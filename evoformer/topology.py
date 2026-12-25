"""Budgeted search with/without a topology-performance surrogate.

The two arms get the same frozen candidate pool, warm-start, holdout split,
random seeds per architecture and evaluation budget. Test targets are NEVER
used to choose, train or fit the topology predictor.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import time
from typing import Literal

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from .catalog import BASE_CATALOG
from .evolution import _base_params, _wrap_params, random_spec, mutate
from .runtime import RuntimeNode, derive_seed
from .specs import Base, Wrap, Spec, depth, estimated_fits, fingerprint, node_count, WRAPPER_ARITIES


def encode_topology(spec: Spec, *, n_samples: int, n_features: int) -> np.ndarray:
    """Deterministic topology encoding: nodes, depths, kind counts, typed edges.

    No target statistics, validation scores, or fitted model attributes.
    The training-set dimensions are allowed as task-context metadata.
    """
    from .specs import BASE_KINDS
    bcounts: Counter[str] = Counter()
    wcounts: Counter[str] = Counter()
    depths: list[int] = []
    edges = np.zeros(32, dtype=float)
    branch: list[int] = []
    paths = np.zeros(16, dtype=float)
    param_log = []

    def bucket(value: str, size: int) -> int:
        return int.from_bytes(hashlib.blake2b(value.encode(), digest_size=4).digest(), 'little') % size

    def visit(node: Spec, level: int, parent: str = "ROOT"):
        depths.append(level)
        if isinstance(node, Base):
            bcounts[node.kind] += 1
        else:
            wcounts[node.kind] += 1
            branch.append(len(node.children))
            for ix, child in enumerate(node.children):
                name = ("B:" if isinstance(child, Base) else "W:") + child.kind
                edges[bucket(f"{node.kind}->{name}", len(edges))] += 1
                paths[bucket(f"{parent}/{node.kind}/{name}/{ix}", len(paths))] += 1
                visit(child, level + 1, node.kind)
        for val in node.params.values():
            if isinstance(val, (float, int)) and not isinstance(val, bool):
                param_log.append(float(np.sign(val) * np.log1p(abs(val))))

    visit(spec, 0)
    nodes = node_count(spec)
    families = {BASE_CATALOG[k].family for k in bcounts}
    first = [
        np.log1p(n_samples), np.log1p(n_features), nodes, depth(spec),
        np.log1p(estimated_fits(spec)), len(families),
        sum(branch) / max(1, len(branch)), max(branch, default=0),
        np.mean(depths), np.std(depths),
        len(param_log), np.mean(param_log) if param_log else 0,
        float(isinstance(spec, Wrap)),
    ]
    return np.asarray(first + [bcounts[k] for k in BASE_KINDS]
                      + [wcounts[k] for k in WRAPPER_ARITIES] + edges.tolist() + paths.tolist(), dtype=float)


@dataclass(frozen=True)
class TopologySearchConfig:
    """Use the SAME configuration when comparing random and surrogate arms."""
    pool_size: int = 36
    evaluations: int = 12
    warmup: int = 5
    max_depth: int = 3
    max_nodes: int = 7
    max_estimated_fits: int = 18
    validation_fraction: float = 0.25
    exploration: float = 0.4
    node_penalty: float = 0.001
    fit_penalty: float = 0.003
    random_state: int = 42
    bases: tuple[str, ...] = ("ridge", "extra_tree", "tree", "hist_boost", "polynomial", "fourier", "pls", "attention_ridge", "cluster_ridge", "pca_ridge")
    wrappers: tuple[str, ...] = ("average", "attention", "covblend", "blend", "residual", "chain", "bag", "features", "cluster_gate", "select")

    def __post_init__(self):
        from .specs import BASE_KINDS
        if not (2 <= self.warmup < self.evaluations <= self.pool_size):
            raise ValueError("Require 2 <= warmup < evaluations <= pool_size")
        if self.max_depth < 1 or self.max_nodes < 1 or self.max_estimated_fits < 1:
            raise ValueError("Invalid architecture limits")
        if not 0.1 <= self.validation_fraction <= 0.5:
            raise ValueError("validation_fraction must be between 0.1 and 0.5")
        if not set(self.bases).issubset(BASE_KINDS) or not self.bases:
            raise ValueError("Unknown base kinds")
        if not set(self.wrappers).issubset(WRAPPER_ARITIES):
            raise ValueError("Unknown wrappers")
        if self.exploration < 0 or self.node_penalty < 0 or self.fit_penalty < 0:
            raise ValueError("Penalties/exploration must be nonnegative")


def propose_architectures(cfg: TopologySearchConfig) -> tuple[Spec, ...]:
    """Freeze the architecture pool before looking at any validation labels."""
    rng = np.random.default_rng(cfg.random_state)
    bank: dict[str, Spec] = {}

    def add(spec: Spec):
        if (node_count(spec) <= cfg.max_nodes and depth(spec) <= cfg.max_depth
                and estimated_fits(spec) <= cfg.max_estimated_fits):
            bank[fingerprint(spec)] = spec

    # Baseline models, plus explicit attention/covariance controls.
    for name in cfg.bases:
        add(Base(name))
    if len(cfg.bases) >= 2:
        a, b = Base(cfg.bases[0]), Base(cfg.bases[1])
        for name in cfg.wrappers:
            arity = WRAPPER_ARITIES[name][0]
            children = (a,) if arity == 1 else (a, b)
            add(Wrap(name, children, _wrap_params(name, rng)))
        add(Wrap("average", (a, b)))
    attempts = 0
    while len(bank) < cfg.pool_size and attempts < cfg.pool_size * 200:
        attempts += 1
        if rng.random() < 0.4 and bank:
            parent = list(bank.values())[int(rng.integers(len(bank)))]
            spec = mutate(parent, rng, cfg.max_depth, cfg.max_nodes, cfg.bases, cfg.wrappers)
        else:
            spec = random_spec(rng, cfg.max_depth, cfg.bases, cfg.wrappers)
        add(spec)
    if len(bank) < cfg.pool_size:
        raise RuntimeError(f"Could generate only {len(bank)} distinct specs")
    return tuple(list(bank.values())[:cfg.pool_size])


@dataclass
class SearchOutcome:
    arm: str
    best_spec: Spec
    best_internal_score: float
    history: list[dict]
    seconds_search: float
    seconds_predictor: float
    n_evaluated: int
    n_failed: int
    model: RuntimeNode

    def report(self) -> dict:
        return {
            "arm": self.arm, "best_spec": self.best_spec.to_dict(),
            "best_internal_score": self.best_internal_score,
            "seconds_search": round(self.seconds_search, 5),
            "seconds_predictor": round(self.seconds_predictor, 5),
            "n_evaluated": self.n_evaluated, "n_failed": self.n_failed,
            "history": self.history,
        }


def search_topologies(X, y, *, arm: Literal["random", "surrogate"],
                      config: TopologySearchConfig,
                      candidates: tuple[Spec, ...] | None = None) -> SearchOutcome:
    """Compare fixed-pool random search with RF-surrogate topological search.

    Searches one internal holdout, refits the selected architecture on all
    provided training rows. An external test split is solely the caller's job.
    The score to the surrogate is normalized MSE + resource penalties.
    """
    if arm not in ("random", "surrogate"):
        raise ValueError("arm must be random or surrogate")
    X, y = np.asarray(X, float), np.asarray(y, float)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) < 50:
        raise ValueError("Expected >=50 examples, 2D X and 1D y")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Inputs must be finite")
    bank = candidates if candidates is not None else propose_architectures(config)
    if len(bank) < config.evaluations:
        raise ValueError("Candidate pool smaller than evaluation budget")
    cfg = config
    Xtr, Xv, yt, yv = train_test_split(X, y, test_size=cfg.validation_fraction,
                                       random_state=cfg.random_state, shuffle=True)
    var_y = max(float(np.var(yv)), 1e-12)
    bank_features = np.vstack([encode_topology(s, n_samples=len(yt), n_features=X.shape[1]) for s in bank])
    seen: list[int] = []
    scores: list[float] = []
    records: list[dict] = []
    predictor_time = 0.0
    tic = time.perf_counter()
    # Same candidate warmup and same random ranking among remaining for both arms.
    permutation = np.random.default_rng(derive_seed(cfg.random_state, "order")).permutation(len(bank))
    warmup_indices = [int(i) for i in permutation[:cfg.warmup]]

    for step in range(cfg.evaluations):
        if step < cfg.warmup:
            chosen = warmup_indices[step]
        elif arm == "random":
            chosen = int(next(k for k in permutation if int(k) not in seen))
        else:
            t_pred = time.perf_counter()
            labeled = bank_features[seen]
            targets = np.asarray(scores)
            predictor = RandomForestRegressor(n_estimators=32, max_depth=6,
                                              min_samples_leaf=1, max_features=0.9,
                                              n_jobs=1, random_state=derive_seed(cfg.random_state, "surrogate", step))
            predictor.fit(labeled, targets)
            available = np.array([i for i in range(len(bank)) if i not in seen], dtype=int)
            all_tree_pred = np.array([tree.predict(bank_features[available]) for tree in predictor.estimators_])
            mu, sd = all_tree_pred.mean(axis=0), all_tree_pred.std(axis=0)
            # LCB for minimization. Exploration is calibrated to the dispersion
            # of observed objective values; this is NOT a confidence interval.
            acquisition = mu - cfg.exploration * sd
            # stable deterministic tie-break favoring the canonical pool order.
            chosen = int(available[np.argmin(acquisition + available * 1e-9)])
            predictor_time += time.perf_counter() - t_pred
        spec = bank[chosen]
        model_seed = derive_seed(cfg.random_state, "candidate", fingerprint(spec))
        t_fit = time.perf_counter()
        try:
            yhat = RuntimeNode(spec, model_seed).fit(Xtr, yt).predict(Xv)
            nmse = float(mean_squared_error(yv, yhat) / var_y)
            if not np.isfinite(nmse):
                raise ValueError("Nonfinite validation loss")
            score = nmse + cfg.node_penalty * node_count(spec) + cfg.fit_penalty * np.log1p(estimated_fits(spec))
            error = None
        except (ValueError, FloatingPointError, ArithmeticError, OverflowError, ImportError) as exc:
            score, nmse, error = 100., float('inf'), f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - t_fit
        seen.append(chosen)
        scores.append(float(score))
        best_idx = int(np.argmin(scores))
        records.append({"step": step + 1, "index": chosen, "kind": spec.kind,
                        "nmse": round(nmse, 7), "objective": round(float(score), 7),
                        "seconds_fit": round(elapsed, 6),
                        "best_so_far": round(float(scores[best_idx]), 7),
                        "best_spec": bank[seen[best_idx]].to_dict(), "error": error})
    seconds_search = time.perf_counter() - tic
    best_idx = int(np.argmin(scores))
    if not np.isfinite(scores[best_idx]) or scores[best_idx] >= 100:
        raise RuntimeError("No successful architecture in the experiment")
    chosen_spec = bank[seen[best_idx]]
    final_model = RuntimeNode(chosen_spec, derive_seed(cfg.random_state, "final", fingerprint(chosen_spec))).fit(X, y)
    return SearchOutcome(arm, chosen_spec, scores[best_idx], records, seconds_search,
                         predictor_time, len(seen), sum(r['error'] is not None for r in records), final_model)
