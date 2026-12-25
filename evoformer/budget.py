"""Equal-evaluation, cost-aware topology search with measured Pareto objectives.

Search labels are exclusively internal-validation measurements; the external
holdout and its labels are never provided to search().
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import time
import warnings
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import mean_squared_error
from .graph import GraphSpec, GraphModel, estimated_graph_fits
from .specs import Base, Wrap, Spec, fingerprint, estimated_fits
from .topology import encode_topology
from .runtime import RuntimeNode, derive_seed
from .validation import ValidationSpec, holdout_indices, split_digest


def _encode(program, n_samples, n_features):
    """Hash-bucket graph/program structure; fixed-width, no target features."""
    bins = np.zeros(64)
    def add(key, weight=1.):
        h = hashlib.blake2b(str(key).encode(), digest_size=8).digest()
        bins[int.from_bytes(h, 'little') % len(bins)] += weight
    if isinstance(program, GraphSpec):
        registry = {n.id: n for n in program.nodes}
        complexity = len(program.nodes)
        for n in program.nodes:
            add(f"op:{n.op},kind:{n.kind}")
            for p in n.parents:
                add(f"edge:{registry[p].op}.{registry[p].kind}->{n.op}.{n.kind}")
            for k,v in n.params.items():
                if isinstance(v, (int,float)) and not isinstance(v, bool):
                    add(f"param:{n.op}.{k}", np.sign(v)*np.log1p(abs(v)))
        reuse = sum(max(0, sum(n.id in child.parents for child in program.nodes)-1) for n in program.nodes)
        return np.r_[np.log1p(n_samples),np.log1p(n_features),complexity,reuse,1., bins]
    def visit(node):
        add(f"node:{type(node).__name__}:{node.kind}")
        for k,v in node.params.items():
            if isinstance(v, (int,float)) and not isinstance(v, bool):
                add(f"param:{node.kind}.{k}",np.sign(v)*np.log1p(abs(v)))
        if isinstance(node, Wrap):
            for ch in node.children:
                add(f"edge:{node.kind}->{ch.kind}")
                visit(ch)
    visit(program)
    from .specs import node_count
    return np.r_[np.log1p(n_samples),np.log1p(n_features),node_count(program),0.,0.,bins]


def _key(spec):
    return spec.fingerprint() if isinstance(spec, GraphSpec) else hashlib.sha256(fingerprint(spec).encode()).hexdigest()


def _make_model(spec, seed):
    if isinstance(spec, GraphSpec):
        return GraphModel(spec, random_state=seed, n_folds=2)
    return RuntimeNode(spec, seed)


def pareto_indices(objectives: np.ndarray) -> list[int]:
    """Nondominated indices for minimizing all objectives; reject nonfinite rows."""
    a = np.asarray(objectives, dtype=float)
    if a.ndim != 2 or a.shape[1] < 2:
        raise ValueError("At least two objectives required")
    good = np.isfinite(a).all(axis=1)
    selected = []
    for i in range(len(a)):
        if not good[i]:
            continue
        if not any(good[j] and j != i and np.all(a[j] <= a[i]) and np.any(a[j] < a[i]) for j in range(len(a))):
            selected.append(i)
    return selected


@dataclass(frozen=True)
class BudgetConfig:
    evaluations: int = 12
    warmup: int = 6
    validation: ValidationSpec = ValidationSpec()
    random_state: int = 42
    surrogate_every: int = 3
    minimum_surrogate_quality: float = .75
    exploration: float = .5
    time_limit: float | None = None
    max_estimated_fits: int | None = None
    objective: str = "accuracy"  # accuracy | tradeoff
    latency_weight: float = .02
    fit_time_weight: float = .02

    def __post_init__(self):
        if self.evaluations < 2 or self.warmup < 2 or self.warmup >= self.evaluations:
            raise ValueError("Require 2 <= warmup < evaluations")
        if self.surrogate_every < 1 or not 0 < self.minimum_surrogate_quality < 1:
            raise ValueError("Invalid surrogate cadence/quality threshold")
        if self.time_limit is not None and self.time_limit <= 0:
            raise ValueError("Invalid time_limit")
        if self.max_estimated_fits is not None and self.max_estimated_fits < 1:
            raise ValueError("Invalid static fit cap")
        if self.objective not in ("accuracy", "tradeoff") or self.latency_weight < 0 or self.fit_time_weight < 0:
            raise ValueError("Invalid scalarized objective")


@dataclass
class BudgetOutcome:
    arm: str
    selected: object
    model: object
    history: list[dict]
    pareto: list[dict]
    duration: float
    surrogate_seconds: float
    n_evaluated: int
    split_sha256: str

    def predict(self, X):
        return self.model.predict(X)

    def report(self):
        return {"arm":self.arm, "selected":self.selected.to_dict(),"history":self.history,
                "pareto":self.pareto,"duration_seconds":self.duration,
                "surrogate_seconds":self.surrogate_seconds,"n_evaluated":self.n_evaluated,
                "split_sha256":self.split_sha256}


def search_programs(X, y, *, candidates, config: BudgetConfig, arm="random", groups=None):
    """Freeze candidates first; compare random/surrogate/adaptive with equal budget.

    When mode='time', *only single leaf bases* are allowed, because existing
    recursively cross-fitted wrappers are not chronological-safe. Graph DAGs
    also require IID/group validation until a purged nested OOF runtime exists.
    """
    if arm not in ("random", "surrogate", "adaptive"):
        raise ValueError("Invalid search arm")
    X, y = np.asarray(X, float), np.asarray(y, float)
    if X.ndim != 2 or y.shape != (len(X),) or len(X) < 30 or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Expected >=30 aligned finite samples")
    candidates = tuple(candidates)
    if len(candidates) < config.evaluations or len({_key(s) for s in candidates}) != len(candidates):
        raise ValueError("Candidate pool must have enough distinct architectures")
    if config.validation.mode == "time" and any(not isinstance(s, Base) for s in candidates):
        raise ValueError("Temporal split forbids nested random-OOF wrappers/graphs; use leaf bases")
    if config.validation.mode == 'group' and any(isinstance(s, Wrap) for s in candidates):
        raise ValueError('Group evaluation forbids ungrouped inner-OOF wrappers; use bases or group-aware GraphModel')
    tr, va = holdout_indices(len(y), config.validation, groups)
    vgroups = None if groups is None else np.asarray(groups)
    Xtr, yt, Xv, yv = X[tr], y[tr], X[va], y[va]
    var = max(float(np.var(yv)), 1e-10)
    features = np.vstack([_encode(s, len(tr), X.shape[1]) for s in candidates])
    permutation = np.random.default_rng(derive_seed(config.random_state, "budget-pool-order")).permutation(len(candidates))
    seen, records = [], []
    surrogate_seconds = 0.
    tic = time.perf_counter()
    predictor = None
    qualified = False
    quality_ratio = None
    cost_predictor = None
    encoded_all = StandardScaler().fit_transform(features)
    for step in range(config.evaluations):
        if config.time_limit is not None and step >= config.warmup and time.perf_counter()-tic >= config.time_limit:
            break
        remaining = np.asarray([int(j) for j in permutation if int(j) not in seen])
        if step < config.warmup or arm == "random":
            chosen = int(remaining[0])
            decision = "random"
        else:
            if predictor is None or (step - config.warmup) % config.surrogate_every == 0:
                t = time.perf_counter()
                observed = [r for r in records if r["error"] is None]
                if len(observed) >= 5:
                    idx = [r["index"] for r in observed]
                    z = features[idx]
                    target = np.asarray([r["loss"] for r in observed])
                    predictor = make_pipeline(StandardScaler(), Ridge(alpha=10.))
                    predictor.fit(z, target)
                    # Separate measured cost model; candidate-specific rather
                    # than assigning the same average time to all candidates.
                    cost_predictor = make_pipeline(StandardScaler(), Ridge(alpha=25.))
                    cost_predictor.fit(z, np.log1p([r["fit_seconds"] for r in observed]))
                    if len(observed) >= 6:
                        # Nested LOOCV on surrogate data ONLY; compared with
                        # leave-one-out constant baseline, never external test.
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            loo_pred = cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=10.)), z,
                                                         target, cv=LeaveOneOut())
                        baseline_pred = (target.sum()-target) / (len(target)-1)
                        quality_ratio = float(np.mean(np.abs(target-loo_pred)) /
                                              max(float(np.mean(np.abs(target-baseline_pred))), 1e-10))
                        expected_remaining_compute = (config.evaluations-step)*float(np.median([r["fit_seconds"] for r in observed]))
                        # Avoid costly surrogate optimization when candidate
                        # fits are too cheap to amortize even the predictor so far.
                        qualified = bool(quality_ratio < config.minimum_surrogate_quality and
                                         expected_remaining_compute > 2*surrogate_seconds)
                    else:
                        qualified = False
                surrogate_seconds += time.perf_counter()-t
            use_surrogate = predictor is not None and (arm == "surrogate" or qualified)
            if use_surrogate:
                t = time.perf_counter()
                predicted = predictor.predict(features[remaining])
                observed_idx = np.asarray([r["index"] for r in records if r["error"] is None],int)
                distances = np.linalg.norm(encoded_all[remaining,None,:] - encoded_all[None,observed_idx,:],axis=2)
                nearest = np.min(distances,axis=1)
                spread = float(np.std([r["loss"] for r in records if r["error"] is None]))
                # Architecture-dependent exploration proxy (NOT calibrated CI).
                uncertainty = spread * nearest / (1 + nearest)
                estimated_cost = np.expm1(cost_predictor.predict(features[remaining])) if cost_predictor is not None else 0.
                estimated_cost = np.maximum(0., estimated_cost)
                score = predicted - config.exploration*uncertainty
                if config.objective == "tradeoff":
                    score += config.fit_time_weight * estimated_cost
                chosen = int(remaining[np.argmin(score + np.arange(len(score))*1e-10)])
                decision = "surrogate"
                surrogate_seconds += time.perf_counter()-t
            else:
                chosen = int(remaining[0])
                decision = "adaptive_fallback" if arm == "adaptive" else "random"
        s = candidates[chosen]
        start = time.perf_counter()
        error = None
        static_cost = estimated_graph_fits(s, 2) if isinstance(s, GraphSpec) else estimated_fits(s)
        try:
            if isinstance(s, GraphSpec) and next(n.output_type for n in s.nodes if n.id == s.output) != "regression.scalar":
                raise ValueError("Candidate graph must produce scalar prediction")
            if config.max_estimated_fits is not None and static_cost > config.max_estimated_fits:
                raise ValueError("Static fit cap exceeded")
            model = _make_model(s, derive_seed(config.random_state, "candidate", _key(s)))
            model.fit(Xtr, yt, **({"groups":vgroups[tr]} if vgroups is not None else {}))
            pred = model.predict(Xv)
            loss = float(mean_squared_error(yv, pred) / var)
            if not np.isfinite(loss):
                raise ValueError("Invalid validation loss")
            p_start = time.perf_counter()
            for _ in range(3):
                model.predict(Xv)
            latency = (time.perf_counter() - p_start) / 3
        except (ValueError, ArithmeticError, FloatingPointError, OverflowError, ImportError, RuntimeError) as exc:
            loss,latency,error = float('inf'),float('inf'),f"{type(exc).__name__}: {exc}"
        duration_fit = time.perf_counter()-start
        record={"step":step+1,"index":chosen,"spec_sha256":_key(s),
                "decision":decision, "loss":loss,"fit_seconds":duration_fit,
                "predict_seconds":latency,"error":error,"surrogate_cv_mae_ratio":quality_ratio}
        records.append(record)
        seen.append(chosen)
    valid = [r for r in records if r["error"] is None]
    if not valid:
        raise RuntimeError("All candidate architectures failed")
    objectives = np.array([[r["loss"],r["fit_seconds"],r["predict_seconds"]] for r in valid])
    pi = pareto_indices(objectives)
    frontier = [{"index": valid[i]["index"],"loss":valid[i]["loss"],
                 "fit_seconds":valid[i]["fit_seconds"],"predict_seconds":valid[i]["predict_seconds"]} for i in pi]
    score = lambda r: r["loss"] + (config.fit_time_weight*r["fit_seconds"]+
                                  config.latency_weight*r["predict_seconds"] if config.objective=="tradeoff" else 0.)
    best = min(valid, key=score)
    spec = candidates[best["index"]]
    model = _make_model(spec, derive_seed(config.random_state,"final",_key(spec)))
    model.fit(X, y, **({"groups":vgroups} if vgroups is not None else {}))
    return BudgetOutcome(arm, spec, model, records, frontier,
                         time.perf_counter()-tic, surrogate_seconds, len(records), split_digest(tr,va))
