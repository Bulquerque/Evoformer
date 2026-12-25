"""Resource-aware, deterministic evolutionary search over typed model trees."""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from .runtime import RuntimeNode, derive_seed
from .specs import (BASE_KINDS, WRAPPER_ARITIES, OPTIMIZERS, Base, Wrap, Spec,
                    fingerprint, node_count, depth, from_dict, pretty, estimated_fits)

FAST_BASES = ("hist_boost", "ridge", "forest", "extra_tree", "gradient_boost", "sgd", "tree", "extra_forest", "knn", "rbf", "neuron", "polynomial", "fourier", "pls", "attention_ridge", "pca_ridge", "cluster_ridge", "gmm_ridge")
FAST_WRAPS = ("average", "blend", "stack", "bag", "boost", "residual", "chain", "gate", "attention", "covblend", "features", "cluster_gate", "select")


def _base_params(kind: str, rng: np.random.Generator) -> dict:
    if kind in ("ridge", "lasso", "elastic", "kernel_ridge", "spline"):
        return {"alpha": float(rng.choice([0.01, 0.1, 1.0, 10.0]))}
    if kind in ("pca_ridge", "cluster_ridge", "gmm_ridge"):
        return {"alpha": float(rng.choice([0.1, 1.0, 10.0]))}
    if kind in ("tree", "extra_tree"):
        return {"max_depth": int(rng.choice([2, 3, 5, 8])), "min_samples_leaf": int(rng.choice([1, 2, 4]))}
    if kind in ("xgboost", "lightgbm", "catboost"):
        return {"n_estimators": int(rng.choice([24, 40, 64])), "max_depth": int(rng.choice([3, 4, 6]))}
    if kind in ("forest", "extra_forest"):
        return {"n_estimators": int(rng.choice([12, 20, 32])), "max_depth": int(rng.choice([3, 5, 7]))}
    if kind == "attention_ridge":
        return {"heads": int(rng.choice([1, 2])), "width": int(rng.choice([4, 6]))}
    if kind == "polynomial":
        return {"degree": 2, "alpha": float(rng.choice([0.1, 1.0, 10.0]))}
    if kind == "fourier":
        return {"n_frequencies": int(rng.choice([1, 2])), "alpha": float(rng.choice([0.1, 1.0]))}
    if kind == "pls":
        return {"n_components": int(rng.choice([1, 2, 3]))}
    if kind == "random_proj":
        return {"n_components": int(rng.choice([8, 16, 32]))}
    if kind == "adaboost":
        return {"n_estimators": int(rng.choice([20, 30, 40]))}
    if kind == "rbf":
        return {"n_components": int(rng.choice([32, 64])), "gamma": float(rng.choice([0.1, 0.4, 1.0]))}
    if kind == "knn":
        return {"n_neighbors": int(rng.choice([3, 5, 9]))}
    if kind in ("mlp", "neuron"):
        return {"max_iter": 200}
    if kind == "boost":
        return {}
    return {}


def _wrap_params(kind: str, rng: np.random.Generator) -> dict:
    if kind == "boost":
        return {"n_estimators": int(rng.choice([2, 3, 4])), "learning_rate": float(rng.choice([0.15, 0.3, 0.5]))}
    if kind == "bag":
        return {"n_estimators": int(rng.choice([3, 5]))}
    if kind in ("stack", "blend"):
        return {"alpha": float(rng.choice([0.1, 1.0, 10.0]))}
    if kind == "attention":
        return {"n_folds": 3, "heads": int(rng.choice([1, 2])), "width": int(rng.choice([4, 8])), "alpha": float(rng.choice([5.0, 15.0]))}
    if kind == "features":
        return {"method": str(rng.choice(["pca", "fourier", "cluster_distance", "rbf", "attention"])),
                "max_features": 80, "passthrough": True}
    if kind == "cluster_gate":
        return {"n_folds": 3, "n_clusters": int(rng.choice([2, 3])), "shrink_strength": 10.0}
    if kind == "select":
        return {"n_folds": 3, "max_experts": 2, "min_improvement": 0.002}
    if kind == "covblend":
        return {"n_folds": 3, "shrinkage": float(rng.choice([0.15, 0.4, 0.7]))}
    if kind == "gate":
        return {"alpha": float(rng.choice([3.0, 10.0]))}
    if kind == "residual":
        return {"learning_rate": float(rng.choice([0.25, 0.5, 1.0]))}
    return {}


def random_spec(rng: np.random.Generator, depth_left: int, base_kinds: tuple[str, ...],
                wrapper_kinds: tuple[str, ...]) -> Spec:
    if depth_left <= 1 or rng.random() < 0.55:
        kind = str(rng.choice(base_kinds))
        return Base(kind, _base_params(kind, rng), optimizer=str(rng.choice(OPTIMIZERS.get(kind, ("auto",)))))
    kind = str(rng.choice(wrapper_kinds))
    low, high = WRAPPER_ARITIES[kind]
    arity = int(rng.integers(low, min(high, 3)+1))
    children = tuple(random_spec(rng, depth_left-1, base_kinds, wrapper_kinds) for _ in range(arity))
    return Wrap(kind, children, _wrap_params(kind, rng))


def _paths(spec: Spec, path: tuple[int, ...] = ()) -> list[tuple[int, ...]]:
    result = [path]
    if isinstance(spec, Wrap):
        for k, child in enumerate(spec.children):
            result.extend(_paths(child, path + (k,)))
    return result


def _get(spec: Spec, path: tuple[int, ...]) -> Spec:
    for index in path:
        assert isinstance(spec, Wrap)
        spec = spec.children[index]
    return spec


def _replace(spec: Spec, path: tuple[int, ...], new: Spec) -> Spec:
    if not path:
        return new
    assert isinstance(spec, Wrap)
    children = list(spec.children)
    children[path[0]] = _replace(children[path[0]], path[1:], new)
    return Wrap(spec.kind, tuple(children), copy.deepcopy(spec.params))


def mutate(spec: Spec, rng: np.random.Generator, max_depth: int, max_nodes: int,
           bases: tuple[str, ...], wrappers: tuple[str, ...]) -> Spec:
    """Replace, grow, prune, swap or re-parameterize a random subtree."""
    for _ in range(24):
        paths = _paths(spec)
        path = paths[int(rng.integers(len(paths)))]
        target = _get(spec, path)
        operation = str(rng.choice(["replace", "parameter", "grow", "prune", "swap"]))
        if operation == "replace":
            subtree = random_spec(rng, max_depth-len(path), bases, wrappers)
        elif operation == "parameter":
            if isinstance(target, Base):
                subtree = Base(target.kind, _base_params(target.kind, rng), optimizer=str(rng.choice(OPTIMIZERS.get(target.kind, ("auto",)))))
            else:
                subtree = Wrap(target.kind, target.children, _wrap_params(target.kind, rng))
        elif operation == "grow":
            if isinstance(target, Wrap) and target.kind in ("average", "blend", "stack", "gate", "attention", "covblend") and len(target.children) < WRAPPER_ARITIES[target.kind][1]:
                subtree = Wrap(target.kind, target.children + (random_spec(rng, 1, bases, wrappers),), target.params)
            else:
                candidates = [w for w in wrappers if WRAPPER_ARITIES[w][0] == 1]
                if not candidates:
                    continue
                kind = str(rng.choice(candidates))
                subtree = Wrap(kind, (target,), _wrap_params(kind, rng))
        elif operation == "prune":
            if not isinstance(target, Wrap):
                continue
            subtree = target.children[int(rng.integers(len(target.children)))]
        else:  # swap child order (material for chain, residual)
            if not isinstance(target, Wrap) or len(target.children) < 2:
                continue
            children = list(target.children)
            a, b = rng.choice(len(children), size=2, replace=False)
            children[int(a)], children[int(b)] = children[int(b)], children[int(a)]
            subtree = Wrap(target.kind, tuple(children), target.params)
        mutant = _replace(spec, path, subtree)
        if node_count(mutant) <= max_nodes and depth(mutant) <= max_depth and fingerprint(mutant) != fingerprint(spec):
            return mutant
    return Base(str(rng.choice(bases)))


@dataclass(frozen=True)
class SearchConfig:
    population_size: int = 8
    generations: int = 2
    max_depth: int = 3
    max_nodes: int = 9
    validation_fraction: float = 0.25
    complexity_penalty: float = 0.002
    fit_cost_penalty: float = 0.0  # multiply log1p(estimated nested fit calls)
    max_estimated_fits: int | None = None  # static cost cap; not a wall-time limit
    random_state: int = 42
    base_kinds: tuple[str, ...] = FAST_BASES
    wrapper_kinds: tuple[str, ...] = FAST_WRAPS

    def __post_init__(self):
        if self.population_size < 2 or self.generations < 1:
            raise ValueError("Need population_size>=2, generations>=1")
        if self.max_depth < 1 or self.max_nodes < 1:
            raise ValueError("Need max_depth,max_nodes >= 1")
        if not 0.1 <= self.validation_fraction <= 0.5:
            raise ValueError("validation_fraction must be between 0.1 and 0.5")
        if self.complexity_penalty < 0 or self.fit_cost_penalty < 0:
            raise ValueError("penalties must be nonnegative")
        if self.max_estimated_fits is not None and self.max_estimated_fits < 1:
            raise ValueError("max_estimated_fits must be positive or None")
        if not self.base_kinds or not set(self.base_kinds).issubset(BASE_KINDS):
            raise ValueError("Unknown or empty base kinds")
        if not set(self.wrapper_kinds).issubset(WRAPPER_ARITIES):
            raise ValueError("Unknown wrapper kind")


class EvoformerRegressor(BaseEstimator, RegressorMixin):
    """Evolutionary model-tree regressor with explicit OOF-safe wrappers.

    Search uses one seeded internal holdout; evaluate externally on untouched
    data. Score = normalized MSE + node penalty + estimated-fit penalty.
    Estimated base fits count recursive training calls, NOT FLOPs or seconds.
    """

    def __init__(self, config: SearchConfig | None = None):
        self.config = config if config is not None else SearchConfig()

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) < 32:
            raise ValueError("Expected 2D X, 1D y and >=32 samples for evolutionary search")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Input must be finite")
        cfg = self.config
        self.n_features_in_ = X.shape[1]
        train_X, valid_X, train_y, valid_y = train_test_split(
            X, y, test_size=cfg.validation_fraction, random_state=cfg.random_state, shuffle=True)
        rng = np.random.default_rng(cfg.random_state)
        baseline = [Base(b) for b in cfg.base_kinds]
        n_baseline = min(len(baseline), max(2, cfg.population_size // 2))
        population = baseline[:n_baseline]
        # Give compositions a fair chance in the first generation. This is
        # important because selection otherwise favors only seeded bases.
        for kind in cfg.wrapper_kinds:
            if len(population) >= cfg.population_size:
                break
            arity = WRAPPER_ARITIES[kind][0]
            candidate = Wrap(kind, tuple(Base(cfg.base_kinds[i % len(cfg.base_kinds)])
                                         for i in range(arity)), _wrap_params(kind, rng))
            if node_count(candidate) <= cfg.max_nodes and depth(candidate) <= cfg.max_depth:
                population.append(candidate)
        while len(population) < cfg.population_size:
            candidate = random_spec(rng, cfg.max_depth, cfg.base_kinds, cfg.wrapper_kinds)
            if node_count(candidate) > cfg.max_nodes:
                candidate = Base(str(rng.choice(cfg.base_kinds)))
            population.append(candidate)
        cache: dict[str, dict[str, Any]] = {}
        history: list[dict[str, Any]] = []
        y_var = max(float(np.var(valid_y)), 1e-12)

        def evaluate(spec: Spec) -> dict[str, Any]:
            key = fingerprint(spec)
            if key not in cache:
                tic = time.perf_counter()
                fits = estimated_fits(spec)
                if cfg.max_estimated_fits is not None and fits > cfg.max_estimated_fits:
                    cache[key] = {"score": float("inf"), "nmse": float("inf"),
                                  "error": f"Static cost cap exceeded: {fits}>{cfg.max_estimated_fits}"}
                else:
                    try:
                        runtime = RuntimeNode(spec, derive_seed(cfg.random_state, "candidate", key))
                        pred = runtime.fit(train_X, train_y).predict(valid_X)
                        loss = float(mean_squared_error(valid_y, pred)) / y_var
                        score = (loss + cfg.complexity_penalty * node_count(spec)
                                 + cfg.fit_cost_penalty * float(np.log1p(fits)))
                        cache[key] = {"score": score, "nmse": loss, "error": None}
                    except (ValueError, FloatingPointError, OverflowError, ArithmeticError) as exc:
                        cache[key] = {"score": float("inf"), "nmse": float("inf"), "error": f"{type(exc).__name__}: {exc}"}
                cache[key]["seconds"] = round(time.perf_counter()-tic, 4)
                cache[key]["nodes"] = node_count(spec)
                cache[key]["depth"] = depth(spec)
                cache[key]["estimated_fit_calls"] = estimated_fits(spec)
            return cache[key]

        for generation in range(cfg.generations):
            ranked = sorted(population, key=lambda candidate: evaluate(candidate)["score"])
            best = ranked[0]
            history.append({"generation": generation, "best_score": evaluate(best)["score"],
                            "best_nmse": evaluate(best)["nmse"], "best_structure": pretty(best),
                            "unique_evaluated": len(cache)})
            elite_size = max(2, cfg.population_size // 3)
            elites = ranked[:elite_size]
            next_gen = list(elites)
            # Tournament selection with deterministic random generator.
            while len(next_gen) < cfg.population_size:
                sampled = rng.choice(len(ranked), size=min(3, len(ranked)), replace=False)
                parent = ranked[min((int(i) for i in sampled), key=lambda i: evaluate(ranked[i])["score"])]
                child = (random_spec(rng, cfg.max_depth, cfg.base_kinds, cfg.wrapper_kinds)
                         if rng.random() < 0.18 else
                         mutate(parent, rng, cfg.max_depth, cfg.max_nodes, cfg.base_kinds, cfg.wrapper_kinds))
                if node_count(child) <= cfg.max_nodes and depth(child) <= cfg.max_depth:
                    next_gen.append(child)
                else:
                    next_gen.append(Base(str(rng.choice(cfg.base_kinds))))
            population = next_gen
        # Select across ALL evaluated candidates, not just the last generation.
        for candidate in population:
            evaluate(candidate)
        candidates = {fingerprint(c): c for c in population}
        # Preserve earlier evaluated candidates by reconstructing their immutable specs.
        candidates.update({key: from_dict(json.loads(key)) for key in cache})
        best_key = min(cache, key=lambda key: cache[key]["score"])
        if not np.isfinite(cache[best_key]["score"]):
            raise RuntimeError(f"All Evoformer candidates failed: {[v['error'] for v in cache.values()][:5]}")
        self.best_spec_ = candidates[best_key]
        self.best_score_ = cache[best_key]["score"]
        self.history_ = history
        self.candidates_ = [{"spec": json.loads(k), **v} for k, v in sorted(cache.items(), key=lambda item: item[1]["score"])]
        self.model_ = RuntimeNode(self.best_spec_, derive_seed(cfg.random_state, "final", best_key)).fit(X, y)
        return self

    def predict(self, X):
        if not hasattr(self, "model_"):
            raise ValueError("Call fit before predict")
        return self.model_.predict(X)

    def analysis(self, **kwargs):
        """Inspect the selected architecture without fitting any other models."""
        if not hasattr(self, "best_spec_"):
            raise ValueError("Call fit before analysis")
        from .design import analyze_spec
        return analyze_spec(self.best_spec_, **kwargs)

    def report(self) -> dict[str, Any]:
        if not hasattr(self, "model_"):
            raise ValueError("Call fit before report")
        return {"best": self.best_spec_.to_dict(), "best_score": self.best_score_,
                "best_tree": pretty(self.best_spec_), "history": self.history_,
                "evaluated": len(self.candidates_), "leaderboard": self.candidates_}


class EvoformerModel(BaseEstimator, RegressorMixin):
    """Manually specified heterogeneous architecture without evolutionary search."""
    def __init__(self, spec: Spec, random_state: int = 42):
        self.spec = spec
        self.random_state = random_state

    def fit(self, X, y):
        self.model_ = RuntimeNode(self.spec, self.random_state).fit(X, y)
        self.n_features_in_ = self.model_.n_features_in_
        return self

    def predict(self, X):
        if not hasattr(self, "model_"):
            raise ValueError("Call fit before predict")
        return self.model_.predict(X)

    def analysis(self, **kwargs):
        """Inspect the hand-built architecture without training."""
        from .design import analyze_spec
        return analyze_spec(self.spec, **kwargs)
