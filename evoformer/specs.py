"""Immutable, serializable, shape-checked grammar for Evoformer model trees."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Union

OPTIMIZERS = {
    "linear": ("auto", "closed_form", "gradient_descent"),
    "ridge": ("auto", "closed_form", "gradient_descent"),
    "sgd": ("auto", "gradient_descent"),
    "mlp": ("auto", "adam", "gradient_descent"),
    "neuron": ("auto", "adam", "gradient_descent"),
    "torch_attention": ("auto", "adam"),
    "torch_soft_tree": ("auto", "adam"),
}

BASE_KINDS = (
    "mean", "linear", "ridge", "lasso", "elastic", "sgd", "huber", "bayesian_ridge", "kernel_ridge", "spline", "tree",
    "extra_tree", "forest", "extra_forest", "gradient_boost", "hist_boost",
    "knn", "svr", "rbf", "mlp", "neuron", "xgboost", "lightgbm", "catboost",
    "polynomial", "fourier", "pls", "adaboost", "random_proj", "attention_ridge",
    "pca_ridge", "cluster_ridge", "gmm_ridge",
    "gaussian_process", "quantile", "ransac", "omp", "torch_attention", "torch_soft_tree",
)
WRAPPER_ARITIES = {
    "average": (2, 5), "blend": (2, 5), "stack": (2, 4),
    "gate": (2, 4), "bag": (1, 1), "boost": (1, 1),
    "residual": (2, 2), "chain": (2, 2),
    "attention": (2, 5), "covblend": (2, 5),
    "features": (1, 1), "cluster_gate": (2, 5), "select": (2, 5),
}
# Only known hyperparameters may be serialized as model configuration.
BASE_PARAMS = {
    "mean": set(), "linear": set(), "bayesian_ridge": set(),
    "kernel_ridge": {"alpha", "gamma"}, "spline": {"alpha", "n_knots", "degree"},
    "ridge": {"alpha"}, "lasso": {"alpha"},
    "elastic": {"alpha", "l1_ratio"}, "sgd": {"alpha", "max_iter"},
    "huber": {"epsilon", "alpha"},
    "tree": {"max_depth", "min_samples_leaf"},
    "extra_tree": {"max_depth", "min_samples_leaf"},
    "forest": {"n_estimators", "max_depth", "min_samples_leaf"},
    "extra_forest": {"n_estimators", "max_depth", "min_samples_leaf"},
    "gradient_boost": {"n_estimators", "learning_rate", "max_depth"},
    "hist_boost": {"max_iter", "learning_rate", "max_leaf_nodes"},
    "knn": {"n_neighbors", "weights"},
    "svr": {"C", "epsilon", "gamma"},
    "rbf": {"n_components", "gamma", "alpha"},
    "mlp": {"hidden_layer_sizes", "alpha", "max_iter"},
    "neuron": {"alpha", "max_iter"},
    "xgboost": {"n_estimators", "learning_rate", "max_depth"},
    "lightgbm": {"n_estimators", "learning_rate", "max_depth"},
    "catboost": {"n_estimators", "learning_rate", "max_depth"},
    "polynomial": {"degree", "alpha"},
    "fourier": {"n_frequencies", "alpha"},
    "pls": {"n_components"},
    "adaboost": {"n_estimators", "learning_rate"},
    "random_proj": {"n_components", "alpha"},
    "attention_ridge": {"width", "heads", "alpha"},
    "pca_ridge": {"n_components", "alpha"},
    "cluster_ridge": {"n_clusters", "alpha", "temperature"},
    "gmm_ridge": {"n_clusters", "alpha"},
    "gaussian_process": {"alpha"}, "quantile": {"quantile", "alpha"},
    "ransac": {"min_samples"}, "omp": {"n_nonzero_coefs"},
    "torch_attention": {"width", "heads", "epochs", "lr", "weight_decay", "batch_size"},
    "torch_soft_tree": {"depth", "epochs", "lr", "temperature"},
}
WRAPPER_PARAMS = {
    "average": set(), "blend": {"alpha"},
    "stack": {"alpha", "n_folds", "passthrough"},
    "gate": {"alpha", "n_folds", "temperature"},
    "bag": {"n_estimators", "sample_fraction"},
    "boost": {"n_estimators", "learning_rate"},
    "residual": {"learning_rate"}, "chain": {"n_folds"},
    "attention": {"n_folds", "temperature", "alpha", "heads", "width"},
    "covblend": {"n_folds", "shrinkage"},
    "features": {"method", "n_components", "n_clusters", "n_frequencies", "width", "heads", "degree", "max_features", "passthrough"},
    "cluster_gate": {"n_clusters", "n_folds", "temperature", "shrink_strength"},
    "select": {"n_folds", "max_experts", "min_improvement"},
}


def _clean_params(params: dict[str, Any], allowed: set[str]) -> None:
    if unknown := (set(params) - allowed):
        raise ValueError(f"Unsupported parameter(s): {sorted(unknown)}")
    for key, val in params.items():
        if isinstance(val, bool) or not isinstance(val, (float, int, str, tuple, list)):
            if not (key == "passthrough" and isinstance(val, bool)):
                raise ValueError(f"Invalid parameter type: {key}={val!r}")
        if isinstance(val, (tuple, list)) and not all(isinstance(v, int) and v > 0 for v in val):
            raise ValueError(f"Invalid dimensions: {key}={val!r}")
        if isinstance(val, (int, float)) and key in {"alpha", "C", "learning_rate", "gamma", "temperature", "sample_fraction", "l1_ratio", "lr"} and val <= 0:
            raise ValueError(f"{key} must be positive")
        if isinstance(val, float) and not __import__("math").isfinite(val):
            raise ValueError(f"Nonfinite parameter: {key}")
        if key == "shrink_strength" and val < 0:
            raise ValueError("shrink_strength must be nonnegative")
        if key in {"n_estimators", "n_folds", "n_neighbors", "n_components", "max_iter", "min_samples_leaf", "max_depth", "max_leaf_nodes", "n_knots", "degree", "n_frequencies", "heads", "width", "n_clusters", "max_features", "max_experts", "epochs", "batch_size", "n_nonzero_coefs"} and (not isinstance(val, int) or val < 1):
            raise ValueError(f"{key} must be a positive integer")
    if "quantile" in params and not 0 < params["quantile"] < 1:
        raise ValueError("quantile must be strictly in (0,1)")
    if "weight_decay" in params and params["weight_decay"] < 0:
        raise ValueError("weight_decay must be nonnegative")
    if "min_samples" in params and not 0 < params["min_samples"] <= 1:
        raise ValueError("min_samples must be a fraction in (0,1]")
    if "method" in params and params["method"] not in {"pca", "fourier", "polynomial", "rbf", "cluster_distance", "attention", "standard"}:
        raise ValueError("Unknown feature transformation method")
    if "min_improvement" in params and not 0 <= params["min_improvement"] <= 1:
        raise ValueError("min_improvement must be in [0, 1]")
    if "sample_fraction" in params and params["sample_fraction"] > 1:
        raise ValueError("sample_fraction must be <= 1")
    if "shrinkage" in params and not 0 <= params["shrinkage"] <= 1:
        raise ValueError("shrinkage must be between 0 and 1")
    if "l1_ratio" in params and params["l1_ratio"] > 1:
        raise ValueError("l1_ratio must be <= 1")
    if "n_folds" in params and params["n_folds"] < 2:
        raise ValueError("n_folds must be >= 2")


@dataclass(frozen=True)
class Base:
    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    optimizer: str = "auto"

    def __post_init__(self) -> None:
        if self.kind not in BASE_KINDS:
            raise ValueError(f"Unknown base: {self.kind}")
        _clean_params(self.params, BASE_PARAMS[self.kind])
        if self.optimizer not in OPTIMIZERS.get(self.kind, ("auto",)):
            raise ValueError(f"Optimizer {self.optimizer!r} not valid for {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"type": "base", "kind": self.kind, "params": self.params, "optimizer": self.optimizer}


@dataclass(frozen=True)
class Wrap:
    kind: str
    children: tuple["Spec", ...]
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in WRAPPER_ARITIES:
            raise ValueError(f"Unknown wrapper: {self.kind}")
        low, high = WRAPPER_ARITIES[self.kind]
        if not low <= len(self.children) <= high:
            raise ValueError(f"Wrapper {self.kind} expects {low}..{high} children")
        if not all(isinstance(child, (Base, Wrap)) for child in self.children):
            raise TypeError("Wrapper children must be Base or Wrap")
        _clean_params(self.params, WRAPPER_PARAMS[self.kind])

    def to_dict(self) -> dict[str, Any]:
        return {"type": "wrap", "kind": self.kind, "params": self.params,
                "children": [c.to_dict() for c in self.children]}


Spec = Union[Base, Wrap]


def from_dict(data: dict[str, Any]) -> Spec:
    if not isinstance(data, dict):
        raise TypeError("Spec must be a dictionary")
    allowed = ({"type", "kind", "params", "optimizer"} if data.get("type") == "base"
               else {"type", "kind", "params", "children"})
    required = allowed - ({"optimizer"} if data.get("type") == "base" else set())
    if not required.issubset(data) or not set(data).issubset(allowed):
        raise ValueError("Unexpected or missing keys in model spec")
    if data["type"] == "base":
        return Base(data["kind"], dict(data["params"]), optimizer=data.get("optimizer", "auto"))
    if data["type"] == "wrap":
        return Wrap(data["kind"], tuple(from_dict(c) for c in data["children"]), dict(data["params"]))
    raise ValueError("type must be 'base' or 'wrap'")


def fingerprint(spec: Spec) -> str:
    return json.dumps(spec.to_dict(), sort_keys=True, separators=(",", ":"))


def node_count(spec: Spec) -> int:
    return 1 if isinstance(spec, Base) else 1 + sum(node_count(c) for c in spec.children)


def depth(spec: Spec) -> int:
    return 1 if isinstance(spec, Base) else 1 + max(depth(c) for c in spec.children)


def pretty(spec: Spec, indent: int = 0) -> str:
    label = f"{spec.kind} {spec.params}" if spec.params else spec.kind
    if isinstance(spec, Base) and spec.optimizer != "auto":
        label += f" [{spec.optimizer}]"
    line = "  " * indent + ("B " if isinstance(spec, Base) else "W ") + label
    if isinstance(spec, Base):
        return line
    return "\n".join([line] + [pretty(c, indent + 1) for c in spec.children])


def estimated_fits(spec: Spec) -> int:
    """Approximate count of nested base fit operations, not CPU seconds.

    This intentionally ignores algorithm-specific cost: a ridge fit and a
    forest fit both count as one; use measured seconds for actual comparisons.
    """
    if isinstance(spec, Base):
        return 1
    p = spec.params
    if spec.kind in ("stack", "gate", "blend", "attention", "covblend", "cluster_gate", "select"):
        return 1 + (p.get("n_folds", 3) + 1) * sum(estimated_fits(c) for c in spec.children)
    if spec.kind == "chain":
        return (p.get("n_folds", 3) + 1) * estimated_fits(spec.children[0]) + estimated_fits(spec.children[1])
    if spec.kind == "bag":
        return p.get("n_estimators", 5) * estimated_fits(spec.children[0])
    if spec.kind == "boost":
        return p.get("n_estimators", 3) * estimated_fits(spec.children[0])
    return sum(estimated_fits(c) for c in spec.children)
