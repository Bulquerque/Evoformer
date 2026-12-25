"""Semantic registry: what learns, what composes, and how fitting is scheduled.

Registry entries are declarative metadata, not a second implementation of
estimators.  Each listed component is backed by the v0.2 runtime.
"""
from __future__ import annotations
from dataclasses import dataclass
from types import MappingProxyType
from .specs import BASE_KINDS, WRAPPER_ARITIES, OPTIMIZERS


@dataclass(frozen=True)
class BaseInfo:
    name: str
    family: str
    granularity: str  # elementary | opaque_composite
    train_mechanism: str
    optimizer_choices: tuple[str, ...]
    output: str = "regression.scalar"
    notes: str = ""


@dataclass(frozen=True)
class WrapperInfo:
    name: str
    family: str
    min_children: int
    max_children: int
    fitting: str
    inference: str
    needs_oof: bool
    output: str = "regression.scalar"


# An elementary base is a LEAF AT THE EVO BIAS API; some leaf estimators still
# have non-trivial internal structure (e.g. an MLP, a spline pipeline).
# Opaque composites have an internal ensemble Evoformer cannot mutate yet.
_BASE_ROWS = (
    ("mean", "baseline", "elementary", "constant"),
    ("linear", "linear", "elementary", "least_squares_or_sgd"),
    ("ridge", "linear", "elementary", "regularized_least_squares_or_sgd"),
    ("lasso", "linear", "elementary", "coordinate_descent"),
    ("elastic", "linear", "elementary", "coordinate_descent"),
    ("sgd", "linear", "elementary", "stochastic_gradient"),
    ("huber", "linear", "elementary", "robust_optimization"),
    ("bayesian_ridge", "linear", "elementary", "bayesian_inference"),
    ("kernel_ridge", "kernel", "elementary", "kernel_linear_solver"),
    ("spline", "spline", "elementary", "feature_expansion_ridge"),
    ("knn", "neighbors", "elementary", "instance_based"),
    ("svr", "kernel", "elementary", "support_vector_optimization"),
    ("rbf", "kernel", "elementary", "random_features_ridge"),
    ("tree", "tree", "elementary", "greedy_splits"),
    ("extra_tree", "tree", "elementary", "randomized_greedy_splits"),
    ("neuron", "neural", "elementary", "backpropagation"),
    ("mlp", "neural", "elementary", "backpropagation"),
    ("forest", "tree_ensemble", "opaque_composite", "internal_bagging"),
    ("extra_forest", "tree_ensemble", "opaque_composite", "internal_randomized_bagging"),
    ("gradient_boost", "boosted_ensemble", "opaque_composite", "internal_boosting"),
    ("hist_boost", "boosted_ensemble", "opaque_composite", "internal_histogram_boosting"),
    ("xgboost", "boosted_ensemble", "opaque_composite", "external_xgboost"),
    ("lightgbm", "boosted_ensemble", "opaque_composite", "external_lightgbm"),
    ("catboost", "boosted_ensemble", "opaque_composite", "external_catboost"),
    ("polynomial", "basis_expansion", "elementary", "polynomial_ridge"),
    ("fourier", "basis_expansion", "elementary", "fourier_ridge"),
    ("pls", "latent_linear", "elementary", "partial_least_squares"),
    ("adaboost", "boosted_ensemble", "opaque_composite", "adaptive_boosting"),
    ("random_proj", "random_features", "elementary", "random_projection_ridge"),
    ("attention_ridge", "attention_features", "elementary", "fixed_random_attention_ridge"),
    ("pca_ridge", "latent_linear", "elementary", "pca_then_ridge"),
    ("cluster_ridge", "local_regression", "elementary", "kmeans_conditional_ridge"),
    ("gmm_ridge", "local_regression", "elementary", "gmm_conditional_ridge"),
    ("gaussian_process", "probabilistic_kernel", "elementary", "fixed_kernel_gaussian_process"),
    ("quantile", "robust_regression", "elementary", "quantile_linear_program"),
    ("ransac", "robust_regression", "elementary", "random_consensus"),
    ("omp", "sparse_regression", "elementary", "greedy_sparse_pursuit"),
    ("torch_attention", "trainable_attention", "elementary", "adamw_backpropagation"),
    ("torch_soft_tree", "differentiable_tree", "elementary", "adamw_soft_routing"),
)
BASE_CATALOG = MappingProxyType({
    name: BaseInfo(name, family, granularity, fitting, OPTIMIZERS.get(name, ("auto",)))
    for name, family, granularity, fitting in _BASE_ROWS
})

_WRAPPER_ROWS = (
    ("average", "aggregation", "independent_children", "arithmetic_mean", False),
    ("blend", "aggregation", "crossfit_then_metafit", "positive_ridge_prediction", True),
    ("stack", "aggregation", "crossfit_then_metafit", "ridge_stacking", True),
    ("gate", "aggregation", "crossfit_then_conditional_metafit", "input_dependent_expert_weighting", True),
    ("bag", "resampling", "bootstrap_replicas", "replica_mean", False),
    ("boost", "sequential_training", "fit_iterative_residuals", "additive_stages", False),
    ("residual", "sequential_training", "fit_second_on_in_sample_residual", "additive_correction", False),
    ("chain", "feature_augmentation", "crossfit_first_then_fit_second", "predict_with_augmented_features", True),
    ("attention", "conditional_aggregation", "crossfit_experts_then_fit_attention_keys", "multihead_attention_weighted_prediction", True),
    ("covblend", "aggregation", "crossfit_then_minimize_error_covariance", "simplex_weighted_prediction", True),
    ("features", "feature_transformation", "fit_unsupervised_mapping_then_child", "predict_with_transformed_features", False),
    ("cluster_gate", "conditional_aggregation", "crossfit_experts_then_cluster_error_router", "soft_clustering_weighted_prediction", True),
    ("select", "expert_selection", "crossfit_then_greedy_select", "mean_selected_experts", True),
)
WRAPPER_CATALOG = MappingProxyType({
    name: WrapperInfo(name, family, *WRAPPER_ARITIES[name], fitting, inference, needs_oof)
    for name, family, fitting, inference, needs_oof in _WRAPPER_ROWS
})

assert set(BASE_CATALOG) == set(BASE_KINDS)
assert set(WRAPPER_CATALOG) == set(WRAPPER_ARITIES)


def catalog_summary() -> dict:
    """Only implemented components; sorted deterministically by declaration order."""
    return {
        "bases": [vars(info).copy() for info in BASE_CATALOG.values()],
        "wrappers": [vars(info).copy() for info in WRAPPER_CATALOG.values()],
        "counts": {
            "bases": len(BASE_CATALOG),
            "elementary": sum(b.granularity == "elementary" for b in BASE_CATALOG.values()),
            "opaque_composite": sum(b.granularity == "opaque_composite" for b in BASE_CATALOG.values()),
            "wrappers": len(WRAPPER_CATALOG),
        },
    }
