"""CPU-friendly heterogeneous regression bases. sklearn owns numerical kernels."""
from __future__ import annotations
from sklearn.dummy import DummyRegressor
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import AdaBoostRegressor
from sklearn.preprocessing import PolynomialFeatures
import numpy as np
from .attention import RandomFeatureAttention
from .modules import FourierFeatureMap
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, SGDRegressor, HuberRegressor, BayesianRidge, QuantileRegressor, RANSACRegressor, OrthogonalMatchingPursuit
from sklearn.tree import DecisionTreeRegressor, ExtraTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.kernel_approximation import RBFSampler
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF as GaussianRBF, WhiteKernel
from .specs import Base



class AdaptivePLSRegressor(BaseEstimator, RegressorMixin):
    """Clip PLS components to training rank; sklearn can return (n,1)."""
    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X, y):
        n = min(self.n_components, X.shape[1], X.shape[0] - 1)
        self.model_ = PLSRegression(n_components=n).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X).reshape(-1)

def build_base(spec: Base, seed: int, n_samples: int):
    p = dict(spec.params)
    s = seed
    kind = spec.kind
    optimizer = spec.optimizer
    if kind == "torch_soft_tree":
        from .torch_models import TorchSoftTreeRegressor
        return TorchSoftTreeRegressor(depth=p.get("depth", 2), epochs=p.get("epochs",60),
                   lr=p.get("lr", .01),temperature=p.get("temperature",1.), random_state=s)
    if kind == "torch_attention":
        from .torch_models import TorchAttentionRegressor
        return TorchAttentionRegressor(width=p.get("width", 8), heads=p.get("heads", 2),
                  epochs=p.get("epochs", 30), lr=p.get("lr", 0.01),
                  weight_decay=p.get("weight_decay", 0.001),
                  batch_size=p.get("batch_size", 64), random_state=s)
    if kind == "gaussian_process":
        if n_samples > 1500:
            raise ValueError("GaussianProcess limited to <=1500 rows: cubic training cost")
        return make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel=GaussianRBF(length_scale=1.),
                         alpha=p.get("alpha", 0.1), normalize_y=True, optimizer=None))
    if kind == "quantile":
        return make_pipeline(StandardScaler(), QuantileRegressor(quantile=p.get("quantile", .5),
                                                   alpha=p.get("alpha", .01), solver="highs"))
    if kind == "ransac":
        return make_pipeline(StandardScaler(), RANSACRegressor(estimator=Ridge(alpha=1.),
                         min_samples=p.get("min_samples", .6), random_state=s))
    if kind == "omp":
        return make_pipeline(StandardScaler(), OrthogonalMatchingPursuit(
                         n_nonzero_coefs=p.get("n_nonzero_coefs", 3)))
    if kind == "pca_ridge":
        from .modules import AdaptivePCA
        return make_pipeline(StandardScaler(), AdaptivePCA(n_components=p.get("n_components", 4), random_state=s), Ridge(alpha=p.get("alpha", 1.0)))
    if kind in ("cluster_ridge", "gmm_ridge"):
        from .modules import LocalRidge
        return LocalRidge(method="kmeans" if kind == "cluster_ridge" else "gmm",
                          n_clusters=p.get("n_clusters", 3), alpha=p.get("alpha", 1.0),
                          temperature=p.get("temperature", 1.0), random_state=s)
    if kind == "polynomial":
        return make_pipeline(StandardScaler(), PolynomialFeatures(degree=p.get("degree", 2), include_bias=False), Ridge(alpha=p.get("alpha", 1.0)))
    if kind == "fourier":
        return make_pipeline(StandardScaler(), FourierFeatureMap(n_frequencies=p.get("n_frequencies", 2)), Ridge(alpha=p.get("alpha", 1.0)))
    if kind == "pls":
        return make_pipeline(StandardScaler(), AdaptivePLSRegressor(n_components=p.get("n_components", 2)))
    if kind == "adaboost":
        return AdaBoostRegressor(n_estimators=p.get("n_estimators", 30), learning_rate=p.get("learning_rate", 0.15), random_state=s)
    if kind == "random_proj":
        from sklearn.random_projection import GaussianRandomProjection
        return make_pipeline(StandardScaler(), GaussianRandomProjection(n_components=p.get("n_components", 16), random_state=s), Ridge(alpha=p.get("alpha", 1.0)))
    if kind == "attention_ridge":
        return make_pipeline(StandardScaler(), RandomFeatureAttention(width=p.get("width", 6), heads=p.get("heads", 2), random_state=s), StandardScaler(), Ridge(alpha=p.get("alpha", 1.0)))
    if kind == "mean":
        return DummyRegressor(strategy="mean")
    if kind == "linear":
        if optimizer == "gradient_descent":
            return make_pipeline(StandardScaler(), SGDRegressor(penalty=None, max_iter=2000, tol=1e-5, random_state=s))
        return LinearRegression()
    if kind == "ridge":
        if optimizer == "gradient_descent":
            return make_pipeline(StandardScaler(), SGDRegressor(alpha=p.get("alpha", 1.0)/n_samples, max_iter=2500, tol=1e-5, random_state=s))
        return make_pipeline(StandardScaler(), Ridge(alpha=p.get("alpha", 1.0)))
    if kind == "bayesian_ridge":
        return make_pipeline(StandardScaler(), BayesianRidge())
    if kind == "kernel_ridge":
        return make_pipeline(StandardScaler(), KernelRidge(kernel="rbf", alpha=p.get("alpha", 1.0), gamma=p.get("gamma", 0.25)))
    if kind == "spline":
        return make_pipeline(StandardScaler(), SplineTransformer(n_knots=p.get("n_knots", 4), degree=p.get("degree", 3)), Ridge(alpha=p.get("alpha", 1.0)))
    if kind == "lasso":
        return make_pipeline(StandardScaler(), Lasso(alpha=p.get("alpha", 0.01), max_iter=3000, random_state=s))
    if kind == "elastic":
        return make_pipeline(StandardScaler(), ElasticNet(alpha=p.get("alpha", 0.01), l1_ratio=p.get("l1_ratio", 0.5), max_iter=3000, random_state=s))
    if kind == "sgd":
        return make_pipeline(StandardScaler(), SGDRegressor(alpha=p.get("alpha", 0.0001), max_iter=p.get("max_iter", 1000), tol=1e-3, random_state=s))
    if kind == "huber":
        return make_pipeline(StandardScaler(), HuberRegressor(epsilon=p.get("epsilon", 1.35), alpha=p.get("alpha", 0.0001), max_iter=300))
    if kind == "tree":
        return DecisionTreeRegressor(max_depth=p.get("max_depth", 5), min_samples_leaf=p.get("min_samples_leaf", 2), random_state=s)
    if kind == "extra_tree":
        return ExtraTreeRegressor(max_depth=p.get("max_depth", 6), min_samples_leaf=p.get("min_samples_leaf", 2), random_state=s)
    if kind == "forest":
        return RandomForestRegressor(n_estimators=p.get("n_estimators", 32), max_depth=p.get("max_depth", 7), min_samples_leaf=p.get("min_samples_leaf", 2), n_jobs=1, random_state=s)
    if kind == "extra_forest":
        return ExtraTreesRegressor(n_estimators=p.get("n_estimators", 32), max_depth=p.get("max_depth", 7), min_samples_leaf=p.get("min_samples_leaf", 2), n_jobs=1, random_state=s)
    if kind == "gradient_boost":
        return GradientBoostingRegressor(n_estimators=p.get("n_estimators", 45), learning_rate=p.get("learning_rate", 0.08), max_depth=p.get("max_depth", 2), random_state=s)
    if kind == "hist_boost":
        return HistGradientBoostingRegressor(max_iter=p.get("max_iter", 50), learning_rate=p.get("learning_rate", 0.08), max_leaf_nodes=p.get("max_leaf_nodes", 15), random_state=s)
    if kind == "knn":
        return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=p.get("n_neighbors", 5), weights=p.get("weights", "distance")))
    if kind == "svr":
        return make_pipeline(StandardScaler(), SVR(C=p.get("C", 1.0), epsilon=p.get("epsilon", 0.1), gamma=p.get("gamma", "scale")))
    if kind == "rbf":
        return make_pipeline(StandardScaler(), RBFSampler(n_components=p.get("n_components", 64), gamma=p.get("gamma", 0.4), random_state=s), Ridge(alpha=p.get("alpha", 1.0)))
    if kind == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ImportError("Install optional booster: pip install evoformer[boosters]") from exc
        return XGBRegressor(n_estimators=p.get("n_estimators", 40), max_depth=p.get("max_depth", 4), learning_rate=p.get("learning_rate", 0.08), n_jobs=1, random_state=s, verbosity=0)
    if kind == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as exc:
            raise ImportError("Install optional booster: pip install evoformer[boosters]") from exc
        return LGBMRegressor(n_estimators=p.get("n_estimators", 40), max_depth=p.get("max_depth", 5), learning_rate=p.get("learning_rate", 0.08), n_jobs=1, random_state=s, verbosity=-1, min_child_samples=5)
    if kind == "catboost":
        try:
            from catboost import CatBoostRegressor
        except ImportError as exc:
            raise ImportError("Install optional booster: pip install evoformer[boosters]") from exc
        return CatBoostRegressor(iterations=p.get("n_estimators", 40), depth=p.get("max_depth", 5), learning_rate=p.get("learning_rate", 0.08), random_seed=s, verbose=False, thread_count=1, allow_writing_files=False)
    if kind in ("mlp", "neuron"):
        hidden = tuple(p.get("hidden_layer_sizes", (12,))) if kind == "mlp" else (1,)
        solver = "sgd" if optimizer == "gradient_descent" else "adam"
        return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=hidden, solver=solver, alpha=p.get("alpha", 0.01), max_iter=p.get("max_iter", 350), learning_rate_init=0.01 if solver == "sgd" else 0.001, early_stopping=False, random_state=s))
    raise ValueError(f"Unknown base {kind}")
