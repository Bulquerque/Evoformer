"""Middle layer: representation maps and local learning. All transforms fit on training X only.

The library deliberately keeps two syntax classes (Base and Wrap).
This module contains algorithms *inside* a base or wrapper, not another syntax node.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from math import comb

from .attention import RandomFeatureAttention, softmax
class FourierFeatureMap(BaseEstimator, TransformerMixin):
    """Per-column sin/cos periodic features; conservative feature counts."""
    def __init__(self, n_frequencies=2):
        self.n_frequencies = n_frequencies

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        blocks = [X]
        for j in range(1, self.n_frequencies + 1):
            blocks.extend((np.sin(np.pi * j * X), np.cos(np.pi * j * X)))
        return np.column_stack(blocks)


class AdaptivePCA(BaseEstimator, TransformerMixin):
    def __init__(self, n_components: int = 4, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        nc = min(self.n_components, X.shape[0] - 1, X.shape[1])
        self.pca_ = PCA(n_components=nc, svd_solver="full").fit(X)
        return self

    def transform(self, X):
        return self.pca_.transform(X)


class ClusterDistanceFeatures(BaseEstimator, TransformerMixin):
    """Unsupervised KMeans distance to centroids, not a predictor by itself."""
    def __init__(self, n_clusters: int = 3, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        nc = min(self.n_clusters, max(1, len(X) // 6))
        self.model_ = KMeans(n_clusters=nc, n_init=5, random_state=self.random_state).fit(X)
        return self

    def transform(self, X):
        return self.model_.transform(np.asarray(X, float))


class FeatureMapper:
    """Bounded feature expansion with an explicit, inspectable output dimension."""
    def __init__(self, method="pca", *, n_components=4, n_clusters=3,
                 n_frequencies=2, degree=2, heads=2, width=4,
                 passthrough=True, max_features=128, random_state=42):
        self.method = method
        self.n_components = int(n_components)
        self.n_clusters = int(n_clusters)
        self.n_frequencies = int(n_frequencies)
        self.degree = int(degree)
        self.heads = int(heads)
        self.width = int(width)
        self.passthrough = bool(passthrough)
        self.max_features = int(max_features)
        self.random_state = int(random_state)

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.in_dim_ = X.shape[1]
        self.scaler_ = StandardScaler().fit(X)
        z = self.scaler_.transform(X)
        m = self.method
        if m == "standard":
            self.model_ = None
        elif m == "pca":
            self.model_ = AdaptivePCA(self.n_components, self.random_state).fit(z)
        elif m == "fourier":
            if self.n_frequencies > 16 or z.shape[1] * (1 + 2 * self.n_frequencies) + (z.shape[1] if self.passthrough else 0) > self.max_features:
                raise ValueError("Feature map Fourier expansion exceeds safe feature budget")
            self.model_ = FourierFeatureMap(self.n_frequencies).fit(z)
        elif m == "polynomial":
            if self.degree > 4 or comb(z.shape[1] + self.degree, self.degree) - 1 + (z.shape[1] if self.passthrough else 0) > self.max_features:
                raise ValueError("Feature map polynomial expansion exceeds safe feature budget")
            self.model_ = PolynomialFeatures(degree=self.degree, include_bias=False).fit(z)
        elif m == "rbf":
            self.model_ = RBFSampler(n_components=self.n_components, random_state=self.random_state).fit(z)
        elif m == "cluster_distance":
            self.model_ = ClusterDistanceFeatures(self.n_clusters, self.random_state).fit(z)
        elif m == "attention":
            if X.shape[1] > 64 or self.width > 32 or self.heads > 8:
                raise ValueError("Attention feature map is O(p²); limit p to 64")
            self.model_ = RandomFeatureAttention(width=self.width, heads=self.heads, random_state=self.random_state).fit(z)
        else:
            raise ValueError("Invalid feature map")
        # Validate max feature budget before completing fit.
        self.out_dim_ = self.transform(X[:1]).shape[1]
        if self.out_dim_ > self.max_features:
            raise ValueError(f"Feature map expands to {self.out_dim_} > max_features={self.max_features}")
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        if X.ndim != 2 or X.shape[1] != self.in_dim_:
            raise ValueError("Feature mapper input dimension mismatch")
        z = self.scaler_.transform(X)
        if self.method == "standard":
            features = z
        else:
            features = self.model_.transform(z)
        result = np.column_stack((X, features)) if self.passthrough else np.asarray(features, float)
        if result.shape[1] > self.max_features:
            raise ValueError("Feature budget exceeded")
        if not np.isfinite(result).all():
            raise ValueError("Feature map produced nonfinite values")
        return result


class LocalRidge(BaseEstimator, RegressorMixin):
    """Unsupervised cluster responsibilities; supervised locally-regularized regressors.

    KMeans is hard assignment with a smooth distance router; GMM is probabilistic.
    Small local groups shrink toward global Ridge via sample-weight smoothing.
    """
    def __init__(self, method="kmeans", n_clusters=3, alpha=1.0,
                 temperature=1.0, random_state=42):
        self.method = method
        self.n_clusters = n_clusters
        self.alpha = alpha
        self.temperature = temperature
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.scaler_ = StandardScaler().fit(X)
        z = self.scaler_.transform(X)
        nc = min(self.n_clusters, max(1, len(X)//12))
        if self.method == "kmeans":
            self.clusters_ = KMeans(n_clusters=nc, n_init=5, random_state=self.random_state).fit(z)
        elif self.method == "gmm":
            self.clusters_ = GaussianMixture(n_components=nc, covariance_type="diag", reg_covar=1e-4,
                                             random_state=self.random_state, max_iter=80).fit(z)
        else:
            raise ValueError("Invalid local routing method")
        assignments = self._routing(z)
        self.experts_ = []
        for c in range(nc):
            # Shrink local fitting to global information; all rows retain >= 0.03 weight.
            weights = .03 + assignments[:, c]
            self.experts_.append(Ridge(alpha=self.alpha).fit(z, y, sample_weight=weights))
        return self

    def _routing(self, z):
        if self.method == "gmm":
            return self.clusters_.predict_proba(z)
        d = self.clusters_.transform(z)
        scale = max(float(np.median(d ** 2)), 1e-8)
        return softmax(-(d ** 2) / (self.temperature * scale))

    def predict(self, X):
        z = self.scaler_.transform(np.asarray(X, float))
        weights = self._routing(z)
        pred = np.column_stack([m.predict(z) for m in self.experts_])
        return np.sum(weights * pred, axis=1)
