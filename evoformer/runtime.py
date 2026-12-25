"""Training semantics for compositional regression trees.

Important: a training graph is not the same as an inference graph. Stacking,
blending, gating and chaining use out-of-fold training predictions to prevent
training-on-own-label leakage in their downstream models.
"""
from __future__ import annotations

import hashlib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .specs import Base, Wrap, Spec
from .bases import build_base
from .attention import AttentionRouter, softmax
from .modules import FeatureMapper
from sklearn.cluster import KMeans


def derive_seed(seed: int, *path: object) -> int:
    data = (str(seed) + ":" + ":".join(map(str, path))).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(data, digest_size=4).digest(), "little") % (2**31 - 1)


def _v(pred, n: int) -> np.ndarray:
    arr = np.asarray(pred, dtype=float)
    if arr.shape != (n,) or not np.isfinite(arr).all():
        raise ValueError(f"Invalid model prediction: expected finite ({n},), received {arr.shape}")
    return arr


def _oof(spec: Spec, X: np.ndarray, y: np.ndarray, folds: int, seed: int,
         groups: np.ndarray | None = None) -> np.ndarray:
    """Cross-fit subtrees. Duplicate bootstrap rows stay in the same fold."""
    if len(y) < 12:
        raise ValueError("Out-of-fold nodes need at least twelve training rows")
    if groups is None:
        groups = np.arange(len(y))
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError("Not enough distinct observations for grouped cross-fitting")
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_groups)
    splits = min(folds, max(2, len(unique_groups)//3))
    preds = np.empty(len(y), dtype=float)
    for i, held_groups in enumerate(np.array_split(unique_groups, splits)):
        is_valid = np.isin(groups, held_groups)
        train, valid = np.where(~is_valid)[0], np.where(is_valid)[0]
        if len(train) < 6:
            raise ValueError("Not enough training rows after grouped cross-fitting")
        model = RuntimeNode(spec, derive_seed(seed, "fold", i)).fit(X[train], y[train], groups=groups[train])
        preds[valid] = model.predict(X[valid])
    return preds


def _oof_matrix(specs: tuple[Spec, ...], X, y, folds, seed, groups):
    return np.column_stack([_oof(spec, X, y, folds, derive_seed(seed, "child", k), groups=groups)
                            for k, spec in enumerate(specs)])


class RuntimeNode:
    """One fitted node. Same API for both base learners and wrappers."""

    def __init__(self, spec: Spec, seed: int = 42):
        self.spec = spec
        self.seed = int(seed)
        self.fitted_ = False

    def _child(self, idx: int, spec: Spec | None = None) -> "RuntimeNode":
        child_spec = self.spec.children[idx] if spec is None else spec
        return RuntimeNode(child_spec, derive_seed(self.seed, "child", idx))

    def fit(self, X, y, *, groups=None) -> "RuntimeNode":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if X.ndim != 2 or len(X) != len(y) or len(y) < 6:
            raise ValueError("Expected >=6 observations, 2D X, and aligned 1D y")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must be finite; impute or clean input first")
        self.n_features_in_ = X.shape[1]
        self.groups_ = np.arange(len(y)) if groups is None else np.asarray(groups)
        if self.groups_.ndim != 1 or len(self.groups_) != len(y):
            raise ValueError("groups must align with training observations")
        spec = self.spec
        if isinstance(spec, Base):
            self.model_ = build_base(spec, self.seed, len(y)).fit(X, y)
        else:
            method = getattr(self, "_fit_" + spec.kind)
            method(X, y)
        self.fitted_ = True
        return self

    def predict(self, X) -> np.ndarray:
        if not self.fitted_:
            raise ValueError("Model must be fitted before predict")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError("Invalid prediction inputs: incompatible columns or nonfinite values")
        if isinstance(self.spec, Base):
            return _v(self.model_.predict(X), len(X))
        return _v(getattr(self, "_predict_" + self.spec.kind)(X), len(X))

    def _fit_average(self, X, y):
        self.children_ = [self._child(i).fit(X, y, groups=self.groups_) for i in range(len(self.spec.children))]

    def _predict_average(self, X):
        return np.mean([child.predict(X) for child in self.children_], axis=0)

    def _fit_blend(self, X, y):
        params = self.spec.params
        meta_x = _oof_matrix(self.spec.children, X, y, folds=3, seed=self.seed, groups=self.groups_)
        self.meta_ = Ridge(alpha=params.get("alpha", 1.0), positive=True, fit_intercept=True).fit(meta_x, y)
        self.children_ = [self._child(i).fit(X, y, groups=self.groups_) for i in range(len(self.spec.children))]

    def _predict_blend(self, X):
        data = np.column_stack([child.predict(X) for child in self.children_])
        return self.meta_.predict(data)

    def _fit_stack(self, X, y):
        params = self.spec.params
        self.passthrough_ = bool(params.get("passthrough", False))
        meta_x = _oof_matrix(self.spec.children, X, y, folds=params.get("n_folds", 3), seed=self.seed, groups=self.groups_)
        if self.passthrough_:
            meta_x = np.column_stack((X, meta_x))
        self.meta_ = make_pipeline(StandardScaler(), Ridge(alpha=params.get("alpha", 2.0)))
        self.meta_.fit(meta_x, y)
        self.children_ = [self._child(i).fit(X, y, groups=self.groups_) for i in range(len(self.spec.children))]

    def _predict_stack(self, X):
        data = np.column_stack([child.predict(X) for child in self.children_])
        if self.passthrough_:
            data = np.column_stack((X, data))
        return self.meta_.predict(data)

    def _fit_gate(self, X, y):
        params = self.spec.params
        oof = _oof_matrix(self.spec.children, X, y, folds=params.get("n_folds", 3), seed=self.seed, groups=self.groups_)
        sqerr = (oof - y[:, None])**2
        temperature = float(params.get("temperature", 0.75))
        scale = max(float(np.var(y)), 1e-12)
        logits = -sqerr / (temperature * scale)
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(np.clip(logits, -100, 0))
        weights /= weights.sum(axis=1, keepdims=True)
        self.gating_ = make_pipeline(StandardScaler(), Ridge(alpha=params.get("alpha", 10.0)))
        self.gating_.fit(X, weights)
        self.children_ = [self._child(i).fit(X, y, groups=self.groups_) for i in range(len(self.spec.children))]

    def _predict_gate(self, X):
        weights = np.maximum(self.gating_.predict(X), 0)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        zero = weights.sum(axis=1) < 1e-12
        if np.any(zero):
            weights[zero, :] = 1.0 / len(self.children_)
        values = np.column_stack([child.predict(X) for child in self.children_])
        return np.sum(weights * values, axis=1)

    def _fit_bag(self, X, y):
        params = self.spec.params
        rng = np.random.default_rng(self.seed)
        n_estimators = params.get("n_estimators", 5)
        n_samples = max(6, int(round(len(y)*params.get("sample_fraction", 0.85))))
        self.children_ = []
        for i in range(n_estimators):
            idx = rng.integers(0, len(y), size=n_samples)
            child = RuntimeNode(self.spec.children[0], derive_seed(self.seed, "bag", i))
            self.children_.append(child.fit(X[idx], y[idx], groups=self.groups_[idx]))

    def _predict_bag(self, X):
        return np.mean([child.predict(X) for child in self.children_], axis=0)

    def _fit_boost(self, X, y):
        params = self.spec.params
        self.initial_ = float(np.mean(y))
        self.rate_ = float(params.get("learning_rate", 0.20))
        stages = params.get("n_estimators", 3)
        pred = np.full(len(y), self.initial_, dtype=float)
        self.children_ = []
        for i in range(stages):
            child = RuntimeNode(self.spec.children[0], derive_seed(self.seed, "stage", i))
            child.fit(X, y - pred, groups=self.groups_)
            pred += self.rate_ * child.predict(X)
            self.children_.append(child)

    def _predict_boost(self, X):
        pred = np.full(len(X), self.initial_, dtype=float)
        for stage in self.children_:
            pred += self.rate_ * stage.predict(X)
        return pred

    def _fit_residual(self, X, y):
        self.rate_ = float(self.spec.params.get("learning_rate", 0.5))
        self.first_ = self._child(0).fit(X, y, groups=self.groups_)
        self.second_ = self._child(1).fit(X, y - self.first_.predict(X), groups=self.groups_)

    def _predict_residual(self, X):
        return self.first_.predict(X) + self.rate_ * self.second_.predict(X)

    def _fit_chain(self, X, y):
        n_folds = self.spec.params.get("n_folds", 3)
        first_oof = _oof(self.spec.children[0], X, y, n_folds, self.seed, groups=self.groups_)
        self.first_ = self._child(0).fit(X, y, groups=self.groups_)
        self.second_ = self._child(1).fit(np.column_stack((X, first_oof)), y, groups=self.groups_)

    def _predict_chain(self, X):
        augmented = np.column_stack((X, self.first_.predict(X)))
        return self.second_.predict(augmented)

    def _fit_attention(self, X, y):
        p = self.spec.params
        meta = _oof_matrix(self.spec.children, X, y, folds=p.get("n_folds", 3), seed=self.seed, groups=self.groups_)
        self.router_ = AttentionRouter(heads=p.get("heads", 2), width=p.get("width", 8),
                                       alpha=p.get("alpha", 10.0),
                                       temperature=p.get("temperature", 1.0), seed=self.seed)
        self.router_.fit(X, meta, y)
        self.children_ = [self._child(i).fit(X, y, groups=self.groups_) for i in range(len(self.spec.children))]

    def _predict_attention(self, X):
        weights = self.router_.weights(X)
        preds = np.column_stack([child.predict(X) for child in self.children_])
        return np.sum(weights * preds, axis=1)

    def _fit_covblend(self, X, y):
        p = self.spec.params
        oof = _oof_matrix(self.spec.children, X, y, folds=p.get("n_folds", 3), seed=self.seed, groups=self.groups_)
        errors = oof - y[:, None]
        covariance = (errors.T @ errors) / len(y)
        shrink = float(p.get("shrinkage", 0.2))
        covariance = (1 - shrink) * covariance + shrink * np.diag(np.diag(covariance))
        covariance += np.eye(covariance.shape[0]) * max(np.trace(covariance), 1e-9) * 1e-6
        # Fast deterministic convex quadratic optimization on the simplex.
        # Projected gradient uses a conservative spectral step size.
        w = np.full(covariance.shape[0], 1.0 / covariance.shape[0])
        eig_bound = max(float(np.linalg.eigvalsh(covariance)[-1]), 1e-12)
        for _ in range(100):
            z = w - (covariance @ w) / eig_bound
            sorted_z = np.sort(z)[::-1]
            threshold = (np.cumsum(sorted_z) - 1) / np.arange(1, len(z)+1)
            active = np.where(sorted_z > threshold)[0]
            theta = threshold[active[-1]] if len(active) else 0
            next_w = np.maximum(z - theta, 0)
            if np.max(np.abs(next_w - w)) < 1e-8:
                w = next_w
                break
            w = next_w
        self.weights_ = w / w.sum()
        self.children_ = [self._child(i).fit(X, y, groups=self.groups_) for i in range(len(self.spec.children))]

    def _predict_covblend(self, X):
        preds = np.column_stack([child.predict(X) for child in self.children_])
        return preds @ self.weights_

    # ---- Intermediate representation / routing modules (v0.4) ----
    def _fit_features(self, X, y):
        p = self.spec.params
        self.feature_mapper_ = FeatureMapper(
            method=p.get("method", "pca"),
            n_components=p.get("n_components", 4),
            n_clusters=p.get("n_clusters", 3),
            n_frequencies=p.get("n_frequencies", 2),
            degree=p.get("degree", 2),
            heads=p.get("heads", 2), width=p.get("width", 4),
            max_features=p.get("max_features", 128),
            passthrough=p.get("passthrough", True),
            random_state=self.seed,
        ).fit(X)
        z = self.feature_mapper_.transform(X)
        self.first_ = self._child(0).fit(z, y, groups=self.groups_)

    def _predict_features(self, X):
        return self.first_.predict(self.feature_mapper_.transform(X))

    def _fit_cluster_gate(self, X, y):
        p = self.spec.params
        # Every expert is evaluated on rows it did not train on.
        oof = _oof_matrix(self.spec.children, X, y, folds=p.get("n_folds", 3),
                          seed=self.seed, groups=self.groups_)
        self.cluster_scaler_ = StandardScaler().fit(X)
        z = self.cluster_scaler_.transform(X)
        n_cl = min(p.get("n_clusters", 3), max(1, len(y) // 12))
        self.clusters_ = KMeans(n_clusters=n_cl, random_state=self.seed, n_init=5).fit(z)
        labels = self.clusters_.labels_
        self.cluster_distance_scale_ = max(float(np.median(self.clusters_.transform(z).min(axis=1))), 1e-6)
        error2 = (oof - y[:, None]) ** 2
        global_error = error2.mean(axis=0)
        local_errors = np.empty((n_cl, len(self.spec.children)))
        shrink = float(p.get("shrink_strength", 10.0))
        for c in range(n_cl):
            subset = labels == c
            count = int(np.sum(subset))
            local_errors[c] = (np.sum(error2[subset], axis=0) + shrink * global_error) / (count + shrink)
        error_scale = max(float(np.mean(global_error)), 1e-10)
        self.cluster_weights_ = softmax(-local_errors / (p.get("temperature", 1.0) * error_scale))
        self.children_ = [self._child(i).fit(X, y, groups=self.groups_)
                          for i in range(len(self.spec.children))]

    def _predict_cluster_gate(self, X):
        z = self.cluster_scaler_.transform(X)
        d = self.clusters_.transform(z)
        membership = softmax(-d / self.cluster_distance_scale_, axis=1)
        weights = membership @ self.cluster_weights_
        preds = np.column_stack([ch.predict(X) for ch in self.children_])
        return np.sum(weights * preds, axis=1)

    def _fit_select(self, X, y):
        p = self.spec.params
        oof = _oof_matrix(self.spec.children, X, y, folds=p.get("n_folds", 3),
                          seed=self.seed, groups=self.groups_)
        max_selected = min(p.get("max_experts", 2), oof.shape[1])
        eps = max(float(np.var(y)), 1e-10)
        selected = [int(np.argmin(np.mean((oof - y[:, None])**2, axis=0)))]
        best_loss = float(np.mean((oof[:, selected].mean(axis=1) - y)**2)) / eps
        for _ in range(1, max_selected):
            options = []
            for j in range(oof.shape[1]):
                if j in selected:
                    continue
                trial = selected + [j]
                loss = float(np.mean((oof[:, trial].mean(axis=1) - y)**2)) / eps
                options.append((loss, j))
            if not options:
                break
            loss, j = min(options)
            if best_loss - loss < p.get("min_improvement", 0.0):
                break
            selected.append(j)
            best_loss = loss
        self.selected_indices_ = tuple(selected)
        self.children_ = [self._child(i).fit(X, y, groups=self.groups_)
                          for i in self.selected_indices_]
        self.selection_oof_nmse_ = best_loss

    def _predict_select(self, X):
        return np.mean([ch.predict(X) for ch in self.children_], axis=0)
