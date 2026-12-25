"""CPU-only attention operations with explicit limitations and stable softmax.

AttentionRouter learns expert keys from OOF squared-error targets.
RandomFeatureAttention uses fixed random Q/K/V and a fitted linear readout:
it is an attention feature map, not an end-to-end Transformer.
"""
from __future__ import annotations
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - np.max(x, axis=axis, keepdims=True)
    z = np.exp(np.clip(x, -80, 0))
    return z / np.maximum(np.sum(z, axis=axis, keepdims=True), 1e-300)


class RandomFeatureAttention(BaseEstimator, TransformerMixin):
    """Random multi-head self-attention over FEATURE tokens; readout fit separately.

    Position embeddings distinguish columns; heads are small; uses NumPy CPU.
    Q/K/V are randomly initialized, frozen, and deterministic for a given seed.
    """

    def __init__(self, width: int = 6, heads: int = 2, random_state: int = 42):
        self.width = width
        self.heads = heads
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] < 1:
            raise ValueError("X must be a nonempty 2D matrix")
        if self.width < 1 or self.heads < 1:
            raise ValueError("width and heads must be positive")
        rng = np.random.default_rng(self.random_state)
        p, d = X.shape[1], self.width
        self.value_ = rng.normal(0, 0.7, (self.heads, p, d))
        self.position_ = rng.normal(0, 0.5, (self.heads, p, d))
        self.wq_ = rng.normal(0, 1 / np.sqrt(d), (self.heads, d, d))
        self.wk_ = rng.normal(0, 1 / np.sqrt(d), (self.heads, d, d))
        self.wv_ = rng.normal(0, 1 / np.sqrt(d), (self.heads, d, d))
        self.n_features_in_ = p
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected feature dimension")
        outputs = [X]
        for h in range(self.heads):
            tokens = X[:, :, None] * self.value_[h][None] + self.position_[h][None]
            Q = tokens @ self.wq_[h]
            K = tokens @ self.wk_[h]
            V = tokens @ self.wv_[h]
            weights = softmax(Q @ np.swapaxes(K, 1, 2) / np.sqrt(self.width))
            context = weights @ V
            outputs.append(context.mean(axis=1))
            outputs.append(context.std(axis=1))
        return np.column_stack(outputs)


class AttentionRouter:
    """Multihead scaled-dot-product attention over experts using input context.

    Uses cross-fitted expert predictions to create soft preference targets,
    learns query-to-key mappings with regularized least squares, and never
    references y or OOF targets at inference time. Heads differ by deterministic
    random Fourier context features. Approximate gating, NOT backprop through experts.
    """

    def __init__(self, heads=2, width=8, alpha=10.0, temperature=1.0, seed=42):
        self.heads, self.width = int(heads), int(width)
        self.alpha, self.temperature, self.seed = float(alpha), float(temperature), int(seed)

    def fit(self, X, predictions_oof, y):
        X, P, y = np.asarray(X, float), np.asarray(predictions_oof, float), np.asarray(y, float)
        if X.ndim != 2 or P.shape[0] != len(X) or y.shape != (len(X),):
            raise ValueError("Bad attention router training shapes")
        if self.temperature <= 0 or self.alpha <= 0 or self.heads < 1 or self.width < 1:
            raise ValueError("Bad attention router hyperparameters")
        self.scaler_ = StandardScaler().fit(X)
        z = np.clip(self.scaler_.transform(X), -8, 8)
        scale = max(float(np.var(y)), 1e-10)
        error = (P - y[:, None]) ** 2 / scale
        target = softmax(-np.clip(error / self.temperature, 0, 60))
        target_log = np.log(np.maximum(target, 1e-10))
        target_log -= target_log.mean(axis=1, keepdims=True)
        rng = np.random.default_rng(self.seed)
        self.projections_ = []
        self.keys_ = []
        for _ in range(self.heads):
            W = rng.normal(0, 0.75 / np.sqrt(max(1, z.shape[1])), (z.shape[1], self.width))
            phase = rng.uniform(0, 2 * np.pi, self.width)
            q = self._query(z, W, phase)
            reg = np.eye(q.shape[1]) * self.alpha
            reg[0, 0] = 1e-5
            keys = np.linalg.solve(q.T @ q + reg, q.T @ target_log) * np.sqrt(q.shape[1])
            self.projections_.append((W, phase))
            self.keys_.append(keys)
        self.n_experts_ = P.shape[1]
        return self

    @staticmethod
    def _query(z, W, phase):
        phi = z @ W + phase
        return np.column_stack([np.ones(len(z)), z, np.sin(phi), np.cos(phi)])

    def weights(self, X):
        z = np.clip(self.scaler_.transform(np.asarray(X, float)), -8, 8)
        weights = []
        for (W, phase), K in zip(self.projections_, self.keys_):
            q = self._query(z, W, phase)
            logits = (q @ K) / np.sqrt(q.shape[1])
            weights.append(softmax(logits))
        return np.mean(weights, axis=0)
