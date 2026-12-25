"""Gradient-trained soft attention over heterogeneous expert predictions."""
import numpy as np
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from .attention import softmax


class GradientGate:
    """Softmax gating parameters optimized analytically using L-BFGS.

    Experts are held fixed. This is trainable conditional *expert attention*,
    not end-to-end Transformer attention through non-differentiable trees.
    Fit on OOF expert predictions to avoid target leakage.
    """
    def __init__(self, alpha=0.1, temperature=1., max_iter=100, random_state=42):
        self.alpha = float(alpha)
        self.temperature = float(temperature)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        if self.alpha <= 0 or self.temperature <= 0 or self.max_iter < 1:
            raise ValueError("Invalid GradientGate regularization/temperature/iterations")

    def fit(self, X, P, y):
        X, P, y = np.asarray(X, float), np.asarray(P, float), np.asarray(y, float)
        if X.ndim != 2 or P.ndim != 2 or len(X) != len(P) or y.shape != (len(X),):
            raise ValueError("Invalid conditional attention input dimensions")
        if P.shape[1] < 2 or not (np.isfinite(X).all() and np.isfinite(P).all() and np.isfinite(y).all()):
            raise ValueError("Need 2+ finite experts")
        self.scaler_ = StandardScaler().fit(X)
        z = np.column_stack([np.ones(len(X)), np.clip(self.scaler_.transform(X), -6, 6)])
        scale = max(float(np.std(y)), 1e-9)
        center = float(np.mean(y))
        pn, yn = (P-center)/scale, (y-center)/scale
        rows, cols = z.shape[1], P.shape[1]
        def f_grad(flat):
            W = flat.reshape(rows, cols)
            probs = softmax((z @ W)/self.temperature)
            pred = np.sum(probs * pn, axis=1)
            residual = pred - yn
            mse = float(np.mean(residual**2))
            loss = mse + self.alpha * float(np.sum(W[1:]**2))
            # d pred/d logits_j = prob_j*(prediction_j - pred)
            delta = 2 / len(y) * residual[:,None] * probs * (pn - pred[:,None]) / self.temperature
            grad = z.T @ delta
            grad[1:] += 2*self.alpha*W[1:]
            return loss, grad.ravel()
        opt = minimize(f_grad, np.zeros(rows*cols), jac=True, method="L-BFGS-B",
                       options={"maxiter": self.max_iter, "ftol": 1e-10})
        self.weights_ = opt.x.reshape(rows, cols)
        self.n_experts_ = cols
        self.optimization_success_ = bool(opt.success)
        self.iterations_ = int(opt.nit)
        return self

    def weights(self, X):
        X = np.asarray(X, float)
        z = np.column_stack([np.ones(len(X)), np.clip(self.scaler_.transform(X), -6, 6)])
        return softmax((z @ self.weights_)/self.temperature)

    def predict(self, X, P):
        P = np.asarray(P, float)
        if P.shape != (len(X), self.n_experts_):
            raise ValueError("Expert matrix incompatible with trained gate")
        return np.sum(self.weights(X)*P, axis=1)
