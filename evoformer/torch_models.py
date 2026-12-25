"""Optional tiny *trainable* tabular self-attention regressor (PyTorch CPU).

Unlike fixed random attention features, Q/K/V and output weights are trained.
This is a small research baseline, not a full pretrained Transformer.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler


class TorchAttentionRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, width=8, heads=2, epochs=30, lr=0.01, weight_decay=0.001,
                 batch_size=64, random_state=42):
        self.width, self.heads, self.epochs = width, heads, epochs
        self.lr, self.weight_decay, self.batch_size = lr, weight_decay, batch_size
        self.random_state = random_state

    def fit(self, X, y):
        try:
            import torch
            from torch import nn
        except ImportError as e:
            raise ImportError("Trainable attention requires: pip install evoformer[torch]") from e
        X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or y.shape != (len(X),) or not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Expected finite 2D input and 1D targets")
        if not (1 <= X.shape[1] <= 64):
            raise ValueError("Trainable attention supports 1..64 features to bound quadratic cost")
        if self.width < 2 or self.heads < 1 or self.width % self.heads or self.epochs < 1:
            raise ValueError("Invalid heads, width or epochs")
        if self.lr <= 0 or self.batch_size < 1 or self.weight_decay < 0:
            raise ValueError("Invalid optimization parameters")
        self.scaler_ = StandardScaler().fit(X)
        x = torch.as_tensor(self.scaler_.transform(X), dtype=torch.float32)
        self.center_ = float(y.mean())
        self.scale_ = max(float(y.std()), 1e-6)
        target = torch.as_tensor((y - self.center_) / self.scale_, dtype=torch.float32)
        n_features, width, heads = X.shape[1], int(self.width), int(self.heads)

        class _Attention(nn.Module):
            def __init__(self):
                super().__init__()
                self.token = nn.Linear(1, width)
                self.position = nn.Parameter(torch.zeros(1, n_features, width))
                self.attn = nn.MultiheadAttention(width, heads, dropout=0., batch_first=True)
                self.norm = nn.LayerNorm(width)
                self.readout = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

            def forward(self, a):
                z = self.token(a.unsqueeze(-1)) + self.position
                attended, _ = self.attn(z, z, z, need_weights=False)
                return self.readout(self.norm(z + attended).mean(dim=1)).squeeze(-1)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(self.random_state))
            self.model_ = _Attention()
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        rng = np.random.default_rng(self.random_state)
        for epoch in range(self.epochs):
            for ids in np.array_split(rng.permutation(len(X)), max(1, int(np.ceil(len(X)/self.batch_size)))):
                optimizer.zero_grad(set_to_none=True)
                loss = ((self.model_(x[ids])-target[ids])**2).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite trainable attention loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 5.)
                optimizer.step()
        self.model_.eval()
        self.n_features_in_ = n_features
        self.n_trainable_parameters_ = sum(p.numel() for p in self.model_.parameters())
        return self

    def predict(self, X):
        import torch
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError("Invalid prediction input")
        with torch.inference_mode():
            pred = self.model_(torch.as_tensor(self.scaler_.transform(X), dtype=torch.float32))
        return pred.cpu().numpy().astype(float) * self.scale_ + self.center_


class TorchSoftTreeRegressor(BaseEstimator, RegressorMixin):
    """Differentiable oblique soft decision tree (all splits trained by AdamW).

    Binary depth <=4. Sigmoid routing mixtures and leaf values are learned
    jointly. This does NOT differentiate through sklearn trees or other wrappers.
    """
    def __init__(self, depth=2, epochs=60, lr=.01, temperature=1., random_state=42):
        self.depth, self.epochs, self.lr = depth, epochs, lr
        self.temperature, self.random_state = temperature, random_state

    def fit(self, X, y):
        try:
            import torch
            from torch import nn
        except ImportError as e:
            raise ImportError('Soft tree requires: pip install evoformer[torch]') from e
        X, y = np.asarray(X, float), np.asarray(y, float)
        if X.ndim != 2 or y.shape != (len(X),) or not (np.isfinite(X).all() and np.isfinite(y).all()):
            raise ValueError('Invalid soft-tree training arrays')
        if not 1 <= self.depth <= 4 or self.epochs < 1 or self.lr <= 0 or self.temperature <= 0:
            raise ValueError('Invalid soft-tree hyperparameters')
        if X.shape[1] > 128:
            raise ValueError('Soft-tree supports <=128 features')
        self.scaler_ = StandardScaler().fit(X)
        train_x = torch.tensor(self.scaler_.transform(X),dtype=torch.float32)
        self.center_ = float(y.mean())
        self.scale_ = max(float(y.std()),1e-6)
        train_y = torch.tensor((y-self.center_)/self.scale_,dtype=torch.float32)
        depth=int(self.depth)
        leaf_nodes=2**depth
        # For every leaf, enumerate its binary decision path through a heap.
        ancestors=np.zeros((leaf_nodes,depth),dtype=int)
        rights=np.zeros((leaf_nodes,depth),dtype=float)
        for leaf in range(leaf_nodes):
            node=0
            for k in range(depth):
                right=(leaf >> (depth-k-1)) & 1
                ancestors[leaf,k]=node
                rights[leaf,k]=right
                node=2*node + 1+right
        path_idx=torch.tensor(ancestors,dtype=torch.long)
        path_right=torch.tensor(rights,dtype=torch.float32)
        temperature = float(self.temperature)
        class _Tree(nn.Module):
            def __init__(self,feature_count):
                super().__init__()
                self.weights=nn.Parameter(torch.randn(leaf_nodes-1,feature_count)*.1)
                self.biases=nn.Parameter(torch.zeros(leaf_nodes-1))
                self.leaves=nn.Parameter(torch.zeros(leaf_nodes))
            def forward(self, features):
                decisions=torch.sigmoid((features@self.weights.T+self.biases)/temperature)
                visited=decisions[:,path_idx]
                paths=torch.where(path_right[None,:,:] > 0, visited, 1-visited).prod(dim=2)
                return paths@self.leaves
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(self.random_state))
            self.model_=_Tree(X.shape[1])
        opt=torch.optim.AdamW(self.model_.parameters(), lr=self.lr)
        for _ in range(self.epochs):
            opt.zero_grad(set_to_none=True)
            err=self.model_(train_x)-train_y
            loss=(err**2).mean() + 1e-4*(self.model_.weights**2).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite soft-tree loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model_.parameters(),5.)
            opt.step()
        self.model_.eval()
        self.n_features_in_=X.shape[1]
        self.n_trainable_parameters_=sum(p.numel() for p in self.model_.parameters())
        return self

    def predict(self, X):
        import torch
        X=np.asarray(X,float)
        if X.ndim!=2 or X.shape[1]!=self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError('Invalid soft-tree prediction input')
        with torch.inference_mode():
            pred=self.model_(torch.tensor(self.scaler_.transform(X),dtype=torch.float32))
        return pred.cpu().numpy().astype(float)*self.scale_+self.center_
