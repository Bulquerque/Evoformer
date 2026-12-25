"""Joint autodiff training for the *differentiable subset* of Evoformer GraphSpec.

Unlike staged GraphModel, every reachable parameter receives gradients from a
single supervised objective. Classical sklearn trees are deliberately excluded:
no mathematical derivative exists for their discrete split/fit algorithm.
"""
from __future__ import annotations

import math
import numpy as np
from sklearn.preprocessing import StandardScaler
from .graph import GraphSpec


class DifferentiabilityError(ValueError):
    """The graph contains an operation not supported by joint autograd."""


class JointGraphRegressor:
    """CPU-friendly end-to-end training over a typed, shared GraphSpec DAG.

    Supported bases: linear, ridge, neuron, mlp, torch_soft_tree.
    Supported feature nodes: standard, polynomial (degree <= 2), fourier,
    attention (trainable multihead feature attention).
    Supported aggregators: mean, stack, attention.
    Graph nodes are reused on each pass, including on fan-out paths.
    """
    def __init__(self, spec: GraphSpec, *, epochs=90, lr=0.02,
                 weight_decay=0.001, random_state=42, early_stopping=15,
                 max_features=128):
        self.spec = spec
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.random_state = int(random_state)
        self.early_stopping = int(early_stopping)
        self.max_features = int(max_features)
        if not isinstance(spec, GraphSpec) or self.epochs < 1 or self.lr <= 0 or self.weight_decay < 0:
            raise ValueError('Expected GraphSpec and positive optimization controls')
        if self.max_features < 1 or self.early_stopping < 0:
            raise ValueError('Invalid dimensional or patience limits')
        self._validate_spec()

    def _validate_spec(self):
        allowed_bases = {'linear', 'ridge', 'neuron', 'mlp', 'torch_soft_tree'}
        allowed_features = {'standard', 'polynomial', 'fourier', 'attention'}
        for node in self.spec.ancestors(self.spec.output).nodes:
            if node.op == 'base' and node.kind not in allowed_bases:
                raise DifferentiabilityError(f'{node.kind} is not differentiable in joint mode; use GraphModel')
            if node.op == 'feature' and node.kind not in allowed_features:
                raise DifferentiabilityError(f'{node.kind} is not supported in joint mode; use GraphModel')
            if node.op == 'feature' and node.kind == 'polynomial' and node.params.get('degree', 2) > 2:
                raise DifferentiabilityError('Polynomial degree > 2 exceeds joint-mode expansion policy')
            if node.op == 'base' and node.optimizer not in ('auto', 'adam'):
                raise DifferentiabilityError('Joint mode uses a shared AdamW optimizer; per-node closed-form/SGD choices require staged training')
            if (node.op == 'base' and node.kind in ('torch_soft_tree', 'mlp', 'neuron')
                    and (set(node.params) & {'epochs','lr','max_iter'})):
                raise DifferentiabilityError('Use JointGraphRegressor(epochs, lr) for joint optimization')
            if node.op == 'attention' and 'max_iter' in node.params:
                raise DifferentiabilityError('Use JointGraphRegressor(epochs) for joint attention optimization')
        output = next(n for n in self.spec.nodes if n.id == self.spec.output)
        if output.output_type != 'regression.scalar':
            raise DifferentiabilityError('JointGraphRegressor requires scalar output')

    def fit(self, X, y):
        try:
            import torch
            from torch import nn
        except ImportError as e:
            raise ImportError('Joint graph requires PyTorch: pip install evoformer[torch]') from e
        X, y = np.asarray(X, float), np.asarray(y, float)
        if X.ndim != 2 or y.shape != (len(X),) or len(X) < 12 or X.shape[1] < 1:
            raise ValueError('Expected >=12 samples, 2D X, scalar y')
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError('Nonfinite training data')
        self.scaler_ = StandardScaler().fit(X)
        self.center_ = float(y.mean())
        self.scale_ = max(float(y.std()), 1e-7)
        tensor_x = torch.tensor(self.scaler_.transform(X), dtype=torch.float32)
        tensor_y = torch.tensor((y-self.center_)/self.scale_, dtype=torch.float32)
        dim = X.shape[1]
        n_features_in = dim
        max_features = self.max_features
        active_nodes = self.spec.ancestors(self.spec.output).nodes

        class SoftTree(nn.Module):
            def __init__(self, d, depth, temperature):
                super().__init__()
                leaf_count = 2**depth
                path_idx, rights = [], []
                for leaf in range(leaf_count):
                    pos, pp, rr = 0, [], []
                    for k in range(depth):
                        b = (leaf >> (depth-k-1)) & 1
                        pp.append(pos)
                        rr.append(b)
                        pos = 2*pos+1+b
                    path_idx.append(pp)
                    rights.append(rr)
                self.register_buffer('path_idx', torch.tensor(path_idx, dtype=torch.long))
                self.register_buffer('rights', torch.tensor(rights, dtype=torch.float32))
                self.w = nn.Parameter(torch.randn(leaf_count-1,d)*0.1)
                self.b = nn.Parameter(torch.zeros(leaf_count-1))
                self.leaves = nn.Parameter(torch.zeros(leaf_count))
                self.temperature = float(temperature)

            def forward(self, x):
                splits = torch.sigmoid((x @ self.w.T+self.b)/self.temperature)
                visits = splits[:,self.path_idx]
                prob = torch.where(self.rights[None,:,:] > 0, visits, 1-visits).prod(-1)
                return prob @ self.leaves

        class FeatureAttention(nn.Module):
            def __init__(self, d, width, heads):
                super().__init__()
                self.token = nn.Linear(1, width)
                self.pos = nn.Parameter(torch.zeros(1,d,width))
                self.attn = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.)
                self.norm = nn.LayerNorm(width)

            def forward(self, x):
                z = self.token(x.unsqueeze(-1)) + self.pos
                attended, _ = self.attn(z,z,z,need_weights=False)
                return self.norm(z+attended).mean(1)

        class Program(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleDict()
                self.out_dims = {}
                for node in active_nodes:
                    p_dims = [self.out_dims[p] for p in node.parents]
                    if node.op in ('mean','stack','attention'):
                        d = len(node.parents)
                    else:
                        d = (n_features_in if node.input_mode == 'concat' else 0)+sum(p_dims)
                    if d < 1 or d > max_features:
                        raise DifferentiabilityError(f'Node {node.id} receives {d} features, limit {max_features}')
                    if node.op == 'base':
                        if node.kind in ('linear','ridge'):
                            layer = nn.Linear(d,1)
                        elif node.kind in ('neuron','mlp'):
                            widths = (1,) if node.kind == 'neuron' else tuple(node.params.get('hidden_layer_sizes',(12,)))
                            if not widths or len(widths)>4 or any((not isinstance(w,int) or w<1 or w>128) for w in widths):
                                raise DifferentiabilityError('Invalid MLP hidden layers')
                            chain=[]
                            previous=d
                            for w in widths:
                                chain.extend((nn.Linear(previous,w),nn.Tanh()))
                                previous=w
                            chain.append(nn.Linear(previous,1))
                            layer=nn.Sequential(*chain)
                        else:
                            depth = int(node.params.get('depth',2))
                            if not 1 <= depth <= 4:
                                raise DifferentiabilityError('Tree depth must be 1..4')
                            layer = SoftTree(d, depth, node.params.get('temperature',1.))
                        self.out_dims[node.id] = 1
                    elif node.op == 'feature':
                        layer = nn.Identity()
                        if node.kind == 'standard':
                            feature_dim = d
                        elif node.kind == 'polynomial':
                            feature_dim = d if int(node.params.get('degree',2))==1 else d + d*(d+1)//2
                        elif node.kind == 'fourier':
                            freq = int(node.params.get('n_frequencies',2))
                            feature_dim = d*(1+2*freq)
                        else:
                            width = int(node.params.get('width',4))
                            heads = int(node.params.get('heads',2))
                            if width % heads or d > 64 or width > 32:
                                raise DifferentiabilityError('Invalid attention width/heads/dimensions')
                            layer = FeatureAttention(d,width,heads)
                            feature_dim = width
                        self.out_dims[node.id] = feature_dim+(d if node.params.get('passthrough', False) else 0)
                    else:
                        layer = (nn.Linear(d,1) if node.op == 'stack' else
                                 nn.Linear(n_features_in,d) if node.op == 'attention' else nn.Identity())
                        self.out_dims[node.id] = 1
                    if self.out_dims[node.id] > max_features:
                        raise DifferentiabilityError('Feature expansion too large')
                    self.layers[node.id] = layer

            def forward(self, x):
                values = {}
                for node in active_nodes:
                    block = self.layers[node.id]
                    if node.op in ('mean','stack','attention'):
                        z = torch.cat([values[p] for p in node.parents],dim=1)
                        if node.op == 'mean':
                            out = z.mean(1,keepdim=True)
                        elif node.op == 'stack':
                            out = block(z)
                        else:
                            gate = torch.softmax(block(x)/float(node.params.get('temperature',1.)),dim=1)
                            out = (z*gate).sum(1,keepdim=True)
                    else:
                        parts = ([x] if node.input_mode == 'concat' else [])+[values[p] for p in node.parents]
                        z = torch.cat(parts,dim=1)
                        if node.op == 'base':
                            out = block(z)
                            if out.ndim == 1:
                                out = out[:,None]
                        else:
                            if node.kind == 'polynomial':
                                feature = (z if int(node.params.get('degree',2))==1 else
                                           torch.cat([z]+[(z[:,i:i+1]*z[:,j:j+1]) for i in range(z.shape[1])
                                                         for j in range(i,z.shape[1])],dim=1))
                            elif node.kind == 'fourier':
                                freq=int(node.params.get('n_frequencies',2))
                                feature=torch.cat([z]+[f(z*math.pi*k) for k in range(1,freq+1)
                                                       for f in (torch.sin,torch.cos)],dim=1)
                            else:
                                feature=block(z)
                            out = torch.cat([z,feature],dim=1) if node.params.get('passthrough',False) else feature
                    values[node.id] = out
                return values[self.output]

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.random_state)
            program = Program()
        program.output = self.spec.output
        self.model_ = program
        optim = torch.optim.AdamW(program.parameters(),lr=self.lr,weight_decay=self.weight_decay)
        best_loss = float('inf')
        best_state = None
        patience = 0
        self.history_ = []
        for ep in range(self.epochs):
            optim.zero_grad(set_to_none=True)
            pred = program(tensor_x).squeeze(1)
            loss = ((pred-tensor_y)**2).mean()
            # Honor the meaning of per-node Ridge/stack/attention regularization.
            for node in active_nodes:
                if ((node.op=='base' and node.kind in ('ridge','neuron','mlp'))
                     or node.op in ('stack','attention')):
                    layer=program.layers[node.id]
                    alpha=float(node.params.get('alpha',0.))
                    if alpha:
                        params=[m.weight for m in layer.modules() if hasattr(m,'weight') and m.weight is not None]
                        if params:
                            loss=loss+(alpha/len(X))*sum((w**2).sum() for w in params)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite joint-graph loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(program.parameters(), 5.)
            optim.step()
            current = float(loss.detach().cpu())
            self.history_.append(current)
            if current < best_loss-1e-5:
                best_loss = current
                best_state = {k:v.detach().clone() for k,v in program.state_dict().items()}
                patience = 0
            else:
                patience += 1
            if self.early_stopping and patience >= self.early_stopping:
                break
        if best_state is not None:
            program.load_state_dict(best_state)
        self.n_features_in_ = n_features_in
        self.n_trainable_parameters_ = sum(p.numel() for p in program.parameters())
        self.epochs_trained_ = len(self.history_)
        self.training_mode_ = 'joint_autograd'
        self.model_.eval()
        return self

    def predict(self, X):
        import torch
        if not hasattr(self,'model_'):
            raise ValueError('Fit the model before predicting')
        X = np.asarray(X,float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError('Prediction features incompatible')
        with torch.inference_mode():
            z = torch.tensor(self.scaler_.transform(X),dtype=torch.float32)
            pred = self.model_(z).squeeze(1).cpu().numpy()
        return pred.astype(float)*self.scale_+self.center_


__all__ = ['JointGraphRegressor','DifferentiabilityError']
