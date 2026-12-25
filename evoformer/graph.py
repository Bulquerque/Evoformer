"""Typed, reusable regression DAG with leakage-aware training dependencies.

All supervised edges train on *out-of-fold* ancestor outputs. At prediction,
ancestors are evaluated once and memoized per call. This is a v0.5 subset of
an unrestricted typed computational graph: tabular -> features / scalar only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from .specs import Base, BASE_KINDS, BASE_PARAMS, OPTIMIZERS
from .bases import build_base
from .modules import FeatureMapper
from .runtime import derive_seed, _v
from .gating import GradientGate

FEATURE_METHODS = ("standard", "pca", "fourier", "polynomial", "rbf", "cluster_distance", "attention")
NODE_OPS = ("base", "feature", "mean", "stack", "attention", "residual", "blend", "bag", "boost")


def _finite_json(value: Any) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError("Parameter keys must be strings")
            _finite_json(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _finite_json(v)
    elif isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            raise ValueError("Nonfinite numeric parameter")
    elif not isinstance(value, (str, int, bool, type(None))):
        raise ValueError("Parameters must be JSON-safe scalars or lists")


@dataclass(frozen=True)
class GraphNode:
    id: str
    op: str
    parents: tuple[str, ...] = ()
    kind: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    optimizer: str = "auto"
    input_mode: str = "concat"  # raw X + parents, or parents_only

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id or len(self.id) > 80:
            raise ValueError("Graph node ID must be a nonempty short string")
        if self.op not in NODE_OPS:
            raise ValueError(f"Unknown graph node op {self.op!r}")
        if not isinstance(self.parents, tuple) or len(self.parents) != len(set(self.parents)):
            raise ValueError("Parents must be an ordered tuple of distinct node IDs")
        _finite_json(self.params)
        if self.input_mode not in ('concat', 'parents_only'):
            raise ValueError('Unknown input_mode')
        if self.input_mode == 'parents_only' and not self.parents:
            raise ValueError('parents_only requires at least one parent')
        if self.op in ('mean','stack','attention','blend','bag','boost') and self.input_mode != 'concat':
            raise ValueError('Combiners cannot set input_mode')
        if self.op in ("base", "residual"):
            Base(self.kind, self.params, self.optimizer)
            if self.op == "residual" and len(self.parents) != 1:
                raise ValueError("Residual requires one scalar parent")
        elif self.op == "feature":
            if self.kind not in FEATURE_METHODS or self.optimizer != "auto":
                raise ValueError("Invalid feature node method or optimizer")
            allowed = {"n_components", "n_clusters", "n_frequencies", "width", "heads", "degree", "max_features", "passthrough"}
            if set(self.params) - allowed:
                raise ValueError("Unsupported feature parameter")
            if any(isinstance(v, (int, float)) and not isinstance(v, bool) and v <= 0 for k,v in self.params.items() if k != "passthrough"):
                raise ValueError("Feature sizes must be positive")
        else:
            if self.kind or self.optimizer != "auto":
                raise ValueError("Combiners cannot specify a base kind or optimizer")
            expected = ({"alpha"} if self.op in ("stack","blend") else
                        {"alpha", "temperature", "max_iter"} if self.op == "attention" else
                        {"n_estimators", "sample_fraction"} if self.op == "bag" else
                        {"n_estimators", "learning_rate"} if self.op == "boost" else set())
            if set(self.params) - expected:
                raise ValueError("Unsupported combiner parameter")
            if any(not isinstance(v, (int, float)) or v <= 0 for v in self.params.values()):
                raise ValueError("Combiner parameters must be positive")
            if self.op in ('bag','boost'):
                if len(self.parents) != 1:
                    raise ValueError('Bagging and boosting require exactly one model/subgraph parent')
                if 'n_estimators' in self.params and (not isinstance(self.params['n_estimators'],int) or not 1<=self.params['n_estimators']<=8):
                    raise ValueError('Research wrapper n_estimators must be between 1 and 8')
                if self.op=='bag' and self.params.get('sample_fraction',.75)>1:
                    raise ValueError('Bagging sample fraction must be <=1')
                if self.op=='boost' and self.params.get('learning_rate',.4)>1:
                    raise ValueError('Boosting learning rate must be <=1')
            elif len(self.parents) < 2:
                raise ValueError("Combiners require at least two parent nodes")

    @property
    def output_type(self):
        return "features.matrix" if self.op == "feature" else "regression.scalar"

    def to_dict(self):
        return {"id": self.id, "op": self.op, "parents": list(self.parents),
                "kind": self.kind, "params": self.params, "optimizer": self.optimizer, "input_mode": self.input_mode}


@dataclass(frozen=True)
class GraphSpec:
    nodes: tuple[GraphNode, ...]
    output: str

    def __post_init__(self):
        if not self.nodes or len(self.nodes) > 40:
            raise ValueError("Graph must contain 1..40 nodes")
        registry = {}
        for node in self.nodes:
            if not isinstance(node, GraphNode) or node.id in registry:
                raise ValueError("Duplicate ID or non-GraphNode")
            for parent in node.parents:
                if parent not in registry:
                    raise ValueError(f"Unknown or forward parent {parent!r} at {node.id}")
                ptype = registry[parent].output_type
                if node.op == "feature" and ptype != "features.matrix":
                    raise ValueError("Feature transformations accept only feature parents")
                if node.op in ("mean", "stack", "attention", "blend", "residual", "bag", "boost") and ptype != "regression.scalar":
                    raise ValueError("Combiners accept only scalar prediction parents")
            registry[node.id] = node
        if self.output not in registry:
            raise ValueError("Graph output must be an existing node")

    def to_dict(self):
        return {"type": "evoformer.graph.v1", "nodes": [n.to_dict() for n in self.nodes], "output": self.output}

    @classmethod
    def from_dict(cls, raw):
        if set(raw) != {"type", "nodes", "output"} or raw["type"] != "evoformer.graph.v1":
            raise ValueError("Not a v1 graph specification")
        nodes = []
        for row in raw["nodes"]:
            required={"id", "op", "parents", "kind", "params", "optimizer"}
            if not required.issubset(row) or set(row)-required-{'input_mode'}:
                raise ValueError("Unexpected node serialization fields")
            nodes.append(GraphNode(row["id"], row["op"], tuple(row["parents"]),
                                   row["kind"], row["params"], row["optimizer"], row.get("input_mode", "concat")))
        return cls(tuple(nodes), raw["output"])

    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def ancestors(self, node_id):
        nodes = {node.id: node for node in self.nodes}
        want = set()
        def visit(name):
            if name not in want:
                want.add(name)
                for parent in nodes[name].parents:
                    visit(parent)
        visit(node_id)
        return GraphSpec(tuple(n for n in self.nodes if n.id in want), node_id)


def _splits(n, groups, folds, seed):
    if groups is None:
        splitter = KFold(n_splits=min(folds, max(2, n // 6)), shuffle=True, random_state=seed)
        return list(splitter.split(np.arange(n)))
    unique = np.unique(groups)
    if len(unique) < 3:
        raise ValueError("At least three independent groups needed for graph OOF")
    rng = np.random.default_rng(seed)
    order = rng.permutation(unique)
    remap = {val: i for i, val in enumerate(order.tolist())}
    mapped = np.asarray([remap[v] for v in groups])
    splitter = GroupKFold(n_splits=min(folds, len(unique)))
    return list(splitter.split(np.arange(n), groups=mapped))


class GraphModel:
    """Explicit-DAG fit/predict. Shared nodes compute only once at inference.

    OOF for a parent is produced by refitting its *entire ancestor subgraph* in
    each fold, preserving nested dependencies. This is expensive but prevents
    an upstream supervised label from leaking into downstream training rows.
    """
    def __init__(self, spec: GraphSpec, *, random_state=42, n_folds=3, fit_cache=None, oof_cache=None):
        if not isinstance(spec, GraphSpec):
            raise TypeError("spec must be a GraphSpec")
        if n_folds < 2:
            raise ValueError("n_folds must be >=2")
        self.spec, self.random_state, self.n_folds = spec, int(random_state), int(n_folds)
        self.fit_cache = fit_cache
        self.oof_cache = oof_cache

    def _oof_parent(self, name):
        if name not in self._oof_cache_:
            pred = None
            sub = self.spec.ancestors(name)
            split_seed = derive_seed(self.random_state, "graph-oof", name)
            splits = _splits(len(self._y_), self._groups_, self.n_folds, split_seed)
            proof = None
            if self.oof_cache is not None:
                proof = self.oof_cache.proof(
                    subgraph=sub,seed=self.random_state,n_folds=self.n_folds,
                    X=self._X_,y=self._y_,groups=self._groups_,
                    row_ids=self._row_ids_,splits=splits)
                pred = self.oof_cache.get(proof)
            if pred is None:
                for k, (tr, val) in enumerate(splits):
                    if len(tr) < 6:
                        raise ValueError("Insufficient training rows inside graph crossfit")
                    fitted = GraphModel(sub, random_state=derive_seed(self.random_state, name, k),
                                        n_folds=self.n_folds, fit_cache=self.fit_cache,
                                        oof_cache=self.oof_cache).fit(
                                            self._X_[tr],self._y_[tr],
                                            groups=None if self._groups_ is None else self._groups_[tr],
                                            row_ids=self._row_ids_[tr])
                    values = fitted._predict_output(self._X_[val])
                    if pred is None:
                        pred = np.empty((len(self._y_),) + values.shape[1:])
                    if values.shape[1:] != pred.shape[1:]:
                        raise ValueError("OOF feature width changes across folds")
                    pred[val] = values
                if proof is not None:
                    self.oof_cache.put(proof,pred)
            self._oof_cache_[name] = pred
        return self._oof_cache_[name]

    def _matrix(self, node, X, *, oof):
        parts = [X] if node.input_mode == 'concat' else []
        for p in node.parents:
            z = self._oof_parent(p) if oof else self._values_[p]
            parts.append(z.reshape(len(X), -1))
        return np.column_stack(parts)

    def fit(self, X, y, *, groups=None, row_ids=None):
        X, y = np.asarray(X, float), np.asarray(y, float)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) < 6:
            raise ValueError("Expected 2D X, 1D y and >=6 samples")
        if not (np.isfinite(X).all() and np.isfinite(y).all()):
            raise ValueError("Only finite numeric X and y supported")
        if groups is not None:
            groups = np.asarray(groups)
            if groups.shape != (len(y),):
                raise ValueError("groups must be aligned 1D")
        if row_ids is None:
            row_ids=np.arange(len(y),dtype=np.int64)
        else:
            row_ids=np.asarray(row_ids)
            if row_ids.ndim!=1 or len(row_ids)!=len(y):
                raise ValueError('row_ids must align with training rows')
        # Duplicate row identities MUST remain in the same fold. They can arise
        # from bootstrap wrappers and grouped/weighted training data.
        if len(np.unique(row_ids))<len(row_ids):
            if groups is None:
                groups=row_ids
            else:
                # Different user group IDs for the same observation are unsafe.
                for rid in np.unique(row_ids):
                    if len(np.unique(groups[row_ids==rid]))>1:
                        raise ValueError('Duplicate row ID occurs in different groups')
        self.n_features_in_ = X.shape[1]
        self._X_, self._y_, self._groups_, self._row_ids_ = X, y, groups, row_ids
        from .compiler import compile_graph
        self.compiled_plan_ = compile_graph(self.spec,n_folds=self.n_folds,require_scalar_output=False)
        self._fitted_, self._values_, self._oof_cache_ = {}, {}, {}
        # Match the compiler's reachable inference plan. Unused nodes can be
        # expensive or even impossible to fit on a particular dataset.
        nodes = {node.id: node for node in self.spec.nodes}
        for step in self.compiled_plan_.training:
            n = nodes[step.node_id]
            seed = derive_seed(self.random_state, "node", n.id)
            if n.op == "feature":
                z = self._matrix(n, X, oof=False)
                key=(self.fit_cache.key(n,seed,z,None,self._groups_)
                     if self.fit_cache is not None and not n.parents else None)
                hit=self.fit_cache.get(key) if key is not None else None
                if hit is not None:
                    mapper,out=hit
                    out=out.copy()
                else:
                    mapper = FeatureMapper(method=n.kind, random_state=seed, **n.params).fit(z)
                    out = mapper.transform(z)
                    if key is not None:self.fit_cache.put(key,mapper,out)
                self._fitted_[n.id] = mapper
            elif n.op == "base":
                z = self._matrix(n, X, oof=bool(n.parents))
                key=(self.fit_cache.key(n,seed,z,y,self._groups_)
                     if self.fit_cache is not None and not n.parents else None)
                hit=self.fit_cache.get(key) if key is not None else None
                if hit is not None:
                    learner,out=hit
                    out=out.copy()
                else:
                    learner = build_base(Base(n.kind, n.params, n.optimizer), seed, len(y)).fit(z, y)
                    out = np.asarray(learner.predict(z), float)
                    if key is not None:self.fit_cache.put(key,learner,out)
                self._fitted_[n.id] = learner
            elif n.op == "residual":
                parent = n.parents[0]
                oof_parent = self._oof_parent(parent).reshape(-1)
                residual_target = y - oof_parent
                z = self._matrix(n, X, oof=True)
                learner = build_base(Base(n.kind, n.params, n.optimizer), seed, len(y)).fit(z, residual_target)
                self._fitted_[n.id] = learner
                # Correction is fitted on cross-fitted ancestor predictions, and
                # deployed with the refit-on-all-data ancestor at inference.
                infer_z = np.column_stack(([X] if n.input_mode == 'concat' else []) +
                                           [self._values_[parent].reshape(len(X), -1)])
                out = self._values_[parent] + learner.predict(infer_z)
            elif n.op == 'bag':
                # Bootstrap duplicate rows are grouped by ORIGINAL index inside
                # the nested cross-fitting graph, avoiding train/OOF duplicates.
                n_models=n.params.get('n_estimators',2)
                frac=n.params.get('sample_fraction',.75)
                sub=self.spec.ancestors(n.parents[0])
                subs=[]; preds=[]
                for k in range(n_models):
                    rng=np.random.default_rng(derive_seed(seed,'bag',k))
                    ix=rng.choice(len(y),size=max(12,int(round(frac*len(y)))),replace=True)
                    # If there were pre-existing groups, preserve their grouping
                    # for every selected copy. Otherwise original row ID is group.
                    inherited=ix if self._groups_ is None else self._groups_[ix]
                    fitted=GraphModel(sub,random_state=derive_seed(seed,'bag-model',k),n_folds=self.n_folds,
                                      fit_cache=self.fit_cache,oof_cache=self.oof_cache).fit(
                        X[ix],y[ix],groups=inherited,row_ids=self._row_ids_[ix])
                    subs.append(fitted);preds.append(fitted.predict(X))
                self._fitted_[n.id]=subs
                out=np.mean(preds,axis=0)
            elif n.op == 'boost':
                n_models=n.params.get('n_estimators',2)
                lr=n.params.get('learning_rate',.4)
                sub=self.spec.ancestors(n.parents[0])
                running=np.zeros(len(y))
                subs=[]
                for k in range(n_models):
                    fitted=GraphModel(sub,random_state=derive_seed(seed,'boost-model',k),n_folds=self.n_folds,
                                      fit_cache=self.fit_cache,oof_cache=self.oof_cache).fit(
                        X,y-running,groups=self._groups_,row_ids=self._row_ids_)
                    running+=lr*fitted.predict(X)
                    subs.append(fitted)
                self._fitted_[n.id]=(subs,lr)
                out=running
            elif n.op == "blend":
                from scipy.optimize import nnls
                z=np.column_stack([self._oof_parent(p).reshape(-1) for p in n.parents])
                mean_z=z.mean(axis=0); mean_y=float(y.mean())
                penalty=float(n.params.get('alpha',1.))
                p=z.shape[1]
                design=np.vstack([z-mean_z, np.sqrt(penalty)*np.eye(p)])
                target=np.r_[y-mean_y,np.zeros(p)]
                weights,_=nnls(design,target)
                intercept=mean_y-float(mean_z@weights)
                self._fitted_[n.id]=(weights,intercept)
                out=np.column_stack([self._values_[p] for p in n.parents])@weights+intercept
            elif n.op == "mean":
                out = np.mean([self._values_[p] for p in n.parents], axis=0)
            elif n.op == "stack":
                z = np.column_stack([self._oof_parent(p).reshape(-1) for p in n.parents])
                learner = Ridge(alpha=n.params.get("alpha", 1.0)).fit(z, y)
                self._fitted_[n.id] = learner
                out = learner.predict(np.column_stack([self._values_[p] for p in n.parents]))
            elif n.op == "attention":
                z = np.column_stack([self._oof_parent(p).reshape(-1) for p in n.parents])
                router = GradientGate(random_state=seed, **n.params).fit(X, z, y)
                self._fitted_[n.id] = router
                out = router.predict(X, np.column_stack([self._values_[p] for p in n.parents]))
            out = np.asarray(out, float)
            if n.output_type == "regression.scalar":
                out = _v(out, len(X))
            elif out.ndim != 2 or len(out) != len(X) or not np.isfinite(out).all():
                raise ValueError("Invalid feature output")
            self._values_[n.id] = out
        self.fitted_ = True
        self.fit_summary_ = {"unique_nodes": len(self.spec.nodes),
                             "oof_parents": len(self._oof_cache_),
                             "oof_refits": self.n_folds * len(self._oof_cache_)}
        # Release training arrays; keep trained estimators for inference.
        del self._X_, self._y_, self._groups_, self._row_ids_, self._values_, self._oof_cache_
        return self

    def _predict_nodes(self, X):
        X = np.asarray(X, float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError("Incompatible prediction input")
        values = {}
        nodes = {node.id: node for node in self.spec.nodes}
        for step in self.compiled_plan_.inference:
            n = nodes[step.node_id]
            z = np.column_stack(([X] if n.input_mode == 'concat' else []) +
                                [values[p].reshape(len(X), -1) for p in n.parents])
            if n.op == "feature":
                out = self._fitted_[n.id].transform(z)
            elif n.op == "base":
                out = self._fitted_[n.id].predict(z)
            elif n.op == "residual":
                out = values[n.parents[0]] + self._fitted_[n.id].predict(z)
            elif n.op == 'bag':
                out=np.mean([m.predict(X) for m in self._fitted_[n.id]],axis=0)
            elif n.op == 'boost':
                models,rate=self._fitted_[n.id]
                out=np.sum([rate*m.predict(X) for m in models],axis=0)
            elif n.op == 'blend':
                weights,intercept=self._fitted_[n.id]
                out=np.column_stack([values[p] for p in n.parents])@weights+intercept
            elif n.op == "mean":
                out = np.mean([values[p] for p in n.parents], axis=0)
            elif n.op == "stack":
                out = self._fitted_[n.id].predict(np.column_stack([values[p] for p in n.parents]))
            elif n.op == "attention":
                out = self._fitted_[n.id].predict(X, np.column_stack([values[p] for p in n.parents]))
            values[n.id] = np.asarray(out, float)
        return values

    def predict_nodes(self, X):
        """Predict all reachable nodes with one traversal (diagnostic use).

        Returns copies, so callers cannot modify the model's internal state.
        Feature outputs may have more than one column. Only use on data held out
        from the fit being diagnosed; it is not an OOF prediction method.
        """
        if not getattr(self, "fitted_", False):
            raise ValueError("Must fit graph before predict")
        return {name: np.asarray(val).copy()
                for name,val in self._predict_nodes(X).items()}

    def _predict_output(self, X):
        return self._predict_nodes(X)[self.spec.output]

    def predict(self, X):
        if not getattr(self, "fitted_", False):
            raise ValueError("Must fit graph before predict")
        if next(n for n in self.spec.nodes if n.id == self.spec.output).output_type != "regression.scalar":
            raise ValueError("Feature-output graphs require transform(), not predict()")
        return _v(self._predict_output(X), len(X))

    def transform(self, X):
        if not getattr(self, "fitted_", False):
            raise ValueError("Must fit graph before transform")
        return self._predict_output(X)


def estimated_graph_fits(spec: GraphSpec, n_folds: int = 3) -> int:
    """Conservative count of nested fit/transform calls in current GraphModel.

    An OOF request refits a full ancestor subgraph per fold. Deduplicates OOF
    parents only within each individual graph fit, matching its memoization.
    This is an operation-count estimate, not measured time or an absolute cap.
    """
    if not isinstance(spec, GraphSpec) or n_folds < 2:
        raise ValueError('Expected GraphSpec and n_folds>=2')
    def count(graph):
        required = set()
        local = 0
        for node in graph.nodes:
            if node.op in ('base','feature','stack','attention','blend','residual'):
                local += 1
            if node.op in ('base','residual') and node.parents:
                required.update(node.parents)
            if node.op in ('stack','attention','blend'):
                required.update(node.parents)
            if node.op in ('bag','boost'):
                local += node.params.get('n_estimators',2)*count(graph.ancestors(node.parents[0]))
        # OOF parent calls refit its full ancestors for each split.
        for name in required:
            local += n_folds * count(graph.ancestors(name))
            if local > 10**9:
                return 10**9
        return local
    return count(spec)
