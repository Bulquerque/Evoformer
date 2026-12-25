"""Auditable spec manifests, excluding training data, labels and fitted model bytes.

A manifest is not a security sandbox or proof of scientific validity.
Its hashes identify *specifications*, not the exact fitted parameters.
"""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import sys
from typing import Any

from .design import analyze_spec
from .planner import training_plan
from .specs import Spec, fingerprint
from .graph import GraphSpec
from .policies import TrainableGraph


def spec_sha256(spec: Spec | GraphSpec) -> str:
    if isinstance(spec, (GraphSpec,TrainableGraph)):
        return spec.fingerprint()
    return hashlib.sha256(fingerprint(spec).encode("utf-8")).hexdigest()


def audit_manifest(spec: Spec | GraphSpec, *, seed: int = 42, n_samples: int | None = None,
                   max_estimated_fits: int | None = None) -> dict[str, Any]:
    """Stable per-spec metadata plus optional ephemeral environment information."""
    graph_mode = isinstance(spec,(GraphSpec,TrainableGraph))
    if graph_mode:
        graph = spec.graph if isinstance(spec,TrainableGraph) else spec
        design = {"node_count": len(graph.nodes), "shared_graph": True,
                  "output": graph.output, "typed_edges": sum(len(n.parents) for n in graph.nodes),
                  "n_samples": n_samples,
                  "warning": "Recursive OOF subgraph refits can grow quickly; no hard time/RAM sandbox."}
        nodes = [{"id": n.id, "kind": n.kind, "operator": n.op,
                  "parents": list(n.parents), "output_type": n.output_type,
                  "optimizer": n.optimizer, "input_mode": n.input_mode} for n in graph.nodes]
    else:
        design = analyze_spec(spec, n_samples=n_samples,
                              max_estimated_fits=max_estimated_fits).to_dict()
        nodes = [step.to_dict() for step in training_plan(spec)]
    versions = {}
    for pkg in ("numpy", "scipy", "scikit-learn", "torch", "xgboost", "lightgbm", "catboost"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return {
        "schema_version": "0.6",
        "hash_algorithm": "sha256",
        "spec_sha256": spec_sha256(spec),
        "spec": spec.to_dict(),
        "seed": int(seed),
        "environment": {"python": sys.version.split()[0], "os": platform.platform(),
                        "dependencies": versions},
        "data_context": {"n_training_rows": n_samples, "data_not_embedded": True},
        "design": design,
        "nodes": nodes,
        "training_warning": "This manifest contains a training plan, not actual fitted weights or data provenance.",
        "evaluation_protocol": "Untouched external test data required; cross-fitted wrappers avoid own-label meta-training leakage.",
    }


def save_audit(path: str | Path, spec: Spec | GraphSpec, *, seed: int = 42,
               n_samples: int | None = None, max_estimated_fits: int | None = None):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit_manifest(spec, seed=seed, n_samples=n_samples,
                                             max_estimated_fits=max_estimated_fits), indent=2,
                               ensure_ascii=False), encoding="utf-8")
    return out


def experiment_manifest(spec, *, seed=42, data_id=None, split_sha256=None,
                        metrics=None, run_settings=None, n_samples=None,
                        expected_spec_hash=None):
    """Audit a concrete experiment without storing raw data or fitted weights.

    Caller owns the test separation and truthfulness of supplied observations.
    This is reproducibility metadata, not a verification certificate.
    """
    core=audit_manifest(spec,seed=seed,n_samples=n_samples)
    observed=spec_sha256(spec)
    if expected_spec_hash is not None and expected_spec_hash != observed:
        raise ValueError('Specification fingerprint mismatch')
    if split_sha256 is not None and (not isinstance(split_sha256,str) or len(split_sha256)!=64 or
                                     any(c not in '0123456789abcdef' for c in split_sha256)):
        raise ValueError('Invalid split SHA256')
    def clean(d):
        if d is None: return {}
        if not isinstance(d,dict): raise TypeError('Expected dictionary')
        out={}
        for k,v in d.items():
            if not isinstance(k,str) or not isinstance(v,(str,int,float,bool,type(None))):
                raise ValueError('Audit attributes must be JSON-safe scalar values')
            if isinstance(v,float) and not __import__('math').isfinite(v):
                raise ValueError('Nonfinite audit metric')
            out[k]=v
        return out
    core.update(schema_version='evoformer.experiment.v1',
                provenance={'data_id':data_id,'split_sha256':split_sha256,
                            'test_labels_never_used_for_search':'caller-attested'},
                measurements=clean(metrics), settings=clean(run_settings))
    return core
