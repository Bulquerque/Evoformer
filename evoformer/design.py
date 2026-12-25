"""Composition design assistance: inspection, cost preflight and safe recipes.

Heuristics are intended to reject wasteful or fragile specifications, not
claimed to find an accuracy-optimal architecture without validation.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from .catalog import BASE_CATALOG, WRAPPER_CATALOG
from .specs import Base, Wrap, Spec, depth, node_count, estimated_fits, fingerprint


@dataclass(frozen=True)
class DesignReport:
    nodes: int
    depth: int
    estimated_base_fits: int
    base_families: tuple[str, ...]
    base_counts: dict[str, int]
    wrapper_counts: dict[str, int]
    oof_wrappers: int
    warnings: tuple[str, ...]
    errors: tuple[str, ...]
    output_contract: str = "regression.scalar"

    @property
    def ready(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {
            "nodes": self.nodes, "depth": self.depth,
            "estimated_base_fits": self.estimated_base_fits,
            "base_families": list(self.base_families),
            "base_counts": dict(self.base_counts),
            "wrapper_counts": dict(self.wrapper_counts),
            "oof_wrappers": self.oof_wrappers,
            "warnings": list(self.warnings), "errors": list(self.errors),
            "output_contract": self.output_contract, "ready": self.ready,
        }


def analyze_spec(spec: Spec, *, n_samples: int | None = None,
                 max_nodes: int | None = None, max_depth: int | None = None,
                 max_estimated_fits: int | None = None) -> DesignReport:
    """Static preflight; not a replacement for numerical fit/evaluation.

    n_samples is the number of training rows at the ROOT. Nested cross-fitting
    can further reduce rows; small samples require actual fit validation.
    """
    bases: Counter[str] = Counter()
    wrappers: Counter[str] = Counter()
    warnings: set[str] = set()
    errors: list[str] = []
    oof_count = 0

    def walk(node: Spec) -> None:
        nonlocal oof_count
        if isinstance(node, Base):
            bases[node.kind] += 1
            if BASE_CATALOG[node.kind].granularity == "opaque_composite":
                # Important conceptual difference: an opaque forest isn't one tree.
                pass
        else:
            wrappers[node.kind] += 1
            meta = WRAPPER_CATALOG[node.kind]
            oof_count += int(meta.needs_oof)
            if node.kind == "bag" and isinstance(node.children[0], Base) and node.children[0].kind in {"forest", "extra_forest"}:
                warnings.add("bag over a forest nests resampling; compare with one larger forest")
            if node.kind == "boost" and isinstance(node.children[0], Base) and node.children[0].kind in {"gradient_boost", "hist_boost", "xgboost", "lightgbm", "catboost"}:
                warnings.add("boosting an already boosted learner may be unnecessarily expensive")
            if node.kind in {"average", "blend", "stack", "gate", "attention", "covblend", "cluster_gate", "select"}:
                duplicates = Counter(fingerprint(c) for c in node.children)
                if any(n > 1 for n in duplicates.values()):
                    warnings.add("identical child specifications can reduce useful diversity")
            if node.kind == "features" and node.params.get("method") == "polynomial":
                warnings.add("polynomial feature expansion can grow combinatorially; max_features limits it")
            if node.kind == "cluster_gate" and n_samples is not None and n_samples < 60:
                warnings.add("cluster_gate may overfit regime-specific expert errors on small samples")
            for child in node.children:
                walk(child)

    walk(spec)
    nodes, levels, fits = node_count(spec), depth(spec), estimated_fits(spec)
    if max_nodes is not None and nodes > max_nodes:
        errors.append(f"nodes={nodes} exceeds max_nodes={max_nodes}")
    if max_depth is not None and levels > max_depth:
        errors.append(f"depth={levels} exceeds max_depth={max_depth}")
    if max_estimated_fits is not None and fits > max_estimated_fits:
        errors.append(f"estimated_base_fits={fits} exceeds max_estimated_fits={max_estimated_fits}")
    if n_samples is not None:
        if n_samples < 6:
            errors.append("the runtime requires at least six training rows")
        elif oof_count and n_samples < 12:
            errors.append("OOF wrappers require at least twelve root training rows")
        elif oof_count and n_samples < 45:
            warnings.add("nested cross-fitting may have too few rows per inner fold")
    if fits >= 100:
        warnings.add("many nested base fits; actual runtime depends on model types and data")
    families = tuple(sorted({BASE_CATALOG[k].family for k in bases}))
    return DesignReport(nodes, levels, fits, families, dict(bases), dict(wrappers), oof_count,
                        tuple(sorted(warnings)), tuple(errors))


def recommend_spec(n_samples: int, *, budget: str = "balanced",
                   base_kinds: tuple[str, ...] = ("ridge", "extra_tree", "hist_boost")) -> Spec:
    """Produce a simple, heterogeneous *starting architecture*, not a winner.

    - tiny data: average, no cross-fit
    - moderate data: positive-weight OOF blend
    - larger data: OOF stack
    - tight budget: mean without nesting (but still diverse algorithmic families)
    All proposals remain ordinary user-editable Base/Wrap specs.
    """
    if n_samples < 6:
        raise ValueError("n_samples must be >= 6")
    if budget not in {"fast", "balanced", "explore"}:
        raise ValueError("budget must be 'fast', 'balanced' or 'explore'")
    if not base_kinds:
        raise ValueError("Provide at least one base kind")
    if any(k not in BASE_CATALOG for k in base_kinds):
        raise ValueError("Unknown base kind")
    selected: list[str] = []
    seen_families: set[str] = set()
    for kind in base_kinds:
        family = BASE_CATALOG[kind].family
        if family not in seen_families:
            selected.append(kind)
            seen_families.add(family)
    if len(selected) < 2:
        return Base(selected[0])
    # Keep search/fit cost bounded, prioritize diversity over sheer count.
    specs = tuple(Base(k) for k in selected[:3])
    if budget == "fast" or n_samples < 45:
        return Wrap("average", specs)
    if budget == "explore" and n_samples >= 150:
        return Wrap("gate", specs, {"n_folds": 3, "alpha": 10.0})
    if n_samples >= 500:
        return Wrap("stack", specs, {"n_folds": 3, "alpha": 2.0})
    return Wrap("blend", specs, {"alpha": 1.0})
