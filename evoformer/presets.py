"""Optional Evoformer v3.2 experimental presets.

The historical defaults remain unchanged. The calibrated preset must be
activated explicitly; it has not shown robust superiority on external data.
"""
from __future__ import annotations
from .growth import GrowthConfig
from .morphogenesis import MorphogenesisConfig


def calibrated_morphogenesis_config(*, growth: GrowthConfig | None = None,
                                    alpha: float = .15, permutations: int = 63,
                                    contextual_probability: float = .70,
                                    **kwargs) -> MorphogenesisConfig:
    """Construct a guided Evoformer search with reliability-gated residual advice.

    Parameters are tunable *research choices*, not statistically validated
    thresholds or guarantees. Pass `growth=...` to maintain an existing budget.
    """
    if any(key in kwargs for key in ('arm','diagnostic_alpha','diagnostic_permutations',
                                     'diagnostic_calibration','contextual_override_probability','growth')):
        raise ValueError('Preset controls cannot be overridden through kwargs')
    return MorphogenesisConfig(
        growth=growth if growth is not None else GrowthConfig(),
        arm='guided',
        diagnostic_calibration='permutation',
        diagnostic_permutations=permutations,
        diagnostic_alpha=alpha,
        contextual_override_probability=contextual_probability,
        **kwargs)


def lean_morphogenesis_config(*, growth: GrowthConfig | None = None,
                               max_nodes: int = 3,
                               diversity: bool = True,
                               **kwargs) -> MorphogenesisConfig:
    """Lean, un-guided evolutionary control (experimental, not a proven winner).

    It still selects and mutates archive parents: it is NOT independent
    random sampling of DAGs. Explicit growth budgets are preserved except
    max_nodes. No calibration, diagnostic probe, or mutation bandit costs.
    """
    from dataclasses import replace
    if max_nodes < 2 or max_nodes > 40:
        raise ValueError('max_nodes must be between 2 and 40')
    prohibited={'arm','diversity','use_mutation_bandit','diagnostic_calibration',
                'contextual_override_probability','diagnostics_enabled'}
    if prohibited.intersection(kwargs):
        raise ValueError('Lean preset owns its policy knobs')
    growth = growth if growth is not None else GrowthConfig()
    growth = replace(growth, max_nodes=max_nodes)
    return MorphogenesisConfig(
        growth=growth, arm='random', diversity=diversity,
        use_mutation_bandit=False, diagnostics_enabled=False,
        diagnostic_calibration='none', contextual_override_probability=0.0, **kwargs)


def cached_calibrated_morphogenesis_config(*, growth: GrowthConfig | None = None,
                                            **kwargs) -> MorphogenesisConfig:
    """Same guided calibration as the v3.2 preset with deterministic probe reuse.

    Per-round permutation calibration is recomputed with its original round seed;
    only the expensive unchanged-champion model fit is reused.
    """
    return calibrated_morphogenesis_config(growth=growth,
        reuse_champion_diagnostics=True, **kwargs)


def reproducible_morphogenesis_config(*, growth: GrowthConfig | None = None,
                                       reuse_diagnostics: bool = False,
                                       **kwargs) -> MorphogenesisConfig:
    """Calibrated search without timing-contaminated ranking or bandit rewards.

    Equal seeds and inputs should produce the same candidate trajectory unless
    other external learner nondeterminism or the wall-time guard intervenes.
    Preserves bounded-time safety checks and reports actual CPU, but does not
    treat noisy timing as a source of model quality. Opt-in research policy.
    """
    for key in ('objective_latency','normalize_bandit_reward_by_cpu',
                'reuse_champion_diagnostics'):
        if key in kwargs:raise ValueError(f'Use explicit preset switch for {key}')
    return calibrated_morphogenesis_config(growth=growth,
        objective_latency=0.0, normalize_bandit_reward_by_cpu=False,
        reuse_champion_diagnostics=bool(reuse_diagnostics),**kwargs)


def marginal_morphogenesis_config(*, growth=None, credit=True, gate=True, **kwargs):
    """Opt into gain-per-CPU credit, a paired winner gate, or either separately.

    CPU measurements affect feedback. Equal seeds need not imply identical paths.
    """
    return reproducible_morphogenesis_config(
        growth=growth, marginal_policy=credit,
        selection_gate='paired_se' if gate else 'none',
        gate_strength=1., **kwargs)


def adaptive_morphogenesis_config(*, seconds, growth=None, **kwargs):
    """Online switch between marginal credit and paired gating."""
    return reproducible_morphogenesis_config(growth=growth,adaptive_policy=True,
        max_search_cpu_seconds=seconds,gate_strength=1.,**kwargs)
