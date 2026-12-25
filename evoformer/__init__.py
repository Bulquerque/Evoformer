"""Evoformer: heterogeneously-composed graph learning and adaptive growth."""
from .specs import Base, Wrap, BASE_KINDS, WRAPPER_ARITIES, from_dict, node_count, depth, pretty, estimated_fits
from .evolution import EvoformerRegressor, EvoformerModel, SearchConfig
from .catalog import BASE_CATALOG, WRAPPER_CATALOG, BaseInfo, WrapperInfo, catalog_summary
from .design import analyze_spec, recommend_spec, DesignReport
from .planner import training_plan, PlanStep
from .audit import audit_manifest, save_audit, spec_sha256
from .topology import (TopologySearchConfig, encode_topology, propose_architectures, search_topologies, SearchOutcome)

__version__ = "3.8.0"
__all__ = ["Base", "Wrap", "BASE_KINDS", "WRAPPER_ARITIES", "from_dict",
           "node_count", "depth", "pretty", "estimated_fits", "EvoformerRegressor",
           "EvoformerModel", "SearchConfig", "BASE_CATALOG", "WRAPPER_CATALOG",
           "BaseInfo", "WrapperInfo", "catalog_summary", "analyze_spec",
           "recommend_spec", "DesignReport", "training_plan", "PlanStep", "TopologySearchConfig", "encode_topology", "propose_architectures", "search_topologies", "SearchOutcome", "audit_manifest", "save_audit", "spec_sha256"]

from .graph import GraphNode, GraphSpec, GraphModel
from .graph_evolution import graph_seed, mutate_graph, propose_graphs
from .gating import GradientGate
from .pareto import ParetoConfig, ParetoOutcome, search_pareto, pareto_indices
__all__ += ["GraphNode", "GraphSpec", "GraphModel", "graph_seed", "mutate_graph", "propose_graphs", "GradientGate", "ParetoConfig", "ParetoOutcome", "search_pareto", "pareto_indices"]

from .classification import EvoformerClassifier, CLS_BASES, CLS_WRAPPERS
__all__ += ["EvoformerClassifier", "CLS_BASES", "CLS_WRAPPERS"]
from .differentiable import JointGraphRegressor, DifferentiabilityError
__all__ += ['JointGraphRegressor', 'DifferentiabilityError']
from .isolation import ResourceLimits, IsolatedResult, evaluate_isolated
__all__ += ['ResourceLimits','IsolatedResult','evaluate_isolated']
from .distillation import DistilledRegressor
from .multifidelity import FidelityConfig, successive_halving
from .transfer import PriorExample, TransferPrior
from .budget import BudgetConfig, BudgetOutcome, search_programs
from .validation import ValidationSpec, holdout_indices, crossval_indices, split_digest
__all__ += ['DistilledRegressor','FidelityConfig','successive_halving','PriorExample','TransferPrior',
            'BudgetConfig','BudgetOutcome','search_programs','ValidationSpec','holdout_indices','crossval_indices','split_digest']
from .time_search import TimeSearchConfig, TimeSearchOutcome, search_time_budget
__all__ += ['TimeSearchConfig','TimeSearchOutcome','search_time_budget']
from .audit import experiment_manifest
from .graph import estimated_graph_fits
__all__ += ['experiment_manifest','estimated_graph_fits']
from .hybrid import HybridGraphRegressor
__all__ += ['HybridGraphRegressor']
from .policies import TrainableGraph
__all__ += ['TrainableGraph']
from .statistics import paired_dataset_summary
__all__ += ['paired_dataset_summary']

from .growth import GrowthConfig, GrowthOutcome, grow_graph, residual_diagnostics, mutate, random_graph
__all__ += ["GrowthConfig", "GrowthOutcome", "grow_graph", "residual_diagnostics", "mutate", "random_graph"]

from .intelligent_growth import (IntelligentConfig, IntelligentOutcome, intelligent_grow_graph,
    Shape, describe, novelty, architecture_signature, Elite, MapElites, MutationBandit, OnlineCostModel)
__all__ += ["IntelligentConfig", "IntelligentOutcome", "intelligent_grow_graph",
            "Shape", "describe", "novelty", "architecture_signature", "Elite", "MapElites", "MutationBandit", "OnlineCostModel"]

from .fit_cache import LeafFitCache
from .intelligent_growth import legal_growth_actions
__all__ += ["LeafFitCache", "legal_growth_actions"]

from .compiler import TypedPort, TrainingStep, CompiledGraph, compile_graph, dead_code_elimination
from .provenance_cache import ProvenanceOOFCache, OOFProof
from .morphogenesis import (paired_gate, MorphogenesisConfig, MorphogenesisOutcome,
                            morphogenetic_search, FunctionalArchive, prediction_distance)
__all__ += ['TypedPort','TrainingStep','CompiledGraph','compile_graph',
            'dead_code_elimination','ProvenanceOOFCache','OOFProof',
            'MorphogenesisConfig','MorphogenesisOutcome','morphogenetic_search',
            'FunctionalArchive','prediction_distance']

from .local_growth import (insert_local_residual, insert_parallel_expert,
                           node_error_diagnostics, select_local_site, propose_local_mutation)
__all__ += ['insert_local_residual','insert_parallel_expert',
            'node_error_diagnostics','select_local_site','propose_local_mutation']

from .marginal_diagnostics import conditional_marginal_sites
__all__ += ["conditional_marginal_sites"]

__all__ += ["paired_gate"]

from .site_credit import SiteCreditBook, site_role
__all__ += ["SiteCreditBook", "site_role"]

from .hard_budget import (morphogenetic_search_isolated,SearchBudgetExceeded,SearchResourceReport)
__all__ += ["morphogenetic_search_isolated","SearchBudgetExceeded","SearchResourceReport"]

from .calibrated_guidance import calibrated_residual_guidance, GuidanceResult
from .presets import calibrated_morphogenesis_config
__all__ += ["calibrated_residual_guidance", "GuidanceResult", "calibrated_morphogenesis_config"]

from .presets import lean_morphogenesis_config
__all__ += ["lean_morphogenesis_config"]

from .presets import cached_calibrated_morphogenesis_config
__all__ += ["cached_calibrated_morphogenesis_config"]

from .presets import reproducible_morphogenesis_config
__all__ += ["reproducible_morphogenesis_config"]
from .anchored_selection import fit_guarded_evo, GuardedOutcome
from .shift_safety_v34 import fit_shift_safe_evo, ShiftSafetyOutcome

from .marginal import marginal_credit
from .presets import marginal_morphogenesis_config
__all__ += ["marginal_credit", "marginal_morphogenesis_config"]

from .presets import adaptive_morphogenesis_config
__all__ += ["adaptive_morphogenesis_config"]
