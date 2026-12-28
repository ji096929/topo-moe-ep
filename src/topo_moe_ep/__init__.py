# SPDX-License-Identifier: Apache-2.0
"""topo-moe-ep: Topology-Aware EPLB, Source-Aware Routing, and TBO for MoE EP."""

from .source_aware_router import (
    KNUTH_MULTIPLIER,
    RankRoutingTable,
    SourceAwareReplicaMapper,
    apply_vllm_knuth_lut,
    compute_layer_routing_matrix,
)
from .vllm_eplb_topo import (
    AbstractEplbPolicy,
    AdaptiveBudgetResult,
    ReferenceDefaultEplbPolicy,
    TopologyAwareEplbPolicy,
    allocate_layer_budgets,
    build_rank_to_domain,
    compute_migration_stats,
    preserve_intragpu_slots,
    rebalance_experts_adaptive,
    resolve_domain_sizes,
)
from .workload_builder import (
    DOMAIN_CORPORA,
    LayerSkewStats,
    build_mixed_domain_texts,
    build_mixed_domain_token_batch,
    load_skew_profile,
    save_skew_profile,
    summarize_router_skew,
)

__all__ = [
    "AbstractEplbPolicy",
    "AdaptiveBudgetResult",
    "DOMAIN_CORPORA",
    "KNUTH_MULTIPLIER",
    "LayerSkewStats",
    "RankRoutingTable",
    "ReferenceDefaultEplbPolicy",
    "SourceAwareReplicaMapper",
    "TopologyAwareEplbPolicy",
    "allocate_layer_budgets",
    "apply_vllm_knuth_lut",
    "build_mixed_domain_texts",
    "build_mixed_domain_token_batch",
    "build_rank_to_domain",
    "compute_layer_routing_matrix",
    "compute_migration_stats",
    "load_skew_profile",
    "preserve_intragpu_slots",
    "rebalance_experts_adaptive",
    "resolve_domain_sizes",
    "save_skew_profile",
    "summarize_router_skew",
]
