# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit tests for TopologyAwareEplbPolicy & CRAFT adaptive budgets."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch

from topo_moe_ep.vllm_eplb_topo import (
    AbstractEplbPolicy,
    ReferenceDefaultEplbPolicy,
    TopologyAwareEplbPolicy,
    allocate_layer_budgets,
    compute_migration_stats,
    rebalance_experts_adaptive,
)


def _zipf_weights(num_layers: int, num_experts: int, alpha: float = 1.4, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    base = 1.0 / (ranks ** alpha)
    rows = []
    for _ in range(num_layers):
        perm = rng.permutation(num_experts)
        rows.append(base[perm] * 10000.0)
    return torch.tensor(np.stack(rows, axis=0), dtype=torch.float32)


def test_vllm_abstract_policy_signature_compatibility() -> None:
    """TopologyAwareEplbPolicy must be 100% signature-compatible with vLLM AbstractEplbPolicy."""
    assert issubclass(TopologyAwareEplbPolicy, AbstractEplbPolicy)

    abs_params = list(inspect.signature(AbstractEplbPolicy.rebalance_experts).parameters.keys())
    topo_params = list(inspect.signature(TopologyAwareEplbPolicy.rebalance_experts).parameters.keys())
    assert topo_params[: len(abs_params)] == abs_params

    # Exact 6-argument vLLM call site (single-node dual-switch: num_nodes=1, num_groups=1, num_ranks=8)
    w = _zipf_weights(4, 128, alpha=1.35, seed=7)
    old_map = torch.arange(144, dtype=torch.int64).remainder(128).unsqueeze(0).repeat(4, 1)
    phy2log = TopologyAwareEplbPolicy.rebalance_experts(w, 144, 1, 1, 8, old_map)

    assert isinstance(phy2log, torch.Tensor)
    assert phy2log.dtype == torch.int64
    assert phy2log.device.type == "cpu"
    assert phy2log.shape == (4, 144)
    for l_idx in range(4):
        present = set(phy2log[l_idx].tolist())
        assert present == set(range(128)), "Every logical expert must appear at least once"


def test_hot_experts_cover_both_switch_domains_vs_default_eplb() -> None:
    """Every replicated hot expert must cover both Switch 0 and Switch 1 under 4+4 topology."""
    w = _zipf_weights(6, 128, alpha=1.5, seed=42)
    num_replicas = 144  # 16 redundant slots/layer -> 18 slots/GPU, 72 slots/Switch
    num_ranks = 8
    slots_per_switch = num_replicas // 2

    topo_map = TopologyAwareEplbPolicy.rebalance_experts(
        w, num_replicas, 1, 1, num_ranks, domain_sizes=(4, 4)
    )
    default_hier_map = ReferenceDefaultEplbPolicy.rebalance_experts(
        w, num_replicas, 8, 2, num_ranks
    )

    topo_covered = 0
    topo_multi = 0
    default_covered = 0
    default_multi = 0

    for l_idx in range(w.shape[0]):
        # Verify Topo-EPLB cross-domain coverage
        t_row = topo_map[l_idx].numpy()
        s0 = set(t_row[:slots_per_switch].tolist())
        s1 = set(t_row[slots_per_switch:].tolist())
        counts = np.bincount(t_row, minlength=128)
        for e in range(128):
            if counts[e] >= 2:
                topo_multi += 1
                if e in s0 and e in s1:
                    topo_covered += 1

        # Verify distinct-GPU placement within each switch for experts with <= 4 replicas/switch
        for sw in range(2):
            sw_slice = t_row[sw * slots_per_switch : (sw + 1) * slots_per_switch].reshape(4, -1)
            sw_counts = np.bincount(sw_slice.ravel(), minlength=128)
            for e in range(128):
                if 1 <= sw_counts[e] <= 4:
                    gpus_with_e = sum(1 for g in range(4) if e in sw_slice[g])
                    assert gpus_with_e == sw_counts[e], (
                        f"Expert {e} duplicated on same GPU inside Switch {sw}"
                    )

        # Contrast: vLLM DefaultEplbPolicy traps all replicas of each expert inside a single node
        d_row = default_hier_map[l_idx].numpy()
        ds0 = set(d_row[:slots_per_switch].tolist())
        ds1 = set(d_row[slots_per_switch:].tolist())
        d_counts = np.bincount(d_row, minlength=128)
        for e in range(128):
            if d_counts[e] >= 2:
                default_multi += 1
                if e in ds0 and e in ds1:
                    default_covered += 1

    assert topo_multi > 0
    assert topo_covered == topo_multi, "100% of replicated hot experts must span both switches"
    assert default_multi > 0
    assert default_covered == 0, "DefaultEplbPolicy hierarchical traps replicas inside one domain"


def test_extreme_super_hot_expert_straggler_guard() -> None:
    """Super-hot expert receiving 45% of layer load must receive >= 4 replicas (no straggler)."""
    w = torch.ones((1, 64), dtype=torch.float32) * 10.0
    w[0, 5] = 500.0  # ~44% of total load on one expert
    phy2log = TopologyAwareEplbPolicy.rebalance_experts(
        w, num_replicas=80, num_groups=1, num_nodes=1, num_ranks=8, domain_sizes=(4, 4)
    )
    row = phy2log[0].numpy()
    counts = np.bincount(row, minlength=64)
    assert counts[5] >= 4, f"Super-hot expert only got {counts[5]} replicas"

    # Verify balanced per-rank load
    per_rep = w[0].numpy() / counts
    rank_loads = per_rep[row].reshape(8, -1).sum(axis=1)
    assert rank_loads.max() / rank_loads.mean() < 1.15


def test_asymmetric_domains_and_domain_specific_demand() -> None:
    """Supports asymmetric domain_sizes (3, 5), 4-domain (2,2,2,2), and asymmetric domain_weight."""
    w = _zipf_weights(2, 64, alpha=1.2, seed=11)
    # Asymmetric 3+5 topology
    phy_asym = TopologyAwareEplbPolicy.rebalance_experts(
        w, num_replicas=72, num_groups=1, num_nodes=1, num_ranks=8, domain_sizes=(3, 5)
    )
    assert phy_asym.shape == (2, 72)
    for l_idx in range(2):
        assert set(phy_asym[l_idx].tolist()) == set(range(64))

    # 4-domain topology (2 GPUs per switch)
    bound_policy = TopologyAwareEplbPolicy.with_topology(domain_sizes=(2, 2, 2, 2))
    phy_4dom = bound_policy.rebalance_experts(w, 80, 1, 1, 8)
    assert phy_4dom.shape == (2, 80)

    # Asymmetric domain demand: expert 10 is single-replica but 95% requested by Domain 1
    w_dom = torch.ones((1, 2, 16), dtype=torch.float32) * 10.0
    w_dom[0, 0, 10] = 1.0
    w_dom[0, 1, 10] = 50.0
    w_tot = w_dom.sum(dim=1)
    phy_loc = TopologyAwareEplbPolicy.rebalance_experts(
        w_tot,
        num_replicas=16,
        num_groups=1,
        num_nodes=1,
        num_ranks=8,
        domain_sizes=(4, 4),
        domain_weight=w_dom,
    )
    row = phy_loc[0].tolist()
    pos_10 = row.index(10)
    assert pos_10 >= 8, "Single-replica expert dominated by Domain 1 should be placed in Domain 1"


def test_migration_aware_assignment_reduces_weight_copies() -> None:
    """Hungarian bag matching + slot preservation strictly reduces migration at zero balance loss."""
    w_t0 = _zipf_weights(6, 128, alpha=1.4, seed=100)
    old_map = TopologyAwareEplbPolicy.rebalance_experts(
        w_t0, num_replicas=144, num_groups=1, num_nodes=1, num_ranks=8, domain_sizes=(4, 4)
    )

    # 1. Exact idempotency: unchanged weights must preserve 100% of physical slots
    same_map = TopologyAwareEplbPolicy.rebalance_experts(
        w_t0,
        num_replicas=144,
        num_groups=1,
        num_nodes=1,
        num_ranks=8,
        old_global_expert_indices=old_map,
        domain_sizes=(4, 4),
        minimize_migration=True,
    )
    idem_stats = compute_migration_stats(old_map, same_map, num_ranks=8, domain_sizes=(4, 4))
    assert idem_stats["same_slot_ratio"] == pytest.approx(1.0)
    assert idem_stats["inter_gpu_copies"] == 0.0

    # 2. Moderate load drift: minimize_migration=True must cut inter-GPU copies vs False
    rng = np.random.default_rng(2026)
    noise = torch.tensor(rng.uniform(0.85, 1.15, size=w_t0.shape), dtype=torch.float32)
    w_t1 = w_t0 * noise

    new_no_mig = TopologyAwareEplbPolicy.rebalance_experts(
        w_t1,
        num_replicas=144,
        num_groups=1,
        num_nodes=1,
        num_ranks=8,
        old_global_expert_indices=old_map,
        domain_sizes=(4, 4),
        minimize_migration=False,
    )
    new_with_mig = TopologyAwareEplbPolicy.rebalance_experts(
        w_t1,
        num_replicas=144,
        num_groups=1,
        num_nodes=1,
        num_ranks=8,
        old_global_expert_indices=old_map,
        domain_sizes=(4, 4),
        minimize_migration=True,
    )

    stats_no = compute_migration_stats(old_map, new_no_mig, num_ranks=8, domain_sizes=(4, 4))
    stats_yes = compute_migration_stats(old_map, new_with_mig, num_ranks=8, domain_sizes=(4, 4))
    assert stats_yes["same_slot_preserved"] > stats_no["same_slot_preserved"]
    assert stats_yes["inter_gpu_copies"] < stats_no["inter_gpu_copies"]

    # Peak rank load must be identical between minimize_migration=True and False
    for l_idx in range(w_t1.shape[0]):
        wl = w_t1[l_idx].numpy()
        for m1, m2 in [(new_no_mig[l_idx].numpy(), new_with_mig[l_idx].numpy())]:
            c1 = np.bincount(m1, minlength=128)
            c2 = np.bincount(m2, minlength=128)
            assert np.array_equal(c1, c2)
            r1 = (wl / c1)[m1].reshape(8, -1).sum(axis=1).max()
            r2 = (wl / c2)[m2].reshape(8, -1).sum(axis=1).max()
            assert r1 == pytest.approx(r2, rel=1e-6)


def test_craft_adaptive_layer_budget_allocation() -> None:
    """CRAFT allocator shifts redundant slots from uniform layers to skewed layers under equal VRAM."""
    # Layers 0..3: strongly skewed Zipf; Layers 4..7: near-uniform
    w_skew = _zipf_weights(4, 128, alpha=1.7, seed=55)
    w_skew = w_skew / w_skew.sum(dim=1, keepdim=True) * 10000.0
    w_unif = torch.full((4, 128), 10000.0 / 128.0, dtype=torch.float32)
    w = torch.cat([w_skew, w_unif], dim=0)

    total_budget = 8 * 16  # 128 redundant slots total (avg 16/layer)
    budgets = allocate_layer_budgets(
        weight=w,
        total_redundant_slots=total_budget,
        num_ranks=8,
        domain_sizes=(4, 4),
        min_redundant_per_layer=0,
        max_redundant_per_layer=32,
    )
    assert len(budgets) == 8
    assert sum(budgets) == total_budget
    assert all(b % 8 == 0 and 0 <= b <= 32 for b in budgets)
    assert sum(budgets[:4]) > sum(budgets[4:]), (
        f"Skewed layers should get more redundant slots than uniform layers: {budgets}"
    )

    res = rebalance_experts_adaptive(
        weight=w,
        total_redundant_slots=total_budget,
        num_ranks=8,
        domain_sizes=(4, 4),
        max_redundant_per_layer=32,
    )
    assert res.adaptive_total_peak_load <= res.uniform_total_peak_load + 1e-3
    assert res.adaptive_total_burst_peak < res.uniform_total_burst_peak
    for l_idx, phy in enumerate(res.physical_to_logical_maps):
        assert phy.shape == (128 + res.redundant_per_layer[l_idx],)
        assert set(phy.tolist()) == set(range(128))


def test_edge_cases_and_validation() -> None:
    """Handles zero-load layers, zero redundant budget, and rejects invalid arguments."""
    w_zero = torch.zeros((2, 32), dtype=torch.float32)
    phy_zero = TopologyAwareEplbPolicy.rebalance_experts(w_zero, 32, 1, 1, 8, domain_sizes=(4, 4))
    assert phy_zero.shape == (2, 32)
    assert set(phy_zero[0].tolist()) == set(range(32))

    with pytest.raises(ValueError):
        TopologyAwareEplbPolicy.rebalance_experts(w_zero, 35, 1, 1, 8)  # not divisible by 8
    with pytest.raises(ValueError):
        TopologyAwareEplbPolicy.rebalance_experts(w_zero, 32, 1, 1, 8, domain_sizes=(3, 3))
    with pytest.raises(ValueError):
        allocate_layer_budgets(w_zero, total_redundant_slots=10, num_ranks=8)
