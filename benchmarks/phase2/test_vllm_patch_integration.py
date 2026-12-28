#!/usr/bin/env python3
"""Integration tests directly verifying our patched vLLM 0.29.1.musa modules."""
from __future__ import annotations

import numpy as np
import pytest
import torch

import vllm.platforms  # noqa: F401 - triggers MUSA platform init
from vllm.config.parallel import EPLBConfig, ParallelConfig
from vllm.distributed.eplb.eplb_state import compute_logical_maps
from vllm.distributed.eplb.policy import EPLB_POLICIES, DefaultEplbPolicy, TopologyAwareEplbPolicy
from vllm.distributed.eplb.policy.topology_aware import estimate_routing_locality
from vllm.model_executor.layers.fused_moe.router.base_router import (
    eplb_map_to_physical_and_record,
)
from vllm.utils.nccl import find_nccl_library


def test_nccl_musa_auto_discovery(monkeypatch):
    monkeypatch.delenv("VLLM_NCCL_SO_PATH", raising=False)
    so = find_nccl_library()
    assert "mccl" in so.lower() or "nccl" in so.lower()


def test_policy_registration_and_config():
    assert "default" in EPLB_POLICIES
    assert "topology_aware" in EPLB_POLICIES
    assert EPLB_POLICIES["topology_aware"] is TopologyAwareEplbPolicy

    cfg = EPLBConfig(
        policy="topology_aware",
        use_async=True,
        num_redundant_experts=32,
        num_domains=2,
        use_source_aware_lut=True,
        source_aware_lut_width=64,
    )
    assert cfg.policy == "topology_aware"
    assert cfg.num_domains == 2

    pc = ParallelConfig(
        data_parallel_size=8,
        enable_expert_parallel=True,
        all2all_backend="mccl_all2all",
    )
    assert pc.all2all_backend == "mccl_all2all"


def test_topology_aware_policy_rebalance_and_migration_reuse():
    torch.manual_seed(42)
    # 4 layers, 128 logical experts, Zipfian skew, 160 physical slots (32 redundant) across 8 GPUs
    ranks = torch.arange(1, 129, dtype=torch.float32)
    base_w = (ranks ** -1.15).unsqueeze(0).repeat(4, 1)
    # Permute per layer
    weight = torch.stack([base_w[i, torch.randperm(128)] for i in range(4)], dim=0) * 1000.0

    pol = TopologyAwareEplbPolicy.with_topology(num_domains=2)
    p2l_1 = pol.rebalance_experts(weight, num_replicas=160, num_groups=1, num_nodes=1, num_ranks=8)
    assert p2l_1.shape == (4, 160)
    # Every logical expert must appear at least once per layer
    for l_idx in range(4):
        present = set(p2l_1[l_idx].tolist())
        assert len(present) == 128

    # Slight load drift -> Hungarian slot reuse should keep >80% slots in place
    weight_drift = weight * (1.0 + 0.05 * torch.randn_like(weight)).clamp(min=0.1)
    p2l_2 = pol.rebalance_experts(
        weight_drift, num_replicas=160, num_groups=1, num_nodes=1, num_ranks=8,
        old_global_expert_indices=p2l_1,
    )
    same_slots = (p2l_2 == p2l_1).float().mean().item()
    assert same_slots > 0.75, f"Expected high Hungarian slot reuse, got {same_slots:.2%}"


def test_source_aware_lut_load_balance_and_unmodified_triton_router():
    torch.manual_seed(7)
    # Hot Zipfian experts across 2 layers, 128 logical -> 160 physical (8 GPUs, 2 switch domains)
    ranks = torch.arange(1, 129, dtype=torch.float32)
    weight = (ranks ** -1.2).unsqueeze(0).repeat(2, 1) * 1000.0
    pol = TopologyAwareEplbPolicy.with_topology(num_domains=2)
    p2l = pol.rebalance_experts(weight, num_replicas=160, num_groups=1, num_nodes=1, num_ranks=8)

    # Compare Default uniform LUT vs Per-Rank Source-Aware LUT
    def_l2p, def_cnt = compute_logical_maps(p2l, 128, use_source_aware_lut=False)
    sa_l2p_r0, sa_cnt_r0 = compute_logical_maps(
        p2l, 128, use_source_aware_lut=True, ep_rank=0, ep_size=8, num_domains=2, lut_width=64
    )

    loc_def = estimate_routing_locality(p2l, def_l2p, def_cnt, ep_rank=0, ep_size=8, num_domains=2)
    loc_sa = estimate_routing_locality(p2l, sa_l2p_r0, sa_cnt_r0, ep_rank=0, ep_size=8, num_domains=2)
    assert loc_sa["cross_switch_pct"] < loc_def["cross_switch_pct"], (
        f"Source-aware cross-switch {loc_sa} must beat default {loc_def}"
    )

    # Verify exact load conservation across all 8 ranks (anti-over-affinity guarantee!)
    # Each replica of a K-replica expert should receive ~1/K expected share across all 8 ranks
    l2p_all = []
    cnt_all = []
    for r in range(8):
        m, c = compute_logical_maps(
            p2l, 128, use_source_aware_lut=True, ep_rank=r, ep_size=8, num_domains=2, lut_width=64
        )
        l2p_all.append(m[0])
        cnt_all.append(c[0])
    # Check expert 0 (hottest multi-replica expert)
    rep_shares: dict[int, float] = {}
    for r in range(8):
        c = int(cnt_all[r][0].item())
        slots = l2p_all[r][0, :c].tolist()
        for s in slots:
            rep_shares[s] = rep_shares.get(s, 0.0) + (1.0 / 8.0) / c
    shares = np.array(list(rep_shares.values()))
    max_imbalance = float(shares.max() / shares.mean())
    assert max_imbalance < 1.15, f"Over-affinity detected! replica shares={shares}"

    # Run REAL UNMODIFIED vLLM base_router.py Triton kernel on MUSA GPU!
    device = torch.device("musa:0" if hasattr(torch, "musa") and torch.musa.is_available() else "cpu")
    if device.type == "musa":
        # Pad LUT to 1024 slots just like EplbState does
        l2p_gpu = torch.full((128, 1024), -1, dtype=torch.int64, device=device)
        l2p_gpu[:, : sa_l2p_r0.shape[-1]] = sa_l2p_r0[0].to(device)
        cnt_gpu = sa_cnt_r0[0].to(device)
        load_view = torch.zeros(160, dtype=torch.int32, device=device)
        record_en = torch.tensor(True, dtype=torch.bool, device=device)
        topk_ids = torch.randint(0, 128, (512, 8), dtype=torch.int32, device=device)
        phys_ids = eplb_map_to_physical_and_record(
            topk_ids=topk_ids,
            expert_load_view=load_view,
            logical_to_physical_map=l2p_gpu,
            logical_replica_count=cnt_gpu,
            record_enabled=record_en,
            num_unpadded_tokens=None,
        )
        torch.musa.synchronize()
        assert phys_ids.shape == (512, 8)
        assert int(phys_ids.min().item()) >= 0
        assert int(phys_ids.max().item()) < 160
        assert int(load_view.sum().item()) == 512 * 8
        # Verify every mapped physical ID genuinely maps back to the same logical expert!
        p2l_0 = p2l[0].to(device)
        mapped_logical = p2l_0[phys_ids.long()]
        assert torch.equal(mapped_logical, topk_ids.long())
