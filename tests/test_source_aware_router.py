# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit tests for SourceAwareReplicaMapper, overflow protection & EP engine equivalence."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from topo_moe_ep.moe_ep8_engine import (
    DeviceRuntime,
    MoEEP8Engine,
    Qwen3MoEConfig,
    verify_numerical_equivalence,
)
from topo_moe_ep.source_aware_router import (
    SourceAwareReplicaMapper,
    apply_vllm_knuth_lut,
)
from topo_moe_ep.vllm_eplb_topo import (
    ReferenceDefaultEplbPolicy,
    TopologyAwareEplbPolicy,
)


def test_locality_cap_prevents_over_affinity_straggler_exact_counterexample() -> None:
    """Explicit 3-replica counterexample (2 on Switch 0, 1 on Switch 1, 50%/50% demand).

    Proves:
      - naive_local causes 1.50x over-affinity straggler on Switch 1's lone replica.
      - uniform keeps 1.00x replica balance but suffers 50.0% cross-Switch traffic.
      - locality_cap achieves EXACT 1.00x replica balance AND TV-minimal 16.67%
        cross-Switch traffic (Switch 1 spills 1/3 locally -> 2/3 local, 1/3 remote).
    """
    # 8 ranks (4+4), 2 slots/GPU -> 16 physical slots, 14 logical experts.
    # Expert 0 gets 3 replicas: 2 on Switch 0 (GPU 0 slot 0, GPU 1 slot 2) and 1 on Switch 1 (GPU 4 slot 8).
    phy = [0, 1, 0, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10, 11, 12, 13]
    phy_t = torch.tensor([phy], dtype=torch.int64)
    # Put 100% weight on expert 0 to isolate the exact 3-replica behavior
    w = torch.zeros((1, 14), dtype=torch.float32)
    w[0, 0] = 600.0

    m_uniform = SourceAwareReplicaMapper(
        phy_t, num_logical_experts=14, num_ranks=8, domain_sizes=(4, 4), mode="uniform"
    )
    m_naive = SourceAwareReplicaMapper(
        phy_t, num_logical_experts=14, num_ranks=8, domain_sizes=(4, 4), mode="naive_local"
    )
    m_cap = SourceAwareReplicaMapper(
        phy_t, num_logical_experts=14, num_ranks=8, domain_sizes=(4, 4), mode="locality_cap"
    )

    met_u = m_uniform.evaluate_analytic_metrics(w)
    met_n = m_naive.evaluate_analytic_metrics(w)
    met_c = m_cap.evaluate_analytic_metrics(w)

    # 1. Naive 100%-local breaks load balance (300 vs 200 fair = 1.50x straggler!)
    assert met_n["worst_replica_over_fair_ratio"] == pytest.approx(1.5, abs=1e-6)
    assert met_n["cross_domain_ratio"] == pytest.approx(0.0, abs=1e-6)

    # 2. Uniform hash balances replicas (1.0x) but wastes 50% cross-Switch traffic!
    assert met_u["worst_replica_over_fair_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert met_u["cross_domain_ratio"] == pytest.approx(0.5, abs=1e-6)

    # 3. Locality Cap achieves BOTH exact 1.0x balance AND TV-minimal 1/6 = 16.67% cross-Switch traffic!
    assert met_c["worst_replica_over_fair_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert met_c["cross_domain_ratio"] == pytest.approx(1.0 / 6.0, abs=1e-6)

    # Inspect per-rank spill probabilities: Switch 0 ranks spill 0%, Switch 1 peer ranks spill > 0%
    for r in range(4):
        tbl = m_cap.build_rank_table(0, r)
        assert float(tbl.spill_prob[0]) == pytest.approx(0.0, abs=1e-6)
    sw1_avg_spill = np.mean([float(m_cap.build_rank_table(0, r).spill_prob[0]) for r in range(4, 8)])
    assert sw1_avg_spill == pytest.approx(1.0 / 3.0, abs=1e-6)


def test_topo_eplb_plus_source_aware_beats_baseline_and_default_eplb() -> None:
    """On Zipfian 128-expert workload, Topo-EPLB + Source-Aware slashes cross-Switch traffic."""
    rng = np.random.default_rng(2026)
    ranks = np.arange(1, 129, dtype=np.float64)
    base = 1.0 / (ranks ** 1.45)
    w = torch.tensor(
        np.stack([base[rng.permutation(128)] * 50000.0 for _ in range(4)], axis=0),
        dtype=torch.float32,
    )

    base_map = torch.arange(128, dtype=torch.int64).unsqueeze(0).repeat(4, 1)
    default_map = ReferenceDefaultEplbPolicy.rebalance_experts(w, 144, 1, 1, 8)
    topo_map = TopologyAwareEplbPolicy.rebalance_experts(w, 144, 1, 1, 8, domain_sizes=(4, 4))

    met_base = SourceAwareReplicaMapper(
        base_map, 128, 8, domain_sizes=(4, 4), mode="uniform"
    ).evaluate_analytic_metrics(w)
    met_def = SourceAwareReplicaMapper(
        default_map, 128, 8, domain_sizes=(4, 4), mode="uniform"
    ).evaluate_analytic_metrics(w)
    met_topo_u = SourceAwareReplicaMapper(
        topo_map, 128, 8, domain_sizes=(4, 4), mode="uniform"
    ).evaluate_analytic_metrics(w)
    met_topo_sa = SourceAwareReplicaMapper(
        topo_map, 128, 8, domain_sizes=(4, 4), mode="locality_cap"
    ).evaluate_analytic_metrics(w)

    # Cross-Switch traffic drops sharply ONLY when combining Topo-EPLB + Source-Aware routing
    assert met_base["cross_domain_ratio"] == pytest.approx(0.5, abs=0.02)
    assert met_def["cross_domain_ratio"] == pytest.approx(0.5, abs=0.03)
    assert met_topo_u["cross_domain_ratio"] == pytest.approx(0.5, abs=0.02)
    assert met_topo_sa["cross_domain_ratio"] < 0.25, (
        f"Expected major cross-Switch reduction, got {met_topo_sa['cross_domain_ratio']:.4f}"
    )
    # Self-GPU hit rate strictly improves over 1/8 = 12.5%
    assert met_topo_sa["self_gpu_ratio"] > met_base["self_gpu_ratio"] + 0.05
    # Exact replica balance & tight rank balance preserved
    assert met_topo_sa["worst_replica_over_fair_ratio"] == pytest.approx(1.0, abs=1e-5)
    assert met_topo_sa["mean_layer_rank_max_over_mean"] < met_base["mean_layer_rank_max_over_mean"]


def test_vllm_compatible_knuth_lut_and_branchless_mapper() -> None:
    """Verify drop-in vLLM base_router LUT & branchless CDF mapper on 16k tokens."""
    rng = np.random.default_rng(9)
    ranks = np.arange(1, 65, dtype=np.float64)
    w = torch.from_numpy(((1.0 / (ranks ** 1.35)) * 10000.0)[None, :]).float()
    phy_map = TopologyAwareEplbPolicy.rebalance_experts(w, 80, 1, 1, 8, domain_sizes=(4, 4))
    mapper = SourceAwareReplicaMapper(
        phy_map,
        num_logical_experts=64,
        num_ranks=8,
        domain_sizes=(4, 4),
        mode="locality_cap",
        vllm_lut_width=16,
    )
    phy_arr = phy_map[0].numpy()

    # Sample 4096 tokens per rank (top_k=4) from the exact Zipf distribution
    probs = (w[0] / w[0].sum()).numpy()
    cross_cdf = 0
    cross_vllm = 0
    total_pairs = 0
    rep_loads_cdf = np.zeros(80, dtype=np.int64)
    rep_loads_vllm = np.zeros(80, dtype=np.int64)

    for rank in range(8):
        tbl = mapper.build_rank_table(0, rank)
        lut_map, lut_cnt = mapper.build_vllm_compatible_lut(rank)
        assert lut_map.shape == (1, 64, 16)
        assert lut_cnt.shape == (1, 64)

        topk_ids = torch.tensor(
            rng.choice(64, size=(2048, 4), p=probs), dtype=torch.int32
        )
        phys_cdf = SourceAwareReplicaMapper.map_tokens(topk_ids, tbl, use_vllm_lut=False)
        phys_vllm = apply_vllm_knuth_lut(topk_ids, lut_map[0], lut_cnt[0])

        assert phys_cdf.shape == topk_ids.shape and phys_cdf.dtype == topk_ids.dtype
        assert phys_vllm.shape == topk_ids.shape and phys_vllm.dtype == topk_ids.dtype

        # Every physical ID must correspond to the exact original logical expert!
        assert np.array_equal(phy_arr[phys_cdf.numpy()], topk_ids.numpy())
        assert np.array_equal(phy_arr[phys_vllm.numpy()], topk_ids.numpy())

        my_dom = 0 if rank < 4 else 1
        dest_dom_cdf = (phys_cdf.numpy() // 10) // 4
        dest_dom_vllm = (phys_vllm.numpy() // 10) // 4
        cross_cdf += int(np.sum(dest_dom_cdf != my_dom))
        cross_vllm += int(np.sum(dest_dom_vllm != my_dom))
        total_pairs += topk_ids.numel()
        rep_loads_cdf += np.bincount(phys_cdf.numpy().ravel(), minlength=80)
        rep_loads_vllm += np.bincount(phys_vllm.numpy().ravel(), minlength=80)

    analytic = mapper.evaluate_analytic_metrics(w)
    emp_cross_cdf = cross_cdf / total_pairs
    emp_cross_vllm = cross_vllm / total_pairs
    assert abs(emp_cross_cdf - analytic["cross_domain_ratio"]) < 0.015
    assert abs(emp_cross_vllm - analytic["cross_domain_ratio"]) < 0.02

    # Verify rank loads remain tightly balanced empirically
    rank_loads_cdf = rep_loads_cdf.reshape(8, 10).sum(axis=1)
    assert rank_loads_cdf.max() / rank_loads_cdf.mean() < 1.10


def test_boundary_cases_empty_and_padded_tokens() -> None:
    """Empty input and padded (-1 / out-of-range) token IDs must never crash."""
    phy_map = torch.arange(16, dtype=torch.int64).unsqueeze(0)
    mapper = SourceAwareReplicaMapper(phy_map, 16, 4, domain_sizes=(2, 2))
    tbl = mapper.build_rank_table(0, 0)

    empty = torch.empty((0, 4), dtype=torch.int32)
    assert SourceAwareReplicaMapper.map_tokens(empty, tbl).shape == (0, 4)
    assert SourceAwareReplicaMapper.map_tokens(empty, tbl, use_vllm_lut=True).shape == (0, 4)

    padded = torch.tensor([[0, -1, 15, 99], [-5, 3, 4, 5]], dtype=torch.int32)
    out_cdf = SourceAwareReplicaMapper.map_tokens(padded, tbl, use_vllm_lut=False)
    out_lut = SourceAwareReplicaMapper.map_tokens(padded, tbl, use_vllm_lut=True)
    for out in (out_cdf, out_lut):
        assert int(out[0, 1]) == -1
        assert int(out[0, 3]) == -1
        assert int(out[1, 0]) == -1
        assert 0 <= int(out[0, 0]) < 16


def test_moe_engine_numerical_equivalence_inference_and_tbo_training() -> None:
    """Verify exact numerical equivalence across Baseline/TBO/DefaultEPLB/TopoEPLB/Joint
    in inference, AND exact loss+gradient equivalence between Sync and TBO training."""
    runtime = DeviceRuntime(device_type="cpu")
    cfg = Qwen3MoEConfig(
        hidden_size=64,
        moe_intermediate_size=32,
        num_experts=16,
        num_experts_per_tok=4,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
    )
    engine = MoEEP8Engine(
        cfg=cfg,
        rank=0,
        world_size=1,
        device=torch.device("cpu"),
        runtime=runtime,
        synthetic_weights=True,
        dtype=torch.float32,
        include_attention=True,
        expert_backend="torch_sorted",
        num_domains=1,
    )
    gen = torch.Generator(device="cpu").manual_seed(123)
    x = torch.randn(4, 12, 64, generator=gen, dtype=torch.float32)

    # 1. Inference equivalence across modes (with redundant replicas!)
    out_base = engine.forward_inference(x, use_tbo=False)
    out_tbo = engine.forward_inference(x, use_tbo=True)
    eq_tbo = verify_numerical_equivalence(out_base, out_tbo)
    assert eq_tbo["max_abs_diff"] < 1e-5
    assert eq_tbo["cosine_similarity"] > 0.999999

    w = torch.tensor(
        [[100, 80, 60, 40] + [5] * 12, [5] * 12 + [90, 70, 50, 30]], dtype=torch.float32
    )
    topo_map = TopologyAwareEplbPolicy.rebalance_experts(w, 20, 1, 1, 1, num_domains=1)
    engine.apply_placement(topo_map, routing_mode="locality_cap")
    out_topo = engine.forward_inference(x, use_tbo=False)
    out_joint = engine.forward_inference(x, use_tbo=True)
    for out in (out_topo, out_joint):
        eq = verify_numerical_equivalence(out_base, out)
        assert eq["max_abs_diff"] < 1e-5
        assert eq["cosine_similarity"] > 0.999999

    # 2. Differentiable training equivalence: Sync vs TBO (loss + every parameter gradient!)
    engine.apply_baseline_placement()
    target = torch.randn(4, 12, 64, generator=gen, dtype=torch.float32)
    init_sd = {k: v.detach().clone() for k, v in engine.layers.state_dict().items()}
    init_norm = {k: v.detach().clone() for k, v in engine.final_norm.state_dict().items()}

    params = list(engine.layers.parameters()) + list(engine.final_norm.parameters())
    opt_sync = torch.optim.SGD(params, lr=0.0)  # lr=0 preserves pure backward grads for inspection
    loss_sync = engine.train_step(x, target, opt_sync, use_tbo=False)
    grads_sync = {
        name: p.grad.detach().clone()
        for name, p in engine.layers.named_parameters()
        if p.grad is not None
    }

    engine.layers.load_state_dict(init_sd)
    engine.final_norm.load_state_dict(init_norm)
    params2 = list(engine.layers.parameters()) + list(engine.final_norm.parameters())
    opt_tbo = torch.optim.SGD(params2, lr=0.0)
    loss_tbo = engine.train_step(x, target, opt_tbo, use_tbo=True)
    grads_tbo = {
        name: p.grad.detach().clone()
        for name, p in engine.layers.named_parameters()
        if p.grad is not None
    }

    assert abs(loss_sync - loss_tbo) < 1e-6
    assert set(grads_sync.keys()) == set(grads_tbo.keys())
    for name in grads_sync:
        g_diff = (grads_sync[name] - grads_tbo[name]).abs().max().item()
        assert g_diff < 1e-5, f"Gradient mismatch on {name}: max_diff={g_diff}"
