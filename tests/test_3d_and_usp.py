# SPDX-License-Identifier: Apache-2.0
"""本地 CPU 单元测试：3D 并行 1F1B 调度等价性、双 Switch 通信核算与 Hybrid USP 数学等价性。"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from topo_moe_ep.fsdp_dcp_audit import Qwen3DenseConfig
from topo_moe_ep.parallel_3d_usp import (
    TPQwen3PipelineStage,
    build_3d_topology,
    build_cp_topology,
    estimate_3d_cross_switch_bytes,
    generate_1f1b_schedule,
    get_qwen3_preset,
    online_softmax_merge,
    run_1f1b_local_equivalence,
    simulate_usp_attention_local,
    theoretical_1f1b_bubble_ratio,
    usp_shard_sequence,
    usp_unshard_sequence,
    zigzag_chunk_ids_for_ring_rank,
)


def test_3d_dual_switch_topology_and_cross_switch_traffic() -> None:
    """验证 8 卡双 Switch 3D 拓扑切分属性：拓扑感知切分完全消除高频 TP 跨 Switch 通信。"""
    cfg8b = get_qwen3_preset("8b")
    cfg14b = get_qwen3_preset("14b")
    assert cfg8b.num_hidden_layers == 36 and cfg8b.hidden_size == 4096
    assert cfg14b.num_hidden_layers == 40 and cfg14b.hidden_size == 5120

    blind = build_3d_topology("tp4_pp2_blind", world_size=8)
    topo = build_3d_topology("tp4_pp2_topo", world_size=8)
    d3 = build_3d_topology("tp2_pp2_dp2_1f1b", world_size=8)

    # 拓扑盲：TP=4 跨双 Switch，跨界环边数 > 0
    assert blind.count_cross_switch_ring_edges(blind.tp_groups) == 4
    # 拓扑感知：TP=4 100% 锁死在同 Switch 内，跨界环边数 == 0
    assert topo.count_cross_switch_ring_edges(topo.tp_groups) == 0
    # 标准 3D (2×2×2)：TP=2 与 PP=2 均 100% 锁在同 Switch 内
    assert d3.count_cross_switch_ring_edges(d3.tp_groups) == 0
    assert d3.count_cross_switch_ring_edges(d3.pp_groups) == 0

    b_bytes = estimate_3d_cross_switch_bytes(blind, cfg8b, num_microbatches_per_dp=8, micro_batch_size=1, seq_len=1024)
    t_bytes = estimate_3d_cross_switch_bytes(topo, cfg8b, num_microbatches_per_dp=8, micro_batch_size=1, seq_len=1024)
    assert t_bytes["tp_cross_switch_bytes"] == 0
    assert b_bytes["tp_cross_switch_bytes"] > 0
    # 拓扑感知将总跨 Switch 流量降低超过 10 倍
    assert b_bytes["total_cross_switch_bytes"] > t_bytes["total_cross_switch_bytes"] * 10


def test_1f1b_schedule_invariants_and_exact_gradient_equivalence() -> None:
    """验证 1F1B 调度动作序列守恒、峰值激活 O(PP) 约束，以及多阶段 1F1B 与单机完整模型梯度严格等价 (<1e-5)。"""
    for pp_size in (2, 4):
        num_mb = 6
        for stage_id in range(pp_size):
            ops = generate_1f1b_schedule(stage_id, pp_size, num_mb)
            fwds = [op.microbatch_id for op in ops if op.kind == "forward"]
            bwds = [op.microbatch_id for op in ops if op.kind == "backward"]
            assert fwds == list(range(num_mb))
            assert bwds == list(range(num_mb))

            # 校验峰值在途激活数严格不超过 (pp_size - stage_id)
            inflight = 0
            max_inflight = 0
            for op in ops:
                inflight += 1 if op.kind == "forward" else -1
                assert inflight >= 0
                max_inflight = max(max_inflight, inflight)
            assert max_inflight <= (pp_size - stage_id)

    assert abs(theoretical_1f1b_bubble_ratio(pp_size=2, num_microbatches=8) - (1.0 / 9.0)) < 1e-9

    # 数值等价：4 层模型拆成 PP=2 阶段走 1F1B，与单阶段 PP=1 完整模型在 4 个微批上反传梯度严格等价
    small_cfg = Qwen3DenseConfig(
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        vocab_size=96,
    )
    ref_stage = TPQwen3PipelineStage(
        small_cfg, pp_rank=0, pp_size=1, tp_size=1, use_activation_checkpointing=False
    )
    ref_stage.init_deterministic_weights(seed=2026)

    pp_stages = [
        TPQwen3PipelineStage(small_cfg, pp_rank=0, pp_size=2, tp_size=1, use_activation_checkpointing=False),
        TPQwen3PipelineStage(small_cfg, pp_rank=1, pp_size=2, tp_size=1, use_activation_checkpointing=False),
    ]
    # 精确拷贝完整参考模型权重到两个流水线阶段
    with torch.no_grad():
        assert ref_stage.embed_tokens is not None and pp_stages[0].embed_tokens is not None
        pp_stages[0].embed_tokens.weight.copy_(ref_stage.embed_tokens.weight)
        for i in range(2):
            pp_stages[0].layers[i].load_state_dict(ref_stage.layers[i].state_dict())
            pp_stages[1].layers[i].load_state_dict(ref_stage.layers[i + 2].state_dict())
        assert ref_stage.norm is not None and pp_stages[1].norm is not None
        assert ref_stage.lm_head is not None and pp_stages[1].lm_head is not None
        pp_stages[1].norm.weight.copy_(ref_stage.norm.weight)
        pp_stages[1].lm_head.weight.copy_(ref_stage.lm_head.weight)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(99)
    num_mb = 4
    mb_in = [torch.randint(0, small_cfg.vocab_size, (2, 16), generator=gen) for _ in range(num_mb)]
    mb_tg = [torch.randint(0, small_cfg.vocab_size, (2, 16), generator=gen) for _ in range(num_mb)]

    # 参考单阶段累积微批反传
    ref_stage.zero_grad(set_to_none=True)
    ref_loss_val = 0.0
    for inp, tg in zip(mb_in, mb_tg):
        logits = ref_stage(inp)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tg.reshape(-1)) / float(num_mb)
        ref_loss_val += float(loss.detach().item())
        loss.backward()

    # PP=2 1F1B 调度反传
    for st in pp_stages:
        st.zero_grad(set_to_none=True)
    pp_loss_val = run_1f1b_local_equivalence(pp_stages, mb_in, mb_tg)

    assert abs(ref_loss_val - pp_loss_val) < 1e-6

    # 逐参数校验梯度完全一致
    max_grad_diff = 0.0
    assert ref_stage.embed_tokens.weight.grad is not None and pp_stages[0].embed_tokens.weight.grad is not None
    max_grad_diff = max(
        max_grad_diff,
        float((ref_stage.embed_tokens.weight.grad - pp_stages[0].embed_tokens.weight.grad).abs().max().item()),
    )
    for i in range(2):
        for p_ref, p_pp in zip(ref_stage.layers[i].parameters(), pp_stages[0].layers[i].parameters()):
            assert p_ref.grad is not None and p_pp.grad is not None
            max_grad_diff = max(max_grad_diff, float((p_ref.grad - p_pp.grad).abs().max().item()))
        for p_ref, p_pp in zip(ref_stage.layers[i + 2].parameters(), pp_stages[1].layers[i].parameters()):
            assert p_ref.grad is not None and p_pp.grad is not None
            max_grad_diff = max(max_grad_diff, float((p_ref.grad - p_pp.grad).abs().max().item()))
    assert ref_stage.lm_head.weight.grad is not None and pp_stages[1].lm_head.weight.grad is not None
    max_grad_diff = max(
        max_grad_diff,
        float((ref_stage.lm_head.weight.grad - pp_stages[1].lm_head.weight.grad).abs().max().item()),
    )
    assert max_grad_diff < 1e-5, f"1F1B 多阶段梯度误差超限: {max_grad_diff}"


def test_online_softmax_merge_and_zigzag_balance_invariants() -> None:
    """验证 Online-Softmax 数值稳定性及 ZigZag 切分/还原与 1.00x 计算量守恒。"""
    # 1. Online-Softmax 任意分块合并与全量 Softmax 完全一致
    torch.manual_seed(42)
    B, H, Lq, Lk, D = 2, 4, 12, 36, 16
    q = torch.randn(B, H, Lq, D)
    k = torch.randn(B, H, Lk, D)
    v = torch.randn(B, H, Lk, D)
    scale = D ** -0.5

    ref = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    acc_o, acc_l = None, None
    for s in range(0, Lk, 9):
        scores = torch.matmul(q, k[:, :, s : s + 9, :].transpose(-2, -1)) * scale
        lse = torch.logsumexp(scores, dim=-1, keepdim=True)
        out = torch.matmul(torch.softmax(scores, dim=-1), v[:, :, s : s + 9, :])
        acc_o, acc_l = online_softmax_merge(acc_o, acc_l, out, lse)

    assert acc_o is not None
    assert float((ref - acc_o).abs().max().item()) < 1e-5

    # 2. ZigZag 因果有效块算力在任意 ring_size 下严格 1.00x 均衡
    for ring_size in (2, 4, 8):
        rank_work = []
        for r in range(ring_size):
            qa, qb = zigzag_chunk_ids_for_ring_rank(r, ring_size)
            # 对角块记 0.5，下三角满块记 1.0
            work = (qa + 0.5) + (qb + 0.5)
            rank_work.append(work)
        assert len(set(rank_work)) == 1, f"ZigZag ring_size={ring_size} 负载未严格均衡: {rank_work}"

    # 3. 2D USP 切分与还原精确可逆
    x = torch.arange(2 * 8 * 64 * 4, dtype=torch.float32).view(2, 8, 64, 4)
    for (u_sz, r_sz) in ((8, 1), (1, 8), (4, 2)):
        shards = [
            usp_shard_sequence(x, r, r_sz, u, u_sz, seq_dim=2)
            for r in range(r_sz)
            for u in range(u_sz)
        ]
        restored = usp_unshard_sequence(shards, ring_size=r_sz, ulysses_size=u_sz, seq_dim=2)
        assert torch.equal(x, restored)


def test_ulysses_ring_and_hybrid_usp_exact_attention_equivalence() -> None:
    """核心数学等价测试：Pure Ulysses (8×1)、Pure Ring (1×8) 与 Hybrid USP (4×2) 均精确等价于单卡 Causal SDPA (<1e-5)。"""
    # 先校验 8 卡 CP 拓扑亲和属性
    t_u8 = build_cp_topology("ulysses_8", world_size=8)
    t_r8 = build_cp_topology("ring_8", world_size=8)
    t_usp = build_cp_topology("hybrid_usp_4x2", world_size=8)
    assert t_u8.ulysses_intra_switch_only is False
    assert t_r8.ring_size == 8 and t_r8.ulysses_size == 1
    assert t_usp.ulysses_size == 4 and t_usp.ring_size == 2
    assert t_usp.ulysses_intra_switch_only is True
    assert t_usp.ulysses_groups == ((0, 1, 2, 3), (4, 5, 6, 7))
    assert t_usp.ring_groups == ((0, 4), (1, 5), (2, 6), (3, 7))

    # 在真实 Qwen3-8B GQA 头比例（32Q / 8KV = 4:1，按 16Q / 8KV 或 32Q / 8KV 构造）下验证精确数值等价
    torch.manual_seed(2026)
    B, H_q, H_kv, S, D = 1, 32, 8, 256, 32
    q = torch.randn(B, H_q, S, D, dtype=torch.float32)
    k = torch.randn(B, H_kv, S, D, dtype=torch.float32)
    v = torch.randn(B, H_kv, S, D, dtype=torch.float32)

    kv_rep = H_q // H_kv
    ref_out = F.scaled_dot_product_attention(
        q,
        k.repeat_interleave(kv_rep, dim=1),
        v.repeat_interleave(kv_rep, dim=1),
        is_causal=True,
    )

    for label, u_sz, r_sz in (
        ("pure_ulysses_8x1", 8, 1),
        ("pure_ring_1x8", 1, 8),
        ("hybrid_usp_4x2", 4, 2),
        ("hybrid_usp_2x4", 2, 4),
    ):
        cand_out = simulate_usp_attention_local(
            q, k, v, ulysses_size=u_sz, ring_size=r_sz, q_tile=32, kv_tile=32
        )
        max_abs = float((ref_out - cand_out).abs().max().item())
        cos_sim = float(
            F.cosine_similarity(ref_out.reshape(1, -1), cand_out.reshape(1, -1)).item()
        )
        assert max_abs < 1e-5, f"{label} 与单卡精确 Causal SDPA 最大误差超限: {max_abs}"
        assert cos_sim > 0.999999, f"{label} 余弦相似度异常: {cos_sim}"
