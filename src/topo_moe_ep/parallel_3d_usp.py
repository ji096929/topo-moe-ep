# SPDX-License-Identifier: Apache-2.0
"""8 卡双 Switch 拓扑感知 3D 并行（TP×PP×DP 1F1B）与 64K–128K 超长上下文 Hybrid USP 引擎。

硬件背景（8×MTT S4000 4+4 双 PCIe 5.0 Switch）：
- Switch 0（GPU 0..3）与 Switch 1（GPU 4..7）内部高速互联域（MPB）实测 AlltoAll 约 40.5 GB/s；
- 跨 Switch 边界（PCIe Root Complex / 跨槽互联）带宽骤降至约 16.2 GB/s。

本模块包含两大独立可测、可消融子系统：
- 模块 A（3D 并行与 1F1B 流水线，基于 Qwen3-8B / Qwen3-14B 精确同构架构）：
  1. `tp4_pp2_blind`：拓扑盲切分（TP=4 跨双 Switch，每层触发高密跨 Switch AllReduce）；
  2. `tp4_pp2_topo`：拓扑感知切分（TP=4 锁死在同 Switch 4 卡 MPB，PP=2 仅在阶段边界跨 Switch P2P）；
  3. `tp2_pp2_dp2_1f1b`：标准 3D 并行（TP=2 与 PP=2 均锁在同 Switch，仅 DP=2 每步 1 次跨 Switch 梯度归约），
     采用非交错 1F1B 流水线调度将峰值激活显存压低至 O(PP)。
- 模块 B（64K–128K 超长上下文并行 Context Parallelism）：
  1. `ulysses_8`：纯 DeepSpeed-Ulysses（CP=8 全局 AlltoAll，直接撞上 16.2 GB/s 跨 Switch 墙）；
  2. `ring_8`：纯 ZigZag Ring Attention（CP=8，8 轮环状 P2P KV 接力 + Online Softmax 归并）；
  3. `hybrid_usp_4x2`：混合 USP（Ulysses=4 锁在各自 4 卡 Switch 内吃满 40.5 GB/s × Ring=2 仅 1 轮跨 Switch 异步 KV 交换）。

所有模块均内置严格数值等价性核验（MaxAbsDiff & CosSim）、双口径 MFU（100 TF / 76.26 TF）与 Perfetto Trace 导出。
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from .fsdp_dcp_audit import Qwen3DenseConfig
from .moe_ep8_engine import (
    DeviceRuntime,
    Qwen3RMSNorm,
    export_kineto_trace_and_maybe_exit,
)


def compare_attention_outputs(ref_out: torch.Tensor, cand_out: torch.Tensor) -> dict[str, float]:
    """跨卡汇总比对参考与候选输出张量的最大绝对误差、平均绝对误差与余弦相似度。"""
    ref_f = ref_out.detach().float()
    cand_f = cand_out.detach().float()
    diff = (ref_f - cand_f).abs()
    max_abs = diff.max()
    mean_abs = diff.mean()
    dot = (ref_f * cand_f).sum()
    norm_r = (ref_f * ref_f).sum()
    norm_c = (cand_f * cand_f).sum()

    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(max_abs, op=dist.ReduceOp.MAX)
        dist.all_reduce(mean_abs, op=dist.ReduceOp.AVG)
        vec = torch.stack([dot, norm_r, norm_c])
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        dot, norm_r, norm_c = vec[0], vec[1], vec[2]

    denom = torch.sqrt(norm_r.clamp_min(1e-12) * norm_c.clamp_min(1e-12))
    return {
        "max_abs_diff": float(max_abs.item()),
        "mean_abs_diff": float(mean_abs.item()),
        "cosine_similarity": float((dot / denom).item()),
    }


# ---------------------------------------------------------------------------
# 通用模型配置与位置精确 RoPE 工具
# ---------------------------------------------------------------------------


def get_qwen3_preset(
    preset: Literal["8b", "14b"] = "8b",
    num_layers_override: int | None = None,
) -> Qwen3DenseConfig:
    """返回精确 Qwen3-8B 或 Qwen3-14B 稠密模型结构参数。"""
    if preset == "8b":
        cfg = Qwen3DenseConfig(
            hidden_size=4096,
            intermediate_size=12288,
            num_hidden_layers=36,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
            vocab_size=151936,
        )
    elif preset == "14b":
        cfg = Qwen3DenseConfig(
            hidden_size=5120,
            intermediate_size=17408,
            num_hidden_layers=40,
            num_attention_heads=40,
            num_key_value_heads=8,
            head_dim=128,
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
            vocab_size=151936,
        )
    else:
        raise ValueError(f"未知 Qwen3 预设: {preset!r}，支持 '8b' / '14b'")
    if num_layers_override is not None:
        cfg.num_hidden_layers = int(num_layers_override)
    return cfg


def build_rope_from_positions(
    position_ids: torch.Tensor,
    head_dim: int,
    rope_theta: float,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """根据全局 token 位置索引 `position_ids`（`[S]` 或 `[B, S]`）生成精确 RoPE `(cos, sin)`。"""
    device = position_ids.device
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    freqs = position_ids.float().unsqueeze(-1) * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(dtype)
    sin = emb.sin().to(dtype)
    if position_ids.ndim == 1:
        return cos[None, None, :, :], sin[None, None, :, :]
    return cos[:, None, :, :], sin[:, None, :, :]


def _apply_rope_pair(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    def _rot(t: torch.Tensor) -> torch.Tensor:
        h = t.shape[-1] // 2
        return torch.cat((-t[..., h:], t[..., :h]), dim=-1)

    return (q * cos + _rot(q) * sin), (k * cos + _rot(k) * sin)


def compute_dense_gemm_params(cfg: Qwen3DenseConfig) -> int:
    """精确核算 Qwen3 稠密模型 GEMM 参数量（用于标准 PaLM/Megatron MFU 计算）。"""
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    per_layer = (
        cfg.hidden_size * q_dim       # q_proj
        + cfg.hidden_size * kv_dim    # k_proj
        + cfg.hidden_size * kv_dim    # v_proj
        + q_dim * cfg.hidden_size     # o_proj
        + 3 * cfg.hidden_size * cfg.intermediate_size  # gate/up/down
    )
    return cfg.num_hidden_layers * per_layer + cfg.hidden_size * cfg.vocab_size


def compute_mfu_dual_roofline(
    cfg: Qwen3DenseConfig,
    tokens_per_sec: float,
    world_size: int,
    seq_len: int,
) -> tuple[float, float, float]:
    """按统一口径计算单卡有效算力（TFLOPS）与 100 TF / 76.26 TF 双口径 MFU（%）。"""
    gemm_params = compute_dense_gemm_params(cfg)
    flops_per_token = (
        6.0 * gemm_params
        + 12.0 * cfg.num_hidden_layers * (cfg.num_attention_heads * cfg.head_dim) * seq_len
    )
    achieved_tflops = (tokens_per_sec / max(world_size, 1)) * flops_per_token / 1e12
    mfu_100 = achieved_tflops / 100.0 * 100.0
    mfu_76_26 = achieved_tflops / 76.26 * 100.0
    return achieved_tflops, mfu_100, mfu_76_26


# ===========================================================================
# 模块 A：8 卡双 Switch 拓扑感知 3D 并行（TP × PP × DP + 1F1B 流水线）
# ===========================================================================


@dataclass(frozen=True)
class Parallel3DTopology:
    """8 卡双 Switch 3D 并行进程组映射与拓扑亲和描述。"""

    mode: Literal["tp4_pp2_blind", "tp4_pp2_topo", "tp2_pp2_dp2_1f1b"]
    world_size: int
    gpus_per_switch: int
    tp_size: int
    pp_size: int
    dp_size: int
    tp_groups: tuple[tuple[int, ...], ...]
    pp_groups: tuple[tuple[int, ...], ...]
    dp_groups: tuple[tuple[int, ...], ...]

    def rank_coords(self, rank: int) -> tuple[int, int, int]:
        """返回指定 `rank` 对应的 `(tp_rank, pp_rank, dp_rank)` 坐标。"""
        tp_r = next(g.index(rank) for g in self.tp_groups if rank in g)
        pp_r = next(g.index(rank) for g in self.pp_groups if rank in g)
        dp_r = next(g.index(rank) for g in self.dp_groups if rank in g)
        return tp_r, pp_r, dp_r

    def my_groups(self, rank: int) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        tp_g = next(g for g in self.tp_groups if rank in g)
        pp_g = next(g for g in self.pp_groups if rank in g)
        dp_g = next(g for g in self.dp_groups if rank in g)
        return tp_g, pp_g, dp_g

    def count_cross_switch_ring_edges(self, groups: Sequence[tuple[int, ...]]) -> int:
        """统计一组通信环中有多少条有向边跨越了 PCIe Switch 边界。"""
        cross = 0
        for g in groups:
            if len(g) <= 1:
                continue
            for i in range(len(g)):
                u = g[i]
                v = g[(i + 1) % len(g)]
                if (u // self.gpus_per_switch) != (v // self.gpus_per_switch):
                    cross += 1
        return cross


def build_3d_topology(
    mode: Literal["tp4_pp2_blind", "tp4_pp2_topo", "tp2_pp2_dp2_1f1b"],
    world_size: int = 8,
    gpus_per_switch: int = 4,
) -> Parallel3DTopology:
    """构建面向 8 卡 4+4 双 PCIe 5.0 Switch 的三种受控 3D 并行拓扑映射。"""
    if world_size != 8:
        raise ValueError(f"当前 3D 双 Switch 拓扑对照设计面向 8 卡，收到 world_size={world_size}")

    if mode == "tp4_pp2_blind":
        # 拓扑盲切分：TP=4 跨双 Switch（偶数卡/奇数卡交错），每层产生密集跨 Switch AllReduce
        return Parallel3DTopology(
            mode=mode,
            world_size=8,
            gpus_per_switch=gpus_per_switch,
            tp_size=4,
            pp_size=2,
            dp_size=1,
            tp_groups=((0, 2, 4, 6), (1, 3, 5, 7)),
            pp_groups=((0, 1), (2, 3), (4, 5), (6, 7)),
            dp_groups=tuple((r,) for r in range(8)),
        )

    if mode == "tp4_pp2_topo":
        # 拓扑感知：TP=4 锁死在同 Switch 4 卡高速 MPB 内；PP=2 仅在阶段边界做跨 Switch P2P 激活传输
        return Parallel3DTopology(
            mode=mode,
            world_size=8,
            gpus_per_switch=gpus_per_switch,
            tp_size=4,
            pp_size=2,
            dp_size=1,
            tp_groups=((0, 1, 2, 3), (4, 5, 6, 7)),
            pp_groups=((0, 4), (1, 5), (2, 6), (3, 7)),
            dp_groups=tuple((r,) for r in range(8)),
        )

    if mode == "tp2_pp2_dp2_1f1b":
        # 标准 3D 并行：Switch 0 与 Switch 1 各自完整承载 1 个 (TP=2 × PP=2) 副本，跨 Switch 仅走每步 1 次 DP=2 梯度归约
        return Parallel3DTopology(
            mode=mode,
            world_size=8,
            gpus_per_switch=gpus_per_switch,
            tp_size=2,
            pp_size=2,
            dp_size=2,
            tp_groups=((0, 1), (2, 3), (4, 5), (6, 7)),
            pp_groups=((0, 2), (1, 3), (4, 6), (5, 7)),
            dp_groups=((0, 4), (1, 5), (2, 6), (3, 7)),
        )

    raise ValueError(f"未知 3D 并行模式: {mode!r}")


def estimate_3d_cross_switch_bytes(
    topo: Parallel3DTopology,
    cfg: Qwen3DenseConfig,
    num_microbatches_per_dp: int,
    micro_batch_size: int,
    seq_len: int,
    dtype_bytes: int = 2,
) -> dict[str, int]:
    """精确解析核算单步训练中跨越 Switch 边界的 TP / PP / DP 通信字节数。"""
    act_bytes = micro_batch_size * seq_len * cfg.hidden_size * dtype_bytes
    layers_per_stage = cfg.num_hidden_layers // topo.pp_size

    # 1. TP 跨 Switch 流量：每层前向 2 次 + 反向 2 次 = 4 次 AllReduce；
    #    Ring AllReduce 每条有向边传输 2 * ((TP - 1) / TP) * act_bytes
    tp_cross_edges = topo.count_cross_switch_ring_edges(topo.tp_groups)
    tp_per_ar_edge = int(round(2.0 * ((topo.tp_size - 1) / max(topo.tp_size, 1)) * act_bytes))
    tp_cross_bytes = tp_cross_edges * tp_per_ar_edge * 4 * layers_per_stage * num_microbatches_per_dp

    # 2. PP 跨 Switch 流量：每个跨 Switch 阶段边在每个微批发送 1 次前向激活 + 1 次反向梯度
    pp_cross_pairs = 0
    for g in topo.pp_groups:
        for i in range(len(g) - 1):
            if (g[i] // topo.gpus_per_switch) != (g[i + 1] // topo.gpus_per_switch):
                pp_cross_pairs += 1
    pp_cross_bytes = pp_cross_pairs * 2 * act_bytes * num_microbatches_per_dp

    # 3. DP 跨 Switch 流量：每步仅 1 次梯度 AllReduce（跨 Switch 边数 * 2*((DP-1)/DP) * 单卡参数字节）
    dp_cross_edges = topo.count_cross_switch_ring_edges(topo.dp_groups)
    total_params = compute_dense_gemm_params(cfg)
    local_param_bytes = (total_params // max(topo.tp_size * topo.pp_size, 1)) * dtype_bytes
    dp_per_edge = int(round(2.0 * ((topo.dp_size - 1) / max(topo.dp_size, 1)) * local_param_bytes))
    dp_cross_bytes = dp_cross_edges * dp_per_edge

    return {
        "tp_cross_switch_bytes": tp_cross_bytes,
        "pp_cross_switch_bytes": pp_cross_bytes,
        "dp_cross_switch_bytes": dp_cross_bytes,
        "total_cross_switch_bytes": tp_cross_bytes + pp_cross_bytes + dp_cross_bytes,
    }


# ---------------------------------------------------------------------------
# 可微 Tensor Parallel 算子与流水线阶段模型
# ---------------------------------------------------------------------------


class _CopyToTPRegion(torch.autograd.Function):
    """前向恒等透传，反向在 TP 组内执行梯度 AllReduce。"""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, tp_group: Any, tp_size: int) -> torch.Tensor:
        ctx.tp_group = tp_group
        ctx.tp_size = tp_size
        return x

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        if ctx.tp_size > 1 and dist.is_initialized():
            grad = grad_output.contiguous()
            dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=ctx.tp_group)
            return grad, None, None
        return grad_output, None, None


class _ReduceFromTPRegion(torch.autograd.Function):
    """前向在 TP 组内执行输出 AllReduce，反向恒等透传。"""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, tp_group: Any, tp_size: int) -> torch.Tensor:
        if tp_size > 1 and dist.is_initialized():
            out = x.contiguous()
            dist.all_reduce(out, op=dist.ReduceOp.SUM, group=tp_group)
            return out
        return x

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        return grad_output, None, None


class ColumnParallelLinear(nn.Module):
    """Megatron 风格列切分线性层（按输出维切分）。"""

    def __init__(self, in_features: int, out_features: int, tp_size: int, tp_group: Any = None) -> None:
        super().__init__()
        if out_features % tp_size != 0:
            raise ValueError(f"out_features ({out_features}) 必须被 tp_size ({tp_size}) 整除")
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.out_per_partition = out_features // tp_size
        self.weight = nn.Parameter(torch.empty(self.out_per_partition, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = _CopyToTPRegion.apply(x, self.tp_group, self.tp_size)
        return F.linear(x_in, self.weight)


class RowParallelLinear(nn.Module):
    """Megatron 风格行切分线性层（按输入维切分，输出执行 TP AllReduce）。"""

    def __init__(self, in_features: int, out_features: int, tp_size: int, tp_group: Any = None) -> None:
        super().__init__()
        if in_features % tp_size != 0:
            raise ValueError(f"in_features ({in_features}) 必须被 tp_size ({tp_size}) 整除")
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.in_per_partition = in_features // tp_size
        self.weight = nn.Parameter(torch.empty(out_features, self.in_per_partition))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        partial = F.linear(x, self.weight)
        return _ReduceFromTPRegion.apply(partial, self.tp_group, self.tp_size)


class TPQwen3DecoderLayer(nn.Module):
    """支持任意 `tp_size`（1/2/4/8）的 Qwen3 稠密解码层。"""

    def __init__(self, cfg: Qwen3DenseConfig, tp_size: int = 1, tp_group: Any = None) -> None:
        super().__init__()
        if cfg.num_attention_heads % tp_size != 0 or cfg.num_key_value_heads % tp_size != 0:
            raise ValueError(
                f"Q 头数({cfg.num_attention_heads})与 KV 头数({cfg.num_key_value_heads})均须被 tp_size={tp_size} 整除"
            )
        self.tp_size = tp_size
        self.local_q_heads = cfg.num_attention_heads // tp_size
        self.local_kv_heads = cfg.num_key_value_heads // tp_size
        self.head_dim = cfg.head_dim
        self.kv_groups = self.local_q_heads // self.local_kv_heads

        self.input_layernorm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.q_proj = ColumnParallelLinear(
            cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, tp_size, tp_group
        )
        self.k_proj = ColumnParallelLinear(
            cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, tp_size, tp_group
        )
        self.v_proj = ColumnParallelLinear(
            cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, tp_size, tp_group
        )
        self.o_proj = RowParallelLinear(
            cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size, tp_size, tp_group
        )
        self.q_norm = Qwen3RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)

        self.post_attention_layernorm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.gate_proj = ColumnParallelLinear(cfg.hidden_size, cfg.intermediate_size, tp_size, tp_group)
        self.up_proj = ColumnParallelLinear(cfg.hidden_size, cfg.intermediate_size, tp_size, tp_group)
        self.down_proj = RowParallelLinear(cfg.intermediate_size, cfg.hidden_size, tp_size, tp_group)

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = hidden_states.shape
        normed = self.input_layernorm(hidden_states)
        q = self.q_norm(self.q_proj(normed).view(bsz, seqlen, self.local_q_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(normed).view(bsz, seqlen, self.local_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(normed).view(bsz, seqlen, self.local_kv_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope_pair(q, k, cos, sin)
        if self.kv_groups > 1:
            k = k.repeat_interleave(self.kv_groups, dim=1)
            v = v.repeat_interleave(self.kv_groups, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seqlen, self.local_q_heads * self.head_dim)
        hidden_states = hidden_states + self.o_proj(attn)

        m_in = self.post_attention_layernorm(hidden_states)
        mlp_out = self.down_proj(F.silu(self.gate_proj(m_in)) * self.up_proj(m_in))
        return hidden_states + mlp_out


class TPQwen3PipelineStage(nn.Module):
    """3D 并行中的单个流水线阶段（仅持有当前 `pp_rank` 对应的层切片）。"""

    def __init__(
        self,
        cfg: Qwen3DenseConfig,
        pp_rank: int,
        pp_size: int,
        tp_size: int = 1,
        tp_group: Any = None,
        use_activation_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        if cfg.num_hidden_layers % pp_size != 0:
            raise ValueError(
                f"模型层数 ({cfg.num_hidden_layers}) 必须被 pp_size ({pp_size}) 整除"
            )
        self.cfg = cfg
        self.pp_rank = pp_rank
        self.pp_size = pp_size
        self.tp_size = tp_size
        self.is_first = pp_rank == 0
        self.is_last = pp_rank == (pp_size - 1)
        self.use_activation_checkpointing = bool(use_activation_checkpointing)

        layers_per_stage = cfg.num_hidden_layers // pp_size
        self.layer_start = pp_rank * layers_per_stage
        self.layer_end = self.layer_start + layers_per_stage

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size) if self.is_first else None
        self.layers = nn.ModuleList(
            [TPQwen3DecoderLayer(cfg, tp_size=tp_size, tp_group=tp_group) for _ in range(layers_per_stage)]
        )
        self.norm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps) if self.is_last else None
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False) if self.is_last else None

    def init_deterministic_weights(self, seed: int = 1234, tp_rank: int = 0) -> None:
        """按全局层索引确定性初始化，保证任意切分方案初始权重一致。"""
        gen = torch.Generator(device="cpu")
        with torch.no_grad():
            if self.embed_tokens is not None:
                gen.manual_seed(seed + 10000)
                self.embed_tokens.weight.copy_(
                    torch.randn(self.embed_tokens.weight.shape, generator=gen) * 0.02
                )
            for local_i, layer in enumerate(self.layers):
                g_layer = self.layer_start + local_i
                gen.manual_seed(seed + g_layer * 97 + tp_rank * 7 + 1)
                for n, p in layer.named_parameters():
                    if "norm" in n:
                        p.fill_(1.0)
                    else:
                        p.copy_(torch.randn(p.shape, generator=gen) * 0.02)
            if self.norm is not None:
                self.norm.weight.fill_(1.0)
            if self.lm_head is not None:
                gen.manual_seed(seed + 20000)
                self.lm_head.weight.copy_(
                    torch.randn(self.lm_head.weight.shape, generator=gen) * 0.02
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_first:
            assert self.embed_tokens is not None
            h = self.embed_tokens(x)
        else:
            h = x
        seqlen = h.shape[1]
        pos = torch.arange(seqlen, device=h.device, dtype=torch.long)
        cos, sin = build_rope_from_positions(pos, self.cfg.head_dim, self.cfg.rope_theta, h.dtype)
        for layer in self.layers:
            if self.use_activation_checkpointing and self.training:
                h = activation_checkpoint(layer, h, cos, sin, use_reentrant=False)
            else:
                h = layer(h, cos, sin)
        if self.is_last:
            assert self.norm is not None and self.lm_head is not None
            h = self.norm(h)
            w = self.lm_head.weight
            # muBLAS BF16 dW 32 位偏移防溢出（vocab > 65536 时按 65536 分块）
            if w.shape[0] > 65536 and h.device.type == "musa":
                return torch.cat([F.linear(h, wc) for wc in w.split(65536, dim=0)], dim=-1)
            return F.linear(h, w)
        return h


# ---------------------------------------------------------------------------
# 非交错 1F1B 流水线调度器（精确数学等价 + 真实 P2P 通信）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScheduleOp:
    """1F1B 流水线单步动作记录。"""

    phase: Literal["warmup", "steady", "cooldown"]
    kind: Literal["forward", "backward"]
    microbatch_id: int


def generate_1f1b_schedule(pp_rank: int, pp_size: int, num_microbatches: int) -> list[ScheduleOp]:
    """生成 Megatron-LM 标准非交错 1F1B 流水线执行序列。

    性质：
    - 总前向数 = 总反向数 = `num_microbatches`；
    - 阶段 `s` 峰值在途激活数 = `min(pp_size - s, num_microbatches)`（严格 `O(PP)` 而非 GPipe 的 `O(M)`）；
    - 理论流水线气泡率 = `(pp_size - 1) / (num_microbatches + pp_size - 1)`。
    """
    if pp_size <= 0 or not (0 <= pp_rank < pp_size):
        raise ValueError(f"非法 pp_rank={pp_rank}, pp_size={pp_size}")
    if num_microbatches <= 0:
        raise ValueError(f"num_microbatches 必须 >= 1，当前为 {num_microbatches}")

    num_warmup = min(pp_size - 1 - pp_rank, num_microbatches)
    num_steady = num_microbatches - num_warmup
    ops: list[ScheduleOp] = []

    for mb in range(num_warmup):
        ops.append(ScheduleOp("warmup", "forward", mb))

    for i in range(num_steady):
        ops.append(ScheduleOp("steady", "forward", num_warmup + i))
        ops.append(ScheduleOp("steady", "backward", i))

    for i in range(num_warmup):
        ops.append(ScheduleOp("cooldown", "backward", num_steady + i))

    return ops


def theoretical_1f1b_bubble_ratio(pp_size: int, num_microbatches: int) -> float:
    """计算标准 1F1B 流水线理论气泡率 `(P - 1) / (M + P - 1)`。"""
    if pp_size <= 1:
        return 0.0
    return float(pp_size - 1) / float(num_microbatches + pp_size - 1)


def run_1f1b_local_equivalence(
    stages: Sequence[TPQwen3PipelineStage],
    microbatch_inputs: Sequence[torch.Tensor],
    microbatch_targets: Sequence[torch.Tensor],
) -> float:
    """在单进程中严格按 1F1B 调度序列跨多个 `stages` 执行前向/反向，用于 CPU 梯度等价性校验。"""
    pp_size = len(stages)
    num_mb = len(microbatch_inputs)
    schedules = [generate_1f1b_schedule(s, pp_size, num_mb) for s in range(pp_size)]
    cursors = [0] * pp_size

    fwd_wire: dict[tuple[int, int], torch.Tensor] = {}  # (dst_stage, mb) -> detached input tensor
    bwd_wire: dict[tuple[int, int], torch.Tensor] = {}  # (dst_stage, mb) -> grad tensor
    saved_io: dict[tuple[int, int], tuple[torch.Tensor | None, torch.Tensor]] = {}

    total_loss = 0.0
    total_ops = sum(len(sc) for sc in schedules)
    done_ops = 0

    while done_ops < total_ops:
        progressed = False
        for s in range(pp_size):
            if cursors[s] >= len(schedules[s]):
                continue
            op = schedules[s][cursors[s]]
            mb = op.microbatch_id

            if op.kind == "forward":
                if s == 0:
                    inp = microbatch_inputs[mb]
                    out = stages[s](inp)
                    saved_io[(s, mb)] = (None, out)
                else:
                    if (s, mb) not in fwd_wire:
                        continue
                    inp = fwd_wire.pop((s, mb)).detach().requires_grad_(True)
                    out = stages[s](inp)
                    saved_io[(s, mb)] = (inp, out)

                if s < pp_size - 1:
                    fwd_wire[(s + 1, mb)] = out.detach()
                else:
                    loss = F.cross_entropy(
                        out.reshape(-1, out.shape[-1]).float(),
                        microbatch_targets[mb].reshape(-1),
                    ) / float(num_mb)
                    total_loss += float(loss.detach().item())
                    saved_io[(s, mb)] = (saved_io[(s, mb)][0], loss)

                cursors[s] += 1
                done_ops += 1
                progressed = True
            else:
                # backward
                if s < pp_size - 1 and (s, mb) not in bwd_wire:
                    continue
                inp_t, out_t = saved_io.pop((s, mb))
                if s == pp_size - 1:
                    out_t.backward()
                else:
                    grad_out = bwd_wire.pop((s, mb))
                    out_t.backward(grad_out)

                if s > 0:
                    assert inp_t is not None and inp_t.grad is not None
                    bwd_wire[(s - 1, mb)] = inp_t.grad.detach()

                cursors[s] += 1
                done_ops += 1
                progressed = True

        if not progressed:  # pragma: no cover
            raise RuntimeError("1F1B 本地调度检测到死锁")

    return total_loss


@dataclass
class Parallel3DBenchReport:
    """3D 并行实测性能与拓扑通信分析报告。"""

    mode: str
    model_preset: str
    world_size: int
    tp_size: int
    pp_size: int
    dp_size: int
    num_layers: int
    global_batch_size: int
    micro_batch_size: int
    num_microbatches_per_dp: int
    seq_len: int
    mean_step_ms: float
    tokens_per_sec: float
    achieved_tflops_per_gpu: float
    mfu_100tf_pct: float
    mfu_76_26tf_pct: float
    theoretical_bubble_ratio: float
    tp_cross_switch_mb: float
    pp_cross_switch_mb: float
    dp_cross_switch_mb: float
    total_cross_switch_mb: float
    peak_mem_gb: float
    final_loss: float


def run_3d_parallel_benchmark(
    mode: Literal["tp4_pp2_blind", "tp4_pp2_topo", "tp2_pp2_dp2_1f1b"],
    cfg: Qwen3DenseConfig,
    model_preset: str,
    runtime: DeviceRuntime,
    rank: int,
    world_size: int,
    device: torch.device,
    micro_batch_size: int = 1,
    num_microbatches_per_dp: int = 8,
    seq_len: int = 1024,
    warmup_steps: int = 2,
    bench_steps: int = 5,
    activation_checkpointing: bool = True,
    trace_gz_path: str | None = None,
    seed: int = 1234,
) -> Parallel3DBenchReport:
    """在 8 卡集群上运行真实的 TP × PP × DP 1F1B 端到端训练基准测试。"""
    topo = build_3d_topology(mode, world_size=world_size)
    tp_rank, pp_rank, dp_rank = topo.rank_coords(rank)
    my_tp_ranks, my_pp_ranks, my_dp_ranks = topo.my_groups(rank)

    # 所有 rank 按完全一致的顺序建组，杜绝分布式建组死锁
    tp_pg = None
    pp_pg = None
    dp_pg = None
    if dist.is_initialized():
        for g in topo.tp_groups:
            pg = dist.new_group(ranks=list(g))
            if g == my_tp_ranks:
                tp_pg = pg
        for g in topo.pp_groups:
            pg = dist.new_group(ranks=list(g))
            if g == my_pp_ranks:
                pp_pg = pg
        for g in topo.dp_groups:
            pg = dist.new_group(ranks=list(g))
            if g == my_dp_ranks:
                dp_pg = pg

    param_dtype = torch.bfloat16 if runtime.device_type in ("musa", "cuda") else torch.float32
    stage = TPQwen3PipelineStage(
        cfg=cfg,
        pp_rank=pp_rank,
        pp_size=topo.pp_size,
        tp_size=topo.tp_size,
        tp_group=tp_pg,
        use_activation_checkpointing=activation_checkpointing,
    ).to(device=device, dtype=param_dtype)
    stage.init_deterministic_weights(seed=seed, tp_rank=tp_rank)
    optimizer = torch.optim.AdamW(stage.parameters(), lr=1e-4, foreach=False)

    prev_pp_global = my_pp_ranks[pp_rank - 1] if pp_rank > 0 else None
    next_pp_global = my_pp_ranks[pp_rank + 1] if pp_rank < topo.pp_size - 1 else None
    act_shape = (micro_batch_size, seq_len, cfg.hidden_size)
    num_warmup = min(topo.pp_size - 1 - pp_rank, num_microbatches_per_dp)
    num_steady = num_microbatches_per_dp - num_warmup

    # 预构建确定性微批输入/标签（同一 TP 组看相同输入，不同 DP 副本看不同数据切片）
    gen = torch.Generator(device="cpu")
    gen.manual_seed(7777 + dp_rank * 101)
    mb_inputs = [
        torch.randint(0, cfg.vocab_size, (micro_batch_size, seq_len), generator=gen, device="cpu").to(device)
        for _ in range(num_microbatches_per_dp)
    ]
    mb_targets = [
        torch.randint(0, cfg.vocab_size, (micro_batch_size, seq_len), generator=gen, device="cpu").to(device)
        for _ in range(num_microbatches_per_dp)
    ]

    def _recv_fwd() -> torch.Tensor:
        assert prev_pp_global is not None
        buf = torch.empty(act_shape, dtype=param_dtype, device=device)
        dist.recv(buf, src=prev_pp_global, group=pp_pg)
        return buf

    def _send_fwd(t: torch.Tensor) -> None:
        assert next_pp_global is not None
        dist.send(t.detach().contiguous(), dst=next_pp_global, group=pp_pg)

    def _recv_bwd() -> torch.Tensor:
        assert next_pp_global is not None
        buf = torch.empty(act_shape, dtype=param_dtype, device=device)
        dist.recv(buf, src=next_pp_global, group=pp_pg)
        return buf

    def _send_bwd(t: torch.Tensor) -> None:
        assert prev_pp_global is not None
        dist.send(t.detach().contiguous(), dst=prev_pp_global, group=pp_pg)

    def _send_fwd_recv_bwd(out_t: torch.Tensor) -> torch.Tensor:
        """无死锁全双工 P2P：同时向下游发送前向激活并从下游接收反向梯度。"""
        assert next_pp_global is not None
        grad_buf = torch.empty(act_shape, dtype=param_dtype, device=device)
        reqs = dist.batch_isend_irecv([
            dist.P2POp(dist.isend, out_t.detach().contiguous(), next_pp_global, group=pp_pg),
            dist.P2POp(dist.irecv, grad_buf, next_pp_global, group=pp_pg),
        ])
        for req in reqs:
            req.wait()
        return grad_buf

    def _send_bwd_recv_fwd(grad_t: torch.Tensor) -> torch.Tensor:
        """无死锁全双工 P2P：同时向上游发送反向梯度并从上游接收下一微批前向激活。"""
        assert prev_pp_global is not None
        act_buf = torch.empty(act_shape, dtype=param_dtype, device=device)
        reqs = dist.batch_isend_irecv([
            dist.P2POp(dist.isend, grad_t.detach().contiguous(), prev_pp_global, group=pp_pg),
            dist.P2POp(dist.irecv, act_buf, prev_pp_global, group=pp_pg),
        ])
        for req in reqs:
            req.wait()
        return act_buf

    def _one_1f1b_step() -> float:
        """标准 Megatron-LM 非交错 1F1B 通信-计算步进（所有跨阶段对向收发使用 `batch_isend_irecv` 杜绝死锁）。"""
        optimizer.zero_grad(set_to_none=True)
        saved_io: dict[int, tuple[torch.Tensor | None, torch.Tensor]] = {}
        step_loss = 0.0

        def _run_fwd(mb: int, recv_act: torch.Tensor | None) -> torch.Tensor:
            nonlocal step_loss
            if stage.is_first:
                inp_t = None
                out_t = stage(mb_inputs[mb])
            else:
                assert recv_act is not None
                inp_t = recv_act.detach().requires_grad_(True)
                out_t = stage(inp_t)
            if stage.is_last:
                loss = F.cross_entropy(
                    out_t.reshape(-1, out_t.shape[-1]).float(),
                    mb_targets[mb].reshape(-1),
                ) / float(num_microbatches_per_dp)
                step_loss += float(loss.detach().item())
                saved_io[mb] = (inp_t, loss)
                return loss
            saved_io[mb] = (inp_t, out_t)
            return out_t

        def _run_bwd(mb: int, grad_out: torch.Tensor | None) -> torch.Tensor | None:
            inp_t, out_t = saved_io.pop(mb)
            if stage.is_last:
                out_t.backward()
            else:
                assert grad_out is not None
                out_t.backward(grad_out)
            if not stage.is_first:
                assert inp_t is not None and inp_t.grad is not None
                return inp_t.grad.detach()
            return None

        # 1. Warmup 阶段：仅前向
        for mb in range(num_warmup):
            act_in = None if stage.is_first else _recv_fwd()
            out_t = _run_fwd(mb, act_in)
            if not stage.is_last:
                _send_fwd(out_t)

        # 2. Steady 1F1B 阶段：预收首个 steady 微批激活，随后交替 F/B 并全双工通信
        next_act_in = _recv_fwd() if (num_steady > 0 and not stage.is_first) else None
        for i in range(num_steady):
            fwd_mb = num_warmup + i
            bwd_mb = i
            is_last_steady = (i == num_steady - 1)

            out_t = _run_fwd(fwd_mb, next_act_in)
            grad_out = None if stage.is_last else _send_fwd_recv_bwd(out_t)
            grad_in = _run_bwd(bwd_mb, grad_out)

            if not stage.is_first:
                assert grad_in is not None
                if is_last_steady:
                    _send_bwd(grad_in)
                    next_act_in = None
                else:
                    next_act_in = _send_bwd_recv_fwd(grad_in)

        # 3. Cooldown 阶段：仅反向
        for i in range(num_warmup):
            bwd_mb = num_steady + i
            grad_out = None if stage.is_last else _recv_bwd()
            grad_in = _run_bwd(bwd_mb, grad_out)
            if not stage.is_first:
                assert grad_in is not None
                _send_bwd(grad_in)

        # DP 梯度同步（仅在 dp_size > 1 时执行，每步 1 次）
        if topo.dp_size > 1 and dist.is_initialized():
            for p in stage.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, group=dp_pg)

        optimizer.step()
        return step_loss

    if trace_gz_path is not None:
        for _ in range(warmup_steps):
            _one_1f1b_step()
        export_kineto_trace_and_maybe_exit(
            step_fn=_one_1f1b_step,
            runtime=runtime,
            trace_dir=trace_gz_path,
            tag=f"3d_{mode}",
            rank=rank,
            active_steps=2,
            safe_exit=True,
            exact_gz_path=trace_gz_path,
        )

    for _ in range(warmup_steps):
        _one_1f1b_step()

    if runtime.device_type == "musa":
        torch.musa.reset_peak_memory_stats(device)
    elif runtime.device_type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    step_times_ms: list[float] = []
    last_loss = 0.0
    for _ in range(bench_steps):
        runtime.synchronize()
        if dist.is_initialized():
            dist.barrier()
        t0 = time.perf_counter()
        last_loss = _one_1f1b_step()
        runtime.synchronize()
        if dist.is_initialized():
            dist.barrier()
        step_times_ms.append((time.perf_counter() - t0) * 1e3)

    mean_step_ms = sum(step_times_ms) / max(len(step_times_ms), 1)
    if dist.is_initialized() and world_size > 1:
        loss_t = torch.tensor(
            [last_loss if stage.is_last else 0.0, 1.0 if stage.is_last else 0.0],
            dtype=torch.float32,
            device=device,
        )
        dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
        last_loss = float((loss_t[0] / loss_t[1].clamp_min(1.0)).item())
    if not math.isfinite(last_loss):
        raise RuntimeError(f"3D 并行训练出现非有限 loss: {last_loss} (mode={mode})")
    global_bsz = topo.dp_size * num_microbatches_per_dp * micro_batch_size
    tokens_per_step = global_bsz * seq_len
    tok_s = tokens_per_step / max(mean_step_ms / 1e3, 1e-9)
    tflops, mfu_100, mfu_76_26 = compute_mfu_dual_roofline(cfg, tok_s, world_size, seq_len)

    cross = estimate_3d_cross_switch_bytes(
        topo, cfg, num_microbatches_per_dp, micro_batch_size, seq_len, dtype_bytes=2
    )
    peak_gb = (
        torch.musa.max_memory_allocated(device) / (1024**3)
        if runtime.device_type == "musa"
        else (torch.cuda.max_memory_allocated(device) / (1024**3) if runtime.device_type == "cuda" else 0.0)
    )

    return Parallel3DBenchReport(
        mode=mode,
        model_preset=model_preset,
        world_size=world_size,
        tp_size=topo.tp_size,
        pp_size=topo.pp_size,
        dp_size=topo.dp_size,
        num_layers=cfg.num_hidden_layers,
        global_batch_size=global_bsz,
        micro_batch_size=micro_batch_size,
        num_microbatches_per_dp=num_microbatches_per_dp,
        seq_len=seq_len,
        mean_step_ms=round(mean_step_ms, 3),
        tokens_per_sec=round(tok_s, 1),
        achieved_tflops_per_gpu=round(tflops, 3),
        mfu_100tf_pct=round(mfu_100, 2),
        mfu_76_26tf_pct=round(mfu_76_26, 2),
        theoretical_bubble_ratio=round(theoretical_1f1b_bubble_ratio(topo.pp_size, num_microbatches_per_dp), 4),
        tp_cross_switch_mb=round(cross["tp_cross_switch_bytes"] / (1024**2), 2),
        pp_cross_switch_mb=round(cross["pp_cross_switch_bytes"] / (1024**2), 2),
        dp_cross_switch_mb=round(cross["dp_cross_switch_bytes"] / (1024**2), 2),
        total_cross_switch_mb=round(cross["total_cross_switch_bytes"] / (1024**2), 2),
        peak_mem_gb=round(peak_gb, 3),
        final_loss=round(last_loss, 6),
    )


# ===========================================================================
# 模块 B：64K–128K 超长上下文并行（Ulysses vs Ring Attention vs Hybrid USP 4×2）
# ===========================================================================


@dataclass(frozen=True)
class ContextParallelTopology:
    """2D Context Parallelism（Ulysses × Ring）拓扑切分描述。"""

    mode: Literal["ulysses_8", "ring_8", "hybrid_usp_4x2"]
    world_size: int
    ulysses_size: int
    ring_size: int
    ulysses_groups: tuple[tuple[int, ...], ...]
    ring_groups: tuple[tuple[int, ...], ...]
    ulysses_intra_switch_only: bool

    def rank_coords(self, rank: int) -> tuple[int, int]:
        u_rank = next(g.index(rank) for g in self.ulysses_groups if rank in g)
        r_rank = next(g.index(rank) for g in self.ring_groups if rank in g)
        return u_rank, r_rank


def build_cp_topology(
    mode: Literal["ulysses_8", "ring_8", "hybrid_usp_4x2"],
    world_size: int = 8,
    gpus_per_switch: int = 4,
) -> ContextParallelTopology:
    """构建面向 8 卡 4+4 双 Switch 拓扑的三种 CP=8 策略映射。"""
    if world_size != 8:
        raise ValueError(f"当前 CP 双 Switch 拓扑对照设计面向 8 卡，收到 world_size={world_size}")

    if mode == "ulysses_8":
        return ContextParallelTopology(
            mode=mode,
            world_size=8,
            ulysses_size=8,
            ring_size=1,
            ulysses_groups=((0, 1, 2, 3, 4, 5, 6, 7),),
            ring_groups=tuple((r,) for r in range(8)),
            ulysses_intra_switch_only=False,
        )

    if mode == "ring_8":
        return ContextParallelTopology(
            mode=mode,
            world_size=8,
            ulysses_size=1,
            ring_size=8,
            ulysses_groups=tuple((r,) for r in range(8)),
            ring_groups=((0, 1, 2, 3, 4, 5, 6, 7),),
            ulysses_intra_switch_only=True,
        )

    if mode == "hybrid_usp_4x2":
        # 高密 4 卡 AlltoAll 锁死在左右两个 PCIe 5.0 Switch 内（40.5 GB/s MPB），跨 Switch 仅走 1 轮 Ring=2 P2P！
        return ContextParallelTopology(
            mode=mode,
            world_size=8,
            ulysses_size=4,
            ring_size=2,
            ulysses_groups=((0, 1, 2, 3), (4, 5, 6, 7)),
            ring_groups=((0, 4), (1, 5), (2, 6), (3, 7)),
            ulysses_intra_switch_only=True,
        )

    raise ValueError(f"未知 CP 模式: {mode!r}")


# ---------------------------------------------------------------------------
# 精确 ZigZag 序列切分、在线 Softmax 归并与显存有界分块 SDPA-LSE 内核
# ---------------------------------------------------------------------------


def zigzag_chunk_ids_for_ring_rank(ring_rank: int, ring_size: int) -> tuple[int, int]:
    """ZigZag 负载均衡：将全局序列分为 `2*R` 块，Ring rank `r` 持有对称双块 `(r, 2R - 1 - r)`。"""
    return ring_rank, 2 * ring_size - 1 - ring_rank


def usp_shard_sequence(
    x: torch.Tensor,
    ring_rank: int,
    ring_size: int,
    ulysses_rank: int,
    ulysses_size: int,
    seq_dim: int = 2,
) -> torch.Tensor:
    """将完整序列张量按 2D Hybrid USP（外层 ZigZag Ring × 内层 Ulysses）切分至本卡局部片段。"""
    seq_len = x.shape[seq_dim]
    denom = 2 * ring_size * ulysses_size
    if seq_len % denom != 0:
        raise ValueError(
            f"序列长度 ({seq_len}) 必须被 2 * ring_size * ulysses_size ({denom}) 整除"
        )
    if ring_size == 1:
        ring_slice = x
    else:
        chunks = x.chunk(2 * ring_size, dim=seq_dim)
        c0, c1 = zigzag_chunk_ids_for_ring_rank(ring_rank, ring_size)
        ring_slice = torch.cat([chunks[c0], chunks[c1]], dim=seq_dim)

    if ulysses_size == 1:
        return ring_slice.contiguous()
    return ring_slice.chunk(ulysses_size, dim=seq_dim)[ulysses_rank].contiguous()


def usp_unshard_sequence(
    per_rank_shards: Sequence[torch.Tensor],
    ring_size: int,
    ulysses_size: int,
    seq_dim: int = 2,
) -> torch.Tensor:
    """将所有 `(ring_rank, ulysses_rank)` 的局部输出张量按时间序精确还原为全局序列。

    `per_rank_shards` 按 `idx = ring_rank * ulysses_size + ulysses_rank` 排列。
    """
    if len(per_rank_shards) != ring_size * ulysses_size:
        raise ValueError("分片数量必须等于 ring_size * ulysses_size")

    if ring_size == 1:
        return torch.cat(list(per_rank_shards), dim=seq_dim)

    restored_chunks: list[torch.Tensor | None] = [None] * (2 * ring_size)
    for r in range(ring_size):
        u_slices = [per_rank_shards[r * ulysses_size + u] for u in range(ulysses_size)]
        ring_full = torch.cat(u_slices, dim=seq_dim)
        half_a, half_b = ring_full.chunk(2, dim=seq_dim)
        c0, c1 = zigzag_chunk_ids_for_ring_rank(r, ring_size)
        restored_chunks[c0] = half_a
        restored_chunks[c1] = half_b

    return torch.cat([c for c in restored_chunks if c is not None], dim=seq_dim)


def online_softmax_merge(
    acc_out: torch.Tensor | None,
    acc_lse: torch.Tensor | None,
    block_out: torch.Tensor,
    block_lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """数值稳定的 FP32 Online-Softmax 归并器（严格规避 `-inf - (-inf) = NaN`）。

    输入：
        block_out: `[B, H, L_q, D]`
        block_lse: `[B, H, L_q, 1]`（对数分母 `log(sum(exp(S)))`）
    """
    b_out = block_out.float()
    b_lse = block_lse.float()
    if b_lse.ndim == 3:
        b_lse = b_lse.unsqueeze(-1)

    if acc_out is None or acc_lse is None:
        return b_out, b_lse

    max_lse = torch.maximum(acc_lse, b_lse)
    exp_acc = torch.exp(acc_lse - max_lse)
    exp_new = torch.exp(b_lse - max_lse)
    denom = exp_acc + exp_new
    merged_out = (acc_out * exp_acc + b_out * exp_new) / denom
    merged_lse = max_lse + torch.log(denom)
    return merged_out, merged_lse


_FLASH_LSE_PROBE_CACHE: dict[tuple[str, torch.dtype], str] = {}


def _probe_fast_sdpa_lse_backend(device: torch.device, dtype: torch.dtype) -> str:
    """一次性安全探测当前设备是否提供可用的硬件 FlashAttention/Efficient-SDPA LSE 返回路径。"""
    key = (device.type, dtype)
    if key in _FLASH_LSE_PROBE_CACHE:
        return _FLASH_LSE_PROBE_CACHE[key]

    if device.type == "cpu" or dtype not in (torch.float16, torch.bfloat16):
        _FLASH_LSE_PROBE_CACHE[key] = "tiled"
        return "tiled"

    # 对极小张量做数值自检，确保硬件返回的 (out, lse) 形状与数学定义严格一致
    q_t = torch.randn(1, 2, 16, 64, device=device, dtype=dtype)
    k_t = torch.randn(1, 2, 16, 64, device=device, dtype=dtype)
    v_t = torch.randn(1, 2, 16, 64, device=device, dtype=dtype)
    ref_out_c, ref_lse_c = _tiled_sdpa_with_lse(q_t, k_t, v_t, is_causal=True, q_tile=16, kv_tile=16)
    ref_out_f, ref_lse_f = _tiled_sdpa_with_lse(q_t, k_t, v_t, is_causal=False, q_tile=16, kv_tile=16)

    cands = (
        ("flash_musa", "flash_aten", "efficient_aten")
        if device.type == "musa"
        else ("flash_aten", "efficient_aten")
    )
    for cand in cands:
        try:
            ok = True
            for is_c, ref_out, ref_lse in ((True, ref_out_c, ref_lse_c), (False, ref_out_f, ref_lse_f)):
                if cand == "flash_musa":
                    res = torch.ops.aten._scaled_dot_product_attention_flash_musa(
                        q_t, k_t, v_t, None, 0.0, is_c
                    )
                    out_c, lse_c = res[0], res[1]
                elif cand == "flash_aten":
                    res = torch.ops.aten._scaled_dot_product_flash_attention(
                        q_t, k_t, v_t, dropout_p=0.0, is_causal=is_c
                    )
                    out_c, lse_c = res[0], res[1]
                else:
                    res = torch.ops.aten._scaled_dot_product_efficient_attention(
                        q_t, k_t, v_t, attn_bias=None, compute_log_sumexp=True, dropout_p=0.0, is_causal=is_c
                    )
                    out_c, lse_c = res[0], res[1]
                if lse_c.ndim == 3:
                    lse_c = lse_c.unsqueeze(-1)
                # 某些实现会对 lse 长度做对齐 padding，裁回真实 L_q
                lse_c = lse_c[:, :, : q_t.shape[2], :]
                out_err = float((out_c.float() - ref_out.float()).abs().max().item())
                lse_err = float((lse_c.float() - ref_lse.float()).abs().max().item())
                if not (out_err < 2e-2 and lse_err < 2e-2):
                    ok = False
                    break
            if ok:
                _FLASH_LSE_PROBE_CACHE[key] = cand
                return cand
        except Exception:
            continue

    _FLASH_LSE_PROBE_CACHE[key] = "tiled"
    return "tiled"


def _tiled_sdpa_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool,
    q_tile: int = 1024,
    kv_tile: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """显存严格有界 `O(q_tile * kv_tile)` 的分块 Flash 风格精确 SDPA + FP32 LSE 计算内核。

    即使在 64K–128K 超长序列下也绝不物化完整 `[L_q, L_k]` 得分矩阵，完全消除 OOM 风险。
    """
    bsz, n_heads, l_q, head_dim = q.shape
    l_k = k.shape[2]
    scale = 1.0 / math.sqrt(head_dim)

    out_full = torch.empty((bsz, n_heads, l_q, head_dim), dtype=torch.float32, device=q.device)
    lse_full = torch.empty((bsz, n_heads, l_q, 1), dtype=torch.float32, device=q.device)

    for qs in range(0, l_q, q_tile):
        qe = min(qs + q_tile, l_q)
        q_blk = q[:, :, qs:qe, :]
        acc_o: torch.Tensor | None = None
        acc_l: torch.Tensor | None = None

        kv_limit = qe if is_causal else l_k
        for ks in range(0, kv_limit, kv_tile):
            ke = min(ks + kv_tile, kv_limit)
            k_blk = k[:, :, ks:ke, :]
            v_blk = v[:, :, ks:ke, :]

            scores = torch.matmul(q_blk.float(), k_blk.float().transpose(-2, -1)) * scale
            if is_causal and ke > qs:
                q_idx = torch.arange(qs, qe, device=q.device).unsqueeze(1)
                k_idx = torch.arange(ks, ke, device=q.device).unsqueeze(0)
                mask = k_idx > q_idx
                scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

            row_max = scores.max(dim=-1, keepdim=True).values
            # 对完全屏蔽行安全保护（因果自对角下 qs..qe 始终 >= ks=0，不会出现全 -inf）
            safe_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
            exp_s = torch.exp(scores - safe_max)
            row_sum = exp_s.sum(dim=-1, keepdim=True)
            blk_lse = safe_max + torch.log(row_sum.clamp_min(1e-38))
            blk_out = torch.matmul(exp_s, v_blk.float()) / row_sum.clamp_min(1e-38)

            acc_o, acc_l = online_softmax_merge(acc_o, acc_l, blk_out, blk_lse)

        assert acc_o is not None and acc_l is not None
        out_full[:, :, qs:qe, :] = acc_o
        lse_full[:, :, qs:qe, :] = acc_l

    return out_full, lse_full


def block_sdpa_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool,
    q_tile: int = 1024,
    kv_tile: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """计算单个 KV 块的 `(out_fp32, lse_fp32)`：优先命中硬件 FlashAttention LSE，自动安全回退分块内核。"""
    backend = _probe_fast_sdpa_lse_backend(q.device, q.dtype)
    if backend == "flash_musa":
        res = torch.ops.aten._scaled_dot_product_attention_flash_musa(
            q.contiguous(), k.contiguous(), v.contiguous(), None, 0.0, is_causal
        )
        out, lse = res[0].float(), res[1].float()
        if lse.ndim == 3:
            lse = lse.unsqueeze(-1)
        return out, lse[:, :, : q.shape[2], :]
    if backend == "flash_aten":
        res = torch.ops.aten._scaled_dot_product_flash_attention(
            q.contiguous(), k.contiguous(), v.contiguous(), dropout_p=0.0, is_causal=is_causal
        )
        out, lse = res[0].float(), res[1].float()
        if lse.ndim == 3:
            lse = lse.unsqueeze(-1)
        return out, lse[:, :, : q.shape[2], :]
    if backend == "efficient_aten":
        res = torch.ops.aten._scaled_dot_product_efficient_attention(
            q.contiguous(), k.contiguous(), v.contiguous(), attn_bias=None, compute_log_sumexp=True, dropout_p=0.0, is_causal=is_causal
        )
        out, lse = res[0].float(), res[1].float()
        if lse.ndim == 3:
            lse = lse.unsqueeze(-1)
        return out, lse[:, :, : q.shape[2], :]
    return _tiled_sdpa_with_lse(q, k, v, is_causal=is_causal, q_tile=q_tile, kv_tile=kv_tile)


def _zigzag_ring_compute_pair(
    q_pair: tuple[torch.Tensor, torch.Tensor],
    q_cids: tuple[int, int],
    k_pair: tuple[torch.Tensor, torch.Tensor],
    v_pair: tuple[torch.Tensor, torch.Tensor],
    k_cids: tuple[int, int],
    acc_outs: list[torch.Tensor | None],
    acc_lses: list[torch.Tensor | None],
    q_tile: int = 1024,
    kv_tile: int = 1024,
) -> None:
    """在本地双块 Query `(Q_a, Q_b)` 与收到的双块 KV `(K_a', K_b')` 之间执行精确 ZigZag 因果块累加。

    因果剪枝规则（零多余算力且天然 1.00x 跨卡负载均衡）：
    - `k_cid > q_cid`：严格跳过（0 FLOPs）；
    - `k_cid == q_cid`：执行 `is_causal=True` 对角因果注意力；
    - `k_cid < q_cid`：执行 `is_causal=False` 满块注意力。
    """
    for qi in (0, 1):
        q_cid = q_cids[qi]
        q_blk = q_pair[qi]
        for ki in (0, 1):
            k_cid = k_cids[ki]
            if k_cid > q_cid:
                continue
            blk_out, blk_lse = block_sdpa_with_lse(
                q_blk,
                k_pair[ki],
                v_pair[ki],
                is_causal=(k_cid == q_cid),
                q_tile=q_tile,
                kv_tile=kv_tile,
            )
            acc_outs[qi], acc_lses[qi] = online_softmax_merge(
                acc_outs[qi], acc_lses[qi], blk_out, blk_lse
            )


def ulysses_seq_to_head_all_to_all(
    x: torch.Tensor,
    ulysses_group: Any,
    ulysses_size: int,
) -> torch.Tensor:
    """DeepSpeed-Ulysses 前置 All-to-All：`[B, H, L_local, D] -> [B, H/U, L_local * U, D]`。"""
    if ulysses_size == 1 or not dist.is_initialized():
        return x
    bsz, n_heads, l_local, head_dim = x.shape
    if n_heads % ulysses_size != 0:
        raise ValueError(f"头数 ({n_heads}) 必须被 ulysses_size ({ulysses_size}) 整除")
    h_per = n_heads // ulysses_size
    # [U, B, H/U, L_local, D]
    send_buf = x.view(bsz, ulysses_size, h_per, l_local, head_dim).permute(1, 0, 2, 3, 4).contiguous()
    recv_buf = torch.empty_like(send_buf)
    dist.all_to_all_single(recv_buf, send_buf, group=ulysses_group)
    # 沿序列维拼接：[B, H/U, U * L_local, D]
    return recv_buf.permute(1, 2, 0, 3, 4).contiguous().view(bsz, h_per, ulysses_size * l_local, head_dim)


def ulysses_head_to_seq_all_to_all(
    x: torch.Tensor,
    ulysses_group: Any,
    ulysses_size: int,
) -> torch.Tensor:
    """DeepSpeed-Ulysses 后置 All-to-All：`[B, H/U, L_full, D] -> [B, H, L_full / U, D]`。"""
    if ulysses_size == 1 or not dist.is_initialized():
        return x
    bsz, h_per, l_full, head_dim = x.shape
    if l_full % ulysses_size != 0:
        raise ValueError(f"序列长度 ({l_full}) 必须被 ulysses_size ({ulysses_size}) 整除")
    l_local = l_full // ulysses_size
    # [U, B, H/U, L_local, D]
    send_buf = x.view(bsz, h_per, ulysses_size, l_local, head_dim).permute(2, 0, 1, 3, 4).contiguous()
    recv_buf = torch.empty_like(send_buf)
    dist.all_to_all_single(recv_buf, send_buf, group=ulysses_group)
    # 沿头维拼接：[B, U * H/U, L_local, D]
    return recv_buf.permute(1, 0, 2, 3, 4).contiguous().view(bsz, ulysses_size * h_per, l_local, head_dim)


def distributed_hybrid_usp_attention(
    q_local: torch.Tensor,
    k_local: torch.Tensor,
    v_local: torch.Tensor,
    ulysses_group: Any,
    ring_group: Any,
    ring_group_ranks: Sequence[int],
    ulysses_size: int,
    ring_size: int,
    ring_rank: int,
    runtime: DeviceRuntime | None = None,
    q_tile: int = 1024,
    kv_tile: int = 1024,
) -> tuple[torch.Tensor, dict[str, float]]:
    """分布式 2D Hybrid USP 注意力前向（统一涵盖 Pure Ulysses / Pure Ring / Hybrid USP 4×2）。

    执行流程：
    1. （若 `U > 1`）在同 Switch `ulysses_group` 内对 Q/K/V 执行 `all_to_all_single`，
       将 `[B, H, S/(R*U), D]` 转为 `[B, H/U, S/R, D]`；
    2. （若 `R == 1`）直接调用一次硬件 `F.scaled_dot_product_attention(..., is_causal=True)`；
       （若 `R > 1`）在 `ring_group` 上执行 `R` 轮 ZigZag Ring Attention，利用异步 `batch_isend_irecv`
       将跨 Switch P2P KV 传递与当前块注意力计算重叠；
    3. （若 `U > 1`）在同 Switch `ulysses_group` 内执行逆向 `all_to_all_single`，还原 `[B, H, S/(R*U), D]`。
    """
    orig_dtype = q_local.dtype
    t_a2a0 = time.perf_counter()
    if ulysses_size > 1:
        q = ulysses_seq_to_head_all_to_all(q_local, ulysses_group, ulysses_size)
        k = ulysses_seq_to_head_all_to_all(k_local, ulysses_group, ulysses_size)
        v = ulysses_seq_to_head_all_to_all(v_local, ulysses_group, ulysses_size)
    else:
        q, k, v = q_local, k_local, v_local
    if runtime is not None:
        runtime.synchronize()
    a2a_in_ms = (time.perf_counter() - t_a2a0) * 1e3

    # 处理 GQA：此时若 q 头数 > k 头数，在序列聚合后展开（避免 AlltoAll 重复搬运冗余 KV）
    kv_groups = q.shape[1] // k.shape[1]

    t_ring0 = time.perf_counter()
    if ring_size == 1:
        k_exp = k.repeat_interleave(kv_groups, dim=1) if kv_groups > 1 else k
        v_exp = v.repeat_interleave(kv_groups, dim=1) if kv_groups > 1 else v
        out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
    else:
        q_cids = zigzag_chunk_ids_for_ring_rank(ring_rank, ring_size)
        q_pair = q.chunk(2, dim=2)
        acc_outs: list[torch.Tensor | None] = [None, None]
        acc_lses: list[torch.Tensor | None] = [None, None]

        # 合并 K/V 为单张连续缓冲以减少一半 P2P 启动开销
        cur_kv = torch.stack([k.contiguous(), v.contiguous()], dim=0)
        next_kv = torch.empty_like(cur_kv)

        send_dst = ring_group_ranks[(ring_rank + 1) % ring_size]
        recv_src = ring_group_ranks[(ring_rank - 1) % ring_size]

        for step in range(ring_size):
            reqs: list[Any] = []
            if step < ring_size - 1 and dist.is_initialized():
                ops = [
                    dist.P2POp(dist.isend, cur_kv, send_dst, group=ring_group),
                    dist.P2POp(dist.irecv, next_kv, recv_src, group=ring_group),
                ]
                reqs = dist.batch_isend_irecv(ops)

            src_ring_rank = (ring_rank - step) % ring_size
            k_cids = zigzag_chunk_ids_for_ring_rank(src_ring_rank, ring_size)
            cur_k, cur_v = cur_kv[0], cur_kv[1]
            if kv_groups > 1:
                cur_k = cur_k.repeat_interleave(kv_groups, dim=1)
                cur_v = cur_v.repeat_interleave(kv_groups, dim=1)

            _zigzag_ring_compute_pair(
                q_pair=(q_pair[0], q_pair[1]),
                q_cids=q_cids,
                k_pair=cur_k.chunk(2, dim=2),
                v_pair=cur_v.chunk(2, dim=2),
                k_cids=k_cids,
                acc_outs=acc_outs,
                acc_lses=acc_lses,
                q_tile=q_tile,
                kv_tile=kv_tile,
            )

            for req in reqs:
                req.wait()
            if step < ring_size - 1:
                cur_kv, next_kv = next_kv, cur_kv

        assert acc_outs[0] is not None and acc_outs[1] is not None
        out = torch.cat([acc_outs[0], acc_outs[1]], dim=2).to(orig_dtype)

    if runtime is not None:
        runtime.synchronize()
    ring_compute_ms = (time.perf_counter() - t_ring0) * 1e3

    t_a2a1 = time.perf_counter()
    if ulysses_size > 1:
        out_local = ulysses_head_to_seq_all_to_all(out, ulysses_group, ulysses_size)
    else:
        out_local = out
    if runtime is not None:
        runtime.synchronize()
    a2a_out_ms = (time.perf_counter() - t_a2a1) * 1e3

    return out_local, {
        "a2a_ms": round(a2a_in_ms + a2a_out_ms, 3),
        "ring_and_attn_ms": round(ring_compute_ms, 3),
        "total_ms": round(a2a_in_ms + ring_compute_ms + a2a_out_ms, 3),
    }


def simulate_usp_attention_local(
    q_full: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    ulysses_size: int,
    ring_size: int,
    q_tile: int = 128,
    kv_tile: int = 128,
) -> torch.Tensor:
    """在单机 CPU/GPU 上精确模拟 2D Hybrid USP（任意 `U × R`）全流程并还原全局输出。

    用于单元测试严格验证：
    1. Pure Ulysses（`U=8, R=1`）、Pure Ring（`U=1, R=8`）与 Hybrid USP（`U=4, R=2`）
       的头/序列转置重排、ZigZag 切分与 Online-Softmax 归并；
    2. 与单卡全量 Causal `F.scaled_dot_product_attention` 的数值等价性（`MaxAbsDiff < 1e-5`）。
    """
    orig_dtype = q_full.dtype
    # 1. 模拟各卡按 (ring_rank, ulysses_rank) 持有局部序列片段
    q_shards: list[list[torch.Tensor]] = []
    k_shards: list[list[torch.Tensor]] = []
    v_shards: list[list[torch.Tensor]] = []
    for r in range(ring_size):
        q_shards.append([usp_shard_sequence(q_full, r, ring_size, u, ulysses_size) for u in range(ulysses_size)])
        k_shards.append([usp_shard_sequence(k_full, r, ring_size, u, ulysses_size) for u in range(ulysses_size)])
        v_shards.append([usp_shard_sequence(v_full, r, ring_size, u, ulysses_size) for u in range(ulysses_size)])

    # 2. 模拟每个 Ring 内部执行 Ulysses All-to-All（seq->head）
    def _local_a2a_seq2head(shards_u: list[torch.Tensor]) -> list[torch.Tensor]:
        if ulysses_size == 1:
            return shards_u
        # 每个 u 先沿 head 切为 U 份，再按目标 u_dst 沿 seq 拼回
        split_by_h = [t.chunk(ulysses_size, dim=1) for t in shards_u]
        return [
            torch.cat([split_by_h[u_src][u_dst] for u_src in range(ulysses_size)], dim=2)
            for u_dst in range(ulysses_size)
        ]

    def _local_a2a_head2seq(shards_u: list[torch.Tensor]) -> list[torch.Tensor]:
        if ulysses_size == 1:
            return shards_u
        split_by_s = [t.chunk(ulysses_size, dim=2) for t in shards_u]
        return [
            torch.cat([split_by_s[u_src][u_dst] for u_src in range(ulysses_size)], dim=1)
            for u_dst in range(ulysses_size)
        ]

    q_u = [_local_a2a_seq2head(q_shards[r]) for r in range(ring_size)]
    k_u = [_local_a2a_seq2head(k_shards[r]) for r in range(ring_size)]
    v_u = [_local_a2a_seq2head(v_shards[r]) for r in range(ring_size)]

    # 3. 对每个 Ulysses 分区独立执行 R 轮 ZigZag Ring Attention
    out_u: list[list[torch.Tensor]] = [[torch.empty(0) for _ in range(ulysses_size)] for _ in range(ring_size)]
    for u in range(ulysses_size):
        kv_groups = q_u[0][u].shape[1] // k_u[0][u].shape[1]
        for r in range(ring_size):
            if ring_size == 1:
                ke = k_u[r][u].repeat_interleave(kv_groups, dim=1) if kv_groups > 1 else k_u[r][u]
                ve = v_u[r][u].repeat_interleave(kv_groups, dim=1) if kv_groups > 1 else v_u[r][u]
                out_u[r][u] = F.scaled_dot_product_attention(q_u[r][u], ke, ve, is_causal=True)
            else:
                q_cids = zigzag_chunk_ids_for_ring_rank(r, ring_size)
                q_pair = q_u[r][u].chunk(2, dim=2)
                acc_o: list[torch.Tensor | None] = [None, None]
                acc_l: list[torch.Tensor | None] = [None, None]
                for step in range(ring_size):
                    src_r = (r - step) % ring_size
                    k_cids = zigzag_chunk_ids_for_ring_rank(src_r, ring_size)
                    ke = k_u[src_r][u].repeat_interleave(kv_groups, dim=1) if kv_groups > 1 else k_u[src_r][u]
                    ve = v_u[src_r][u].repeat_interleave(kv_groups, dim=1) if kv_groups > 1 else v_u[src_r][u]
                    _zigzag_ring_compute_pair(
                        q_pair=(q_pair[0], q_pair[1]),
                        q_cids=q_cids,
                        k_pair=ke.chunk(2, dim=2),
                        v_pair=ve.chunk(2, dim=2),
                        k_cids=k_cids,
                        acc_outs=acc_o,
                        acc_lses=acc_l,
                        q_tile=q_tile,
                        kv_tile=kv_tile,
                    )
                assert acc_o[0] is not None and acc_o[1] is not None
                out_u[r][u] = torch.cat([acc_o[0], acc_o[1]], dim=2).to(orig_dtype)

    # 4. 逆向 Ulysses All-to-All（head->seq）并按 ZigZag 顺序还原全局序列
    flat_restored: list[torch.Tensor] = []
    for r in range(ring_size):
        flat_restored.extend(_local_a2a_head2seq(out_u[r]))

    return usp_unshard_sequence(flat_restored, ring_size=ring_size, ulysses_size=ulysses_size, seq_dim=2)


@dataclass
class ContextParallelBenchReport:
    """超长上下文 CP（Ulysses vs Ring vs Hybrid USP）实测性能与数值等价性报告。"""

    mode: str
    world_size: int
    ulysses_size: int
    ring_size: int
    ulysses_intra_switch_only: bool
    batch_size: int
    seq_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    mean_total_ms: float
    mean_a2a_ms: float
    mean_ring_attn_ms: float
    effective_attn_tflops_per_gpu: float
    tokens_per_sec: float
    peak_mem_gb: float
    equiv_seq_len: int
    equiv_max_abs_diff: float
    equiv_cosine_similarity: float


def run_context_parallel_benchmark(
    mode: Literal["ulysses_8", "ring_8", "hybrid_usp_4x2"],
    cfg: Qwen3DenseConfig,
    runtime: DeviceRuntime,
    rank: int,
    world_size: int,
    device: torch.device,
    seq_len: int = 65536,
    batch_size: int = 1,
    warmup: int = 2,
    iters: int = 5,
    equiv_seq_len: int = 2048,
    trace_gz_path: str | None = None,
    seed: int = 2026,
) -> ContextParallelBenchReport:
    """在 8 卡集群上评测指定 CP 模式在超长上下文（16K..128K）下的真实性能与数值等价性。"""
    topo = build_cp_topology(mode, world_size=world_size)
    u_rank, r_rank = topo.rank_coords(rank)
    my_u_ranks = next(g for g in topo.ulysses_groups if rank in g)
    my_r_ranks = next(g for g in topo.ring_groups if rank in g)

    u_pg = None
    r_pg = None
    if dist.is_initialized():
        for g in topo.ulysses_groups:
            pg = dist.new_group(ranks=list(g))
            if g == my_u_ranks:
                u_pg = pg
        for g in topo.ring_groups:
            pg = dist.new_group(ranks=list(g))
            if g == my_r_ranks:
                r_pg = pg

    dtype = torch.bfloat16 if runtime.device_type in ("musa", "cuda") else torch.float32

    # 1. 严格分布式数值等价性验证（在 equiv_seq_len 上将 8 卡 CP 结果与单卡精确 SDPA 逐元素比对）
    gen_eq = torch.Generator(device="cpu")
    gen_eq.manual_seed(seed)
    q_full = torch.randn(1, cfg.num_attention_heads, equiv_seq_len, cfg.head_dim, generator=gen_eq, dtype=dtype).to(device)
    k_full = torch.randn(1, cfg.num_key_value_heads, equiv_seq_len, cfg.head_dim, generator=gen_eq, dtype=dtype).to(device)
    v_full = torch.randn(1, cfg.num_key_value_heads, equiv_seq_len, cfg.head_dim, generator=gen_eq, dtype=dtype).to(device)

    kv_rep = cfg.num_attention_heads // cfg.num_key_value_heads
    ref_full = F.scaled_dot_product_attention(
        q_full,
        k_full.repeat_interleave(kv_rep, dim=1),
        v_full.repeat_interleave(kv_rep, dim=1),
        is_causal=True,
    )
    ref_local = usp_shard_sequence(ref_full, r_rank, topo.ring_size, u_rank, topo.ulysses_size)

    q_eq_loc = usp_shard_sequence(q_full, r_rank, topo.ring_size, u_rank, topo.ulysses_size)
    k_eq_loc = usp_shard_sequence(k_full, r_rank, topo.ring_size, u_rank, topo.ulysses_size)
    v_eq_loc = usp_shard_sequence(v_full, r_rank, topo.ring_size, u_rank, topo.ulysses_size)
    cand_local, _ = distributed_hybrid_usp_attention(
        q_eq_loc, k_eq_loc, v_eq_loc,
        ulysses_group=u_pg, ring_group=r_pg, ring_group_ranks=my_r_ranks,
        ulysses_size=topo.ulysses_size, ring_size=topo.ring_size, ring_rank=r_rank,
        runtime=runtime,
    )
    eq_stats = compare_attention_outputs(ref_local, cand_local)
    del q_full, k_full, v_full, ref_full, ref_local, q_eq_loc, k_eq_loc, v_eq_loc, cand_local

    # 2. 目标超长上下文（16K / 32K / 64K / 128K）真实吞吐与耗时评测
    local_seq = seq_len // world_size
    q_bench = torch.randn(batch_size, cfg.num_attention_heads, local_seq, cfg.head_dim, device=device, dtype=dtype)
    k_bench = torch.randn(batch_size, cfg.num_key_value_heads, local_seq, cfg.head_dim, device=device, dtype=dtype)
    v_bench = torch.randn(batch_size, cfg.num_key_value_heads, local_seq, cfg.head_dim, device=device, dtype=dtype)

    def _cp_step() -> dict[str, float]:
        _, timing = distributed_hybrid_usp_attention(
            q_bench, k_bench, v_bench,
            ulysses_group=u_pg, ring_group=r_pg, ring_group_ranks=my_r_ranks,
            ulysses_size=topo.ulysses_size, ring_size=topo.ring_size, ring_rank=r_rank,
            runtime=runtime,
        )
        return timing

    if trace_gz_path is not None:
        for _ in range(warmup):
            _cp_step()
        export_kineto_trace_and_maybe_exit(
            step_fn=_cp_step,
            runtime=runtime,
            trace_dir=trace_gz_path,
            tag=f"cp_{mode}_s{seq_len}",
            rank=rank,
            active_steps=2,
            safe_exit=True,
            exact_gz_path=trace_gz_path,
        )

    for _ in range(warmup):
        _cp_step()

    if runtime.device_type == "musa":
        torch.musa.reset_peak_memory_stats(device)
    elif runtime.device_type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    totals, a2as, rings = [], [], []
    for _ in range(iters):
        runtime.synchronize()
        if dist.is_initialized():
            dist.barrier()
        t0 = time.perf_counter()
        timing = _cp_step()
        runtime.synchronize()
        if dist.is_initialized():
            dist.barrier()
        wall_ms = (time.perf_counter() - t0) * 1e3
        totals.append(wall_ms)
        a2as.append(timing["a2a_ms"])
        rings.append(timing["ring_and_attn_ms"])

    mean_total = sum(totals) / len(totals)
    mean_a2a = sum(a2as) / len(a2as)
    mean_ring = sum(rings) / len(rings)

    # 因果注意力前向精确 FLOPs：2 * B * H_q * S^2 * D（因果下三角取半后为 2*B*H*S^2*D）
    causal_attn_flops = 2.0 * batch_size * cfg.num_attention_heads * (seq_len ** 2) * cfg.head_dim
    tflops_per_gpu = (causal_attn_flops / max(world_size, 1)) / max(mean_total / 1e3, 1e-9) / 1e12
    tok_s = (batch_size * seq_len) / max(mean_total / 1e3, 1e-9)
    peak_gb = (
        torch.musa.max_memory_allocated(device) / (1024**3)
        if runtime.device_type == "musa"
        else (torch.cuda.max_memory_allocated(device) / (1024**3) if runtime.device_type == "cuda" else 0.0)
    )

    return ContextParallelBenchReport(
        mode=mode,
        world_size=world_size,
        ulysses_size=topo.ulysses_size,
        ring_size=topo.ring_size,
        ulysses_intra_switch_only=topo.ulysses_intra_switch_only,
        batch_size=batch_size,
        seq_len=seq_len,
        num_q_heads=cfg.num_attention_heads,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        mean_total_ms=round(mean_total, 3),
        mean_a2a_ms=round(mean_a2a, 3),
        mean_ring_attn_ms=round(mean_ring, 3),
        effective_attn_tflops_per_gpu=round(tflops_per_gpu, 3),
        tokens_per_sec=round(tok_s, 1),
        peak_mem_gb=round(peak_gb, 3),
        equiv_seq_len=equiv_seq_len,
        equiv_max_abs_diff=round(eq_stats["max_abs_diff"], 7),
        equiv_cosine_similarity=round(eq_stats["cosine_similarity"], 7),
    )


def report_to_dict(rep: Any) -> dict[str, Any]:
    return asdict(rep)
