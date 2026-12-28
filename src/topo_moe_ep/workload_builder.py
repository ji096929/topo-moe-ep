# SPDX-License-Identifier: Apache-2.0
"""Real mixed-domain workload builder and 48-layer Qwen3-30B-A3B router skew profiler.

Constructs realistic multi-domain prompt batches spanning four distinct language
and structure distributions (Python/C++ Systems Code, Formal Mathematics,
Chinese Technical Prose, and English Scientific/Engineering Prose) so router
skew measurements reflect authentic real-world serving workloads rather than
synthetic uniform noise.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from .vllm_eplb_topo import build_rank_to_domain, resolve_domain_sizes

# Authentic multi-domain technical corpora (code / math / Chinese / English)
DOMAIN_CORPORA: dict[str, list[str]] = {
    "code": [
        (
            "def all_to_all_dispatch(hidden_states, topk_ids, num_experts, ep_group):\n"
            "    # Permute tokens by destination EP rank and pack contiguous chunks\n"
            "    order = torch.argsort(topk_ids.reshape(-1), stable=True)\n"
            "    sorted_ids = topk_ids.reshape(-1)[order]\n"
            "    counts = torch.bincount(sorted_ids, minlength=num_experts)\n"
            "    rank_splits = counts.view(ep_group.size(), -1).sum(dim=1)\n"
            "    return hidden_states[order // topk_ids.shape[1]], rank_splits\n"
        ),
        (
            "template <int BLOCK_M, int BLOCK_N, int BLOCK_K>\n"
            "__global__ void fused_moe_swiglu_kernel(const __bf16* __restrict__ A,\n"
            "    const __bf16* __restrict__ B_gate, const __bf16* __restrict__ B_up,\n"
            "    __bf16* __restrict__ C, const int* __restrict__ expert_offsets) {\n"
            "    int pid = blockIdx.x;\n"
            "    float acc_gate = 0.0f, acc_up = 0.0f;\n"
            "    float silu = acc_gate / (1.0f + expf(-acc_gate));\n"
            "    C[pid] = __float2bfloat16(silu * acc_up);\n"
            "}\n"
        ),
        (
            "async def schedule_microbatches(stream_compute, stream_comm, mb0, mb1):\n"
            "    ev0 = torch.cuda.Event()\n"
            "    with torch.cuda.stream(stream_compute):\n"
            "        packed0 = prepare_dispatch(mb0)\n"
            "        ev0.record(stream_compute)\n"
            "    with torch.cuda.stream(stream_comm):\n"
            "        stream_comm.wait_event(ev0)\n"
            "        work0 = dist.all_to_all_single(out0, packed0, async_op=True)\n"
            "    return work0\n"
        ),
    ],
    "math": [
        (
            "Theorem (Load-Balanced Locality Cap). Let D >= 2 denote switch domains with "
            "originating demand distribution d = (d_0, ..., d_{D-1}) and replica share "
            "t = (k_0/K, ..., k_{D-1}/K) where sum_s k_s = K. The minimum cross-domain "
            "routing probability subject to exact uniform replica load 1/K equals the "
            "Total Variation distance TV(d, t) = sum_s max(d_s - t_s, 0). Proof: Any "
            "transport plan P mapping supply d_s to capacity t_u must satisfy "
            "P_{s,s} <= min(d_s, t_s), hence cross-domain mass >= sum_s (d_s - min(d_s, t_s))."
        ),
        (
            "Consider the convex optimization problem min_x f(x) + (rho/2)||Ax - b||_2^2 "
            "subject to sum_{i=1}^n x_i = 1 and x_i >= 0. By KKT stationarity, there exists "
            "a Lagrange multiplier lambda such that x_i^* = max(0, y_i - lambda). For "
            "Zipfian routing weights w_e = e^{-alpha}, the Gini coefficient grows monotonically "
            "with alpha and the expected maximum bin load scales with H_{E, alpha}^{-1}."
        ),
        (
            "In a hierarchical PCIe 5.0 dual-switch topology with intra-switch bandwidth "
            "B_intra and inter-switch bandwidth B_inter < B_intra, the collective step time "
            "for All-to-All with cross-switch fraction gamma satisfies "
            "T_a2a(gamma) = max((1 - gamma) * V / B_intra, gamma * V / B_inter) + L_lat. "
            "Reducing gamma below B_inter / (B_intra + B_inter) shifts the bottleneck back "
            "to the fast intra-switch fabric."
        ),
    ],
    "zh": [
        (
            "在八卡双 PCIe 5.0 Switch 互联架构中，同 Switch 岛内四张 GPU 之间通过直连交换芯片"
            "实现高速点对点通信，而跨 Switch 流量必须经过主机 Root Complex 与双路 NUMA 互连，"
            "实测有效带宽显著低于岛内带宽。当混合专家模型采用全局专家并行（EP=8）时，若副本放置"
            "忽略物理交换机边界且路由器采用全局均匀哈希，高频热点专家会持续产生大量跨岛通信，"
            "成为推理延迟与训练吞吐的主要短板。"
        ),
        (
            "为了在不引入额外同步开销的前提下消除跨岛热点放大，需要从副本放置与源端路由两个层面"
            "协同设计：首先在离线重排阶段将热点逻辑专家跨交换机岛双活复制，并利用匈牙利匹配最大"
            "程度复用既有显存槽位以降低权重迁移字节数；其次在热路径查表阶段引入负载感知的局部"
            "亲和上限，使同岛副本优先吸收本岛请求直至达到公平容量，超出部分平滑溢出至对岸副本。"
        ),
        (
            "面向千亿级以下稠密模型与稀疏混合专家模型的训练系统验证，不仅需要关注单步吞吐和显存"
            "占用，还必须严格核验异步检查点（Async DCP）在启用钉住内存与共享内存暂存后的前台"
            "停顿缩减幅度，以及断点续训连续十步损失曲线与无中断基线的逐点数值对齐情况。"
        ),
    ],
    "en": [
        (
            "Modern Mixture-of-Experts language models decouple parameter capacity from per-token "
            "FLOPs by activating only a sparse top-k subset of feed-forward experts per layer. "
            "In production serving and large-scale pretraining, however, token-to-expert routing "
            "exhibits strong domain-dependent skew: specialized syntax, mathematical notation, and "
            "multilingual phrases repeatedly concentrate on a narrow band of experts in early and "
            "late transformer blocks, creating severe stragglers under Expert Parallelism."
        ),
        (
            "Two-Batch Overlap (TBO) hides All-to-All dispatch and combine latency by splitting "
            "the incoming activation batch into two microbatches and pipelining asynchronous "
            "communication on a dedicated collective stream concurrently with attention and fused "
            "expert GEMM kernels on the compute stream. Because collective ordering across ranks "
            "must remain strictly deterministic, event-based synchronization avoids host stalls "
            "while preserving exact numerical equivalence with synchronous execution."
        ),
        (
            "Hybrid Sharded Data Parallelism (HSDP) aligns PyTorch FSDP2 parameter sharding with "
            "hierarchical switch boundaries: frequent per-layer AllGather and ReduceScatter "
            "collectives stay confined within each fast 4-GPU PCIe switch island, while only the "
            "outer gradient AllReduce traverses the slower inter-switch link once per step."
        ),
    ],
}


def build_mixed_domain_texts(
    num_samples: int = 32,
    domain_mix: dict[str, float] | None = None,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Generate a deterministic mixed-domain text corpus and domain labels."""
    if domain_mix is None:
        domain_mix = {"code": 0.25, "math": 0.25, "zh": 0.25, "en": 0.25}
    domains = list(domain_mix.keys())
    probs = np.asarray([float(domain_mix[d]) for d in domains], dtype=np.float64)
    probs = probs / probs.sum()

    rng = np.random.default_rng(seed)
    texts: list[str] = []
    labels: list[str] = []
    for i in range(num_samples):
        dom = str(domains[int(rng.choice(len(domains), p=probs))])
        pool = DOMAIN_CORPORA[dom]
        # Concatenate 2-3 passages so tokenized sequences easily fill 256-1024 tokens
        parts = [pool[(i + j) % len(pool)] for j in range(3)]
        texts.append("\n\n".join(parts))
        labels.append(dom)
    return texts, labels


def build_mixed_domain_token_batch(
    tokenizer: Any | None,
    batch_size: int,
    seq_len: int,
    vocab_size: int = 151936,
    domain_mix: dict[str, float] | None = None,
    seed: int = 42,
) -> tuple[torch.Tensor, list[str]]:
    """Build ``input_ids`` tensor of shape ``[batch_size, seq_len]`` from mixed domains.

    When ``tokenizer`` is provided (real ``AutoTokenizer.from_pretrained``), encodes
    authentic mixed-domain text and tiles/truncates each sample to ``seq_len``.
    When ``tokenizer`` is None (offline/synthetic fallback), produces structured
    domain-clustered token distributions rather than uniform random IDs.
    """
    texts, labels = build_mixed_domain_texts(
        num_samples=batch_size, domain_mix=domain_mix, seed=seed
    )
    if tokenizer is not None:
        rows: list[list[int]] = []
        for text in texts:
            ids = tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                ids = [1]
            while len(ids) < seq_len:
                ids = ids + ids
            rows.append(ids[:seq_len])
        return torch.tensor(rows, dtype=torch.long), labels

    # Structured domain-specific Zipf token fallback when tokenizer is unavailable
    rng = np.random.default_rng(seed)
    dom_offsets = {"code": 1000, "math": 25000, "zh": 60000, "en": 100000}
    rows_arr = np.empty((batch_size, seq_len), dtype=np.int64)
    for idx, dom in enumerate(labels):
        base = dom_offsets.get(dom, 1000)
        # Zipfian token IDs within domain vocabulary band
        z = rng.zipf(1.35, size=seq_len) % 8192
        rows_arr[idx] = (base + z) % vocab_size
    return torch.from_numpy(rows_arr), labels


@dataclass
class LayerSkewStats:
    """Router load skew & baseline cross-switch statistics for a single MoE layer."""

    layer_idx: int
    total_assignments: int
    active_experts: int
    max_expert_tokens: int
    mean_expert_tokens: float
    expert_max_over_mean: float
    gini_coefficient: float
    top8_expert_share: float
    top16_expert_share: float
    baseline_rank_max_over_mean: float
    baseline_cross_domain_ratio: float
    top_experts: list[int]


def _gini(x: np.ndarray) -> float:
    arr = np.sort(np.maximum(x.astype(np.float64), 0.0))
    total = float(arr.sum())
    if total <= 0.0 or arr.size == 0:
        return 0.0
    n = arr.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * arr)) / (n * total) - (n + 1.0) / n)


def summarize_router_skew(
    layer_expert_counts: torch.Tensor | np.ndarray,
    num_ranks: int = 8,
    num_domains: int = 2,
    domain_sizes: tuple[int, ...] | None = None,
    layer_domain_counts: torch.Tensor | np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize 48-layer router hotspot skew and baseline cross-switch traffic.

    Args:
        layer_expert_counts: ``[num_layers, num_experts]`` token-expert counts.
        num_ranks: number of EP ranks (default 8).
        num_domains: number of switch domains (default 2 for 4+4).
        domain_sizes: optional explicit domain sizes.
        layer_domain_counts: optional ``[num_layers, num_domains, num_experts]``
            exact per-domain token-expert counts.
    """
    counts_np = (
        layer_expert_counts.detach().float().cpu().numpy()
        if isinstance(layer_expert_counts, torch.Tensor)
        else np.asarray(layer_expert_counts, dtype=np.float64)
    )
    if counts_np.ndim != 2:
        raise ValueError(f"Expected 2D [layers, experts], got {counts_np.shape}")
    num_layers, num_experts = counts_np.shape
    if num_experts % num_ranks != 0:
        raise ValueError("num_experts must be divisible by num_ranks for contiguous baseline")

    sizes = resolve_domain_sizes(num_ranks, num_domains=num_domains, domain_sizes=domain_sizes)
    rank_to_dom = build_rank_to_domain(sizes)
    dom_shares = np.asarray(sizes, dtype=np.float64) / float(num_ranks)
    exp_per_rank = num_experts // num_ranks
    expert_to_dom = rank_to_dom[np.arange(num_experts) // exp_per_rank]

    dom_counts_np: np.ndarray | None = None
    if layer_domain_counts is not None:
        dom_counts_np = (
            layer_domain_counts.detach().float().cpu().numpy()
            if isinstance(layer_domain_counts, torch.Tensor)
            else np.asarray(layer_domain_counts, dtype=np.float64)
        )

    per_layer: list[LayerSkewStats] = []
    for l_idx in range(num_layers):
        c = np.maximum(counts_np[l_idx], 0.0)
        tot = float(c.sum())
        mean_e = tot / float(num_experts) if tot > 0 else 0.0
        max_e = float(c.max())
        order = np.argsort(-c)
        top8 = float(c[order[:8]].sum() / tot) if tot > 0 else 0.0
        top16 = float(c[order[:16]].sum() / tot) if tot > 0 else 0.0

        # Baseline contiguous sharding (rank r holds [r*E/G, (r+1)*E/G))
        rank_loads = c.reshape(num_ranks, exp_per_rank).sum(axis=1)
        rank_mean = float(rank_loads.mean())
        rank_imbal = float(rank_loads.max() / rank_mean) if rank_mean > 0 else 1.0

        if dom_counts_np is not None and tot > 0:
            cross = 0.0
            for d in range(len(sizes)):
                cross += float(dom_counts_np[l_idx, d, expert_to_dom != d].sum())
            cross_ratio = cross / tot
        elif tot > 0:
            # Under uniform originating distribution across ranks, expert in domain d
            # receives fraction (1 - dom_shares[d]) from other domains.
            cross = float(np.sum(c * (1.0 - dom_shares[expert_to_dom])))
            cross_ratio = cross / tot
        else:
            cross_ratio = 0.0

        per_layer.append(
            LayerSkewStats(
                layer_idx=l_idx,
                total_assignments=int(round(tot)),
                active_experts=int(np.sum(c > 0)),
                max_expert_tokens=int(round(max_e)),
                mean_expert_tokens=round(mean_e, 3),
                expert_max_over_mean=round(max_e / mean_e, 4) if mean_e > 0 else 1.0,
                gini_coefficient=round(_gini(c), 4),
                top8_expert_share=round(top8, 4),
                top16_expert_share=round(top16, 4),
                baseline_rank_max_over_mean=round(rank_imbal, 4),
                baseline_cross_domain_ratio=round(cross_ratio, 4),
                top_experts=[int(x) for x in order[:8]],
            )
        )

    return {
        "num_layers": num_layers,
        "num_experts": num_experts,
        "num_ranks": num_ranks,
        "domain_sizes": list(sizes),
        "summary": {
            "mean_expert_max_over_mean": round(
                float(np.mean([s.expert_max_over_mean for s in per_layer])), 4
            ),
            "max_expert_max_over_mean": round(
                float(np.max([s.expert_max_over_mean for s in per_layer])), 4
            ),
            "mean_gini": round(
                float(np.mean([s.gini_coefficient for s in per_layer])), 4
            ),
            "mean_top16_share": round(
                float(np.mean([s.top16_expert_share for s in per_layer])), 4
            ),
            "mean_baseline_rank_max_over_mean": round(
                float(np.mean([s.baseline_rank_max_over_mean for s in per_layer])), 4
            ),
            "max_baseline_rank_max_over_mean": round(
                float(np.max([s.baseline_rank_max_over_mean for s in per_layer])), 4
            ),
            "mean_baseline_cross_domain_ratio": round(
                float(np.mean([s.baseline_cross_domain_ratio for s in per_layer])), 4
            ),
        },
        "layers": [asdict(s) for s in per_layer],
        "layer_expert_counts": counts_np.tolist(),
    }


def save_skew_profile(profile: dict[str, Any], out_path: str) -> None:
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)


def load_skew_profile(path: str) -> tuple[torch.Tensor, dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    counts = torch.tensor(data["layer_expert_counts"], dtype=torch.float32)
    return counts, data
