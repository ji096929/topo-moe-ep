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
        (
            "struct RingBuffer {\n"
            "    std::vector<uint8_t*> slots;\n"
            "    std::atomic<size_t> head{0}, tail{0};\n"
            "    bool try_push(const uint8_t* src, size_t nbytes) {\n"
            "        size_t next = (head.load(std::memory_order_relaxed) + 1) % slots.size();\n"
            "        if (next == tail.load(std::memory_order_acquire)) return false;\n"
            "        std::memcpy(slots[head], src, nbytes);\n"
            "        head.store(next, std::memory_order_release);\n"
            "        return true;\n"
            "    }\n"
            "};\n"
        ),
        (
            "def hungarian_slot_alignment(old_map: np.ndarray, new_bags: list[list[int]]) -> np.ndarray:\n"
            "    n_ranks = len(new_bags)\n"
            "    cost = np.zeros((n_ranks, n_ranks), dtype=np.int64)\n"
            "    for r_old in range(n_ranks):\n"
            "        old_set = Counter(old_map[r_old].tolist())\n"
            "        for r_new in range(n_ranks):\n"
            "            cost[r_old, r_new] = -sum((old_set & Counter(new_bags[r_new])).values())\n"
            "    row_ind, col_ind = linear_sum_assignment(cost)\n"
            "    return np.asarray([new_bags[col_ind[r]] for r in row_ind], dtype=np.int64)\n"
        ),
        (
            "SELECT s.cluster_id, e.layer_idx, PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY e.latency_ms) AS p99_ms,\n"
            "       SUM(e.cross_switch_bytes) / NULLIF(SUM(e.total_bytes), 0) AS cross_ratio\n"
            "FROM moe_telemetry_events e\n"
            "JOIN gpu_topology_snapshots s ON e.node_id = s.node_id\n"
            "WHERE e.recorded_at >= NOW() - INTERVAL '6 hours' AND e.world_size = 8\n"
            "GROUP BY s.cluster_id, e.layer_idx\n"
            "HAVING COUNT(*) > 1000 ORDER BY p99_ms DESC LIMIT 20;\n"
        ),
        (
            "impl<T: Copy + Send> ShardedArena<T> {\n"
            "    pub fn scatter_write(&mut self, indices: &[usize], values: &[T]) -> Result<usize, ArenaErr> {\n"
            "        if indices.len() != values.len() { return Err(ArenaErr::LengthMismatch); }\n"
            "        for (&idx, &val) in indices.iter().zip(values.iter()) {\n"
            "            *self.buf.get_mut(idx).ok_or(ArenaErr::OutOfBounds(idx))? = val;\n"
            "        }\n"
            "        Ok(indices.len())\n"
            "    }\n"
            "}\n"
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
        (
            "Let A in R^{m x n} have singular value decomposition A = U Sigma V^T with singular "
            "values sigma_1 >= sigma_2 >= ... >= sigma_r > 0. By the Eckart-Young-Mirsky theorem, "
            "the best rank-k approximation in both spectral norm and Frobenius norm is A_k = sum_{i=1}^k "
            "sigma_i u_i v_i^T, achieving ||A - A_k||_F^2 = sum_{i=k+1}^r sigma_i^2. When randomized "
            "subspace iteration with oversampling p and power q is applied, the expected approximation "
            "error decays geometrically with (sigma_{k+1} / sigma_k)^{2q}."
        ),
        (
            "Suppose X_1, ..., X_n are independent random variables taking values in [a_i, b_i] with "
            "sum S_n = sum_{i=1}^n X_i. Hoeffding's inequality bounds the upper tail probability by "
            "P(S_n - E[S_n] >= t) <= exp(-2 t^2 / sum_{i=1}^n (b_i - a_i)^2). For heavy-tailed router "
            "loads with variance V_n, Bernstein's inequality tightens the exponent to "
            "-t^2 / (2 V_n + (2/3) M t), explaining why batch-size scaling suppresses burst stragglers."
        ),
        (
            "Consider the discrete-time Markov chain on finite state space S with irreducible aperiodic "
            "transition matrix P and stationary distribution pi satisfying pi P = pi. If P is reversible "
            "with respect to pi, the spectral gap gamma = 1 - lambda_2 governs the mixing time "
            "t_mix(epsilon) <= (1 / gamma) * log(1 / (epsilon * pi_min)). Perturbing the transition "
            "kernel by Delta induces a stationary shift bounded by ||pi' - pi||_1 <= kappa(P) ||Delta||_inf."
        ),
        (
            "Given a bipartite graph G = (U, V, E) with non-negative edge weights w(u, v), the maximum "
            "weight perfect matching problem can be formulated as the linear program max sum w(u,v) x_{u,v} "
            "subject to sum_v x_{u,v} = 1, sum_u x_{u,v} = 1, x_{u,v} >= 0. Because the incidence matrix "
            "of a bipartite graph is totally unimodular, every extreme point of the Birkhoff polytope is "
            "integral, guaranteeing exact integer optima via the primal-dual Kuhn-Munkres algorithm in O(n^3)."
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
        (
            "近年来，国内人工智能算力基础设施在国产全功能 GPU 与高速片间互联领域持续演进。"
            "在大规模预训练与高并发在线推理部署中，除了关注单卡浮点峰值算力与显存带宽利用率之外，"
            "系统软件栈对非对称拓扑、集合通信通道调度以及异构主机内存管理路径的精细适配同样决定"
            "着集群端到端有效算力。只有打通底层驱动、通信库与上层推理框架之间的协同瓶颈，才能释放"
            "硬件集群的真实吞吐潜力。"
        ),
        (
            "在量化金融高频交易与宏观风险评估场景中，机构通常需要同时处理结构化盘口数据、财报"
            "公告长文本以及产业链上下游知识图谱。当大语言模型被引入多模态投研流水线后，不同时段"
            "的请求分布呈现显著的潮汐效应与领域漂移：早盘开盘阶段以短上下文行情摘要和合规代码校验"
            "为主，午后与收盘后则集中涌现万字级研报深度归纳与跨期对比分析，这对专家并行的动态负载"
            "均衡提出了严苛的在线迁移成本约束。"
        ),
        (
            "从临床医学影像辅助诊断到基因组学序列变异注释，生物医药研究正加速向多组学联合建模"
            "转型。真实医院信息系统中的电子病历包含大量非标准缩写、中文主诉描述与检验指标表格，"
            "模型在推理阶段不仅要保证医学实体的精确召回与逻辑可追溯性，还必须在严格的数据本地化"
            "与低延迟响应要求下稳定运行，避免长尾延迟拖垮整个急诊分诊系统的吞吐。"
        ),
        (
            "北宋中叶以来，江南运河沿线的市镇经济与手工业分工迅速细化，水陆转运节点逐渐演化为"
            "区域性商品集散中心。地方志与碑刻史料记载，丝织、陶瓷与漕粮贸易不仅塑造了跨府县的商帮"
            "网络，也推动了仓储记账、契约公证与水运调度制度的演进。透过这些制度变迁可以清晰看到，"
            "基础设施的局部瓶颈往往会催生绕行路径与就近囤储机制，这与现代分布式系统的拓扑优化颇有"
            "异曲同工之处。"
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
        (
            "Across continental power grids integrating high shares of utility-scale solar and offshore "
            "wind generation, transmission congestion between generation corridors and coastal load centers "
            "increasingly dictates wholesale electricity prices. Grid operators combine dynamic line rating, "
            "battery energy storage co-located at constrained substations, and security-constrained economic "
            "dispatch to curtail renewable spillage while preserving N-1 contingency reliability."
        ),
        (
            "Recent advances in cryo-electron microscopy and generative protein structure modeling have "
            "transformed rational enzyme engineering. Rather than screening millions of random point "
            "mutations blindly, computational biochemists now map conformational ensembles around active "
            "sites, identify epistatic residue pairs that stabilize transition states, and synthesize "
            "focused combinatorial libraries that achieve tenfold catalytic turnover improvements in weeks."
        ),
        (
            "In macroeconomics and international trade, supply-chain resilience depends critically on "
            "network topology rather than aggregate inventory ratios alone. Empirical studies of maritime "
            "shipping disruptions demonstrate that single-sourced intermediate components located at high-"
            "centrality chokepoints amplify regional shocks across downstream manufacturing sectors, "
            "whereas selective dual-sourcing of bottleneck inputs captures most of the risk reduction."
        ),
        (
            "Observational cosmology combines galaxy redshift surveys, weak gravitational lensing maps, "
            "and cosmic microwave background anisotropies to constrain the expansion history of the "
            "universe. Controlling photometric calibration drift and baryonic feedback systematics across "
            "billions of faint galaxies requires end-to-end forward simulations calibrated against "
            "spectroscopic subsamples and multi-wavelength deep fields."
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
        # Sample a varied combination of passages so sequences fill 512-1024 tokens with rich diversity
        n_pick = min(len(pool), 5)
        chosen_idxs = rng.choice(len(pool), size=n_pick, replace=False)
        parts = [pool[int(idx)] for idx in chosen_idxs]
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
