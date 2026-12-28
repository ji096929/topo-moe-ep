# SPDX-License-Identifier: Apache-2.0
"""Source-Aware Replica Mapping with Closed-Form Load-Balanced Locality Cap.

Solves two fundamental issues in MoE Expert Parallelism with redundant experts:
  1. Standard vLLM ``base_router.py`` hashes tokens uniformly across *all*
     physical replicas globally, wasting switch locality even when a local
     replica exists on the originating switch island or GPU.
  2. Naive 100%-local routing suffers from **over-affinity skew**: whenever a
     switch island holds fewer replicas than its share of token demand (e.g.,
     2 replicas on Switch 0 and 1 replica on Switch 1 under 50%/50% demand),
     routing 100% of Switch 1's tokens locally overloads Switch 1's replica by
     1.5x while leaving Switch 0's replicas underutilized!

Our closed-form **Hierarchical Water-Filling Locality Cap** computes a per-rank
static routing distribution ``P[rank, replica]`` offline (only on rebalance):
  - Level 1 (optional): absorb local supply on the originating GPU itself up to
    that GPU's fair replica share ``k_self / K``.
  - Level 2: absorb remaining supply on peer GPUs inside the same switch domain
    up to the domain's fair share ``k_domain / K``.
  - Level 3 (overflow protection): spill only excess supply ``max(d_s - k_s/K, 0)``
    proportionally to deficit domains.

Theorem:
  For any topology partition ``domain_sizes``, any replica placement, and any
  supply distribution ``d``, the resulting routing matrix simultaneously achieves:
    (a) Exact ``1 / K`` expected load on every physical replica (zero straggler
        penalty from over-affinity).
    (b) Information-theoretic minimum cross-domain traffic
        ``sum_s max(d_s - k_s / K, 0)`` (Total Variation lower bound).

Runtime Execution (Zero Communication, Zero Dynamic Branches, Graph-Safe):
  - Native branchless ``uint32`` Knuth-hash CDF lookup (``RankRoutingTable``).
  - Drop-in vLLM ``base_router.py`` LUT export (``build_vllm_compatible_lut``)
    that works directly with vLLM's unmodified ``_eplb_map_and_record_i32_kernel``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from .vllm_eplb_topo import build_rank_to_domain, resolve_domain_sizes

KNUTH_MULTIPLIER = 2654435769  # floor(2^32 / phi), matches vLLM base_router.py:52
TOPK_SALT_MULTIPLIER = 2654435761  # secondary prime-like Knuth salt for top-k slots
U32_MOD = 1 << 32


@dataclass
class RankRoutingTable:
    """Static per-rank lookup tables for branchless, graph-safe replica mapping.

    All tensors are contiguous and fixed-shape per layer so they can be updated
    in-place via ``.copy_()`` without breaking CUDA/MUSA Graphs.
    """

    rank: int
    domain: int
    num_logical_experts: int
    target_physical_ids: torch.Tensor  # [E, max_targets], int64 (-1 padded)
    cdf_u32: torch.Tensor  # [E, max_targets], int64 in [0, 2^32]
    local_map: torch.Tensor  # [E, max_local], int64 (-1 padded)
    local_count: torch.Tensor  # [E], int64
    spill_prob: torch.Tensor  # [E], float32 in [0, 1] (prob of crossing domain)
    self_gpu_prob: torch.Tensor  # [E], float32 in [0, 1]
    vllm_lut_map: torch.Tensor  # [E, lut_width], int64 (-1 padded)
    vllm_lut_count: torch.Tensor  # [E], int64

    def to(self, device: torch.device | str) -> RankRoutingTable:
        return RankRoutingTable(
            rank=self.rank,
            domain=self.domain,
            num_logical_experts=self.num_logical_experts,
            target_physical_ids=self.target_physical_ids.to(device),
            cdf_u32=self.cdf_u32.to(device),
            local_map=self.local_map.to(device),
            local_count=self.local_count.to(device),
            spill_prob=self.spill_prob.to(device),
            self_gpu_prob=self.self_gpu_prob.to(device),
            vllm_lut_map=self.vllm_lut_map.to(device),
            vllm_lut_count=self.vllm_lut_count.to(device),
        )


def _quantize_probabilities_to_slots(
    probs: np.ndarray,
    physical_ids: np.ndarray,
    lut_width: int,
) -> tuple[np.ndarray, int]:
    """Quantize a discrete probability vector onto ``<= lut_width`` LUT entries.

    If the distribution is already exact uniform over ``m <= lut_width`` active
    replicas (e.g. ``[0.5, 0.5]`` or ``[1.0]``), returns exact length ``m`` with
    zero quantization error. Otherwise uses Hamilton's largest-remainder method
    with ``lut_width`` slots so every active target keeps proportional weight.
    """
    active = probs > 1e-12
    p = probs[active]
    ids = physical_ids[active]
    m = len(ids)
    if m == 0:
        return np.full(lut_width, -1, dtype=np.int64), 1
    if m == 1:
        row = np.full(lut_width, -1, dtype=np.int64)
        row[0] = int(ids[0])
        return row, 1

    p = p / p.sum()
    # Fast exact path for uniform distributions over m replicas
    if m <= lut_width and np.allclose(p, 1.0 / m, atol=1e-6):
        row = np.full(lut_width, -1, dtype=np.int64)
        row[:m] = ids
        return row, m

    # Check if an exact small denominator d <= lut_width reproduces p cleanly
    for denom in range(m, lut_width + 1):
        scaled = p * denom
        rounded = np.rint(scaled).astype(np.int64)
        if rounded.sum() == denom and np.all(rounded >= 0) and np.allclose(
            rounded / denom, p, atol=1e-6
        ):
            row = np.full(lut_width, -1, dtype=np.int64)
            pos = 0
            for phys_id, cnt in zip(ids, rounded):
                for _ in range(int(cnt)):
                    row[pos] = int(phys_id)
                    pos += 1
            return row, int(denom)

    # General Hamilton largest-remainder apportionment onto lut_width slots
    raw = p * lut_width
    floors = np.floor(raw).astype(np.int64)
    # Ensure non-zero probabilities don't vanish when lut_width >= m
    if lut_width >= m:
        zero_mask = floors == 0
        floors[zero_mask] = 1
    diff = lut_width - int(floors.sum())
    if diff > 0:
        rem = raw - floors
        order = np.argsort(-rem, kind="stable")
        for idx in order[:diff]:
            floors[idx] += 1
    elif diff < 0:
        rem = raw - floors
        # Trim from entries with floors > 1 first
        order = np.argsort(rem, kind="stable")
        need = -diff
        for idx in order:
            while floors[idx] > 1 and need > 0:
                floors[idx] -= 1
                need -= 1
            if need == 0:
                break

    row = np.full(lut_width, -1, dtype=np.int64)
    pos = 0
    for phys_id, cnt in zip(ids, floors):
        for _ in range(int(cnt)):
            if pos < lut_width:
                row[pos] = int(phys_id)
                pos += 1
    return row, max(pos, 1)


def compute_layer_routing_matrix(
    phy2log: np.ndarray,
    num_logical_experts: int,
    num_ranks: int,
    domain_sizes: tuple[int, ...],
    rank_demand: np.ndarray | None = None,
    prefer_self_gpu: bool = True,
    mode: str = "locality_cap",
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compute per-expert routing matrices ``P_e[rank, replica_idx]``.

    Args:
        phy2log: ``[num_replicas]`` int64 array mapping physical slot -> logical id.
        num_logical_experts: total logical experts ``E``.
        num_ranks: total EP ranks ``G``.
        domain_sizes: per-domain GPU counts summing to ``G``.
        rank_demand: optional ``[G, E]`` non-negative demand generated by each rank
            for each logical expert. Defaults to uniform ``1 / G``.
        prefer_self_gpu: if True, absorb local demand on the originating GPU first
            (zero PCIe traffic) before spilling to same-domain peers.
        mode: one of:
            - ``"locality_cap"`` (default): exact 3-level hierarchical water-filling
              achieving exact ``1/K`` replica load balance + TV-minimal cross-domain
              traffic.
            - ``"uniform"``: standard vLLM global uniform routing across all replicas.
            - ``"naive_local"``: 100% same-domain affinity with NO overflow protection
              (exposed explicitly for ablation & counterexample testing).

    Returns:
        ``(expert_replicas, expert_probs)`` where for each logical expert ``e``:
          - ``expert_replicas[e]``: ``[K_e]`` int64 physical expert IDs
          - ``expert_probs[e]``: ``[G, K_e]`` float64 routing probabilities
    """
    num_replicas = int(phy2log.shape[0])
    if num_replicas % num_ranks != 0:
        raise ValueError(
            f"num_replicas ({num_replicas}) must be divisible by num_ranks ({num_ranks})"
        )
    slots_per_gpu = num_replicas // num_ranks
    rank_to_dom = build_rank_to_domain(domain_sizes)
    num_domains = len(domain_sizes)

    dom_to_ranks: list[list[int]] = [[] for _ in range(num_domains)]
    for g in range(num_ranks):
        dom_to_ranks[int(rank_to_dom[g])].append(g)

    # Group physical replica slots per logical expert
    replicas_by_expert: list[list[int]] = [[] for _ in range(num_logical_experts)]
    for phys_id, log_id in enumerate(phy2log):
        e = int(log_id)
        if 0 <= e < num_logical_experts:
            replicas_by_expert[e].append(phys_id)

    expert_replicas: list[np.ndarray] = []
    expert_probs: list[np.ndarray] = []

    for e in range(num_logical_experts):
        reps = np.asarray(replicas_by_expert[e], dtype=np.int64)
        k = len(reps)
        expert_replicas.append(reps)
        if k == 0:
            expert_probs.append(np.zeros((num_ranks, 0), dtype=np.float64))
            continue

        if mode == "uniform" or k == 1:
            expert_probs.append(np.full((num_ranks, k), 1.0 / k, dtype=np.float64))
            continue

        rep_gpus = reps // slots_per_gpu
        rep_doms = rank_to_dom[rep_gpus]

        if mode == "naive_local":
            probs = np.zeros((num_ranks, k), dtype=np.float64)
            for g in range(num_ranks):
                d = int(rank_to_dom[g])
                if prefer_self_gpu:
                    self_mask = rep_gpus == g
                    if np.any(self_mask):
                        probs[g, self_mask] = 1.0 / float(self_mask.sum())
                        continue
                dom_mask = rep_doms == d
                if np.any(dom_mask):
                    probs[g, dom_mask] = 1.0 / float(dom_mask.sum())
                else:
                    probs[g, :] = 1.0 / float(k)
            expert_probs.append(probs)
            continue

        if mode != "locality_cap":
            raise ValueError(f"Unknown routing mode: {mode!r}")

        # Exact 3-level Hierarchical Water-Filling (Load-Balanced Locality Cap)
        if rank_demand is not None:
            orig_sup = np.maximum(rank_demand[:, e].astype(np.float64, copy=False), 0.0)
            s_tot = float(orig_sup.sum())
            if s_tot > 0.0:
                orig_sup = orig_sup / s_tot
            else:
                orig_sup = np.full(num_ranks, 1.0 / num_ranks, dtype=np.float64)
        else:
            orig_sup = np.full(num_ranks, 1.0 / num_ranks, dtype=np.float64)

        sup = orig_sup.copy()
        cap = np.full(k, 1.0 / float(k), dtype=np.float64)
        flow = np.zeros((num_ranks, k), dtype=np.float64)

        # Level 1: Self-GPU absorption (zero PCIe traffic)
        if prefer_self_gpu:
            for g in range(num_ranks):
                if sup[g] <= 0.0:
                    continue
                self_idxs = np.nonzero(rep_gpus == g)[0]
                if len(self_idxs) == 0:
                    continue
                c_self = float(cap[self_idxs].sum())
                take = min(float(sup[g]), c_self)
                if take > 0.0 and c_self > 0.0:
                    share = cap[self_idxs] / c_self
                    flow[g, self_idxs] += take * share
                    sup[g] -= take
                    cap[self_idxs] -= take * share

        # Level 2: Intra-domain (same Switch) absorption
        for d in range(num_domains):
            ranks_d = dom_to_ranks[d]
            idxs_d = np.nonzero(rep_doms == d)[0]
            if len(idxs_d) == 0:
                continue
            s_d = float(sum(sup[g] for g in ranks_d))
            c_d = float(cap[idxs_d].sum())
            take_d = min(s_d, c_d)
            if take_d > 0.0 and s_d > 0.0 and c_d > 0.0:
                cap_share = cap[idxs_d] / c_d
                frac_used = take_d / s_d
                for g in ranks_d:
                    if sup[g] <= 0.0:
                        continue
                    used_g = float(sup[g]) * frac_used
                    flow[g, idxs_d] += used_g * cap_share
                    sup[g] -= used_g
                cap[idxs_d] -= take_d * cap_share

        # Level 3: Cross-domain overflow spill to deficit replicas
        s_rem = float(sup.sum())
        c_rem = float(cap.sum())
        if s_rem > 1e-12 and c_rem > 1e-12:
            cap_share = np.maximum(cap, 0.0) / c_rem
            for g in range(num_ranks):
                if sup[g] > 1e-15:
                    flow[g, :] += float(sup[g]) * cap_share
                    sup[g] = 0.0

        # Convert flow to conditional probabilities P[g, i] = flow[g, i] / orig_sup[g]
        probs = np.zeros((num_ranks, k), dtype=np.float64)
        for g in range(num_ranks):
            if orig_sup[g] > 1e-15:
                row = np.maximum(flow[g, :], 0.0)
                row_sum = float(row.sum())
                probs[g, :] = row / row_sum if row_sum > 0.0 else (1.0 / k)
            else:
                # Zero-demand rank: default to local-domain replicas if present
                d = int(rank_to_dom[g])
                dom_mask = rep_doms == d
                if np.any(dom_mask):
                    probs[g, dom_mask] = 1.0 / float(dom_mask.sum())
                else:
                    probs[g, :] = 1.0 / float(k)
        expert_probs.append(probs)

    return expert_replicas, expert_probs


class SourceAwareReplicaMapper:
    """Builds and executes per-rank static source-aware replica tables.

    Supports multi-layer models (uniform or variable physical expert count per
    layer), exact branchless ``uint32`` Knuth-hash lookup, and drop-in vLLM
    ``base_router.py`` LUT export.
    """

    def __init__(
        self,
        physical_to_logical_maps: torch.Tensor | Sequence[torch.Tensor],
        num_logical_experts: int,
        num_ranks: int,
        num_domains: int | None = 2,
        domain_sizes: Sequence[int] | None = None,
        rank_demand: torch.Tensor | None = None,
        prefer_self_gpu: bool = True,
        mode: str = "locality_cap",
        vllm_lut_width: int = 16,
    ) -> None:
        if isinstance(physical_to_logical_maps, torch.Tensor):
            if physical_to_logical_maps.ndim == 1:
                layer_maps = [physical_to_logical_maps.detach().cpu().numpy()]
            elif physical_to_logical_maps.ndim == 2:
                layer_maps = [
                    physical_to_logical_maps[i].detach().cpu().numpy()
                    for i in range(physical_to_logical_maps.shape[0])
                ]
            else:
                raise ValueError("physical_to_logical_maps must be 1D or 2D")
        else:
            layer_maps = [
                m.detach().cpu().numpy() if isinstance(m, torch.Tensor) else np.asarray(m)
                for m in physical_to_logical_maps
            ]

        self.num_layers = len(layer_maps)
        self.num_logical_experts = int(num_logical_experts)
        self.num_ranks = int(num_ranks)
        self.domain_sizes = resolve_domain_sizes(
            num_ranks, num_domains=num_domains, domain_sizes=domain_sizes
        )
        self.rank_to_domain = build_rank_to_domain(self.domain_sizes)
        self.prefer_self_gpu = bool(prefer_self_gpu)
        self.mode = mode
        self.vllm_lut_width = int(vllm_lut_width)
        self.layer_maps = layer_maps

        demand_np: np.ndarray | None = None
        if rank_demand is not None:
            demand_np = rank_demand.detach().float().cpu().numpy()
            if demand_np.ndim == 2:
                demand_np = np.broadcast_to(
                    demand_np[None, :, :],
                    (self.num_layers, self.num_ranks, self.num_logical_experts),
                )
            elif demand_np.shape != (
                self.num_layers,
                self.num_ranks,
                self.num_logical_experts,
            ):
                raise ValueError(
                    f"rank_demand shape mismatch: got {demand_np.shape}, "
                    f"expected {(self.num_layers, self.num_ranks, self.num_logical_experts)}"
                )
        self._demand_np = demand_np

        self._layer_replicas: list[list[np.ndarray]] = []
        self._layer_probs: list[list[np.ndarray]] = []
        for l_idx in range(self.num_layers):
            reps, probs = compute_layer_routing_matrix(
                phy2log=layer_maps[l_idx],
                num_logical_experts=self.num_logical_experts,
                num_ranks=self.num_ranks,
                domain_sizes=self.domain_sizes,
                rank_demand=demand_np[l_idx] if demand_np is not None else None,
                prefer_self_gpu=self.prefer_self_gpu,
                mode=self.mode,
            )
            self._layer_replicas.append(reps)
            self._layer_probs.append(probs)

    def build_rank_table(
        self,
        layer_idx: int,
        rank: int,
        device: torch.device | str = "cpu",
    ) -> RankRoutingTable:
        """Build the static GPU/CPU lookup table for ``(layer_idx, rank)``."""
        if not (0 <= layer_idx < self.num_layers):
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.num_layers})")
        if not (0 <= rank < self.num_ranks):
            raise IndexError(f"rank {rank} out of range [0, {self.num_ranks})")

        phy2log = self.layer_maps[layer_idx]
        slots_per_gpu = int(phy2log.shape[0]) // self.num_ranks
        reps_list = self._layer_replicas[layer_idx]
        probs_list = self._layer_probs[layer_idx]
        dom = int(self.rank_to_domain[rank])

        max_targets = max((len(r) for r in reps_list), default=1)
        max_local = 1
        for reps in reps_list:
            if len(reps) > 0:
                cnt = int(np.sum(self.rank_to_domain[reps // slots_per_gpu] == dom))
                max_local = max(max_local, cnt)

        target_ids = np.full((self.num_logical_experts, max_targets), -1, dtype=np.int64)
        cdf_u32 = np.full((self.num_logical_experts, max_targets), U32_MOD, dtype=np.int64)
        local_map = np.full((self.num_logical_experts, max_local), -1, dtype=np.int64)
        local_count = np.zeros(self.num_logical_experts, dtype=np.int64)
        spill_prob = np.zeros(self.num_logical_experts, dtype=np.float32)
        self_gpu_prob = np.zeros(self.num_logical_experts, dtype=np.float32)
        vllm_lut = np.full(
            (self.num_logical_experts, self.vllm_lut_width), -1, dtype=np.int64
        )
        vllm_cnt = np.ones(self.num_logical_experts, dtype=np.int64)

        for e in range(self.num_logical_experts):
            reps = reps_list[e]
            probs = probs_list[e][rank]
            if len(reps) == 0:
                continue

            rep_gpus = reps // slots_per_gpu
            rep_doms = self.rank_to_domain[rep_gpus]
            local_reps = reps[rep_doms == dom]
            local_count[e] = len(local_reps)
            if len(local_reps) > 0:
                local_map[e, : len(local_reps)] = local_reps

            # Order active targets: self-GPU first, then intra-domain, then remote
            order = sorted(
                range(len(reps)),
                key=lambda i: (
                    0 if int(rep_gpus[i]) == rank else (1 if int(rep_doms[i]) == dom else 2),
                    int(reps[i]),
                ),
            )
            ordered_reps = reps[order]
            ordered_probs = probs[order]

            self_gpu_prob[e] = float(probs[rep_gpus == rank].sum())
            spill_prob[e] = float(probs[rep_doms != dom].sum())

            active_mask = ordered_probs > 1e-12
            act_reps = ordered_reps[active_mask]
            act_probs = ordered_probs[active_mask]
            if len(act_reps) == 0:
                act_reps = ordered_reps[:1]
                act_probs = np.array([1.0], dtype=np.float64)
            else:
                act_probs = act_probs / act_probs.sum()

            n_act = len(act_reps)
            target_ids[e, :n_act] = act_reps
            if n_act < max_targets:
                target_ids[e, n_act:] = act_reps[-1]
            cum = np.cumsum(act_probs)
            thresholds = np.rint(cum * U32_MOD).astype(np.int64)
            thresholds = np.clip(thresholds, 0, U32_MOD)
            thresholds[-1] = U32_MOD
            cdf_u32[e, :n_act] = thresholds
            if n_act < max_targets:
                cdf_u32[e, n_act:] = U32_MOD

            lut_row, lut_len = _quantize_probabilities_to_slots(
                ordered_probs, ordered_reps, self.vllm_lut_width
            )
            vllm_lut[e] = lut_row
            vllm_cnt[e] = lut_len

        table = RankRoutingTable(
            rank=rank,
            domain=dom,
            num_logical_experts=self.num_logical_experts,
            target_physical_ids=torch.from_numpy(target_ids),
            cdf_u32=torch.from_numpy(cdf_u32),
            local_map=torch.from_numpy(local_map),
            local_count=torch.from_numpy(local_count),
            spill_prob=torch.from_numpy(spill_prob),
            self_gpu_prob=torch.from_numpy(self_gpu_prob),
            vllm_lut_map=torch.from_numpy(vllm_lut),
            vllm_lut_count=torch.from_numpy(vllm_cnt),
        )
        return table.to(device) if str(device) != "cpu" else table

    def build_vllm_compatible_lut(
        self,
        rank: int,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build drop-in ``(logical_to_physical_map, logical_replica_count)`` for vLLM.

        Shapes:
          - ``logical_to_physical_map``: ``[num_layers, num_logical_experts, vllm_lut_width]``
          - ``logical_replica_count``: ``[num_layers, num_logical_experts]``

        Plugs directly into vLLM's unmodified ``_eplb_map_and_record_i32_kernel``
        (``vllm/model_executor/layers/fused_moe/router/base_router.py:19-145``).
        """
        luts = []
        cnts = []
        for l_idx in range(self.num_layers):
            tbl = self.build_rank_table(l_idx, rank, device="cpu")
            luts.append(tbl.vllm_lut_map)
            cnts.append(tbl.vllm_lut_count)
        lut_tensor = torch.stack(luts, dim=0)
        cnt_tensor = torch.stack(cnts, dim=0)
        if str(device) != "cpu":
            lut_tensor = lut_tensor.to(device)
            cnt_tensor = cnt_tensor.to(device)
        return lut_tensor, cnt_tensor

    @staticmethod
    def map_tokens(
        topk_ids: torch.Tensor,
        table: RankRoutingTable,
        token_offset: int = 0,
        use_vllm_lut: bool = False,
    ) -> torch.Tensor:
        """Branchless, zero-communication mapping from logical IDs to physical IDs.

        Args:
            topk_ids: ``[num_tokens, top_k]`` integer logical expert IDs.
            table: precomputed ``RankRoutingTable`` on the same device.
            token_offset: optional token index offset (e.g. for microbatch 1 in TBO).
            use_vllm_lut: if True, executes exact vLLM ``base_router.py`` Knuth modulo
                lookup on ``table.vllm_lut_map`` & ``table.vllm_lut_count``.
        """
        if use_vllm_lut:
            return apply_vllm_knuth_lut(
                topk_ids=topk_ids,
                logical_to_physical_map=table.vllm_lut_map,
                logical_replica_count=table.vllm_lut_count,
                token_offset=token_offset,
            )

        orig_dtype = topk_ids.dtype
        num_tokens, top_k = topk_ids.shape
        if num_tokens == 0:
            return topk_ids.clone()

        device = topk_ids.device
        safe_ids = topk_ids.to(torch.int64)
        valid_mask = (safe_ids >= 0) & (safe_ids < table.num_logical_experts)
        clamped_ids = torch.where(valid_mask, safe_ids, torch.zeros_like(safe_ids))

        # Branchless Knuth multiplicative hash with per-topk-slot decorrelation salt
        tok_idx = torch.arange(
            token_offset, token_offset + num_tokens, device=device, dtype=torch.int64
        ).unsqueeze(1)
        slot_idx = torch.arange(top_k, device=device, dtype=torch.int64).unsqueeze(0)
        hashed = (
            (tok_idx * KNUTH_MULTIPLIER) ^ (slot_idx * TOPK_SALT_MULTIPLIER)
        ) & 0xFFFFFFFF

        cdfs = table.cdf_u32[clamped_ids]  # [M, K, max_targets]
        choice = (hashed.unsqueeze(-1) >= cdfs).sum(dim=-1)
        choice = choice.clamp(max=table.target_physical_ids.shape[1] - 1)

        targets = table.target_physical_ids[clamped_ids]  # [M, K, max_targets]
        phys_ids = torch.gather(targets, dim=-1, index=choice.unsqueeze(-1)).squeeze(-1)
        phys_ids = torch.where(valid_mask, phys_ids, torch.full_like(phys_ids, -1))
        return phys_ids.to(orig_dtype)

    def evaluate_analytic_metrics(
        self,
        weight: torch.Tensor | np.ndarray,
    ) -> dict[str, float]:
        """Compute exact analytic cross-switch traffic & load-balance metrics."""
        w_np = weight.detach().float().cpu().numpy() if isinstance(weight, torch.Tensor) else np.asarray(weight, dtype=np.float64)
        if w_np.ndim == 1:
            w_np = w_np[None, :]
        assert w_np.shape == (self.num_layers, self.num_logical_experts)

        total_tokens = 0.0
        cross_domain_tokens = 0.0
        self_gpu_tokens = 0.0
        intra_peer_tokens = 0.0
        rank_imbalances: list[float] = []
        replica_imbalances: list[float] = []

        for l_idx in range(self.num_layers):
            phy2log = self.layer_maps[l_idx]
            num_replicas = int(phy2log.shape[0])
            slots_per_gpu = num_replicas // self.num_ranks
            w_l = np.maximum(w_np[l_idx], 0.0)
            layer_sum = float(w_l.sum())
            if layer_sum <= 0.0:
                continue

            phy_load = np.zeros(num_replicas, dtype=np.float64)
            reps_list = self._layer_replicas[l_idx]
            probs_list = self._layer_probs[l_idx]

            for e in range(self.num_logical_experts):
                we = float(w_l[e])
                if we <= 0.0:
                    continue
                reps = reps_list[e]
                probs = probs_list[e]
                if len(reps) == 0:
                    continue

                if self._demand_np is not None:
                    d_e = np.maximum(self._demand_np[l_idx, :, e], 0.0)
                    ds = float(d_e.sum())
                    sup_g = (d_e / ds) * we if ds > 0.0 else np.full(self.num_ranks, we / self.num_ranks)
                else:
                    sup_g = np.full(self.num_ranks, we / self.num_ranks, dtype=np.float64)

                rep_gpus = reps // slots_per_gpu
                rep_doms = self.rank_to_domain[rep_gpus]
                flow = sup_g[:, None] * probs  # [G, K]
                phy_load[reps] += flow.sum(axis=0)

                total_tokens += we
                for g in range(self.num_ranks):
                    g_dom = int(self.rank_to_domain[g])
                    self_gpu_tokens += float(flow[g, rep_gpus == g].sum())
                    intra_peer_tokens += float(
                        flow[g, (rep_doms == g_dom) & (rep_gpus != g)].sum()
                    )
                    cross_domain_tokens += float(flow[g, rep_doms != g_dom].sum())

                # Per-replica skew relative to fair share we / K
                rep_loads = flow.sum(axis=0)
                fair = we / float(len(reps))
                if fair > 0.0:
                    replica_imbalances.append(float(rep_loads.max() / fair))

            rank_loads = phy_load.reshape(self.num_ranks, slots_per_gpu).sum(axis=1)
            mean_rank = float(rank_loads.mean())
            if mean_rank > 0.0:
                rank_imbalances.append(float(rank_loads.max() / mean_rank))

        denom = max(total_tokens, 1e-12)
        return {
            "cross_domain_ratio": cross_domain_tokens / denom,
            "self_gpu_ratio": self_gpu_tokens / denom,
            "intra_domain_peer_ratio": intra_peer_tokens / denom,
            "intra_domain_total_ratio": (self_gpu_tokens + intra_peer_tokens) / denom,
            "mean_layer_rank_max_over_mean": float(np.mean(rank_imbalances)) if rank_imbalances else 1.0,
            "worst_layer_rank_max_over_mean": float(np.max(rank_imbalances)) if rank_imbalances else 1.0,
            "worst_replica_over_fair_ratio": float(np.max(replica_imbalances)) if replica_imbalances else 1.0,
        }


def apply_vllm_knuth_lut(
    topk_ids: torch.Tensor,
    logical_to_physical_map: torch.Tensor,
    logical_replica_count: torch.Tensor,
    token_offset: int = 0,
) -> torch.Tensor:
    """Bit-exact PyTorch mirror of vLLM ``_eplb_map_and_record_i32_kernel``."""
    orig_dtype = topk_ids.dtype
    num_tokens, top_k = topk_ids.shape
    if num_tokens == 0:
        return topk_ids.clone()
    device = topk_ids.device
    num_logical = logical_replica_count.shape[0]
    safe_ids = topk_ids.to(torch.int64)
    valid = (safe_ids >= 0) & (safe_ids < num_logical)
    clamped = torch.where(valid, safe_ids, torch.zeros_like(safe_ids))

    tok_idx = torch.arange(
        token_offset, token_offset + num_tokens, device=device, dtype=torch.int64
    ).unsqueeze(1)
    hashed = (tok_idx * KNUTH_MULTIPLIER) & 0xFFFFFFFF
    rep_cnt = logical_replica_count[clamped].to(torch.int64).clamp(min=1)
    rep_idx = hashed % rep_cnt
    phys = logical_to_physical_map[clamped, rep_idx]
    phys = torch.where(valid, phys, torch.full_like(phys, -1))
    return phys.to(orig_dtype)
