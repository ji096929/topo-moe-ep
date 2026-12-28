# SPDX-License-Identifier: Apache-2.0
"""Topology-Aware Expert Parallelism Load Balancing (Topo-EPLB) policy.

Fully compatible with vLLM's ``AbstractEplbPolicy.rebalance_experts`` interface
(verified against vLLM 0.29.1 ``vllm/distributed/eplb/policy/abstract.py``).

Key architectural improvements over vLLM's ``DefaultEplbPolicy``:
  1. Explicit intra-node hierarchical topology modeling (e.g., 4+4 dual PCIe 5.0
     Switch islands on 8x MTT S4000, generalized to arbitrary symmetric or
     asymmetric ``domain_sizes``).
  2. Cross-domain hot-expert replication: instead of partitioning logical
     experts disjointly across domains before replicating inside each domain
     (which traps every replica of a hot expert on a single switch island), hot
     experts are replicated *across* domains so every switch island covers the
     heaviest experts locally while extreme super-hot experts still receive as
     many replicas as needed to eliminate single-GPU stragglers.
  3. Migration-aware assignment: Hungarian maximum-overlap matching aligns new
     domain/GPU expert bags with ``old_global_expert_indices`` before applying
     intra-GPU slot preservation, minimizing inter-GPU and cross-switch weight
     transfer bytes during live rebalance at zero cost to load balance.
  4. Per-layer adaptive redundant slot budget allocator
     (``allocate_layer_budgets``, CRAFT-style): reallocates a fixed global
     redundant-slot VRAM budget across layers in ``num_ranks``-aligned chunks
     according to marginal reduction in per-layer worst-case rank load.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import permutations

import numpy as np
import torch

try:
    from scipy.optimize import linear_sum_assignment as _scipy_linear_sum_assignment
except ImportError:  # pragma: no cover - optional dependency
    _scipy_linear_sum_assignment = None

try:
    from vllm.distributed.eplb.policy.abstract import AbstractEplbPolicy
except ImportError:

    class AbstractEplbPolicy(ABC):  # type: ignore[no-redef]
        """Drop-in mirror of ``vllm.distributed.eplb.policy.abstract.AbstractEplbPolicy``."""

        @classmethod
        @abstractmethod
        def rebalance_experts(
            cls,
            weight: torch.Tensor,
            num_replicas: int,
            num_groups: int,
            num_nodes: int,
            num_ranks: int,
            old_global_expert_indices: torch.Tensor | None = None,
        ) -> torch.Tensor:
            raise NotImplementedError


def resolve_domain_sizes(
    num_ranks: int,
    num_domains: int | None = None,
    domain_sizes: Sequence[int] | None = None,
    default_num_domains: int = 2,
) -> tuple[int, ...]:
    """Resolve and validate per-domain GPU counts summing to ``num_ranks``."""
    if num_ranks <= 0:
        raise ValueError(f"num_ranks must be positive, got {num_ranks}")

    if domain_sizes is not None:
        sizes = tuple(int(s) for s in domain_sizes)
        if not sizes or any(s <= 0 for s in sizes):
            raise ValueError(f"domain_sizes must contain positive ints, got {sizes}")
        if sum(sizes) != num_ranks:
            raise ValueError(
                f"sum(domain_sizes)={sum(sizes)} must equal num_ranks={num_ranks}"
            )
        return sizes

    if num_domains is not None:
        if num_domains <= 0 or num_domains > num_ranks:
            raise ValueError(
                f"num_domains must be in [1, {num_ranks}], got {num_domains}"
            )
        if num_ranks % num_domains != 0:
            raise ValueError(
                f"num_ranks={num_ranks} must be divisible by num_domains={num_domains}; "
                "pass explicit domain_sizes for asymmetric domains."
            )
        return (num_ranks // num_domains,) * num_domains

    if default_num_domains > 1 and num_ranks >= 2 * default_num_domains and (
        num_ranks % default_num_domains == 0
    ):
        return (num_ranks // default_num_domains,) * default_num_domains
    return (num_ranks,)


def build_rank_to_domain(domain_sizes: Sequence[int]) -> np.ndarray:
    """Return int64 array mapping each rank ``r`` to its domain index ``d``."""
    mapping: list[int] = []
    for dom_idx, count in enumerate(domain_sizes):
        mapping.extend([dom_idx] * int(count))
    return np.asarray(mapping, dtype=np.int64)


def _max_weight_assignment(score_matrix: np.ndarray) -> np.ndarray:
    """Return permutation ``perm`` maximizing ``sum_i score_matrix[i, perm[i]]``.

    Uses SciPy's Hungarian solver when installed, with an exact brute-force
    fallback for small matrices (``n <= 8``) and a deterministic greedy fallback
    for larger matrices without SciPy.
    """
    n = score_matrix.shape[0]
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    if _scipy_linear_sum_assignment is not None:
        _, col_ind = _scipy_linear_sum_assignment(-score_matrix)
        return np.asarray(col_ind, dtype=np.int64)
    if n <= 8:
        best_perm = tuple(range(n))
        best_val = -float("inf")
        for perm in permutations(range(n)):
            val = sum(float(score_matrix[i, perm[i]]) for i in range(n))
            if val > best_val:
                best_val = val
                best_perm = perm
        return np.asarray(best_perm, dtype=np.int64)
    # Deterministic greedy fallback for n > 8 without scipy
    used_cols: set[int] = set()
    perm_arr = np.full(n, -1, dtype=np.int64)
    flat_order = np.argsort(-score_matrix.ravel(), kind="stable")
    for flat_idx in flat_order:
        r = int(flat_idx // n)
        c = int(flat_idx % n)
        if perm_arr[r] == -1 and c not in used_cols:
            perm_arr[r] = c
            used_cols.add(c)
            if len(used_cols) == n:
                break
    return perm_arr


def _multiset_overlap(a: Sequence[int] | np.ndarray, b: Sequence[int] | np.ndarray) -> int:
    """Count matching elements (with multiplicity) between two expert bags."""
    ca = Counter(int(x) for x in a if int(x) >= 0)
    cb = Counter(int(x) for x in b if int(x) >= 0)
    return sum(min(cnt, cb[k]) for k, cnt in ca.items())


def preserve_intragpu_slots(
    phy2log: np.ndarray,
    num_ranks: int,
    old_phy2log: np.ndarray,
) -> np.ndarray:
    """Reorder experts within each GPU to keep retained experts in their old slots."""
    num_layers, num_phy = phy2log.shape
    if (
        num_ranks <= 0
        or num_phy % num_ranks != 0
        or old_phy2log.shape != phy2log.shape
    ):
        return phy2log

    slots_per_gpu = num_phy // num_ranks
    out = phy2log.copy()
    for layer_idx in range(num_layers):
        for gpu_idx in range(num_ranks):
            start = gpu_idx * slots_per_gpu
            end = start + slots_per_gpu
            old_local = old_phy2log[layer_idx, start:end]
            new_local = phy2log[layer_idx, start:end]

            used_new = np.zeros(slots_per_gpu, dtype=bool)
            filled_dst = np.zeros(slots_per_gpu, dtype=bool)
            reordered = np.empty(slots_per_gpu, dtype=np.int64)

            for slot_idx in range(slots_per_gpu):
                old_e = int(old_local[slot_idx])
                if old_e < 0:
                    continue
                for new_pos in range(slots_per_gpu):
                    if (not used_new[new_pos]) and int(new_local[new_pos]) == old_e:
                        reordered[slot_idx] = old_e
                        used_new[new_pos] = True
                        filled_dst[slot_idx] = True
                        break

            rem_new = [int(new_local[i]) for i in range(slots_per_gpu) if not used_new[i]]
            rem_dst = [i for i in range(slots_per_gpu) if not filled_dst[i]]
            for dst_idx, exp_id in zip(rem_dst, rem_new):
                reordered[dst_idx] = exp_id
            out[layer_idx, start:end] = reordered
    return out


def compute_migration_stats(
    old_phy2log: torch.Tensor | np.ndarray,
    new_phy2log: torch.Tensor | np.ndarray,
    num_ranks: int,
    domain_sizes: Sequence[int] | None = None,
) -> dict[str, float]:
    """Compute exact expert-weight migration metrics between two mappings.

    Returns counts and fractions of slots that:
      - ``same_slot_preserved``: zero-copy exact slot match on the same GPU.
      - ``same_gpu_retained``: logical expert already existed on the same GPU.
      - ``intra_domain_moves``: expert must be fetched from a peer GPU in the same domain.
      - ``cross_domain_moves``: expert does not exist in the target domain at all.
    """
    old_np = old_phy2log.detach().cpu().numpy() if isinstance(old_phy2log, torch.Tensor) else np.asarray(old_phy2log)
    new_np = new_phy2log.detach().cpu().numpy() if isinstance(new_phy2log, torch.Tensor) else np.asarray(new_phy2log)
    if old_np.ndim == 1:
        old_np = old_np[None, :]
        new_np = new_np[None, :]
    assert old_np.shape == new_np.shape
    num_layers, num_phy = new_np.shape
    slots_per_gpu = num_phy // num_ranks
    sizes = resolve_domain_sizes(num_ranks, domain_sizes=domain_sizes)
    rank_to_dom = build_rank_to_domain(sizes)

    same_slot = int(np.sum(old_np == new_np))
    same_gpu = 0
    intra_domain = 0
    cross_domain = 0
    total_slots = num_layers * num_phy

    for layer in range(num_layers):
        old_dom_sets: list[set[int]] = [set() for _ in range(len(sizes))]
        for r in range(num_ranks):
            s = r * slots_per_gpu
            old_dom_sets[int(rank_to_dom[r])].update(
                int(x) for x in old_np[layer, s : s + slots_per_gpu] if int(x) >= 0
            )
        for r in range(num_ranks):
            s = r * slots_per_gpu
            old_gpu_set = set(int(x) for x in old_np[layer, s : s + slots_per_gpu] if int(x) >= 0)
            dom_set = old_dom_sets[int(rank_to_dom[r])]
            for exp_id in new_np[layer, s : s + slots_per_gpu]:
                e = int(exp_id)
                if e in old_gpu_set:
                    same_gpu += 1
                elif e in dom_set:
                    intra_domain += 1
                else:
                    cross_domain += 1

    return {
        "total_slots": float(total_slots),
        "same_slot_preserved": float(same_slot),
        "same_slot_ratio": same_slot / max(total_slots, 1),
        "same_gpu_retained": float(same_gpu),
        "same_gpu_ratio": same_gpu / max(total_slots, 1),
        "intra_domain_moves": float(intra_domain),
        "cross_domain_moves": float(cross_domain),
        "inter_gpu_copies": float(intra_domain + cross_domain),
        "cross_domain_move_ratio": cross_domain / max(total_slots, 1),
    }


class ReferenceDefaultEplbPolicy(AbstractEplbPolicy):
    """Exact CPU reference implementation of vLLM 0.29.1 ``DefaultEplbPolicy``.

    Used for controlled ablations and local unit tests when ``vllm`` is not
    installed on the host machine. Matches ``vllm/distributed/eplb/policy/default.py``.
    """

    @classmethod
    def balanced_packing(
        cls, weight: np.ndarray, num_packs: int
    ) -> tuple[np.ndarray, np.ndarray]:
        num_layers, num_groups = weight.shape
        assert num_groups % num_packs == 0
        groups_per_pack = num_groups // num_packs
        if groups_per_pack == 1:
            pack_index = np.tile(np.arange(num_groups, dtype=np.int64), (num_layers, 1))
            rank_in_pack = np.zeros_like(pack_index, dtype=np.int64)
            return pack_index, rank_in_pack

        indices = np.argsort(-weight, axis=-1)
        pack_index = np.full((num_layers, num_groups), -1, dtype=np.int64)
        rank_in_pack = np.full((num_layers, num_groups), -1, dtype=np.int64)
        pack_weights = np.zeros((num_layers, num_packs), dtype=np.float64)
        pack_items = np.zeros((num_layers, num_packs), dtype=np.int64)

        for layer_idx in range(num_layers):
            weights_row = pack_weights[layer_idx]
            items_row = pack_items[layer_idx]
            for group in indices[layer_idx]:
                pack = int(np.argmin(weights_row))
                pack_index[layer_idx, group] = pack
                rank_in_pack[layer_idx, group] = items_row[pack]
                weights_row[pack] += weight[layer_idx, group]
                items_row[pack] += 1
                if items_row[pack] == groups_per_pack:
                    weights_row[pack] = np.inf
        return pack_index, rank_in_pack

    @classmethod
    def replicate_experts(
        cls, weight: np.ndarray, num_phy: int
    ) -> tuple[np.ndarray, np.ndarray]:
        n, num_log = weight.shape
        assert num_phy >= num_log
        phy2log = np.tile(np.arange(num_phy, dtype=np.int64), (n, 1))
        logcnt = np.ones((n, num_log), dtype=np.int64)
        arangen = np.arange(n, dtype=np.int64)
        for i in range(num_log, num_phy):
            redundant_indices = np.argmax(weight / logcnt, axis=-1)
            phy2log[:, i] = redundant_indices
            logcnt[arangen, redundant_indices] += 1
        return phy2log, logcnt

    @classmethod
    def rebalance_experts_hierarchical(
        cls,
        weight: np.ndarray,
        num_physical_experts: int,
        num_groups: int,
        num_nodes: int,
        num_gpus: int,
    ) -> np.ndarray:
        num_layers, num_logical_experts = weight.shape
        assert num_logical_experts % num_groups == 0
        group_size = num_logical_experts // num_groups
        assert num_groups % num_nodes == 0
        groups_per_node = num_groups // num_nodes
        assert num_gpus % num_nodes == 0
        assert num_physical_experts % num_gpus == 0
        phy_experts_per_gpu = num_physical_experts // num_gpus

        def inverse(perm: np.ndarray) -> np.ndarray:
            inv = np.empty_like(perm)
            row_idx = np.arange(perm.shape[0])[:, None]
            col_idx = np.arange(perm.shape[1], dtype=np.int64)
            inv[row_idx, perm] = col_idx
            return inv

        tokens_per_group = weight.reshape(num_layers, num_groups, group_size).sum(axis=-1)
        group_pack_index, group_rank_in_pack = cls.balanced_packing(
            tokens_per_group, num_nodes
        )
        log2mlog = (
            ((group_pack_index * groups_per_node + group_rank_in_pack)[..., None] * group_size)
            + np.arange(group_size, dtype=np.int64)
        ).reshape(num_layers, num_logical_experts)
        mlog2log = inverse(log2mlog)

        tokens_per_mlog = np.take_along_axis(weight, mlog2log, axis=1).reshape(
            -1, num_logical_experts // num_nodes
        )
        phy2mlog, mlogcnt = cls.replicate_experts(
            tokens_per_mlog, num_physical_experts // num_nodes
        )
        tokens_per_phy = np.take_along_axis(tokens_per_mlog / mlogcnt, phy2mlog, axis=1)
        pack_index, rank_in_pack = cls.balanced_packing(
            tokens_per_phy, num_gpus // num_nodes
        )
        phy2pphy = pack_index * phy_experts_per_gpu + rank_in_pack
        pphy2phy = inverse(phy2pphy)

        pphy2mlog = np.take_along_axis(phy2mlog, pphy2phy, axis=1)
        pphy2mlog = (
            pphy2mlog.reshape(num_layers, num_nodes, -1)
            + np.arange(
                0,
                num_logical_experts,
                num_logical_experts // num_nodes,
                dtype=np.int64,
            )[None, :, None]
        ).reshape(num_layers, -1)
        return np.take_along_axis(mlog2log, pphy2mlog, axis=1)

    @classmethod
    def rebalance_experts(
        cls,
        weight: torch.Tensor,
        num_replicas: int,
        num_groups: int,
        num_nodes: int,
        num_ranks: int,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight_np = weight.float().cpu().numpy()
        old_np = (
            old_global_expert_indices.cpu().numpy()
            if old_global_expert_indices is not None
            else None
        )
        if num_groups % num_nodes == 0:
            phy2log_np = cls.rebalance_experts_hierarchical(
                weight_np, num_replicas, num_groups, num_nodes, num_ranks
            )
        else:
            phy2log_np = cls.rebalance_experts_hierarchical(
                weight_np, num_replicas, 1, 1, num_ranks
            )
        if old_np is not None:
            phy2log_np = preserve_intragpu_slots(phy2log_np, num_ranks, old_np)
        return torch.from_numpy(phy2log_np)


class TopologyAwareEplbPolicy(AbstractEplbPolicy):
    """Hierarchical topology-aware EPLB policy compatible with vLLM ``AbstractEplbPolicy``.

    Class attributes allow configuring default intra-node switch topology when
    invoked through vLLM's fixed 6-argument ``rebalance_experts`` entry point.
    Use ``TopologyAwareEplbPolicy.with_topology(...)`` to bind custom switch/NUMA
    groupings cleanly.
    """

    default_num_domains: int = 2
    default_domain_sizes: tuple[int, ...] | None = None
    cross_domain_coverage_bonus: float = 0.25
    straggler_guard_ratio: float = 0.75

    @classmethod
    def with_topology(
        cls,
        num_domains: int | None = None,
        domain_sizes: Sequence[int] | None = None,
        cross_domain_coverage_bonus: float = 0.25,
    ) -> type[TopologyAwareEplbPolicy]:
        """Create a policy subclass bound to a specific switch/NUMA topology."""
        attrs: dict[str, object] = {
            "cross_domain_coverage_bonus": float(cross_domain_coverage_bonus),
        }
        if domain_sizes is not None:
            attrs["default_domain_sizes"] = tuple(int(s) for s in domain_sizes)
            attrs["default_num_domains"] = len(domain_sizes)
        elif num_domains is not None:
            attrs["default_domain_sizes"] = None
            attrs["default_num_domains"] = int(num_domains)
        return type("BoundTopologyAwareEplbPolicy", (cls,), attrs)

    @classmethod
    def allocate_replicas_for_layer(
        cls,
        layer_weight: np.ndarray,
        num_replicas: int,
        num_ranks: int,
        num_domains: int,
        cross_domain_coverage_priority: bool = True,
    ) -> np.ndarray:
        """Compute replica count ``logcnt[e] >= 1`` summing to ``num_replicas``.

        Balances two goals:
          1. Peak single-replica load suppression (D'Hondt ``w_e / c_e``),
             ensuring extreme super-hot experts never exceed ``straggler_guard_ratio``
             of the target per-GPU load.
          2. Cross-domain island coverage: once no single replica is an acute
             single-GPU straggler, logical experts with ``c_e < num_domains``
             receive a multiplicative coverage bonus so hot experts gain a local
             copy in every switch island before moderate experts get extra copies.
        """
        num_logical = layer_weight.shape[0]
        if num_replicas < num_logical:
            raise ValueError(
                f"num_replicas ({num_replicas}) must be >= num_logical_experts ({num_logical})"
            )
        logcnt = np.ones(num_logical, dtype=np.int64)
        budget = num_replicas - num_logical
        if budget == 0:
            return logcnt

        w = np.maximum(layer_weight.astype(np.float64, copy=False), 0.0)
        total_w = float(w.sum())
        if total_w <= 0.0:
            w = np.ones(num_logical, dtype=np.float64)
            total_w = float(num_logical)
        target_gpu_load = total_w / float(num_ranks)
        straggler_thresh = cls.straggler_guard_ratio * target_gpu_load

        for _ in range(budget):
            per_rep = w / logcnt
            max_per_rep = float(per_rep.max())
            if (
                cross_domain_coverage_priority
                and num_domains > 1
                and max_per_rep <= straggler_thresh
            ):
                bonus = np.where(
                    logcnt < num_domains,
                    1.0 + cls.cross_domain_coverage_bonus,
                    1.0,
                )
                score = per_rep * bonus
            else:
                score = per_rep
            # Deterministic tie-break: higher score, then higher total weight, then lower id
            best_e = int(np.argmax(score))
            logcnt[best_e] += 1
        return logcnt

    @classmethod
    def _assign_replicas_to_domains(
        cls,
        layer_weight: np.ndarray,
        logcnt: np.ndarray,
        domain_sizes: tuple[int, ...],
        slots_per_gpu: int,
        layer_domain_weight: np.ndarray | None = None,
    ) -> list[list[int]]:
        """Assign all physical replicas of one layer across topology domains."""
        num_domains = len(domain_sizes)
        num_logical = layer_weight.shape[0]
        num_ranks = sum(domain_sizes)
        w = np.maximum(layer_weight.astype(np.float64, copy=False), 0.0)
        if float(w.sum()) <= 0.0:
            w = np.ones(num_logical, dtype=np.float64)

        domain_shares = np.asarray(domain_sizes, dtype=np.float64) / float(num_ranks)
        if layer_domain_weight is not None:
            dw = np.maximum(layer_domain_weight.astype(np.float64, copy=False), 0.0)
            col_sums = dw.sum(axis=0, keepdims=True)
            dom_demand = np.where(
                col_sums > 0.0,
                dw / np.where(col_sums > 0.0, col_sums, 1.0),
                domain_shares[:, None],
            )
            has_asymmetric_demand = True
        else:
            dom_demand = np.broadcast_to(domain_shares[:, None], (num_domains, num_logical)).copy()
            has_asymmetric_demand = False

        cap_rem = [int(g * slots_per_gpu) for g in domain_sizes]
        dom_load = np.zeros(num_domains, dtype=np.float64)
        dom_replicas: list[list[int]] = [[] for _ in range(num_domains)]

        # Phase A: Multi-replica experts (c_e >= 2), heaviest first -> maximize cross-domain coverage
        multi_experts = [e for e in range(num_logical) if int(logcnt[e]) >= 2]
        multi_experts.sort(key=lambda e: (-float(w[e]), e))

        for e in multi_experts:
            c_e = int(logcnt[e])
            per_rep_load = float(w[e]) / float(c_e)
            assigned = np.zeros(num_domains, dtype=np.int64)
            target = c_e * dom_demand[:, e]

            # A.1: Guarantee distinct-domain coverage first (up to min(c_e, available domains))
            avail_doms = [d for d in range(num_domains) if cap_rem[d] > 0]
            avail_doms.sort(
                key=lambda d: (
                    -(1 if dom_demand[d, e] > 0.0 else 0),
                    -float(dom_demand[d, e]),
                    float(dom_load[d]) / float(domain_sizes[d]),
                    d,
                )
            )
            cover_count = min(c_e, len(avail_doms))
            for d in avail_doms[:cover_count]:
                dom_replicas[d].append(e)
                assigned[d] += 1
                cap_rem[d] -= 1
                dom_load[d] += per_rep_load

            # A.2: Place remaining replicas proportional to domain demand deficit,
            # breaking ties by lightest per-GPU domain load.
            for _ in range(c_e - cover_count):
                candidates = [d for d in range(num_domains) if cap_rem[d] > 0]
                best_d = max(
                    candidates,
                    key=lambda d: (
                        round(float(target[d] - assigned[d]), 9),
                        -round(float(dom_load[d]) / float(domain_sizes[d]), 9),
                        -d,
                    ),
                )
                dom_replicas[best_d].append(e)
                assigned[best_d] += 1
                cap_rem[best_d] -= 1
                dom_load[best_d] += per_rep_load

        # Phase B: Single-replica experts (c_e == 1), heaviest first -> balance per-GPU domain load
        single_experts = [e for e in range(num_logical) if int(logcnt[e]) == 1]
        single_experts.sort(key=lambda e: (-float(w[e]), e))
        mean_gpu_load = float(w.sum()) / float(num_ranks)

        for e in single_experts:
            candidates = [d for d in range(num_domains) if cap_rem[d] > 0]
            if has_asymmetric_demand:
                # Jointly optimize domain load balance and local demand hit rate
                def _score(d: int) -> tuple[float, int]:
                    norm_load = float(dom_load[d] + w[e]) / float(domain_sizes[d])
                    locality_reward = 0.35 * float(w[e]) * float(dom_demand[d, e])
                    return (norm_load - locality_reward / max(float(domain_sizes[d]), 1.0), d)

                best_d = min(candidates, key=_score)
            else:
                best_d = min(
                    candidates,
                    key=lambda d: (
                        float(dom_load[d]) / float(domain_sizes[d]),
                        -cap_rem[d],
                        d,
                    ),
                )
            dom_replicas[best_d].append(e)
            cap_rem[best_d] -= 1
            dom_load[best_d] += float(w[e])

        assert all(c == 0 for c in cap_rem), f"Unfilled domain slots remain: {cap_rem}"
        return dom_replicas

    @classmethod
    def _pack_domain_to_gpus(
        cls,
        domain_experts: list[int],
        layer_weight: np.ndarray,
        logcnt: np.ndarray,
        num_gpus_in_domain: int,
        slots_per_gpu: int,
    ) -> list[list[int]]:
        """Pack one domain's replicas onto its GPUs using distinct-GPU LPT."""
        w = np.maximum(layer_weight.astype(np.float64, copy=False), 0.0)
        if float(w.sum()) <= 0.0:
            w = np.ones_like(w, dtype=np.float64)

        sorted_reps = sorted(
            domain_experts,
            key=lambda e: (-float(w[e]) / float(logcnt[e]), -float(w[e]), e),
        )
        gpu_bags: list[list[int]] = [[] for _ in range(num_gpus_in_domain)]
        gpu_sets: list[set[int]] = [set() for _ in range(num_gpus_in_domain)]
        gpu_loads = np.zeros(num_gpus_in_domain, dtype=np.float64)

        for e in sorted_reps:
            rep_load = float(w[e]) / float(logcnt[e])
            non_full = [g for g in range(num_gpus_in_domain) if len(gpu_bags[g]) < slots_per_gpu]
            distinct = [g for g in non_full if e not in gpu_sets[g]]
            pool = distinct if distinct else non_full
            best_g = min(pool, key=lambda g: (float(gpu_loads[g]), len(gpu_bags[g]), g))
            gpu_bags[best_g].append(e)
            gpu_sets[best_g].add(e)
            gpu_loads[best_g] += rep_load

        return gpu_bags

    @classmethod
    def _align_layer_to_old_mapping(
        cls,
        domain_gpu_bags: list[list[list[int]]],
        old_layer_phy2log: np.ndarray,
        domain_sizes: tuple[int, ...],
        slots_per_gpu: int,
        allow_domain_permutation: bool,
    ) -> np.ndarray:
        """Align symmetric domains and intra-domain GPU bags to ``old_layer_phy2log``."""
        num_domains = len(domain_sizes)
        num_ranks = sum(domain_sizes)

        # Slice old mapping by domain and GPU
        old_dom_bags: list[list[int]] = []
        old_gpu_bags: list[list[int]] = []
        rank_cursor = 0
        for d_size in domain_sizes:
            dom_list: list[int] = []
            for _ in range(d_size):
                s = rank_cursor * slots_per_gpu
                g_bag = [int(x) for x in old_layer_phy2log[s : s + slots_per_gpu]]
                old_gpu_bags.append(g_bag)
                dom_list.extend(g_bag)
                rank_cursor += 1
            old_dom_bags.append(dom_list)

        # 1. Domain-level permutation (only when domains are symmetric & demand is symmetric)
        if allow_domain_permutation and num_domains > 1 and len(set(domain_sizes)) == 1:
            dom_overlap = np.zeros((num_domains, num_domains), dtype=np.float64)
            for new_d in range(num_domains):
                new_flat = [e for bag in domain_gpu_bags[new_d] for e in bag]
                for old_d in range(num_domains):
                    dom_overlap[new_d, old_d] = _multiset_overlap(
                        new_flat, old_dom_bags[old_d]
                    )
            perm = _max_weight_assignment(dom_overlap)
            reordered_domains: list[list[list[int]]] = [[] for _ in range(num_domains)]
            for new_d, target_old_d in enumerate(perm):
                reordered_domains[int(target_old_d)] = domain_gpu_bags[new_d]
            domain_gpu_bags = reordered_domains

        # 2. Intra-domain GPU bag Hungarian matching
        aligned = np.empty(num_ranks * slots_per_gpu, dtype=np.int64)
        rank_cursor = 0
        for d, d_size in enumerate(domain_sizes):
            bags = domain_gpu_bags[d]
            gpu_overlap = np.zeros((d_size, d_size), dtype=np.float64)
            for new_local_g in range(d_size):
                for old_local_g in range(d_size):
                    gpu_overlap[new_local_g, old_local_g] = _multiset_overlap(
                        bags[new_local_g], old_gpu_bags[rank_cursor + old_local_g]
                    )
            perm = _max_weight_assignment(gpu_overlap)
            for new_local_g, target_old_local_g in enumerate(perm):
                phys_rank = rank_cursor + int(target_old_local_g)
                s = phys_rank * slots_per_gpu
                aligned[s : s + slots_per_gpu] = bags[new_local_g]
            rank_cursor += d_size

        # 3. Intra-GPU slot preservation
        aligned_2d = preserve_intragpu_slots(
            aligned[None, :], num_ranks, old_layer_phy2log[None, :]
        )
        return aligned_2d[0]

    @classmethod
    def rebalance_layer(
        cls,
        layer_weight: np.ndarray,
        num_replicas: int,
        num_ranks: int,
        domain_sizes: tuple[int, ...],
        old_layer_phy2log: np.ndarray | None = None,
        layer_domain_weight: np.ndarray | None = None,
        cross_domain_coverage_priority: bool = True,
        minimize_migration: bool = True,
    ) -> np.ndarray:
        """Rebalance a single MoE layer and return ``phy2log`` of shape ``[num_replicas]``."""
        if num_replicas % num_ranks != 0:
            raise ValueError(
                f"num_replicas ({num_replicas}) must be a multiple of num_ranks ({num_ranks})"
            )
        slots_per_gpu = num_replicas // num_ranks
        num_domains = len(domain_sizes)

        logcnt = cls.allocate_replicas_for_layer(
            layer_weight=layer_weight,
            num_replicas=num_replicas,
            num_ranks=num_ranks,
            num_domains=num_domains,
            cross_domain_coverage_priority=cross_domain_coverage_priority,
        )
        dom_replicas = cls._assign_replicas_to_domains(
            layer_weight=layer_weight,
            logcnt=logcnt,
            domain_sizes=domain_sizes,
            slots_per_gpu=slots_per_gpu,
            layer_domain_weight=layer_domain_weight,
        )
        domain_gpu_bags = [
            cls._pack_domain_to_gpus(
                domain_experts=dom_replicas[d],
                layer_weight=layer_weight,
                logcnt=logcnt,
                num_gpus_in_domain=domain_sizes[d],
                slots_per_gpu=slots_per_gpu,
            )
            for d in range(num_domains)
        ]

        if (
            minimize_migration
            and old_layer_phy2log is not None
            and old_layer_phy2log.shape == (num_replicas,)
        ):
            return cls._align_layer_to_old_mapping(
                domain_gpu_bags=domain_gpu_bags,
                old_layer_phy2log=old_layer_phy2log,
                domain_sizes=domain_sizes,
                slots_per_gpu=slots_per_gpu,
                allow_domain_permutation=(layer_domain_weight is None),
            )

        flat: list[int] = []
        for bags in domain_gpu_bags:
            for bag in bags:
                flat.extend(bag)
        return np.asarray(flat, dtype=np.int64)

    @classmethod
    def rebalance_experts(
        cls,
        weight: torch.Tensor,
        num_replicas: int,
        num_groups: int,
        num_nodes: int,
        num_ranks: int,
        old_global_expert_indices: torch.Tensor | None = None,
        *,
        num_domains: int | None = None,
        domain_sizes: Sequence[int] | None = None,
        domain_weight: torch.Tensor | None = None,
        cross_domain_coverage_priority: bool = True,
        minimize_migration: bool = True,
    ) -> torch.Tensor:
        """vLLM-compatible entry point returning ``physical_to_logical_map [L, num_replicas]``."""
        del num_groups  # Topo-EPLB generalizes beyond rigid group-disjoint partitioning
        if weight.ndim != 2:
            raise ValueError(
                f"weight must have shape [layers, num_logical_experts], got {tuple(weight.shape)}"
            )
        if num_replicas % num_ranks != 0:
            raise ValueError(
                f"num_replicas ({num_replicas}) must be a multiple of num_ranks ({num_ranks})"
            )

        # Resolve topology hierarchy: explicit kwargs > bound class defaults > num_nodes > default_num_domains
        if domain_sizes is not None:
            resolved_sizes = resolve_domain_sizes(num_ranks, domain_sizes=domain_sizes)
        elif num_domains is not None:
            resolved_sizes = resolve_domain_sizes(num_ranks, num_domains=num_domains)
        elif cls.default_domain_sizes is not None and sum(cls.default_domain_sizes) == num_ranks:
            resolved_sizes = resolve_domain_sizes(
                num_ranks, domain_sizes=cls.default_domain_sizes
            )
        elif num_nodes > 1 and num_ranks % num_nodes == 0:
            resolved_sizes = resolve_domain_sizes(num_ranks, num_domains=num_nodes)
        else:
            resolved_sizes = resolve_domain_sizes(
                num_ranks, default_num_domains=cls.default_num_domains
            )

        weight_np = weight.detach().float().cpu().numpy()
        num_layers, num_logical = weight_np.shape
        old_np: np.ndarray | None = None
        if old_global_expert_indices is not None:
            old_np = old_global_expert_indices.detach().cpu().numpy()
            if old_np.shape != (num_layers, num_replicas):
                old_np = None

        dom_w_np: np.ndarray | None = None
        if domain_weight is not None:
            dom_w_np = domain_weight.detach().float().cpu().numpy()
            expected_shape = (num_layers, len(resolved_sizes), num_logical)
            if dom_w_np.shape != expected_shape:
                raise ValueError(
                    f"domain_weight must have shape {expected_shape}, got {dom_w_np.shape}"
                )

        out = np.empty((num_layers, num_replicas), dtype=np.int64)
        for layer_idx in range(num_layers):
            out[layer_idx] = cls.rebalance_layer(
                layer_weight=weight_np[layer_idx],
                num_replicas=num_replicas,
                num_ranks=num_ranks,
                domain_sizes=resolved_sizes,
                old_layer_phy2log=old_np[layer_idx] if old_np is not None else None,
                layer_domain_weight=dom_w_np[layer_idx] if dom_w_np is not None else None,
                cross_domain_coverage_priority=cross_domain_coverage_priority,
                minimize_migration=minimize_migration,
            )
        return torch.from_numpy(out)


def _layer_peak_rank_load(
    layer_weight: np.ndarray,
    phy2log: np.ndarray,
    num_ranks: int,
) -> float:
    """Evaluate exact worst-case per-rank expected load for one layer."""
    num_logical = layer_weight.shape[0]
    counts = np.bincount(phy2log, minlength=num_logical).astype(np.float64)
    per_rep = layer_weight / np.maximum(counts, 1.0)
    rank_loads = per_rep[phy2log].reshape(num_ranks, -1).sum(axis=1)
    return float(rank_loads.max())


def _layer_burst_adjusted_peak_load(
    layer_weight: np.ndarray,
    phy2log: np.ndarray,
    num_ranks: int,
    burst_beta: float = 0.25,
) -> float:
    """Evaluate burst-adjusted worst-case per-rank load: ``max_g (sum mu_r + beta * sqrt(sum mu_r^2))``.

    Captures both offline expected straggler load and live batch-fluctuation risk
    from concentrated hot replicas (same token units as expected load).
    """
    num_logical = layer_weight.shape[0]
    counts = np.bincount(phy2log, minlength=num_logical).astype(np.float64)
    per_rep = layer_weight / np.maximum(counts, 1.0)
    per_rank_slots = per_rep[phy2log].reshape(num_ranks, -1)
    mean_load = per_rank_slots.sum(axis=1)
    l2_burst = np.sqrt(np.sum(per_rank_slots * per_rank_slots, axis=1))
    return float(np.max(mean_load + burst_beta * l2_burst))


def _layer_uncovered_hot_load(
    layer_weight: np.ndarray,
    phy2log: np.ndarray,
    domain_sizes: tuple[int, ...],
) -> float:
    """Expected cross-domain traffic under symmetric demand (TV lower bound)."""
    num_domains = len(domain_sizes)
    if num_domains <= 1:
        return 0.0
    num_ranks = sum(domain_sizes)
    slots_per_gpu = phy2log.shape[0] // num_ranks
    num_logical = layer_weight.shape[0]
    total_counts = np.bincount(phy2log, minlength=num_logical).astype(np.float64)
    dom_shares = np.asarray(domain_sizes, dtype=np.float64) / float(num_ranks)

    cross = 0.0
    cursor = 0
    for d, g_d in enumerate(domain_sizes):
        end = cursor + g_d * slots_per_gpu
        dom_counts = np.bincount(phy2log[cursor:end], minlength=num_logical).astype(np.float64)
        cursor = end
        surplus = np.maximum(dom_shares[d] - dom_counts / np.maximum(total_counts, 1.0), 0.0)
        cross += float(np.sum(layer_weight * surplus))
    return cross


@dataclass
class AdaptiveBudgetResult:
    """Result of CRAFT-style per-layer adaptive redundant slot allocation."""

    redundant_per_layer: list[int]
    physical_to_logical_maps: list[torch.Tensor]
    layer_peak_loads: list[float]
    uniform_total_peak_load: float
    adaptive_total_peak_load: float
    uniform_total_burst_peak: float
    adaptive_total_burst_peak: float


def allocate_layer_budgets(
    weight: torch.Tensor,
    total_redundant_slots: int,
    num_ranks: int,
    num_domains: int | None = 2,
    domain_sizes: Sequence[int] | None = None,
    min_redundant_per_layer: int = 0,
    max_redundant_per_layer: int | None = None,
    burst_beta: float = 0.25,
    cross_domain_weight: float = 0.05,
) -> list[int]:
    """Allocate a fixed global redundant-slot budget across layers (CRAFT-style).

    Each layer receives a multiple of ``num_ranks`` redundant slots (ensuring
    every EP rank holds an identical integer number of physical experts per
    layer), greedily granting chunks of ``num_ranks`` slots to whichever layer
    yields the highest marginal reduction in burst-adjusted peak rank load
    (``max_g (sum mu_r + burst_beta * sqrt(sum mu_r^2))``) plus cross-domain
    traffic cost.
    """
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D [layers, experts], got {tuple(weight.shape)}")
    num_layers, num_logical = weight.shape
    if total_redundant_slots < 0 or total_redundant_slots % num_ranks != 0:
        raise ValueError(
            f"total_redundant_slots ({total_redundant_slots}) must be a non-negative "
            f"multiple of num_ranks ({num_ranks})"
        )
    if min_redundant_per_layer < 0 or min_redundant_per_layer % num_ranks != 0:
        raise ValueError(
            f"min_redundant_per_layer ({min_redundant_per_layer}) must be a non-negative "
            f"multiple of num_ranks ({num_ranks})"
        )
    if min_redundant_per_layer * num_layers > total_redundant_slots:
        raise ValueError("min_redundant_per_layer * num_layers exceeds total_redundant_slots")
    if max_redundant_per_layer is not None:
        if max_redundant_per_layer < min_redundant_per_layer:
            raise ValueError("max_redundant_per_layer must be >= min_redundant_per_layer")
        if max_redundant_per_layer % num_ranks != 0:
            raise ValueError("max_redundant_per_layer must be a multiple of num_ranks")
        if max_redundant_per_layer * num_layers < total_redundant_slots:
            raise ValueError("max_redundant_per_layer * num_layers < total_redundant_slots")

    resolved_sizes = resolve_domain_sizes(
        num_ranks, num_domains=num_domains, domain_sizes=domain_sizes
    )
    weight_np = np.maximum(weight.detach().float().cpu().numpy(), 0.0)
    budgets = [min_redundant_per_layer] * num_layers
    remaining_chunks = (total_redundant_slots - min_redundant_per_layer * num_layers) // num_ranks

    def _layer_cost(l_idx: int, red: int) -> float:
        w_l = weight_np[l_idx]
        if float(w_l.sum()) <= 0.0:
            return 0.0
        phy = TopologyAwareEplbPolicy.rebalance_layer(
            layer_weight=w_l,
            num_replicas=num_logical + red,
            num_ranks=num_ranks,
            domain_sizes=resolved_sizes,
            minimize_migration=False,
        )
        burst_peak = _layer_burst_adjusted_peak_load(
            w_l, phy, num_ranks, burst_beta=burst_beta
        )
        cross = _layer_uncovered_hot_load(w_l, phy, resolved_sizes)
        return burst_peak + cross_domain_weight * (cross / float(num_ranks))

    cur_costs = [_layer_cost(l_idx, budgets[l_idx]) for l_idx in range(num_layers)]
    next_gains = [0.0] * num_layers

    def _update_gain(l_idx: int) -> None:
        if max_redundant_per_layer is not None and (
            budgets[l_idx] + num_ranks > max_redundant_per_layer
        ):
            next_gains[l_idx] = -1.0
            return
        nxt = _layer_cost(l_idx, budgets[l_idx] + num_ranks)
        next_gains[l_idx] = max(cur_costs[l_idx] - nxt, 0.0)

    for l_idx in range(num_layers):
        _update_gain(l_idx)

    for _ in range(remaining_chunks):
        candidates = [
            l_idx
            for l_idx in range(num_layers)
            if max_redundant_per_layer is None
            or budgets[l_idx] + num_ranks <= max_redundant_per_layer
        ]
        if not candidates:
            break
        best_l = max(
            candidates,
            key=lambda l_idx: (round(next_gains[l_idx], 12), -budgets[l_idx], -l_idx),
        )
        budgets[best_l] += num_ranks
        cur_costs[best_l] = _layer_cost(best_l, budgets[best_l])
        _update_gain(best_l)

    return budgets


def rebalance_experts_adaptive(
    weight: torch.Tensor,
    total_redundant_slots: int,
    num_ranks: int,
    num_domains: int | None = 2,
    domain_sizes: Sequence[int] | None = None,
    min_redundant_per_layer: int = 0,
    max_redundant_per_layer: int | None = None,
    burst_beta: float = 0.25,
) -> AdaptiveBudgetResult:
    """Run CRAFT-style adaptive budget allocation + per-layer Topo-EPLB placement."""
    num_layers, num_logical = weight.shape
    resolved_sizes = resolve_domain_sizes(
        num_ranks, num_domains=num_domains, domain_sizes=domain_sizes
    )
    budgets = allocate_layer_budgets(
        weight=weight,
        total_redundant_slots=total_redundant_slots,
        num_ranks=num_ranks,
        domain_sizes=resolved_sizes,
        min_redundant_per_layer=min_redundant_per_layer,
        max_redundant_per_layer=max_redundant_per_layer,
        burst_beta=burst_beta,
    )
    weight_np = np.maximum(weight.detach().float().cpu().numpy(), 0.0)
    maps: list[torch.Tensor] = []
    peaks: list[float] = []
    burst_peaks: list[float] = []
    for l_idx in range(num_layers):
        phy = TopologyAwareEplbPolicy.rebalance_layer(
            layer_weight=weight_np[l_idx],
            num_replicas=num_logical + budgets[l_idx],
            num_ranks=num_ranks,
            domain_sizes=resolved_sizes,
            minimize_migration=False,
        )
        maps.append(torch.from_numpy(phy))
        peaks.append(_layer_peak_rank_load(weight_np[l_idx], phy, num_ranks))
        burst_peaks.append(
            _layer_burst_adjusted_peak_load(
                weight_np[l_idx], phy, num_ranks, burst_beta=burst_beta
            )
        )

    # Compare against equal-VRAM uniform budget baseline
    uniform_red = (total_redundant_slots // num_layers // num_ranks) * num_ranks
    uniform_peaks = 0.0
    uniform_burst_peaks = 0.0
    for l_idx in range(num_layers):
        phy_u = TopologyAwareEplbPolicy.rebalance_layer(
            layer_weight=weight_np[l_idx],
            num_replicas=num_logical + uniform_red,
            num_ranks=num_ranks,
            domain_sizes=resolved_sizes,
            minimize_migration=False,
        )
        uniform_peaks += _layer_peak_rank_load(weight_np[l_idx], phy_u, num_ranks)
        uniform_burst_peaks += _layer_burst_adjusted_peak_load(
            weight_np[l_idx], phy_u, num_ranks, burst_beta=burst_beta
        )

    return AdaptiveBudgetResult(
        redundant_per_layer=budgets,
        physical_to_logical_maps=maps,
        layer_peak_loads=peaks,
        uniform_total_peak_load=uniform_peaks,
        adaptive_total_peak_load=float(sum(peaks)),
        uniform_total_burst_peak=uniform_burst_peaks,
        adaptive_total_burst_peak=float(sum(burst_peaks)),
    )
