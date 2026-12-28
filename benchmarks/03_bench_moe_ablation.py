#!/usr/bin/env python3
"""Step 3: Controlled 8-GPU Qwen3-30B-A3B EP=8 Ablation, Pareto, Migration & Trace Suite.

Compares 7 controlled configurations on identical mixed-domain inputs and real weights:
  1. baseline              : Contiguous sharding (E=16, no EPLB), Sync All-to-All.
  2. vllm_default_eplb     : Upstream vLLM DefaultEplbPolicy + uniform Knuth hash, Sync.
  3. topo_eplb_naive_local : Topo-EPLB + unconstrained same-island affinity (over-affinity counterexample).
  4. topo_eplb_static      : TopologyAwareEplbPolicy (uniform budget) + Source-Aware locality_cap, Sync.
  5. topo_eplb_craft       : CRAFT per-layer adaptive budget + Source-Aware locality_cap, Sync.
  6. tbo_only              : Contiguous sharding + Two-Batch Overlap async All-to-All.
  7. joint                 : Topo-EPLB (CRAFT) + Source-Aware locality_cap + TBO.

Also supports:
  - --run-pareto    : Redundancy VRAM budget sweep (0, 8, 16, 32, 64 slots/layer)
  - --run-migration : Real 8-GPU MCCL online weight migration benchmark (Domain A -> Domain B)
  - --profile       : 2-step steady-state Perfetto trace export with safe os._exit(0)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from topo_moe_ep.moe_ep8_engine import (
    DeviceRuntime,
    MoEEP8Engine,
    Qwen3MoEConfig,
    export_kineto_trace_and_maybe_exit,
    init_distributed,
    verify_numerical_equivalence,
)
from topo_moe_ep.vllm_eplb_topo import (
    ReferenceDefaultEplbPolicy,
    TopologyAwareEplbPolicy,
    compute_migration_stats,
    rebalance_experts_adaptive,
)
from topo_moe_ep.workload_builder import (
    build_mixed_domain_token_batch,
    load_skew_profile,
)

try:
    from vllm.distributed.eplb.policy.default import DefaultEplbPolicy as VllmDefaultEplbPolicy
except Exception:
    VllmDefaultEplbPolicy = ReferenceDefaultEplbPolicy


def _reset_and_read_peak_mem_gb(
    runtime: DeviceRuntime, device: torch.device, reset: bool = False
) -> float:
    if runtime.device_type == "musa" and hasattr(torch, "musa"):
        if reset:
            torch.musa.reset_peak_memory_stats(device)
            return 0.0
        val = float(torch.musa.max_memory_allocated(device)) / (1024.0 ** 3)
    elif runtime.device_type == "cuda":
        if reset:
            torch.cuda.reset_peak_memory_stats(device)
            return 0.0
        val = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
    else:
        return 0.0
    if dist.is_initialized() and dist.get_world_size() > 1:
        t = torch.tensor([val], device=device, dtype=torch.float32)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return float(t.item())
    return val


def _write_csv(path: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _collect_telemetry_and_time(
    engine: MoEEP8Engine,
    hidden: torch.Tensor,
    use_tbo: bool,
    warmup: int,
    iters: int,
    runtime: DeviceRuntime,
) -> tuple[torch.Tensor, dict[str, float]]:
    num_layers = engine.cfg.num_hidden_layers
    bsz, seqlen, hdim = hidden.shape
    elem_bytes = hidden.element_size()

    # 1. Single telemetry pass (outside timed loop -> zero telemetry overhead)
    tele: dict[str, Any] = {}
    out_ref = engine.forward_inference(hidden, use_tbo=use_tbo, telemetry=tele)
    runtime.synchronize()

    tot_disp = torch.tensor(
        [
            float(tele.get("total_dispatches", 0)),
            float(tele.get("cross_domain_dispatches", 0)),
            float(tele.get("self_gpu_dispatches", 0)),
        ],
        device=hidden.device,
        dtype=torch.float64,
    )
    per_layer_recv = torch.tensor(
        [float(tele.get("recv_tokens_per_layer", {}).get(l_idx, 0)) for l_idx in range(num_layers)],
        device=hidden.device,
        dtype=torch.float64,
    )
    if dist.is_initialized() and engine.world_size > 1:
        dist.all_reduce(tot_disp, op=dist.ReduceOp.SUM)
        all_recv = [torch.zeros_like(per_layer_recv) for _ in range(engine.world_size)]
        dist.all_gather(all_recv, per_layer_recv)
        recv_mat = torch.stack(all_recv, dim=0).cpu().numpy()  # [G, L]
    else:
        recv_mat = per_layer_recv.unsqueeze(0).cpu().numpy()

    # True per-layer straggler ratio across 48 synchronization barriers
    layer_means = np.maximum(recv_mat.mean(axis=0), 1e-9)
    layer_ratios = recv_mat.max(axis=0) / layer_means
    mean_layer_rank_max_over_mean = float(np.mean(layer_ratios))
    worst_layer_rank_max_over_mean = float(np.max(layer_ratios))
    step_rank_sums = recv_mat.sum(axis=1)
    step_rank_max_over_mean = float(step_rank_sums.max() / max(float(step_rank_sums.mean()), 1e-9))

    # 2. Timed latency passes (telemetry=None)
    for _ in range(warmup):
        _ = engine.forward_inference(hidden, use_tbo=use_tbo, telemetry=None)
    runtime.synchronize()
    _reset_and_read_peak_mem_gb(runtime, hidden.device, reset=True)
    if dist.is_initialized():
        dist.barrier()

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = engine.forward_inference(hidden, use_tbo=use_tbo, telemetry=None)
    runtime.synchronize()
    if dist.is_initialized():
        dist.barrier()
    step_ms = (time.perf_counter() - t0) / iters * 1e3
    peak_mem_gb = _reset_and_read_peak_mem_gb(runtime, hidden.device, reset=False)

    total_d = max(float(tot_disp[0].item()), 1.0)
    cross_d = float(tot_disp[1].item())
    cross_mb_dispatch = cross_d * hdim * elem_bytes / 1e6
    cross_mb_roundtrip = cross_mb_dispatch * 2.0
    total_tokens = engine.world_size * bsz * seqlen
    throughput_tok_s = total_tokens / max(step_ms / 1e3, 1e-9)

    return out_ref, {
        "step_ms": round(step_ms, 3),
        "throughput_tok_s": round(throughput_tok_s, 1),
        "cross_domain_ratio": round(cross_d / total_d, 4),
        "cross_switch_mb_dispatch": round(cross_mb_dispatch, 2),
        "cross_switch_mb_roundtrip": round(cross_mb_roundtrip, 2),
        "self_gpu_ratio": round(float(tot_disp[2].item()) / total_d, 4),
        "rank_max_over_mean": round(mean_layer_rank_max_over_mean, 4),
        "worst_layer_rank_max_over_mean": round(worst_layer_rank_max_over_mean, 4),
        "step_rank_max_over_mean": round(step_rank_max_over_mean, 4),
        "peak_mem_gb": round(peak_mem_gb, 3),
    }


def _execute_mccl_weight_migration(
    engine: MoEEP8Engine,
    old_map: torch.Tensor,
    new_map: torch.Tensor,
    reuse_local: bool,
    chunk_layers: int = 8,
) -> dict[str, Any]:
    """Execute real 8-GPU MCCL weight migration from ``old_map`` to ``new_map`` across 48 layers."""
    num_layers, num_phy = old_map.shape
    world = engine.world_size
    rank = engine.rank
    slots_per_gpu = num_phy // world
    rank_to_dom = engine.rank_to_domain
    old_np = old_map.detach().cpu().numpy()
    new_np = new_map.detach().cpu().numpy()

    w1_shape = tuple(engine.layers[0].w1.shape[1:])
    w2_shape = tuple(engine.layers[0].w2.shape[1:])
    w1_numel = int(np.prod(w1_shape))
    w2_numel = int(np.prod(w2_shape))
    exp_numel = w1_numel + w2_numel
    exp_bytes = exp_numel * engine.layers[0].w1.element_size()

    chunk_plans = []
    tot_same_slot = 0
    tot_local_d2d = 0
    tot_mccl_intra = 0
    tot_mccl_cross = 0
    tot_mccl_self = 0

    for l_start in range(0, num_layers, chunk_layers):
        l_end = min(num_layers, l_start + chunk_layers)
        local_copies: list[tuple[int, int, int]] = []
        send_by_dst: list[list[tuple[int, int]]] = [[] for _ in range(world)]
        recv_by_src: list[list[tuple[int, int]]] = [[] for _ in range(world)]
        send_counts = [0] * world
        recv_counts = [0] * world

        for l_idx in range(l_start, l_end):
            owners: dict[int, list[tuple[int, int]]] = {}
            for r in range(world):
                base = r * slots_per_gpu
                for s in range(slots_per_gpu):
                    e = int(old_np[l_idx, base + s])
                    owners.setdefault(e, []).append((r, s))

            owner_egress = [0] * world
            for dst_r in range(world):
                dst_dom = int(rank_to_dom[dst_r])
                base = dst_r * slots_per_gpu
                old_local_map = {int(old_np[l_idx, base + s]): s for s in range(slots_per_gpu)}
                for dst_s in range(slots_per_gpu):
                    e = int(new_np[l_idx, base + dst_s])
                    if int(old_np[l_idx, base + dst_s]) == e:
                        tot_same_slot += 1
                        if dst_r == rank:
                            local_copies.append((l_idx, dst_s, dst_s))
                        continue
                    if reuse_local and (e in old_local_map):
                        tot_local_d2d += 1
                        if dst_r == rank:
                            local_copies.append((l_idx, old_local_map[e], dst_s))
                        continue

                    cands = owners[e]
                    if not reuse_local:
                        peer_cands = [c for c in cands if c[0] != dst_r]
                        if peer_cands:
                            cands = peer_cands
                    same_dom_cands = [c for c in cands if int(rank_to_dom[c[0]]) == dst_dom]
                    pool = same_dom_cands if same_dom_cands else cands
                    src_r, src_s = min(pool, key=lambda c: owner_egress[c[0]])
                    owner_egress[src_r] += 1
                    if src_r == dst_r:
                        tot_mccl_self += 1
                    elif int(rank_to_dom[src_r]) == dst_dom:
                        tot_mccl_intra += 1
                    else:
                        tot_mccl_cross += 1
                    if src_r == rank:
                        send_by_dst[dst_r].append((l_idx, src_s))
                        send_counts[dst_r] += 1
                    if dst_r == rank:
                        recv_by_src[src_r].append((l_idx, dst_s))
                        recv_counts[src_r] += 1

        chunk_plans.append(
            (l_start, l_end, local_copies, send_by_dst, recv_by_src, send_counts, recv_counts)
        )

    engine.runtime.synchronize()
    if dist.is_initialized():
        dist.barrier()
    t0 = time.perf_counter()

    dtype = engine.layers[0].w1.dtype
    device = engine.device

    for l_start, l_end, local_copies, send_by_dst, recv_by_src, send_counts, recv_counts in chunk_plans:
        new_w1s = {l_idx: torch.empty_like(engine.layers[l_idx].w1.data) for l_idx in range(l_start, l_end)}
        new_w2s = {l_idx: torch.empty_like(engine.layers[l_idx].w2.data) for l_idx in range(l_start, l_end)}
        for l_idx, src_s, dst_s in local_copies:
            new_w1s[l_idx][dst_s].copy_(engine.layers[l_idx].w1.data[src_s])
            new_w2s[l_idx][dst_s].copy_(engine.layers[l_idx].w2.data[src_s])

        tot_send = sum(send_counts)
        tot_recv = sum(recv_counts)
        send_buf = torch.empty((tot_send, exp_numel), device=device, dtype=dtype)
        pos = 0
        for dst_r in range(world):
            for l_idx, src_s in send_by_dst[dst_r]:
                send_buf[pos, :w1_numel].copy_(engine.layers[l_idx].w1.data[src_s].reshape(-1))
                send_buf[pos, w1_numel:].copy_(engine.layers[l_idx].w2.data[src_s].reshape(-1))
                pos += 1

        recv_buf = torch.empty((tot_recv, exp_numel), device=device, dtype=dtype)
        if dist.is_initialized() and world > 1:
            # Use batch_isend_irecv skipping zero-count pairs (avoids MCCL all_to_all zero-split bug)
            p2p_ops = []
            s_off = 0
            r_off = 0
            for peer in range(world):
                sc = send_counts[peer]
                rc = recv_counts[peer]
                if peer == rank:
                    if sc > 0:
                        recv_buf[r_off : r_off + rc].copy_(send_buf[s_off : s_off + sc])
                else:
                    if sc > 0:
                        p2p_ops.append(dist.P2POp(dist.isend, send_buf[s_off : s_off + sc].contiguous(), peer))
                    if rc > 0:
                        p2p_ops.append(dist.P2POp(dist.irecv, recv_buf[r_off : r_off + rc], peer))
                s_off += sc
                r_off += rc
            if p2p_ops:
                reqs = dist.batch_isend_irecv(p2p_ops)
                for req in reqs:
                    req.wait()
        else:
            recv_buf.copy_(send_buf)

        pos = 0
        for src_r in range(world):
            for l_idx, dst_s in recv_by_src[src_r]:
                new_w1s[l_idx][dst_s].copy_(recv_buf[pos, :w1_numel].view(w1_shape))
                new_w2s[l_idx][dst_s].copy_(recv_buf[pos, w1_numel:].view(w2_shape))
                pos += 1

        for l_idx in range(l_start, l_end):
            engine.layers[l_idx].w1.data.copy_(new_w1s[l_idx])
            engine.layers[l_idx].w2.data.copy_(new_w2s[l_idx])

    engine.runtime.synchronize()
    if dist.is_initialized():
        dist.barrier()
    mig_ms = (time.perf_counter() - t0) * 1e3

    max_w_diff = 0.0
    if engine.loader is not None:
        for check_l in [0, 15, 31, num_layers - 1]:
            base = rank * slots_per_gpu
            ids = [int(new_np[check_l, base + s]) for s in range(slots_per_gpu)]
            ref_w1, ref_w2 = engine.loader.load_layer_experts(check_l, ids, dtype=dtype)
            d1 = (engine.layers[check_l].w1.data.cpu() - ref_w1).abs().max().item()
            d2 = (engine.layers[check_l].w2.data.cpu() - ref_w2).abs().max().item()
            max_w_diff = max(max_w_diff, float(d1), float(d2))
    if dist.is_initialized() and world > 1:
        t_diff = torch.tensor([max_w_diff], device=device, dtype=torch.float32)
        dist.all_reduce(t_diff, op=dist.ReduceOp.MAX)
        max_w_diff = float(t_diff.item())

    total_mccl_experts = tot_mccl_intra + tot_mccl_cross + tot_mccl_self
    total_slots = num_layers * num_phy
    return {
        "migration_ms": round(mig_ms, 2),
        "total_slots": total_slots,
        "same_slot_preserved": tot_same_slot,
        "same_slot_ratio": round(tot_same_slot / max(total_slots, 1), 4),
        "local_d2d_copies": tot_local_d2d,
        "mccl_transferred_experts": total_mccl_experts,
        "mccl_intra_domain_experts": tot_mccl_intra,
        "mccl_cross_domain_experts": tot_mccl_cross,
        "mccl_transferred_gb": round(total_mccl_experts * exp_bytes / (1024.0 ** 3), 3),
        "effective_cluster_bw_gbs": round(
            (total_mccl_experts * exp_bytes / 1e9) / max(mig_ms / 1e3, 1e-6), 2
        ),
        "weight_verify_max_abs_diff": max_w_diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled 8-GPU Qwen3-30B-A3B EP=8 ablation.")
    parser.add_argument("--model-dir", default="/dev/shm/models/Qwen3-30B-A3B")
    parser.add_argument("--synthetic-weights", action="store_true")
    parser.add_argument("--skew-json", default=None, help="Pre-profiled router skew JSON from Step 2")
    parser.add_argument("--drift-json", default=None, help="Domain A vs B drift JSON from Step 2")
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--batch-size-per-rank", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--redundant-per-layer", type=int, default=32)
    parser.add_argument("--num-domains", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--expert-backend", default="auto", choices=["auto", "vllm_fused", "grouped_mm", "torch_sorted"])
    parser.add_argument("--verify-precision", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-only", action="store_true", help="Skip ablation loop and export trace only")
    parser.add_argument(
        "--profile-mode",
        default="topo_eplb_craft",
        choices=["baseline", "vllm_default_eplb", "topo_eplb_naive_local", "topo_eplb_static", "topo_eplb_craft", "tbo_only", "joint"],
    )
    parser.add_argument("--trace-dir", default="traces/ablation")
    parser.add_argument("--exact-trace-path", default=None, help="Exact .json.gz output path for Perfetto trace")
    parser.add_argument("--out-json", default="results/ablation_summary.json")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--run-pareto", action="store_true")
    parser.add_argument("--pareto-out-json", default=None)
    parser.add_argument("--run-migration", action="store_true")
    parser.add_argument("--migration-out-json", default=None)
    args = parser.parse_args()

    runtime = DeviceRuntime()
    rank, world, _, device = init_distributed(runtime)
    dtype = torch.bfloat16 if runtime.device_type in ("musa", "cuda") else torch.float32

    model_dir = None if args.synthetic_weights else args.model_dir
    cfg = Qwen3MoEConfig.from_model_dir(model_dir, num_layers_override=args.num_layers)
    engine = MoEEP8Engine(
        cfg=cfg,
        rank=rank,
        world_size=world,
        device=device,
        runtime=runtime,
        model_dir=model_dir,
        synthetic_weights=args.synthetic_weights,
        dtype=dtype,
        include_attention=True,
        expert_backend=args.expert_backend,
        num_domains=args.num_domains,
    )

    tokenizer = None
    if model_dir is not None and os.path.isdir(model_dir):
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        except Exception:
            tokenizer = None

    input_ids, _ = build_mixed_domain_token_batch(
        tokenizer=tokenizer,
        batch_size=args.batch_size_per_rank,
        seq_len=args.seq_len,
        vocab_size=cfg.vocab_size,
        seed=2026 + rank * 17,
    )
    hidden = engine.embed(input_ids)

    if args.skew_json is not None and os.path.isfile(args.skew_json):
        load_weights, _ = load_skew_profile(args.skew_json)
        load_weights = load_weights[: cfg.num_hidden_layers]
    else:
        local_counts = torch.zeros((cfg.num_hidden_layers, cfg.num_experts), dtype=torch.int64)
        _ = engine.forward_inference(hidden, use_tbo=False, telemetry={"logical_counts": local_counts})
        g_cnt = local_counts.to(device=device)
        if dist.is_initialized() and world > 1:
            dist.all_reduce(g_cnt, op=dist.ReduceOp.SUM)
        load_weights = g_cnt.float().cpu()

    num_replicas_uniform = cfg.num_experts + args.redundant_per_layer
    base_map = torch.arange(cfg.num_experts, dtype=torch.int64).unsqueeze(0).repeat(
        cfg.num_hidden_layers, 1
    )
    default_eplb_map = VllmDefaultEplbPolicy.rebalance_experts(
        weight=load_weights,
        num_replicas=num_replicas_uniform,
        num_groups=1,
        num_nodes=1,
        num_ranks=world,
    )
    topo_uniform_map = TopologyAwareEplbPolicy.rebalance_experts(
        weight=load_weights,
        num_replicas=num_replicas_uniform,
        num_groups=1,
        num_nodes=1,
        num_ranks=world,
        domain_sizes=engine.domain_sizes,
    )
    adaptive_res = rebalance_experts_adaptive(
        weight=load_weights,
        total_redundant_slots=args.redundant_per_layer * cfg.num_hidden_layers,
        num_ranks=world,
        domain_sizes=engine.domain_sizes,
        max_redundant_per_layer=min(cfg.num_experts, args.redundant_per_layer * 2),
    )

    configs: list[tuple[str, Any, str, bool]] = [
        ("baseline", base_map, "none", False),
        ("vllm_default_eplb", default_eplb_map, "uniform", False),
        ("topo_eplb_naive_local", topo_uniform_map, "naive_local", False),
        ("topo_eplb_static", topo_uniform_map, "locality_cap", False),
        ("topo_eplb_craft", adaptive_res.physical_to_logical_maps, "locality_cap", False),
        ("tbo_only", base_map, "none", True),
        ("joint", adaptive_res.physical_to_logical_maps, "locality_cap", True),
    ]

    if args.profile and args.profile_only:
        prof_cfg = {c[0]: c for c in configs}[args.profile_mode]
        _, placement, routing_mode, use_tbo = prof_cfg
        engine.apply_placement(placement, routing_mode=routing_mode)
        for _ in range(args.warmup):
            _ = engine.forward_inference(hidden, use_tbo=use_tbo, telemetry=None)
        runtime.synchronize()
        export_kineto_trace_and_maybe_exit(
            step_fn=lambda: engine.forward_inference(hidden, use_tbo=use_tbo, telemetry=None),
            runtime=runtime,
            trace_dir=args.trace_dir,
            tag=f"qwen3_30b_{args.profile_mode}",
            rank=rank,
            active_steps=2,
            safe_exit=True,
            exact_gz_path=args.exact_trace_path,
        )
        return

    if not args.skip_ablation:
        results: list[dict[str, Any]] = []
        baseline_out: torch.Tensor | None = None
        baseline_mb_out: torch.Tensor | None = None
        baseline_ms: float | None = None
        vllm_def_ms: float | None = None
        baseline_cross: float | None = None

        for name, placement, routing_mode, use_tbo in configs:
            engine.apply_placement(placement, routing_mode=routing_mode)
            out_tensor, metrics = _collect_telemetry_and_time(
                engine=engine,
                hidden=hidden,
                use_tbo=use_tbo,
                warmup=args.warmup,
                iters=args.iters,
                runtime=runtime,
            )
            if name == "baseline":
                baseline_out = out_tensor.clone()
                baseline_ms = metrics["step_ms"]
                baseline_cross = metrics["cross_domain_ratio"]
                if args.verify_precision and hidden.shape[0] >= 2 and hidden.shape[0] % 2 == 0:
                    h0, h1 = hidden.chunk(2, dim=0)
                    baseline_mb_out = torch.cat(
                        [engine.forward_inference(h0, use_tbo=False), engine.forward_inference(h1, use_tbo=False)],
                        dim=0,
                    ).clone()
            elif name == "vllm_default_eplb":
                vllm_def_ms = metrics["step_ms"]

            speedup_base = (baseline_ms / metrics["step_ms"]) if baseline_ms and metrics["step_ms"] > 0 else 1.0
            speedup_vllm = (vllm_def_ms / metrics["step_ms"]) if vllm_def_ms and metrics["step_ms"] > 0 else 1.0
            cross_cut_pct = (
                (1.0 - metrics["cross_domain_ratio"] / baseline_cross) * 100.0
                if baseline_cross and baseline_cross > 0
                else 0.0
            )
            row: dict[str, Any] = {
                "mode": name,
                "use_tbo": use_tbo,
                "routing_mode": routing_mode,
                **metrics,
                "speedup_vs_baseline": round(speedup_base, 4),
                "speedup_vs_vllm_default": round(speedup_vllm, 4),
                "cross_switch_reduction_pct": round(cross_cut_pct, 2),
            }
            if args.verify_precision and baseline_out is not None:
                eq = verify_numerical_equivalence(baseline_out, out_tensor)
                row["max_abs_diff"] = round(eq["max_abs_diff"], 6)
                row["mean_abs_diff"] = round(eq["mean_abs_diff"], 6)
                row["cosine_similarity"] = round(eq["cosine_similarity"], 7)
                if use_tbo and baseline_mb_out is not None:
                    eq_mb = verify_numerical_equivalence(baseline_mb_out, out_tensor)
                    row["max_abs_diff_vs_sync_mb"] = round(eq_mb["max_abs_diff"], 6)
                    row["cosine_similarity_vs_sync_mb"] = round(eq_mb["cosine_similarity"], 7)

            results.append(row)
            if rank == 0:
                prec_str = (
                    f" | MaxDiff={row['max_abs_diff']:.5f} CosSim={row['cosine_similarity']:.6f}"
                    if "max_abs_diff" in row
                    else ""
                )
                print(
                    f"[{name:<22}] Step={row['step_ms']:7.2f} ms ({row['speedup_vs_baseline']:.3f}x base / {row['speedup_vs_vllm_default']:.3f}x def) | "
                    f"Tok/s={row['throughput_tok_s']:8.1f} | Cross={row['cross_domain_ratio']*100:5.2f}% ({row['cross_switch_mb_roundtrip']:6.1f}MB) | "
                    f"Max/Mean={row['rank_max_over_mean']:.3f} (Worst={row['worst_layer_rank_max_over_mean']:.3f}) | "
                    f"VRAM={row['peak_mem_gb']:.2f}GB{prec_str}",
                    flush=True,
                )

        if rank == 0:
            out_dir = os.path.dirname(args.out_json)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "config": {
                            "num_layers": cfg.num_hidden_layers,
                            "world_size": world,
                            "batch_size_per_rank": args.batch_size_per_rank,
                            "seq_len": args.seq_len,
                            "total_tokens_per_step": world * args.batch_size_per_rank * args.seq_len,
                            "domain_sizes": list(engine.domain_sizes),
                            "redundant_per_layer": args.redundant_per_layer,
                            "expert_backend": args.expert_backend,
                            "adaptive_layer_budgets": adaptive_res.redundant_per_layer,
                        },
                        "results": results,
                    },
                    f,
                    indent=2,
                )
            csv_path = args.out_json[:-5] + ".csv" if args.out_json.endswith(".json") else args.out_json + ".csv"
            _write_csv(csv_path, results)
            print(f"Saved ablation summary -> {args.out_json} & {csv_path}", flush=True)

    if args.run_pareto:
        pareto_rows: list[dict[str, Any]] = []
        engine.apply_placement(base_map, routing_mode="none")
        _, base_m = _collect_telemetry_and_time(engine, hidden, False, args.warmup, args.iters, runtime)
        base_ms_p = base_m["step_ms"]
        base_cross_p = base_m["cross_domain_ratio"]
        base_vram_p = base_m["peak_mem_gb"]
        expert_gb_per_slot_all_layers = (
            cfg.num_hidden_layers * (3 * cfg.hidden_size * cfg.moe_intermediate_size * 2) / (1024.0 ** 3)
        )
        if rank == 0:
            print(
                f"\n=== Pareto Redundancy Sweep (Baseline Step={base_ms_p:.2f}ms, Cross={base_cross_p*100:.2f}%, VRAM={base_vram_p:.2f}GB) ===",
                flush=True,
            )
        for red in [0, 8, 16, 32, 64]:
            slots_gpu = (cfg.num_experts + red) // world
            extra_slots_gpu = red // world
            theo_extra_vram_gb = extra_slots_gpu * expert_gb_per_slot_all_layers
            for policy_name in ["topo_eplb_static", "topo_eplb_craft"]:
                if red == 0 and policy_name == "topo_eplb_craft":
                    p_map = TopologyAwareEplbPolicy.rebalance_experts(
                        weight=load_weights, num_replicas=cfg.num_experts, num_groups=1, num_nodes=1, num_ranks=world, domain_sizes=engine.domain_sizes
                    )
                elif policy_name == "topo_eplb_static":
                    p_map = TopologyAwareEplbPolicy.rebalance_experts(
                        weight=load_weights, num_replicas=cfg.num_experts + red, num_groups=1, num_nodes=1, num_ranks=world, domain_sizes=engine.domain_sizes
                    )
                else:
                    ar = rebalance_experts_adaptive(
                        weight=load_weights,
                        total_redundant_slots=red * cfg.num_hidden_layers,
                        num_ranks=world,
                        domain_sizes=engine.domain_sizes,
                        max_redundant_per_layer=min(cfg.num_experts, red * 2),
                    )
                    p_map = ar.physical_to_logical_maps
                engine.apply_placement(p_map, routing_mode="locality_cap")
                _, pm = _collect_telemetry_and_time(engine, hidden, False, args.warmup, args.iters, runtime)
                prow = {
                    "policy": policy_name,
                    "redundant_per_layer": red,
                    "slots_per_gpu": slots_gpu,
                    "extra_weight_vram_gb_per_gpu": round(theo_extra_vram_gb, 3),
                    "measured_extra_vram_gb": round(max(pm["peak_mem_gb"] - base_vram_p, 0.0), 3),
                    **pm,
                    "cross_switch_reduction_pct": round((1.0 - pm["cross_domain_ratio"] / max(base_cross_p, 1e-9)) * 100.0, 2),
                    "speedup_vs_baseline": round(base_ms_p / max(pm["step_ms"], 1e-6), 4),
                }
                pareto_rows.append(prow)
                if rank == 0:
                    print(
                        f"[Pareto {policy_name:<16} red={red:2d} E={slots_gpu:2d}] +VRAM={prow['extra_weight_vram_gb_per_gpu']:.2f}GB (Peak={prow['peak_mem_gb']:.2f}GB) | "
                        f"Step={prow['step_ms']:7.2f}ms ({prow['speedup_vs_baseline']:.3f}x) | Tok/s={prow['throughput_tok_s']:8.1f} | "
                        f"Cross={prow['cross_domain_ratio']*100:5.2f}% (-{prow['cross_switch_reduction_pct']:5.2f}%) | Max/Mean={prow['rank_max_over_mean']:.3f}",
                        flush=True,
                    )
        if rank == 0 and args.pareto_out_json:
            out_dir = os.path.dirname(args.pareto_out_json)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(args.pareto_out_json, "w", encoding="utf-8") as f:
                json.dump({"baseline": base_m, "pareto": pareto_rows}, f, indent=2)
            p_csv = args.pareto_out_json[:-5] + ".csv" if args.pareto_out_json.endswith(".json") else args.pareto_out_json + ".csv"
            _write_csv(p_csv, pareto_rows)
            print(f"Saved Pareto sweep -> {args.pareto_out_json} & {p_csv}", flush=True)

    if args.run_migration and args.drift_json and os.path.isfile(args.drift_json):
        with open(args.drift_json, encoding="utf-8") as f:
            drift = json.load(f)
        wa = torch.tensor(drift["domain_a"]["layer_expert_counts"], dtype=torch.float32)[: cfg.num_hidden_layers]
        wb = torch.tensor(drift["domain_b"]["layer_expert_counts"], dtype=torch.float32)[: cfg.num_hidden_layers]
        n_rep = cfg.num_experts + args.redundant_per_layer
        old_map = TopologyAwareEplbPolicy.rebalance_experts(
            wa, n_rep, 1, 1, world, domain_sizes=engine.domain_sizes
        )
        new_unaligned = TopologyAwareEplbPolicy.rebalance_experts(
            wb, n_rep, 1, 1, world, domain_sizes=engine.domain_sizes, minimize_migration=False
        )
        new_hungarian = TopologyAwareEplbPolicy.rebalance_experts(
            wb, n_rep, 1, 1, world, old_global_expert_indices=old_map, domain_sizes=engine.domain_sizes, minimize_migration=True
        )

        ids_b, _ = build_mixed_domain_token_batch(
            tokenizer=tokenizer,
            batch_size=args.batch_size_per_rank,
            seq_len=args.seq_len,
            vocab_size=cfg.vocab_size,
            domain_mix={"zh": 0.5, "en": 0.5},
            seed=7777 + rank * 19,
        )
        hidden_b = engine.embed(ids_b)

        engine.apply_placement(base_map, routing_mode="none")
        _, domb_base = _collect_telemetry_and_time(engine, hidden_b, False, args.warmup, args.iters, runtime)
        engine.apply_placement(old_map, routing_mode="locality_cap")
        _, domb_stale = _collect_telemetry_and_time(engine, hidden_b, False, args.warmup, args.iters, runtime)
        engine.apply_placement(new_hungarian, routing_mode="locality_cap")
        _, domb_rebal = _collect_telemetry_and_time(engine, hidden_b, False, args.warmup, args.iters, runtime)

        saving_vs_stale_ms = max(domb_stale["step_ms"] - domb_rebal["step_ms"], 1e-6)
        saving_vs_base_ms = max(domb_base["step_ms"] - domb_rebal["step_ms"], 1e-6)

        mig_rows: list[dict[str, Any]] = []
        for strat_name, target_map, reuse_local in [
            ("naive_no_slot_reuse", new_unaligned, False),
            ("unaligned_local_reuse", new_unaligned, True),
            ("hungarian_slot_reuse", new_hungarian, True),
        ]:
            engine.apply_placement(old_map, routing_mode="locality_cap")
            mstats = _execute_mccl_weight_migration(
                engine=engine,
                old_map=old_map,
                new_map=target_map,
                reuse_local=reuse_local,
                chunk_layers=8,
            )
            analytic_m = compute_migration_stats(old_map, target_map, world, domain_sizes=engine.domain_sizes)
            row_m = {
                "strategy": strat_name,
                **mstats,
                "analytic_same_slot_preserved": int(analytic_m["same_slot_preserved"]),
                "analytic_same_gpu_retained": int(analytic_m["same_gpu_retained"]),
                "domb_baseline_ms": domb_base["step_ms"],
                "domb_stale_ms": domb_stale["step_ms"],
                "domb_rebalanced_ms": domb_rebal["step_ms"],
                "saving_vs_stale_ms": round(domb_stale["step_ms"] - domb_rebal["step_ms"], 3),
                "saving_vs_baseline_ms": round(domb_base["step_ms"] - domb_rebal["step_ms"], 3),
                "breakeven_steps_vs_stale": round(mstats["migration_ms"] / saving_vs_stale_ms, 1),
                "breakeven_steps_vs_baseline": round(mstats["migration_ms"] / saving_vs_base_ms, 1),
            }
            mig_rows.append(row_m)
            if rank == 0:
                print(
                    f"[Migration {strat_name:<22}] Time={row_m['migration_ms']:7.2f} ms | "
                    f"SameSlot={row_m['same_slot_preserved']:4d} ({row_m['same_slot_ratio']*100:5.2f}%) | "
                    f"LocalD2D={row_m['local_d2d_copies']:4d} | MCCL={row_m['mccl_transferred_experts']:4d} ({row_m['mccl_transferred_gb']:.2f} GB, {row_m['effective_cluster_bw_gbs']:.1f} GB/s) | "
                    f"BreakEven={row_m['breakeven_steps_vs_stale']:.1f} steps (vs stale) / {row_m['breakeven_steps_vs_baseline']:.1f} (vs base) | WDiff={row_m['weight_verify_max_abs_diff']}",
                    flush=True,
                )
        if rank == 0 and args.migration_out_json:
            out_dir = os.path.dirname(args.migration_out_json)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(args.migration_out_json, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "domain_b_steady_state": {
                            "baseline": domb_base,
                            "stale_domain_a": domb_stale,
                            "rebalanced_domain_b": domb_rebal,
                        },
                        "strategies": mig_rows,
                    },
                    f,
                    indent=2,
                )
            m_csv = args.migration_out_json[:-5] + ".csv" if args.migration_out_json.endswith(".json") else args.migration_out_json + ".csv"
            _write_csv(m_csv, mig_rows)
            print(f"Saved migration benchmark -> {args.migration_out_json} & {m_csv}", flush=True)

    if args.profile:
        prof_cfg = {c[0]: c for c in configs}[args.profile_mode]
        _, placement, routing_mode, use_tbo = prof_cfg
        engine.apply_placement(placement, routing_mode=routing_mode)
        for _ in range(args.warmup):
            _ = engine.forward_inference(hidden, use_tbo=use_tbo, telemetry=None)
        runtime.synchronize()
        export_kineto_trace_and_maybe_exit(
            step_fn=lambda: engine.forward_inference(hidden, use_tbo=use_tbo, telemetry=None),
            runtime=runtime,
            trace_dir=args.trace_dir,
            tag=f"qwen3_30b_{args.profile_mode}",
            rank=rank,
            active_steps=2,
            safe_exit=True,
            exact_gz_path=args.exact_trace_path,
        )

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
