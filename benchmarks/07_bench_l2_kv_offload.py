#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Part 2A Benchmark: 985 GB Host RAM L2 KV Cache Offload vs Recompute Crossover.

Evaluates on both CPU smoke mode (``--device cpu --smoke``) and 1/4/8-GPU MTT S4000
(``torchrun --nproc_per_node=8 benchmarks/07_bench_l2_kv_offload.py``):

  Experiment 1 (Micro + Roofline Crossover + Multi-GPU Contention Scaling):
    - Real BF16/FP32 Transformer (Qwen3-8B) and Sparse Top-8 MoE (Qwen3-30B-A3B)
      prefill compute kernels (GQA + QK-Norm + RoPE + chunked causal SDPA +
      SwiGLU / Top-8 MoE FFN — zero synthetic sleeps).
    - Sweeps ``seq_len in {512, 1024, 2048, 4096, 8192, 16384, 32768}`` measuring:
        * Full Prefill Recompute TTFT (strong GPU baseline when L1 evicted)
        * Synchronous L2 Host RAM Restore + Suffix Prefill TTFT
        * Async Layer-Pipelined L2 Restore overlapped with Suffix Prefill TTFT
        * Exact bitwise KV roundtrip equivalence (``MaxAbsDiff == 0.0``)
    - Multi-GPU Host Contention Scaling (``1 GPU`` vs ``4 GPUs same Switch`` vs
      ``8 GPUs dual Switch``) restoring concurrently from pageable host RAM
      through a strictly bounded ``<= 256 MiB/GPU`` pinned ring buffer, revealing
      true PCIe 5.0 uplink / NUMA-0 DDR5 saturation knees and contended crossover.

  Experiment 2 (Multi-Turn Agent/RAG Shared-Prefix Eviction Replay):
    - Replays deterministic multi-turn Agent/RAG sessions whose shared prefix
      KV working set exceeds GPU L1 HBM capacity by 4x while fitting easily in
      Host RAM L2.
    - Compares ``gpu_prefix_cache_only`` vs ``l2_cpu_offload_sync`` vs
      ``l2_cpu_offload_async_prefetch`` on identical seeded turn traces.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from topo_moe_ep.l2_kv_offload import (
    GPUKVCacheL1Pool,
    HostL2KVCachePool,
    KVPrefillBenchmarkModel,
    ModelKVSpec,
    PinnedRingBuffer,
    compute_kv_bytes_per_token,
    compute_kv_total_bytes,
    compute_prefill_flops,
    compute_prefix_hash,
    estimate_crossover_tokens,
    get_model_kv_spec,
    verify_kv_bitwise_equal,
)
from topo_moe_ep.moe_ep8_engine import DeviceRuntime, init_distributed


def _pct(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0


def _write_csv(rows: list[dict[str, Any]], path: str) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _empty_device_cache(runtime: DeviceRuntime) -> None:
    gc.collect()
    if runtime.device_type == "musa" and hasattr(torch, "musa"):
        torch.musa.empty_cache()
    elif runtime.device_type == "cuda":
        torch.cuda.empty_cache()


def _resolve_dtype(device_type: str, dtype_arg: str) -> torch.dtype:
    if dtype_arg == "auto":
        return torch.bfloat16 if device_type in ("musa", "cuda") else torch.float32
    mapping = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if dtype_arg not in mapping:
        raise ValueError(f"Unsupported dtype {dtype_arg!r}")
    return mapping[dtype_arg]


# ---------------------------------------------------------------------------
# Experiment 1A: Single-GPU Roofline Crossover Sweep (Recompute vs Sync vs Async)
# ---------------------------------------------------------------------------


def run_crossover_sweep(
    models: list[str],
    seq_lens: list[int],
    suffix_len: int,
    runtime: DeviceRuntime,
    device: torch.device,
    dtype: torch.dtype,
    ring: PinnedRingBuffer,
    l2_host_budget_bytes: int,
    unique_weight_layers: int,
    num_layers_override: int | None,
    attn_chunk_size: int,
    warmup: int,
    iters: int,
    prefetch_depth: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Measure full recompute vs sync L2 restore vs async layer-pipelined restore."""
    rows: list[dict[str, Any]] = []
    roofline_summaries: dict[str, Any] = {}
    dtype_bytes = torch.tensor([], dtype=dtype).element_size()

    for model_name in models:
        spec = get_model_kv_spec(
            model_name,
            num_layers_override=num_layers_override,
            dtype_bytes=dtype_bytes,
        )
        print(
            f"\n[Exp1A Crossover] Model={spec.name} (L={spec.num_layers}, "
            f"H={spec.hidden_size}, Q={spec.num_q_heads}, KV={spec.num_kv_heads}, "
            f"MoE={spec.is_moe}, KV={compute_kv_bytes_per_token(spec)/1024:.1f} KiB/tok, "
            f"unique_weight_layers={min(unique_weight_layers, spec.num_layers)})",
            flush=True,
        )
        model = KVPrefillBenchmarkModel(
            spec=spec,
            device=device,
            dtype=dtype,
            unique_weight_layers=unique_weight_layers,
            attn_chunk_size=attn_chunk_size,
            seed=2026,
        )
        l2_pool = HostL2KVCachePool(ring_buffer=ring, max_host_bytes=l2_host_budget_bytes)

        measured_tflops_samples: list[float] = []
        measured_restore_gbs_samples: list[float] = []

        for seq_len in seq_lens:
            kv_bytes = compute_kv_total_bytes(spec, seq_len=seq_len, batch_size=1)
            if kv_bytes > l2_host_budget_bytes:
                print(
                    f"  [SKIP] seq_len={seq_len}: KV {kv_bytes/1e9:.2f} GB > L2 budget",
                    flush=True,
                )
                continue

            prefix_key = compute_prefix_hash(f"{spec.name}_seq_{seq_len}")
            torch.manual_seed(1000 + seq_len)
            prefix_hidden = torch.randn(1, seq_len, spec.hidden_size, device=device, dtype=dtype)
            suffix_hidden = torch.randn(1, suffix_len, spec.hidden_size, device=device, dtype=dtype)
            full_hidden = torch.cat([prefix_hidden, suffix_hidden], dim=1)

            # Warmup & produce canonical prefix KV
            for _ in range(max(warmup, 1)):
                _, orig_k, orig_v = model.prefill_full(prefix_hidden)
                runtime.synchronize()

            # Measure D2H offload to Host RAM L2
            l2_pool.clear()
            offload_m = l2_pool.offload_sync(prefix_key, orig_k, orig_v)

            # Pre-allocate reusable GPU KV target buffers (eliminates allocator jitter)
            dst_k = [torch.empty_like(t) for t in orig_k]
            dst_v = [torch.empty_like(t) for t in orig_v]

            # Warmup sync & async paths
            for _ in range(max(warmup, 1)):
                l2_pool.restore_sync(prefix_key, device=device, target_k_layers=dst_k, target_v_layers=dst_v)
                out_sync_ref = model.prefill_suffix_with_kv(suffix_hidden, dst_k, dst_v)
                runtime.synchronize()

            # Verify bitwise KV equivalence for sync restore
            eq_sync = verify_kv_bitwise_equal(orig_k, orig_v, dst_k, dst_v)

            # Zero out target buffers before async pipelined check so stale values cannot mask bugs
            for t in dst_k:
                t.zero_()
            for t in dst_v:
                t.zero_()

            def _layer_fn(
                l_idx: int,
                h: torch.Tensor,
                k_l: torch.Tensor,
                v_l: torch.Tensor,
            ) -> torch.Tensor:
                return model.forward_layer_with_prefix_kv(l_idx, h, k_l, v_l)

            out_async_ref, _, _, _ = l2_pool.restore_async_layer_pipelined(
                prefix_key,
                layer_compute_fn=_layer_fn,
                initial_hidden=suffix_hidden,
                device=device,
                prefetch_depth=prefetch_depth,
                target_k_layers=dst_k,
                target_v_layers=dst_v,
            )
            eq_async = verify_kv_bitwise_equal(orig_k, orig_v, dst_k, dst_v)
            suffix_out_diff = float(
                (out_sync_ref.float() - out_async_ref.float()).abs().max().item()
            )
            if not (eq_sync["bitwise_exact"] and eq_async["bitwise_exact"]):
                raise AssertionError(
                    f"KV bitwise equivalence failed for {spec.name} S={seq_len}: "
                    f"sync={eq_sync}, async={eq_async}"
                )

            # --- Timed measurements ---
            recompute_full_ms_list: list[float] = []
            suffix_only_ms_list: list[float] = []
            restore_sync_only_ms_list: list[float] = []
            restore_sync_total_ms_list: list[float] = []
            restore_async_total_ms_list: list[float] = []

            for _ in range(max(iters, 1)):
                # 1. Strong Baseline: Full Prefill Recompute (prefix + suffix)
                runtime.synchronize()
                t0 = time.perf_counter()
                _, _tmp_k, _tmp_v = model.prefill_full(full_hidden)
                runtime.synchronize()
                recompute_full_ms_list.append((time.perf_counter() - t0) * 1e3)
                del _tmp_k, _tmp_v

                # 2. L1 Hit Reference: Suffix Prefill Only (KV already in GPU HBM)
                runtime.synchronize()
                t0 = time.perf_counter()
                _ = model.prefill_suffix_with_kv(suffix_hidden, orig_k, orig_v)
                runtime.synchronize()
                suffix_only_ms_list.append((time.perf_counter() - t0) * 1e3)

                # 3. Sync L2 Restore + Suffix Prefill
                runtime.synchronize()
                t0 = time.perf_counter()
                _, _, m_rs = l2_pool.restore_sync(
                    prefix_key, device=device, target_k_layers=dst_k, target_v_layers=dst_v
                )
                t_after_rs = time.perf_counter()
                _ = model.prefill_suffix_with_kv(suffix_hidden, dst_k, dst_v)
                runtime.synchronize()
                t_end_rs = time.perf_counter()
                restore_sync_only_ms_list.append((t_after_rs - t0) * 1e3)
                restore_sync_total_ms_list.append((t_end_rs - t0) * 1e3)

                # 4. Async Layer-Pipelined L2 Restore overlapped with Suffix Prefill
                _, _, _, m_ra = l2_pool.restore_async_layer_pipelined(
                    prefix_key,
                    layer_compute_fn=_layer_fn,
                    initial_hidden=suffix_hidden,
                    device=device,
                    prefetch_depth=prefetch_depth,
                    target_k_layers=dst_k,
                    target_v_layers=dst_v,
                )
                restore_async_total_ms_list.append(m_ra.total_ms)

            recompute_ms = float(np.median(recompute_full_ms_list))
            suffix_only_ms = float(np.median(suffix_only_ms_list))
            restore_sync_only_ms = float(np.median(restore_sync_only_ms_list))
            restore_sync_total_ms = float(np.median(restore_sync_total_ms_list))
            restore_async_total_ms = float(np.median(restore_async_total_ms_list))

            restore_sync_gbs = (kv_bytes / 1e9) / max(restore_sync_only_ms * 1e-3, 1e-9)
            flops_info = compute_prefill_flops(spec, seq_len=seq_len + suffix_len, batch_size=1)
            achieved_tflops = (flops_info["total_flops"] / 1e12) / max(recompute_ms * 1e-3, 1e-9)
            if seq_len >= 2048:
                measured_tflops_samples.append(achieved_tflops)
                measured_restore_gbs_samples.append(restore_sync_gbs)

            overlap_gain_pct = (
                100.0 * (restore_sync_total_ms - restore_async_total_ms) / max(restore_sync_total_ms, 1e-9)
            )
            speedup_sync = recompute_ms / max(restore_sync_total_ms, 1e-9)
            speedup_async = recompute_ms / max(restore_async_total_ms, 1e-9)
            winner = (
                "l2_async_pipelined"
                if restore_async_total_ms < min(recompute_ms, restore_sync_total_ms)
                else ("l2_sync" if restore_sync_total_ms < recompute_ms else "recompute")
            )

            row = {
                "model": spec.name,
                "num_layers": spec.num_layers,
                "unique_weight_layers": model.unique_weight_layers,
                "seq_len": seq_len,
                "suffix_len": suffix_len,
                "kv_bytes": kv_bytes,
                "kv_mib": round(kv_bytes / (1024.0 * 1024.0), 3),
                "prefill_recompute_ms": round(recompute_ms, 3),
                "l1_hit_suffix_only_ms": round(suffix_only_ms, 3),
                "offload_sync_ms": round(offload_m.elapsed_ms, 3),
                "offload_gbs": round(offload_m.effective_gbs, 3),
                "restore_sync_only_ms": round(restore_sync_only_ms, 3),
                "restore_sync_gbs": round(restore_sync_gbs, 3),
                "restore_sync_plus_suffix_ms": round(restore_sync_total_ms, 3),
                "restore_async_pipelined_ms": round(restore_async_total_ms, 3),
                "pipelined_overlap_gain_pct": round(overlap_gain_pct, 2),
                "speedup_sync_vs_recompute": round(speedup_sync, 3),
                "speedup_async_vs_recompute": round(speedup_async, 3),
                "achieved_prefill_tflops": round(achieved_tflops, 3),
                "pinned_peak_mib": round(ring.peak_pinned_bytes / (1024.0 * 1024.0), 2),
                "kv_sync_max_abs_diff": eq_sync["max_abs_diff"],
                "kv_async_max_abs_diff": eq_async["max_abs_diff"],
                "suffix_out_sync_vs_async_max_abs_diff": round(suffix_out_diff, 8),
                "bitwise_exact": bool(eq_sync["bitwise_exact"] and eq_async["bitwise_exact"]),
                "winner": winner,
            }
            rows.append(row)
            print(
                f"  S={seq_len:>5} (+{suffix_len}) | KV={row['kv_mib']:7.1f} MiB | "
                f"Recomp={recompute_ms:7.2f}ms | L1Hit={suffix_only_ms:6.2f}ms | "
                f"L2Sync={restore_sync_total_ms:6.2f}ms ({restore_sync_gbs:5.1f} GB/s) | "
                f"L2Async={restore_async_total_ms:6.2f}ms (overlap={overlap_gain_pct:+5.1f}%) | "
                f"Speedup={speedup_async:5.2f}x | Diff=0.0",
                flush=True,
            )

            # Free large sequence tensors promptly
            del orig_k, orig_v, dst_k, dst_v, prefix_hidden, suffix_hidden, full_hidden
            l2_pool.clear()
            _empty_device_cache(runtime)

        eff_tflops = float(np.median(measured_tflops_samples)) if measured_tflops_samples else 1.0
        eff_gbs = float(np.median(measured_restore_gbs_samples)) if measured_restore_gbs_samples else 1.0
        est = estimate_crossover_tokens(
            spec,
            effective_tflops=max(eff_tflops, 1e-4),
            effective_restore_gbs=max(eff_gbs, 1e-4),
        )
        roofline_summaries[spec.name] = est.to_dict()

        del model
        _empty_device_cache(runtime)

    return rows, roofline_summaries


# ---------------------------------------------------------------------------
# Experiment 1B: Multi-GPU Concurrent Host Restore Contention Sweep (1 / 4 / 8)
# ---------------------------------------------------------------------------


def run_multi_gpu_contention_sweep(
    models: list[str],
    seq_lens: list[int],
    runtime: DeviceRuntime,
    device: torch.device,
    dtype: torch.dtype,
    ring: PinnedRingBuffer,
    rank: int,
    world_size: int,
    num_layers_override: int | None,
    iters: int,
) -> list[dict[str, Any]]:
    """Measure 1-GPU vs 4-GPU (same switch) vs 8-GPU (dual switch) concurrent host restore."""
    dtype_bytes = torch.tensor([], dtype=dtype).element_size()

    if world_size >= 8:
        configs = [
            ("1_gpu_isolated", [0]),
            ("4_gpu_same_switch", [0, 1, 2, 3]),
            ("8_gpu_dual_switch", list(range(8))),
        ]
    elif world_size >= 4:
        configs = [
            ("1_gpu_isolated", [0]),
            ("4_gpu_same_switch", [0, 1, 2, 3]),
        ]
    else:
        configs = [("1_gpu_isolated", [0])]

    subgroups: dict[str, Any] = {}
    if dist.is_initialized():
        for tag, active_ranks in configs:
            if len(active_ranks) == world_size:
                subgroups[tag] = dist.group.WORLD
            elif len(active_ranks) > 1:
                subgroups[tag] = dist.new_group(ranks=active_ranks)
            else:
                subgroups[tag] = None

    rows: list[dict[str, Any]] = []
    for model_name in models:
        spec = get_model_kv_spec(
            model_name,
            num_layers_override=num_layers_override,
            dtype_bytes=dtype_bytes,
        )
        for seq_len in seq_lens:
            kv_bytes = compute_kv_total_bytes(spec, seq_len=seq_len, batch_size=1)
            layer_shape = (1, spec.num_kv_heads, seq_len, spec.head_dim)
            l2_pool = HostL2KVCachePool(ring_buffer=ring, max_host_bytes=max(kv_bytes * 2, 64 * 1024 * 1024))
            prefix_key = compute_prefix_hash(f"contend_{spec.name}_s{seq_len}_r{rank}")

            # Each rank prepares its own host KV entry and destination GPU buffers
            torch.manual_seed(777 + rank)
            src_k = [torch.randn(layer_shape, device=device, dtype=dtype) for _ in range(spec.num_layers)]
            src_v = [torch.randn(layer_shape, device=device, dtype=dtype) for _ in range(spec.num_layers)]
            l2_pool.offload_sync(prefix_key, src_k, src_v)
            dst_k = [torch.empty_like(t) for t in src_k]
            dst_v = [torch.empty_like(t) for t in src_v]
            del src_k, src_v
            _empty_device_cache(runtime)

            baseline_1gpu_gbs: float | None = None

            for tag, active_ranks in configs:
                if dist.is_initialized():
                    dist.barrier()
                is_active = rank in active_ranks
                subg = subgroups.get(tag)

                # Warmup 1 pass
                if is_active:
                    if subg is not None:
                        dist.barrier(group=subg)
                    l2_pool.restore_sync(prefix_key, device=device, target_k_layers=dst_k, target_v_layers=dst_v)
                    runtime.synchronize()

                restore_ms_samples: list[float] = []
                offload_ms_samples: list[float] = []
                for _ in range(max(iters, 1)):
                    if is_active:
                        if subg is not None:
                            dist.barrier(group=subg)
                        runtime.synchronize()
                        t0 = time.perf_counter()
                        l2_pool.restore_sync(
                            prefix_key, device=device, target_k_layers=dst_k, target_v_layers=dst_v
                        )
                        runtime.synchronize()
                        restore_ms_samples.append((time.perf_counter() - t0) * 1e3)

                        if subg is not None:
                            dist.barrier(group=subg)
                        runtime.synchronize()
                        t1 = time.perf_counter()
                        l2_pool.offload_sync(prefix_key, dst_k, dst_v, overwrite=True)
                        runtime.synchronize()
                        offload_ms_samples.append((time.perf_counter() - t1) * 1e3)

                local_rest = float(np.median(restore_ms_samples)) if restore_ms_samples else 0.0
                local_off = float(np.median(offload_ms_samples)) if offload_ms_samples else 0.0

                if dist.is_initialized():
                    gathered_rest: list[float] = [0.0] * world_size
                    gathered_off: list[float] = [0.0] * world_size
                    dist.all_gather_object(gathered_rest, local_rest)
                    dist.all_gather_object(gathered_off, local_off)
                else:
                    gathered_rest = [local_rest]
                    gathered_off = [local_off]

                if rank == 0:
                    active_rest = [gathered_rest[r] for r in active_ranks]
                    active_off = [gathered_off[r] for r in active_ranks]
                    n_act = len(active_ranks)
                    max_rest_ms = max(active_rest)
                    mean_rest_ms = float(np.mean(active_rest))
                    max_off_ms = max(active_off)

                    per_gpu_restore_gbs = (kv_bytes / 1e9) / max(mean_rest_ms * 1e-3, 1e-9)
                    agg_restore_gbs = (n_act * kv_bytes / 1e9) / max(max_rest_ms * 1e-3, 1e-9)
                    agg_offload_gbs = (n_act * kv_bytes / 1e9) / max(max_off_ms * 1e-3, 1e-9)

                    if baseline_1gpu_gbs is None:
                        baseline_1gpu_gbs = per_gpu_restore_gbs
                    contention_ratio = baseline_1gpu_gbs / max(per_gpu_restore_gbs, 1e-9)
                    scaling_eff = agg_restore_gbs / max(baseline_1gpu_gbs * n_act, 1e-9)

                    row = {
                        "model": spec.name,
                        "seq_len": seq_len,
                        "kv_mib_per_gpu": round(kv_bytes / (1024.0 * 1024.0), 3),
                        "topology_config": tag,
                        "active_gpus": n_act,
                        "restore_ms_min": round(min(active_rest), 3),
                        "restore_ms_mean": round(mean_rest_ms, 3),
                        "restore_ms_max": round(max_rest_ms, 3),
                        "per_gpu_restore_gbs": round(per_gpu_restore_gbs, 3),
                        "aggregate_restore_gbs": round(agg_restore_gbs, 3),
                        "aggregate_offload_gbs": round(agg_offload_gbs, 3),
                        "per_gpu_contention_slowdown_x": round(contention_ratio, 3),
                        "scaling_efficiency": round(scaling_eff, 3),
                        "pinned_peak_mib_per_gpu": round(ring.peak_pinned_bytes / (1024.0 * 1024.0), 2),
                    }
                    rows.append(row)
                    print(
                        f"  [Exp1B Contention | {spec.name} S={seq_len:>5} | {tag:<17}] "
                        f"perGPU={per_gpu_restore_gbs:5.2f} GB/s | agg={agg_restore_gbs:6.2f} GB/s | "
                        f"max_t={max_rest_ms:6.2f}ms | slowdown={contention_ratio:.2f}x",
                        flush=True,
                    )

            del dst_k, dst_v
            l2_pool.clear()
            _empty_device_cache(runtime)

    return rows


# ---------------------------------------------------------------------------
# Experiment 2: Multi-Turn Agent/RAG Shared-Prefix Eviction Replay
# ---------------------------------------------------------------------------


def build_agent_rag_turn_trace(
    num_sessions: int,
    turns_per_session: int,
    l1_slots: int,
    seed: int = 2026,
) -> list[dict[str, int]]:
    """Build deterministic multi-turn Agent/RAG trace with hot + warm session tiers.

    Hot sessions (~20% of sessions, <= max(1, l1_slots // 2)) stay mostly warm
    in GPU L1, while warm sessions rotate across a working set 3x-5x larger than
    GPU L1 capacity so realistic LRU evictions occur on revisits.
    """
    rng = np.random.default_rng(seed)
    n_hot = max(1, min(max(1, l1_slots // 2), num_sessions // 5))
    hot_ids = list(range(n_hot))
    warm_ids = list(range(n_hot, num_sessions))

    trace: list[dict[str, int]] = []
    seen_turns = [0] * num_sessions

    # Round-by-round interleaving: each round visits all warm sessions in shuffled
    # order while interspersing hot sessions so hot stays in L1 and warm evicts L1.
    for round_idx in range(turns_per_session):
        warm_order = rng.permutation(warm_ids).tolist() if warm_ids else []
        hot_stride = max(1, len(warm_order) // max(len(hot_ids), 1))
        h_ptr = 0
        for idx, sid in enumerate(warm_order):
            trace.append({"session_id": sid, "turn_idx": seen_turns[sid], "is_hot": 0})
            seen_turns[sid] += 1
            if (idx + 1) % hot_stride == 0 and h_ptr < len(hot_ids):
                h_sid = hot_ids[h_ptr]
                trace.append({"session_id": h_sid, "turn_idx": seen_turns[h_sid], "is_hot": 1})
                seen_turns[h_sid] += 1
                h_ptr += 1
        while h_ptr < len(hot_ids):
            h_sid = hot_ids[h_ptr]
            trace.append({"session_id": h_sid, "turn_idx": seen_turns[h_sid], "is_hot": 1})
            seen_turns[h_sid] += 1
            h_ptr += 1

    return trace


def run_agent_rag_replay(
    models: list[str],
    num_sessions: int,
    l1_slots: int,
    turns_per_session: int,
    prefix_len: int,
    suffix_len: int,
    runtime: DeviceRuntime,
    device: torch.device,
    dtype: torch.dtype,
    ring: PinnedRingBuffer,
    l2_host_budget_bytes: int,
    unique_weight_layers: int,
    num_layers_override: int | None,
    attn_chunk_size: int,
    prefetch_depth: int,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Replay identical multi-turn Agent/RAG turns across L1-only vs L2-sync vs L2-async."""
    rows: list[dict[str, Any]] = []
    dtype_bytes = torch.tensor([], dtype=dtype).element_size()
    trace = build_agent_rag_turn_trace(
        num_sessions=num_sessions,
        turns_per_session=turns_per_session,
        l1_slots=l1_slots,
        seed=seed,
    )

    modes = [
        "gpu_prefix_cache_only",
        "l2_cpu_offload_sync",
        "l2_cpu_offload_async_prefetch",
    ]

    for model_name in models:
        spec = get_model_kv_spec(
            model_name,
            num_layers_override=num_layers_override,
            dtype_bytes=dtype_bytes,
        )
        entry_kv_bytes = compute_kv_total_bytes(spec, seq_len=prefix_len, batch_size=1)
        l1_budget_bytes = entry_kv_bytes * max(l1_slots, 1)
        total_working_set_bytes = entry_kv_bytes * num_sessions
        if total_working_set_bytes > l2_host_budget_bytes:
            raise MemoryError(
                f"Replay working set ({total_working_set_bytes/1e9:.2f} GB) exceeds "
                f"L2 budget ({l2_host_budget_bytes/1e9:.2f} GB)"
            )

        print(
            f"\n[Exp2 Replay] Model={spec.name} | sessions={num_sessions} x {turns_per_session} turns "
            f"(total={len(trace)}) | prefix={prefix_len} + suffix={suffix_len} | "
            f"L1={l1_slots} slots ({l1_budget_bytes/1e9:.2f} GB) vs WorkingSet="
            f"{total_working_set_bytes/1e9:.2f} GB ({num_sessions/max(l1_slots,1):.1f}x oversub)",
            flush=True,
        )

        model = KVPrefillBenchmarkModel(
            spec=spec,
            device=device,
            dtype=dtype,
            unique_weight_layers=unique_weight_layers,
            attn_chunk_size=attn_chunk_size,
            seed=seed,
        )

        # Deterministic per-session input seeds (compact CPU tensors to avoid wasting GPU RAM)
        prefix_keys = [compute_prefix_hash(f"{spec.name}_sess_{sid}_p{prefix_len}") for sid in range(num_sessions)]
        # Reusable scratch hidden tensors filled deterministically per turn
        gen = torch.Generator(device="cpu")

        for mode in modes:
            l2_pool = (
                HostL2KVCachePool(ring_buffer=ring, max_host_bytes=l2_host_budget_bytes)
                if mode != "gpu_prefix_cache_only"
                else None
            )
            l1_pool = GPUKVCacheL1Pool(max_gpu_bytes=l1_budget_bytes, l2_pool=l2_pool)

            ttft_all_ms: list[float] = []
            ttft_revisit_ms: list[float] = []
            l1_hits = 0
            l2_hits = 0
            cold_or_evict_recomputes = 0
            restore_bytes_total = 0
            restore_time_s_total = 0.0
            l2_peak_bytes = 0
            eviction_offload_ms_total = 0.0

            def _layer_fn(
                l_idx: int,
                h: torch.Tensor,
                k_l: torch.Tensor,
                v_l: torch.Tensor,
            ) -> torch.Tensor:
                return model.forward_layer_with_prefix_kv(l_idx, h, k_l, v_l)

            for step_i, ev in enumerate(trace):
                sid = ev["session_id"]
                turn_idx = ev["turn_idx"]
                pkey = prefix_keys[sid]

                gen.manual_seed(seed + sid * 1009 + turn_idx * 17)
                suffix_h = torch.randn(1, suffix_len, spec.hidden_size, generator=gen, dtype=torch.float32).to(
                    device=device, dtype=dtype
                )

                runtime.synchronize()
                t0 = time.perf_counter()

                l1_kv = l1_pool.get(pkey)
                if l1_kv is not None:
                    # GPU L1 prefix cache HIT
                    l1_hits += 1
                    _ = model.prefill_suffix_with_kv(suffix_h, l1_kv[0], l1_kv[1])
                    runtime.synchronize()
                    ttft_ms = (time.perf_counter() - t0) * 1e3
                elif l2_pool is not None and l2_pool.contains(pkey):
                    # GPU L1 miss -> Host RAM L2 HIT
                    l2_hits += 1
                    if mode == "l2_cpu_offload_sync":
                        gpu_k, gpu_v, m_rs = l2_pool.restore_sync(pkey, device=device)
                        _ = model.prefill_suffix_with_kv(suffix_h, gpu_k, gpu_v)
                        runtime.synchronize()
                        ttft_ms = (time.perf_counter() - t0) * 1e3
                        restore_bytes_total += m_rs.total_bytes
                        restore_time_s_total += m_rs.elapsed_ms * 1e-3
                    else:
                        _, gpu_k, gpu_v, m_ra = l2_pool.restore_async_layer_pipelined(
                            pkey,
                            layer_compute_fn=_layer_fn,
                            initial_hidden=suffix_h,
                            device=device,
                            prefetch_depth=prefetch_depth,
                        )
                        ttft_ms = (time.perf_counter() - t0) * 1e3
                        restore_bytes_total += m_ra.total_bytes
                        restore_time_s_total += m_ra.total_ms * 1e-3
                    # Promote restored prefix back into GPU L1 (evicting LRU to L2)
                    _, ev_ms = l1_pool.put(pkey, gpu_k, gpu_v, offload_evicted=True)
                    eviction_offload_ms_total += ev_ms
                else:
                    # Cold miss (or evicted under gpu_prefix_cache_only) -> Full Prefill Recompute
                    cold_or_evict_recomputes += 1
                    gen.manual_seed(seed + sid * 1009)
                    prefix_h = torch.randn(
                        1, prefix_len, spec.hidden_size, generator=gen, dtype=torch.float32
                    ).to(device=device, dtype=dtype)
                    _, k_pref, v_pref = model.prefill_full(prefix_h)
                    _ = model.prefill_suffix_with_kv(suffix_h, k_pref, v_pref)
                    runtime.synchronize()
                    ttft_ms = (time.perf_counter() - t0) * 1e3
                    del prefix_h

                    # Insert into GPU L1 (evicting LRU to Host RAM L2 if L2 enabled)
                    _, ev_ms = l1_pool.put(pkey, k_pref, v_pref, offload_evicted=(l2_pool is not None))
                    eviction_offload_ms_total += ev_ms

                if l2_pool is not None:
                    l2_peak_bytes = max(l2_peak_bytes, l2_pool.used_bytes)

                ttft_all_ms.append(ttft_ms)
                if turn_idx >= 1:
                    ttft_revisit_ms.append(ttft_ms)
                del suffix_h

            total_turns = len(trace)
            revisit_turns = max(len(ttft_revisit_ms), 1)
            eff_restore_gbs = (
                (restore_bytes_total / 1e9) / max(restore_time_s_total, 1e-9)
                if restore_bytes_total > 0
                else 0.0
            )
            row = {
                "model": spec.name,
                "mode": mode,
                "num_sessions": num_sessions,
                "turns_per_session": turns_per_session,
                "total_turns": total_turns,
                "prefix_len": prefix_len,
                "suffix_len": suffix_len,
                "l1_slots": l1_slots,
                "oversubscription_ratio": round(num_sessions / max(l1_slots, 1), 2),
                "l1_hits": l1_hits,
                "l2_hits": l2_hits,
                "recomputes": cold_or_evict_recomputes,
                "l1_hit_rate": round(l1_hits / max(total_turns, 1), 4),
                "l2_hit_rate": round(l2_hits / max(total_turns, 1), 4),
                "revisit_l2_hit_rate": round(l2_hits / revisit_turns, 4),
                "ttft_p50_ms": round(_pct(ttft_all_ms, 50), 3),
                "ttft_p95_ms": round(_pct(ttft_all_ms, 95), 3),
                "ttft_p99_ms": round(_pct(ttft_all_ms, 99), 3),
                "revisit_ttft_p50_ms": round(_pct(ttft_revisit_ms, 50), 3),
                "revisit_ttft_p95_ms": round(_pct(ttft_revisit_ms, 95), 3),
                "revisit_ttft_p99_ms": round(_pct(ttft_revisit_ms, 99), 3),
                "effective_restore_gbs": round(eff_restore_gbs, 3),
                "eviction_offload_total_ms": round(eviction_offload_ms_total, 2),
                "l1_evictions": l1_pool.total_evictions,
                "l2_peak_host_gib": round(l2_peak_bytes / (1024.0**3), 4),
                "pinned_peak_mib": round(ring.peak_pinned_bytes / (1024.0 * 1024.0), 2),
            }
            rows.append(row)
            print(
                f"  [{mode:<29}] L1={row['l1_hit_rate']*100:4.1f}% L2={row['l2_hit_rate']*100:4.1f}% | "
                f"Revisit TTFT P50/P95/P99={row['revisit_ttft_p50_ms']:6.1f}/"
                f"{row['revisit_ttft_p95_ms']:6.1f}/{row['revisit_ttft_p99_ms']:6.1f}ms | "
                f"Restore={eff_restore_gbs:5.1f} GB/s | L2Peak={row['l2_peak_host_gib']:.2f}GiB | "
                f"Pinned={row['pinned_peak_mib']:.1f}MiB",
                flush=True,
            )

            l1_pool.clear()
            if l2_pool is not None:
                l2_pool.clear()
            _empty_device_cache(runtime)

        del model
        _empty_device_cache(runtime)

    return rows


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Part 2A: Host RAM L2 KV Offload vs Prefill Recompute Crossover Benchmark"
    )
    p.add_argument("--device", default="auto", choices=["auto", "musa", "cuda", "cpu"])
    p.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--smoke", action="store_true", help="Fast CPU/local verification preset")
    p.add_argument(
        "--models",
        nargs="+",
        default=["qwen3_8b", "qwen3_30b_a3b"],
        choices=["qwen3_8b", "qwen3_30b_a3b"],
    )
    p.add_argument(
        "--seq-lens",
        nargs="+",
        type=int,
        default=[512, 1024, 2048, 4096, 8192, 16384, 32768],
    )
    p.add_argument(
        "--contention-seq-lens",
        nargs="+",
        type=int,
        default=[4096, 8192, 16384, 32768],
    )
    p.add_argument("--suffix-len", type=int, default=256)
    p.add_argument("--pinned-mb", type=float, default=256.0, help="Per-GPU pinned ring cap (<= 512 MiB)")
    p.add_argument("--ring-slots", type=int, default=4)
    p.add_argument("--memcpy-threads", type=int, default=4)
    p.add_argument("--l2-budget-gb", type=float, default=128.0, help="Pageable Host RAM L2 cap per GPU")
    p.add_argument("--unique-weight-layers", type=int, default=4)
    p.add_argument("--num-layers", type=int, default=None, help="Optional layer count override")
    p.add_argument("--attn-chunk-size", type=int, default=2048)
    p.add_argument("--prefetch-depth", type=int, default=1)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--iters", type=int, default=3)
    # Experiment 2 replay args
    p.add_argument("--skip-replay", action="store_true")
    p.add_argument("--replay-sessions", type=int, default=32)
    p.add_argument("--replay-l1-slots", type=int, default=8)
    p.add_argument("--replay-turns", type=int, default=3)
    p.add_argument("--replay-prefix-len", type=int, default=4096)
    p.add_argument("--replay-suffix-len", type=int, default=256)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output-dir", default="results/s4000_8gpu/phase3_l2_kv")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.smoke:
        args.seq_lens = [64, 128]
        args.contention_seq_lens = [64, 128]
        args.suffix_len = 16
        args.num_layers = 2
        args.unique_weight_layers = 1
        args.pinned_mb = 4.0
        args.ring_slots = 2
        args.memcpy_threads = 2
        args.l2_budget_gb = 2.0
        args.warmup = 1
        args.iters = 1
        args.replay_sessions = 6
        args.replay_l1_slots = 2
        args.replay_turns = 2
        args.replay_prefix_len = 64
        args.replay_suffix_len = 16

    dev_override = None if args.device == "auto" else args.device
    runtime = DeviceRuntime(device_type=dev_override)
    rank, world_size, local_rank, device = init_distributed(runtime)
    dtype = _resolve_dtype(runtime.device_type, args.dtype)

    ring = PinnedRingBuffer(
        device=device,
        runtime=runtime,
        pool_mb=args.pinned_mb,
        num_slots=args.ring_slots,
        memcpy_threads=args.memcpy_threads,
    )
    l2_budget_bytes = int(args.l2_budget_gb * (1024**3))

    try:
        if rank == 0:
            print(
                f"=== 07_bench_l2_kv_offload | device={device} ({runtime.device_type}) | "
                f"world_size={world_size} | dtype={dtype} | pinned_pool={args.pinned_mb} MiB "
                f"({args.ring_slots} slots) ===",
                flush=True,
            )

        # Experiment 1A: Single-GPU Roofline Crossover Sweep (rank 0)
        crossover_rows: list[dict[str, Any]] = []
        roofline_summaries: dict[str, Any] = {}
        if rank == 0:
            crossover_rows, roofline_summaries = run_crossover_sweep(
                models=args.models,
                seq_lens=args.seq_lens,
                suffix_len=args.suffix_len,
                runtime=runtime,
                device=device,
                dtype=dtype,
                ring=ring,
                l2_host_budget_bytes=l2_budget_bytes,
                unique_weight_layers=args.unique_weight_layers,
                num_layers_override=args.num_layers,
                attn_chunk_size=args.attn_chunk_size,
                warmup=args.warmup,
                iters=args.iters,
                prefetch_depth=args.prefetch_depth,
            )
        if dist.is_initialized():
            dist.barrier()

        # Experiment 1B: Multi-GPU Host Contention Scaling (1 / 4 / 8 GPUs)
        contention_rows = run_multi_gpu_contention_sweep(
            models=args.models,
            seq_lens=args.contention_seq_lens,
            runtime=runtime,
            device=device,
            dtype=dtype,
            ring=ring,
            rank=rank,
            world_size=world_size,
            num_layers_override=args.num_layers,
            iters=args.iters,
        )
        if dist.is_initialized():
            dist.barrier()

        # Experiment 2: Multi-Turn Agent/RAG Shared-Prefix Eviction Replay (rank 0)
        replay_rows: list[dict[str, Any]] = []
        if not args.skip_replay and rank == 0:
            replay_rows = run_agent_rag_replay(
                models=args.models,
                num_sessions=args.replay_sessions,
                l1_slots=args.replay_l1_slots,
                turns_per_session=args.replay_turns,
                prefix_len=args.replay_prefix_len,
                suffix_len=args.replay_suffix_len,
                runtime=runtime,
                device=device,
                dtype=dtype,
                ring=ring,
                l2_host_budget_bytes=l2_budget_bytes,
                unique_weight_layers=args.unique_weight_layers,
                num_layers_override=args.num_layers,
                attn_chunk_size=args.attn_chunk_size,
                prefetch_depth=args.prefetch_depth,
                seed=args.seed,
            )

        if rank == 0:
            os.makedirs(args.output_dir, exist_ok=True)
            _write_csv(crossover_rows, os.path.join(args.output_dir, "07_l2_kv_crossover.csv"))
            _write_csv(contention_rows, os.path.join(args.output_dir, "07_l2_kv_multi_gpu_contention.csv"))
            _write_csv(replay_rows, os.path.join(args.output_dir, "07_l2_kv_replay.csv"))

            # Derive contended 8-GPU roofline crossover estimate if 8-GPU data was collected
            contended_roofline: dict[str, Any] = {}
            dtype_bytes = torch.tensor([], dtype=dtype).element_size()
            for m_name in args.models:
                m_cont8 = [
                    r for r in contention_rows
                    if r["model"] == m_name and r["active_gpus"] == max(r2["active_gpus"] for r2 in contention_rows)
                ]
                if m_cont8 and m_name in roofline_summaries:
                    gbs_cont = float(np.median([r["per_gpu_restore_gbs"] for r in m_cont8]))
                    spec = get_model_kv_spec(m_name, num_layers_override=args.num_layers, dtype_bytes=dtype_bytes)
                    contended_roofline[m_name] = estimate_crossover_tokens(
                        spec,
                        effective_tflops=max(roofline_summaries[m_name]["effective_tflops"], 1e-4),
                        effective_restore_gbs=max(gbs_cont, 1e-4),
                    ).to_dict()

            summary = {
                "meta": {
                    "device_type": runtime.device_type,
                    "world_size": world_size,
                    "dtype": str(dtype),
                    "smoke": bool(args.smoke),
                    "pinned_pool_mb_per_gpu": args.pinned_mb,
                    "pinned_peak_mib_per_gpu": round(ring.peak_pinned_bytes / (1024.0 * 1024.0), 2),
                    "ring_slots": args.ring_slots,
                    "memcpy_threads": args.memcpy_threads,
                    "l2_budget_gb_per_gpu": args.l2_budget_gb,
                    "unique_weight_layers": args.unique_weight_layers,
                    "all_bitwise_exact": all(r["bitwise_exact"] for r in crossover_rows),
                },
                "roofline_isolated_1gpu": roofline_summaries,
                "roofline_max_concurrent_gpus": contended_roofline,
                "crossover_rows": crossover_rows,
                "contention_rows": contention_rows,
                "replay_rows": replay_rows,
            }
            out_json = os.path.join(args.output_dir, "07_l2_kv_summary.json")
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            print(f"\n[07 DONE] Saved CSV + JSON artifacts -> {args.output_dir}", flush=True)
    finally:
        ring.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
