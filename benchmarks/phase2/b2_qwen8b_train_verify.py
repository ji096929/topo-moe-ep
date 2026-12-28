#!/usr/bin/env python3
"""B2 Step 2: 36-Layer Qwen3-8B 8-GPU FSDP2 vs 2x4 HSDP MCCL Protocol Verification."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys
import time
from collections import Counter

import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, "/root/topo-moe-ep/src")
from topo_moe_ep.fsdp_dcp_audit import (
    Qwen3DenseConfig,
    build_sharded_qwen8b,
    deterministic_batch,
    profile_fsdp_steady_state,
)
from topo_moe_ep.moe_ep8_engine import DeviceRuntime, init_distributed


def run_bench(args: argparse.Namespace) -> None:
    runtime = DeviceRuntime()
    rank, world, _, device = init_distributed(runtime, need_cpu_backend=False)
    cfg = Qwen3DenseConfig(num_hidden_layers=args.num_layers)

    if args.profile_trace:
        profile_fsdp_steady_state(
            parallel_mode=args.mode,
            cfg=cfg,
            runtime=runtime,
            rank=rank,
            world_size=world,
            device=device,
            trace_gz_path=args.profile_trace,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            warmup_steps=args.warmup,
            active_steps=2,
            activation_checkpointing=True,
        )
        return

    model, optimizer = build_sharded_qwen8b(
        cfg=cfg,
        parallel_mode=args.mode,
        runtime=runtime,
        device=device,
        world_size=world,
        seed=1234,
        activation_checkpointing=True,
    )
    total_params = sum(p.numel() for p in model.parameters())
    embed_params = cfg.vocab_size * cfg.hidden_size
    gemm_params = total_params - embed_params

    def _one_step(step_i: int) -> float:
        x_ids, y_ids = deterministic_batch(
            step_i, rank, args.batch_size, args.seq_len, cfg.vocab_size, device
        )
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_ids)
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size).float(), y_ids.reshape(-1))
        loss.backward()
        optimizer.step()
        return float(loss.detach().item())

    for w in range(args.warmup):
        _one_step(-100 - w)
    runtime.synchronize()
    dist.barrier()

    if hasattr(torch, "musa"):
        torch.musa.reset_peak_memory_stats(device)

    step_times_ms: list[float] = []
    losses: list[float] = []
    for s in range(args.steps):
        runtime.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        loss_val = _one_step(s)
        runtime.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1e3
        step_times_ms.append(round(dt_ms, 3))
        losses.append(round(loss_val, 6))

    peak_alloc_gb = torch.musa.max_memory_allocated(device) / (1024**3)
    peak_res_gb = torch.musa.max_memory_reserved(device) / (1024**3)

    if rank == 0:
        mean_step_ms = sum(step_times_ms) / len(step_times_ms)
        tokens_per_step = world * args.batch_size * args.seq_len
        tokens_per_sec = tokens_per_step / (mean_step_ms / 1e3)
        flops_per_token = (
            6.0 * gemm_params
            + 12.0 * cfg.num_hidden_layers * (cfg.num_attention_heads * cfg.head_dim) * args.seq_len
        )
        achieved_tflops = (tokens_per_sec / world) * flops_per_token / 1e12
        mfu_100 = achieved_tflops / 100.0 * 100.0
        mfu_76 = achieved_tflops / 76.26 * 100.0

        rec = {
            "tag": args.tag,
            "parallel_mode": args.mode,
            "world_size": world,
            "num_layers": cfg.num_hidden_layers,
            "total_params": total_params,
            "gemm_params": gemm_params,
            "batch_size_per_rank": args.batch_size,
            "seq_len": args.seq_len,
            "mccl_proto": os.environ.get("MCCL_PROTO", "default"),
            "mccl_algo": os.environ.get("MCCL_ALGO", "default"),
            "mccl_buffsize": os.environ.get("MCCL_BUFFSIZE", "default"),
            "mccl_channels": os.environ.get("MCCL_MIN_NCHANNELS", "default"),
            "steady_steps": args.steps,
            "mean_step_ms": round(mean_step_ms, 3),
            "min_step_ms": round(min(step_times_ms), 3),
            "max_step_ms": round(max(step_times_ms), 3),
            "tokens_per_sec": round(tokens_per_sec, 1),
            "achieved_tflops_per_gpu": round(achieved_tflops, 3),
            "mfu_100tf_pct": round(mfu_100, 2),
            "mfu_76_26tf_pct": round(mfu_76, 2),
            "peak_mem_allocated_gb": round(peak_alloc_gb, 3),
            "peak_mem_reserved_gb": round(peak_res_gb, 3),
            "step_times_ms": step_times_ms,
            "mean_loss": round(sum(losses) / len(losses), 6),
        }
        print(
            f"[{args.tag} | {args.mode}] Step={mean_step_ms:.2f}ms ({tokens_per_sec:.1f} tok/s) "
            f"MFU={mfu_100:.2f}%@100TF / {mfu_76:.2f}%@76.26TF "
            f"PeakMem={peak_alloc_gb:.2f}GB (res {peak_res_gb:.2f}GB)",
            flush=True,
        )
        os.makedirs(os.path.dirname(args.out_jsonl), exist_ok=True)
        with open(args.out_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    dist.barrier()
    dist.destroy_process_group()


def _merge_intervals(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    intervals.sort()
    total = 0.0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def _subtract_intervals(
    target: list[tuple[float, float]], subtract: list[tuple[float, float]]
) -> float:
    if not target:
        return 0.0
    target_sorted = sorted(target)
    merged_t: list[tuple[float, float]] = []
    for s, e in target_sorted:
        if merged_t and s <= merged_t[-1][1]:
            merged_t[-1] = (merged_t[-1][0], max(merged_t[-1][1], e))
        else:
            merged_t.append((s, e))
    sub_sorted = sorted(subtract)
    merged_s: list[tuple[float, float]] = []
    for s, e in sub_sorted:
        if merged_s and s <= merged_s[-1][1]:
            merged_s[-1] = (merged_s[-1][0], max(merged_s[-1][1], e))
        else:
            merged_s.append((s, e))

    exposed = 0.0
    j = 0
    for ts, te in merged_t:
        cur = ts
        while j < len(merged_s) and merged_s[j][1] <= ts:
            j += 1
        k = j
        while k < len(merged_s) and merged_s[k][0] < te:
            ss, se = merged_s[k]
            if ss > cur:
                exposed += ss - cur
            cur = max(cur, se)
            if cur >= te:
                break
            k += 1
        if cur < te:
            exposed += te - cur
    return exposed


def parse_trace(path: str) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    events = data.get("traceEvents", [])
    comm_ivs: list[tuple[float, float]] = []
    comp_ivs: list[tuple[float, float]] = []
    all_gpu_ivs: list[tuple[float, float]] = []
    mccl_kernels_ms: Counter = Counter()
    mccl_kernels_cnt: Counter = Counter()
    min_ts, max_ts = float("inf"), float("-inf")

    for e in events:
        if e.get("ph") != "X":
            continue
        cat = str(e.get("cat", "")).lower()
        name = str(e.get("name", ""))
        ts = float(e.get("ts", 0.0))
        dur = float(e.get("dur", 0.0))
        if dur <= 0:
            continue
        is_gpu = (cat in ("kernel", "gpu_memcpy", "gpu_memset", "musa_kernel")) or (
            "mcclkernel" in name.lower()
        )
        if not is_gpu:
            continue
        min_ts = min(min_ts, ts)
        max_ts = max(max_ts, ts + dur)
        all_gpu_ivs.append((ts, ts + dur))
        if "mccl" in name.lower():
            comm_ivs.append((ts, ts + dur))
            mccl_kernels_ms[name] += dur / 1e3
            mccl_kernels_cnt[name] += 1
        else:
            comp_ivs.append((ts, ts + dur))

    wall_ms = (max_ts - min_ts) / 1e3 if max_ts > min_ts else 0.0
    comm_union_ms = _merge_intervals(comm_ivs) / 1e3
    comp_union_ms = _merge_intervals(comp_ivs) / 1e3
    exposed_comm_ms = _subtract_intervals(comm_ivs, comp_ivs) / 1e3
    overlap_ms = max(0.0, comm_union_ms - exposed_comm_ms)

    return {
        "trace_file": path,
        "gpu_wall_2steps_ms": round(wall_ms, 2),
        "per_step_gpu_wall_ms": round(wall_ms / 2.0, 2),
        "comm_union_2steps_ms": round(comm_union_ms, 2),
        "comp_union_2steps_ms": round(comp_union_ms, 2),
        "exposed_mccl_2steps_ms": round(exposed_comm_ms, 2),
        "overlap_ms": round(overlap_ms, 2),
        "exposed_mccl_pct_of_wall": round(100.0 * exposed_comm_ms / wall_ms, 2) if wall_ms > 0 else 0.0,
        "comm_pct_of_wall": round(100.0 * comm_union_ms / wall_ms, 2) if wall_ms > 0 else 0.0,
        "mccl_kernels": [
            {"name": k, "count": mccl_kernels_cnt[k], "total_2steps_ms": round(v, 2)}
            for k, v in mccl_kernels_ms.most_common(10)
        ],
    }


def summarize(args: argparse.Namespace) -> None:
    rows = []
    if os.path.exists(args.out_jsonl):
        with open(args.out_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))

    traces = {}
    for label, p in [
        ("phase1_fsdp2_default_ch28", "/root/autodl-tmp/s4000_project/03_perfetto_traces/qwen8b_fsdp2.json.gz"),
        ("phase1_hsdp2x4_default_ch28", "/root/autodl-tmp/s4000_project/03_perfetto_traces/qwen8b_hsdp2x4.json.gz"),
        ("phase2_fsdp2_simple_ch28", "/root/autodl-tmp/s4000_project/phase2_results/traces/qwen8b_fsdp2_simple.json.gz"),
        ("phase2_hsdp2x4_simple_ch28", "/root/autodl-tmp/s4000_project/phase2_results/traces/qwen8b_hsdp2x4_simple.json.gz"),
    ]:
        if os.path.exists(p):
            traces[label] = parse_trace(p)

    # Attach trace summary to matching rows
    trace_map = {
        ("default_BUFF8M_CH28", "fsdp2"): "phase1_fsdp2_default_ch28",
        ("default_BUFF8M_CH28", "hsdp_2x4"): "phase1_hsdp2x4_default_ch28",
        ("PROTO=Simple_BUFF8M_CH28", "fsdp2"): "phase2_fsdp2_simple_ch28",
        ("PROTO=Simple_BUFF8M_CH28", "hsdp_2x4"): "phase2_hsdp2x4_simple_ch28",
    }
    for r in rows:
        tk = trace_map.get((r["tag"], r["parallel_mode"]))
        if tk and tk in traces:
            tr = traces[tk]
            r["exposed_mccl_pct"] = tr["exposed_mccl_pct_of_wall"]
            r["top_mccl_kernel"] = tr["mccl_kernels"][0]["name"] if tr["mccl_kernels"] else "none"
        else:
            r["exposed_mccl_pct"] = None
            r["top_mccl_kernel"] = ""

    out_json = args.out_json
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"runs": rows, "traces": traces}, f, indent=2)

    out_csv = out_json.replace(".json", ".csv")
    fields = [
        "tag", "parallel_mode", "world_size", "num_layers", "mccl_proto", "mccl_buffsize",
        "mccl_channels", "mean_step_ms", "tokens_per_sec", "achieved_tflops_per_gpu",
        "mfu_100tf_pct", "mfu_76_26tf_pct", "peak_mem_allocated_gb", "peak_mem_reserved_gb",
        "exposed_mccl_pct", "top_mccl_kernel",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print("=== B2 QWEN3-8B SUMMARY ===")
    for r in rows:
        print(
            f"  {r['tag']:<26} {r['parallel_mode']:<9} Step={r['mean_step_ms']:7.2f}ms "
            f"Tok/s={r['tokens_per_sec']:7.1f} MFU={r['mfu_100tf_pct']:5.2f}%/{r['mfu_76_26tf_pct']:5.2f}% "
            f"Peak={r['peak_mem_allocated_gb']:.2f}GB ExpMCCL={r['exposed_mccl_pct']}%"
        )
    print("\n=== PERFETTO TRACE KERNEL ATTRIBUTION ===")
    for k, tr in traces.items():
        print(f"  {k}: 2-step wall={tr['gpu_wall_2steps_ms']}ms, exposed_mccl={tr['exposed_mccl_pct_of_wall']}%")
        for kn in tr["mccl_kernels"][:4]:
            print(f"    - {kn['name']} (cnt={kn['count']}, 2step_ms={kn['total_2steps_ms']})")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--mode", choices=["fsdp2", "hsdp_2x4"], default="fsdp2")
    p.add_argument("--tag", default="default_BUFF8M_CH28")
    p.add_argument("--num-layers", type=int, default=36)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--profile-trace", default=None)
    p.add_argument("--out-jsonl", default="/root/autodl-tmp/s4000_project/phase2_results/csv/qwen8b_mccl_proto_runs.jsonl")
    p.add_argument("--out-json", default="/root/autodl-tmp/s4000_project/phase2_results/csv/qwen8b_mccl_proto_comparison.json")
    args = p.parse_args()
    if args.summarize:
        summarize(args)
    else:
        run_bench(args)


if __name__ == "__main__":
    main()
