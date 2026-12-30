#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""方向 3 专项基准：8 卡双 Switch 拓扑感知 3D 并行（TP×PP×DP 1F1B）与 16K–128K Hybrid USP。

支持一键或分项运行：
1. `--suite 3d`：Qwen3-8B / Qwen3-14B 同构模型下对比：
   - `tp4_pp2_blind`（TP=4 跨双 Switch × PP=2）；
   - `tp4_pp2_topo`（TP=4 锁同 Switch MPB × PP=2 跨 Switch P2P）；
   - `tp2_pp2_dp2_1f1b`（TP=2 × PP=2 × DP=2 标准 3D 并行 1F1B）。
2. `--suite usp`：16K / 32K / 64K / 128K 超长上下文受控消融：
   - `ulysses_8`（全局 8 卡 AlltoAll，撞 16.2 GB/s 跨 Switch 墙）；
   - `ring_8`（8 步 ZigZag Ring Attention）；
   - `hybrid_usp_4x2`（Ulysses=4 锁同 Switch 40.5 GB/s MPB × Ring=2 跨 Switch 异步 KV 交换）。
3. 支持 `--profile-3d` / `--profile-usp` 导出压缩 Perfetto `.trace.json.gz` 并 `os._exit(0)` 安全退出。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from topo_moe_ep.moe_ep8_engine import DeviceRuntime, init_distributed
from topo_moe_ep.parallel_3d_usp import (
    get_qwen3_preset,
    report_to_dict,
    run_3d_parallel_benchmark,
    run_context_parallel_benchmark,
)


def _save_json_csv(rows: list[dict], out_json: str, csv_fields: list[str]) -> None:
    out_dir = os.path.dirname(out_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    csv_path = out_json[:-5] + ".csv" if out_json.endswith(".json") else out_json + ".csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in csv_fields})


def main() -> None:
    parser = argparse.ArgumentParser(description="8 卡双 Switch 3D 并行 & 64K-128K Hybrid USP 基准测试")
    parser.add_argument("--suite", default="both", choices=["3d", "usp", "both"])
    parser.add_argument("--model", default="8b", choices=["8b", "14b"])
    parser.add_argument("--num-layers", type=int, default=None, help="默认使用 8b=36L / 14b=40L")
    # 3D 并行参数
    parser.add_argument(
        "--modes-3d",
        nargs="+",
        default=["tp4_pp2_blind", "tp4_pp2_topo", "tp2_pp2_dp2_1f1b"],
        choices=["tp4_pp2_blind", "tp4_pp2_topo", "tp2_pp2_dp2_1f1b"],
    )
    parser.add_argument("--mbs", type=int, default=1)
    parser.add_argument("--num-microbatches", type=int, default=8, help="总微批数（按 DP 副本均分）")
    parser.add_argument("--seq-len-3d", type=int, default=1024)
    parser.add_argument("--no-activation-checkpointing", action="store_true")
    # USP 上下文并行参数
    parser.add_argument(
        "--modes-usp",
        nargs="+",
        default=["ulysses_8", "ring_8", "hybrid_usp_4x2"],
        choices=["ulysses_8", "ring_8", "hybrid_usp_4x2"],
    )
    parser.add_argument("--seq-lens-usp", nargs="+", type=int, default=[16384, 32768, 65536, 131072])
    parser.add_argument("--equiv-seq-len", type=int, default=2048)
    # 通用迭代与 Trace
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--profile-3d", default=None, choices=["tp4_pp2_blind", "tp4_pp2_topo", "tp2_pp2_dp2_1f1b"])
    parser.add_argument("--profile-usp", default=None, choices=["ulysses_8", "ring_8", "hybrid_usp_4x2"])
    parser.add_argument("--profile-seq-len", type=int, default=65536)
    parser.add_argument("--trace-out", default=None)
    parser.add_argument("--out-3d-json", default="results/s4000_8gpu/06_3d_parallel.json")
    parser.add_argument("--out-usp-json", default="results/s4000_8gpu/06_hybrid_usp.json")
    args = parser.parse_args()

    runtime = DeviceRuntime()
    rank, world, _, device = init_distributed(runtime)
    if world != 8:
        raise RuntimeError(f"06_bench_3d_and_usp.py 需要 8 卡运行（world_size=8），当前为 {world}")

    cfg = get_qwen3_preset(args.model, num_layers_override=args.num_layers)

    # Trace 采集快捷路径（导出后自动 os._exit(0) 安全退出）
    if args.profile_3d is not None:
        dp_div = 2 if args.profile_3d == "tp2_pp2_dp2_1f1b" else 1
        trace_gz = args.trace_out or f"traces/06_3d_{args.model}_{args.profile_3d}.trace.json.gz"
        run_3d_parallel_benchmark(
            mode=args.profile_3d,
            cfg=cfg,
            model_preset=args.model,
            runtime=runtime,
            rank=rank,
            world_size=world,
            device=device,
            micro_batch_size=args.mbs,
            num_microbatches_per_dp=max(2, args.num_microbatches // dp_div),
            seq_len=args.seq_len_3d,
            warmup_steps=args.warmup,
            bench_steps=2,
            activation_checkpointing=not args.no_activation_checkpointing,
            trace_gz_path=trace_gz,
        )
        return

    if args.profile_usp is not None:
        trace_gz = args.trace_out or f"traces/06_usp_{args.profile_usp}_s{args.profile_seq_len}.trace.json.gz"
        run_context_parallel_benchmark(
            mode=args.profile_usp,
            cfg=cfg,
            runtime=runtime,
            rank=rank,
            world_size=world,
            device=device,
            seq_len=args.profile_seq_len,
            warmup=args.warmup,
            iters=2,
            equiv_seq_len=args.equiv_seq_len,
            trace_gz_path=trace_gz,
        )
        return

    # 1. 模块 A：3D 并行双 Switch 拓扑消融
    if args.suite in ("3d", "both"):
        rows_3d: list[dict] = []
        for mode in args.modes_3d:
            # 保持总 Global Batch Size 恒定（DP=2 时每个副本分担一半微批数）
            dp_div = 2 if mode == "tp2_pp2_dp2_1f1b" else 1
            mbs_per_dp = max(2, args.num_microbatches // dp_div)
            rep = run_3d_parallel_benchmark(
                mode=mode,
                cfg=cfg,
                model_preset=args.model,
                runtime=runtime,
                rank=rank,
                world_size=world,
                device=device,
                micro_batch_size=args.mbs,
                num_microbatches_per_dp=mbs_per_dp,
                seq_len=args.seq_len_3d,
                warmup_steps=args.warmup,
                bench_steps=args.iters,
                activation_checkpointing=not args.no_activation_checkpointing,
            )
            d = report_to_dict(rep)
            rows_3d.append(d)
            if rank == 0:
                print(
                    f"[3D {mode:<17}] Step={rep.mean_step_ms:8.2f} ms ({rep.tokens_per_sec:8.1f} tok/s) | "
                    f"MFU={rep.mfu_100tf_pct:5.2f}%@100TF / {rep.mfu_76_26tf_pct:5.2f}%@76.26TF | "
                    f"Bubble={rep.theoretical_bubble_ratio*100:4.1f}% | "
                    f"CrossSW={rep.total_cross_switch_mb:7.1f} MiB "
                    f"(TP={rep.tp_cross_switch_mb:.1f}, PP={rep.pp_cross_switch_mb:.1f}, DP={rep.dp_cross_switch_mb:.1f}) | "
                    f"PeakMem={rep.peak_mem_gb:.2f} GiB",
                    flush=True,
                )

        if rank == 0 and rows_3d:
            _save_json_csv(
                rows_3d,
                args.out_3d_json,
                [
                    "mode", "model_preset", "tp_size", "pp_size", "dp_size", "num_layers",
                    "global_batch_size", "seq_len", "mean_step_ms", "tokens_per_sec",
                    "achieved_tflops_per_gpu", "mfu_100tf_pct", "mfu_76_26tf_pct",
                    "theoretical_bubble_ratio", "tp_cross_switch_mb", "pp_cross_switch_mb",
                    "dp_cross_switch_mb", "total_cross_switch_mb", "peak_mem_gb",
                ],
            )
            print(f"已保存 3D 并行消融报告 -> {args.out_3d_json}", flush=True)

    # 2. 模块 B：16K–128K 超长上下文 Ulysses vs Ring vs Hybrid USP 4×2 消融
    if args.suite in ("usp", "both"):
        rows_usp: list[dict] = []
        for s_len in args.seq_lens_usp:
            for mode in args.modes_usp:
                rep = run_context_parallel_benchmark(
                    mode=mode,
                    cfg=cfg,
                    runtime=runtime,
                    rank=rank,
                    world_size=world,
                    device=device,
                    seq_len=s_len,
                    batch_size=1,
                    warmup=args.warmup,
                    iters=args.iters,
                    equiv_seq_len=min(args.equiv_seq_len, s_len),
                )
                d = report_to_dict(rep)
                rows_usp.append(d)
                if rank == 0:
                    print(
                        f"[USP {mode:<14} | S={s_len:6d}] Total={rep.mean_total_ms:8.2f} ms "
                        f"(A2A={rep.mean_a2a_ms:6.2f} ms, RingAttn={rep.mean_ring_attn_ms:7.2f} ms) | "
                        f"AttnTF={rep.effective_attn_tflops_per_gpu:6.2f} TF/GPU | "
                        f"PeakMem={rep.peak_mem_gb:.2f} GiB | "
                        f"Equiv@{rep.equiv_seq_len}: MaxDiff={rep.equiv_max_abs_diff:.2e}, "
                        f"CosSim={rep.equiv_cosine_similarity:.7f}",
                        flush=True,
                    )

        if rank == 0 and rows_usp:
            _save_json_csv(
                rows_usp,
                args.out_usp_json,
                [
                    "mode", "ulysses_size", "ring_size", "ulysses_intra_switch_only", "seq_len",
                    "mean_total_ms", "mean_a2a_ms", "mean_ring_attn_ms",
                    "effective_attn_tflops_per_gpu", "tokens_per_sec", "peak_mem_gb",
                    "equiv_seq_len", "equiv_max_abs_diff", "equiv_cosine_similarity",
                ],
            )
            print(f"已保存 Hybrid USP 消融报告 -> {args.out_usp_json}", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
