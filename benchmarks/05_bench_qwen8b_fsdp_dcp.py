#!/usr/bin/env python3
"""Step 5: 8-GPU Qwen3-8B FSDP2 vs 2x4 HSDP & Native DefaultStager Async DCP Audit."""

from __future__ import annotations

import argparse
import os
import sys

import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from topo_moe_ep.fsdp_dcp_audit import (
    Qwen3DenseConfig,
    run_fsdp_dcp_audit,
    save_audit_reports,
)
from topo_moe_ep.moe_ep8_engine import DeviceRuntime, init_distributed


def main() -> None:
    parser = argparse.ArgumentParser(description="8-GPU Qwen3-8B FSDP2 vs 2x4 HSDP + Async DCP Audit.")
    parser.add_argument("--modes", nargs="+", default=["fsdp2", "hsdp_2x4"], choices=["fsdp2", "hsdp_2x4"])
    parser.add_argument("--num-layers", type=int, default=36, help="36 for full Qwen3-8B")
    parser.add_argument("--batch-size-per-rank", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--ckpt-step", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--no-activation-checkpointing", action="store_true")
    parser.add_argument("--ckpt-dir", default="/dev/shm/dcp_audit_ckpts")
    parser.add_argument("--out-json", default="results/qwen8b_fsdp_dcp_audit.json")
    args = parser.parse_args()

    runtime = DeviceRuntime()
    rank, world, _, device = init_distributed(runtime)
    cfg = Qwen3DenseConfig(num_hidden_layers=args.num_layers)

    reports = []
    for mode in args.modes:
        if mode == "hsdp_2x4" and world < 2:
            if rank == 0:
                print("[Skip] hsdp_2x4 requires world_size >= 2.", flush=True)
            continue
        rep = run_fsdp_dcp_audit(
            parallel_mode=mode,
            cfg=cfg,
            runtime=runtime,
            rank=rank,
            world_size=world,
            device=device,
            ckpt_root=args.ckpt_dir,
            batch_size=args.batch_size_per_rank,
            seq_len=args.seq_len,
            total_steps=args.steps,
            ckpt_step=args.ckpt_step,
            warmup_steps=args.warmup,
            activation_checkpointing=not args.no_activation_checkpointing,
        )
        reports.append(rep)
        if rank == 0:
            print(
                f"[{mode:<8}] Step={rep.mean_step_ms:7.2f} ms ({rep.tokens_per_sec:8.1f} tok/s) | "
                f"SyncDCP={rep.sync_dcp_stall_ms:7.1f} ms | "
                f"AsyncDCP FG={rep.async_dcp_foreground_stall_ms:6.1f} ms "
                f"({rep.stall_reduction_ratio:.2f}x less stall, flush={rep.async_dcp_total_flush_ms:.1f} ms) | "
                f"10-Step Resume MaxLossDiff={rep.resume_max_abs_diff:.7f} "
                f"({'PASS' if rep.resume_aligned else 'WARN'})",
                flush=True,
            )

    if rank == 0 and reports:
        save_audit_reports(reports, args.out_json)
        print(f"Saved FSDP2/HSDP + DCP audit -> {args.out_json}", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
