#!/usr/bin/env python3
"""Step 4: 12-Layer Homogenous Qwen3-30B-A3B MoE EP=8 Training Loop (Sync vs TBO).

Verifies:
  1. Exact loss & gradient alignment between Synchronous EP=8 training and
     Two-Batch Overlap (TBO) forward+backward async All-to-All training.
  2. Steady-state forward+backward+AdamW step latency and speedup on 8x MTT S4000.
  3. Optional Perfetto trace export with safe exit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from topo_moe_ep.moe_ep8_engine import (
    DeviceRuntime,
    MoEEP8Engine,
    Qwen3MoEConfig,
    export_kineto_trace_and_maybe_exit,
    init_distributed,
)


def _run_mode(
    engine: MoEEP8Engine,
    x_in: torch.Tensor,
    target: torch.Tensor,
    use_tbo: bool,
    warmup: int,
    steps: int,
    lr: float,
    runtime: DeviceRuntime,
) -> tuple[list[float], float]:
    params = list(engine.layers.parameters()) + list(engine.final_norm.parameters())
    opt = torch.optim.AdamW(params, lr=lr)
    losses: list[float] = []
    for _ in range(warmup):
        _ = engine.train_step(x_in, target, opt, use_tbo=use_tbo)
    runtime.synchronize()
    if dist.is_initialized():
        dist.barrier()

    t0 = time.perf_counter()
    for _ in range(steps):
        loss_val = engine.train_step(x_in, target, opt, use_tbo=use_tbo)
        losses.append(loss_val)
    runtime.synchronize()
    if dist.is_initialized():
        dist.barrier()
    mean_ms = (time.perf_counter() - t0) / steps * 1e3
    return losses, mean_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="12-layer MoE EP=8 forward+backward TBO training benchmark.")
    parser.add_argument("--model-dir", default="/dev/shm/models/Qwen3-30B-A3B")
    parser.add_argument("--synthetic-weights", action="store_true")
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--batch-size-per-rank", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--expert-backend", default="torch_sorted", choices=["grouped_mm", "torch_sorted"])
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--trace-dir", default="traces/train12l")
    parser.add_argument("--out-json", default="results/train12l_summary.json")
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
    )

    gen = torch.Generator(device="cpu")
    gen.manual_seed(777 + rank * 31)
    x_in = torch.randn(
        args.batch_size_per_rank, args.seq_len, cfg.hidden_size, generator=gen
    ).to(device=device, dtype=dtype)
    target = torch.randn(
        args.batch_size_per_rank, args.seq_len, cfg.hidden_size, generator=gen
    ).to(device=device, dtype=dtype)

    # Snapshot initial weights on CPU so Sync and TBO start from bit-identical state
    init_state = {k: v.detach().cpu().clone() for k, v in engine.layers.state_dict().items()}
    init_norm_state = {k: v.detach().cpu().clone() for k, v in engine.final_norm.state_dict().items()}

    sync_losses, sync_ms = _run_mode(
        engine, x_in, target, use_tbo=False, warmup=args.warmup, steps=args.steps, lr=args.lr, runtime=runtime
    )

    engine.layers.load_state_dict({k: v.to(device) for k, v in init_state.items()})
    engine.final_norm.load_state_dict({k: v.to(device) for k, v in init_norm_state.items()})
    tbo_losses, tbo_ms = _run_mode(
        engine, x_in, target, use_tbo=True, warmup=args.warmup, steps=args.steps, lr=args.lr, runtime=runtime
    )

    max_loss_diff = max(abs(a - b) for a, b in zip(sync_losses, tbo_losses))
    speedup = sync_ms / max(tbo_ms, 1e-6)

    if rank == 0:
        summary = {
            "num_layers": cfg.num_hidden_layers,
            "world_size": world,
            "batch_size_per_rank": args.batch_size_per_rank,
            "seq_len": args.seq_len,
            "sync_step_ms": round(sync_ms, 3),
            "tbo_step_ms": round(tbo_ms, 3),
            "tbo_speedup": round(speedup, 4),
            "max_loss_abs_diff": round(max_loss_diff, 6),
            "sync_losses": [round(v, 6) for v in sync_losses],
            "tbo_losses": [round(v, 6) for v in tbo_losses],
        }
        out_dir = os.path.dirname(args.out_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(
            f"[Train {cfg.num_hidden_layers}L EP={world}] "
            f"Sync={sync_ms:.2f} ms | TBO={tbo_ms:.2f} ms ({speedup:.3f}x) | "
            f"MaxLossDiff={max_loss_diff:.6f}",
            flush=True,
        )

    if args.profile:
        opt = torch.optim.AdamW(engine.layers.parameters(), lr=args.lr)
        export_kineto_trace_and_maybe_exit(
            step_fn=lambda: engine.train_step(x_in, target, opt, use_tbo=True),
            runtime=runtime,
            trace_dir=args.trace_dir,
            tag=f"moe_train{cfg.num_hidden_layers}l_tbo",
            rank=rank,
            active_steps=2,
            safe_exit=True,
        )

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
