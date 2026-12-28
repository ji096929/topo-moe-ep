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
    parser.add_argument("--profile-mode", default="tbo", choices=["sync", "tbo"])
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--trace-dir", default="traces/train12l")
    parser.add_argument("--trace-out", default=None, help="Exact .json.gz output path for rank 0 trace")
    parser.add_argument("--out-json", default="results/train12l_summary.json")
    args = parser.parse_args()

    runtime = DeviceRuntime()
    rank, world, _, device = init_distributed(runtime)
    dtype = torch.bfloat16 if runtime.device_type in ("musa", "cuda") else torch.float32

    cfg = Qwen3MoEConfig.from_model_dir(args.model_dir, num_layers_override=args.num_layers)
    model_dir = None if args.synthetic_weights else args.model_dir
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

    if args.profile and args.profile_only:
        params = list(engine.layers.parameters()) + list(engine.final_norm.parameters())
        opt = torch.optim.AdamW(params, lr=args.lr)
        use_tbo_prof = (args.profile_mode == "tbo")
        for _ in range(args.warmup):
            _ = engine.train_step(x_in, target, opt, use_tbo=use_tbo_prof)
        export_kineto_trace_and_maybe_exit(
            step_fn=lambda: engine.train_step(x_in, target, opt, use_tbo=use_tbo_prof),
            runtime=runtime,
            trace_dir=args.trace_dir,
            tag=f"moe_train{cfg.num_hidden_layers}l_{args.profile_mode}",
            rank=rank,
            active_steps=2,
            safe_exit=True,
            exact_gz_path=args.trace_out,
        )

    # Step-0 exact loss & gradient equivalence check (Sync vs TBO, zero optimizer step)
    all_params = list(engine.layers.parameters()) + list(engine.final_norm.parameters())
    dummy_opt = torch.optim.AdamW(all_params, lr=args.lr)
    loss0_sync = engine.train_step(x_in, target, dummy_opt, use_tbo=False, step_optimizer=False)
    runtime.synchronize()
    grads_sync = [p.grad.detach().float().cpu().clone() for p in all_params if p.grad is not None]

    engine.layers.load_state_dict({k: v.to(device) for k, v in init_state.items()})
    engine.final_norm.load_state_dict({k: v.to(device) for k, v in init_norm_state.items()})
    loss0_tbo = engine.train_step(x_in, target, dummy_opt, use_tbo=True, step_optimizer=False)
    runtime.synchronize()
    grads_tbo = [p.grad.detach().float().cpu().clone() for p in all_params if p.grad is not None]

    grad_max_abs = 0.0
    grad_dot = 0.0
    grad_nr = 0.0
    grad_nc = 0.0
    for gs, gt in zip(grads_sync, grads_tbo):
        d = (gs - gt).abs().max().item()
        if d > grad_max_abs:
            grad_max_abs = d
        grad_dot += float((gs * gt).sum().item())
        grad_nr += float((gs * gs).sum().item())
        grad_nc += float((gt * gt).sum().item())
    if dist.is_initialized() and world > 1:
        t_max = torch.tensor([grad_max_abs], device=device, dtype=torch.float64)
        dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
        grad_max_abs = float(t_max.item())
        t_vec = torch.tensor([grad_dot, grad_nr, grad_nc], device=device, dtype=torch.float64)
        dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
        grad_dot, grad_nr, grad_nc = float(t_vec[0].item()), float(t_vec[1].item()), float(t_vec[2].item())
    grad_cos_sim = grad_dot / max((grad_nr * grad_nc) ** 0.5, 1e-12)
    step0_loss_diff = abs(loss0_sync - loss0_tbo)
    del grads_sync, grads_tbo

    # Reset to bit-identical init weights before multi-step Sync vs TBO timing
    engine.layers.load_state_dict({k: v.to(device) for k, v in init_state.items()})
    engine.final_norm.load_state_dict({k: v.to(device) for k, v in init_norm_state.items()})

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
    tokens_per_step = world * args.batch_size_per_rank * args.seq_len
    sync_tok_s = tokens_per_step / (sync_ms / 1e3)
    tbo_tok_s = tokens_per_step / (tbo_ms / 1e3)
    peak_mem_gb = (
        torch.musa.max_memory_allocated(device) / (1024**3)
        if runtime.device_type == "musa"
        else (torch.cuda.max_memory_allocated(device) / (1024**3) if runtime.device_type == "cuda" else 0.0)
    )

    if rank == 0:
        summary = {
            "num_layers": cfg.num_hidden_layers,
            "world_size": world,
            "batch_size_per_rank": args.batch_size_per_rank,
            "seq_len": args.seq_len,
            "tokens_per_step": tokens_per_step,
            "expert_backend": args.expert_backend,
            "sync_step_ms": round(sync_ms, 3),
            "tbo_step_ms": round(tbo_ms, 3),
            "sync_tokens_per_sec": round(sync_tok_s, 1),
            "tbo_tokens_per_sec": round(tbo_tok_s, 1),
            "tbo_speedup": round(speedup, 4),
            "peak_mem_gb": round(peak_mem_gb, 3),
            "step0_loss_sync": round(loss0_sync, 6),
            "step0_loss_tbo": round(loss0_tbo, 6),
            "step0_loss_abs_diff": round(step0_loss_diff, 7),
            "step0_grad_max_abs_diff": round(grad_max_abs, 7),
            "step0_grad_cosine_sim": round(grad_cos_sim, 8),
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
            f"Sync={sync_ms:.2f} ms ({sync_tok_s:.1f} tok/s) | "
            f"TBO={tbo_ms:.2f} ms ({tbo_tok_s:.1f} tok/s, {speedup:.3f}x) | "
            f"Step0 GradCos={grad_cos_sim:.7f} GradMaxDiff={grad_max_abs:.6f} | "
            f"MaxLossDiff={max_loss_diff:.6f} | PeakMem={peak_mem_gb:.2f} GB",
            flush=True,
        )

    if args.profile:
        params = list(engine.layers.parameters()) + list(engine.final_norm.parameters())
        opt = torch.optim.AdamW(params, lr=args.lr)
        use_tbo_prof = (args.profile_mode == "tbo")
        export_kineto_trace_and_maybe_exit(
            step_fn=lambda: engine.train_step(x_in, target, opt, use_tbo=use_tbo_prof),
            runtime=runtime,
            trace_dir=args.trace_dir,
            tag=f"moe_train{cfg.num_hidden_layers}l_{args.profile_mode}",
            rank=rank,
            active_steps=2,
            safe_exit=True,
            exact_gz_path=args.trace_out,
        )

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
