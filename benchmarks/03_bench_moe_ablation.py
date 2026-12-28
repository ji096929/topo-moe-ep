#!/usr/bin/env python3
"""Step 3: Controlled 8-GPU Qwen3-30B-A3B EP=8 Ablation Benchmark.

Compares 6 configurations on identical mixed-domain inputs and real weights:
  1. baseline             : Contiguous sharding (no EPLB), Sync All-to-All.
  2. default_eplb         : vLLM DefaultEplbPolicy + uniform Knuth hash, Sync.
  3. topo_eplb_uniform    : TopologyAwareEplbPolicy (uniform budget) + Source-Aware, Sync.
  4. topo_eplb_adaptive   : TopologyAwareEplbPolicy (CRAFT per-layer budget) + Source-Aware, Sync.
  5. tbo                  : Contiguous sharding + Two-Batch Overlap async All-to-All.
  6. joint                : TopologyAwareEplbPolicy (CRAFT) + Source-Aware + TBO.

Also verifies exact numerical equivalence (Max Abs Diff & Cosine Similarity vs
Baseline) and optionally exports gzipped Kineto Perfetto traces with safe exit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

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


def _collect_telemetry_and_time(
    engine: MoEEP8Engine,
    hidden: torch.Tensor,
    use_tbo: bool,
    warmup: int,
    iters: int,
    runtime: DeviceRuntime,
) -> tuple[torch.Tensor, dict[str, float]]:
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
    recv_sum = float(sum(tele.get("recv_tokens_per_layer", {}).values()))
    recv_vec = torch.tensor([recv_sum], device=hidden.device, dtype=torch.float64)
    if dist.is_initialized() and engine.world_size > 1:
        dist.all_reduce(tot_disp, op=dist.ReduceOp.SUM)
        all_recv = [torch.zeros_like(recv_vec) for _ in range(engine.world_size)]
        dist.all_gather(all_recv, recv_vec)
        recv_list = [float(t.item()) for t in all_recv]
    else:
        recv_list = [recv_sum]

    mean_recv = sum(recv_list) / max(len(recv_list), 1)
    rank_max_over_mean = max(recv_list) / max(mean_recv, 1e-9)

    # 2. Timed latency passes (telemetry=None)
    for _ in range(warmup):
        _ = engine.forward_inference(hidden, use_tbo=use_tbo, telemetry=None)
    runtime.synchronize()
    if dist.is_initialized():
        dist.barrier()

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = engine.forward_inference(hidden, use_tbo=use_tbo, telemetry=None)
    runtime.synchronize()
    if dist.is_initialized():
        dist.barrier()
    step_ms = (time.perf_counter() - t0) / iters * 1e3

    total_d = max(float(tot_disp[0].item()), 1.0)
    return out_ref, {
        "step_ms": round(step_ms, 3),
        "cross_domain_ratio": round(float(tot_disp[1].item()) / total_d, 4),
        "self_gpu_ratio": round(float(tot_disp[2].item()) / total_d, 4),
        "rank_max_over_mean": round(rank_max_over_mean, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled 8-GPU Qwen3-30B-A3B EP=8 ablation.")
    parser.add_argument("--model-dir", default="/dev/shm/models/Qwen3-30B-A3B")
    parser.add_argument("--synthetic-weights", action="store_true")
    parser.add_argument("--skew-json", default=None, help="Pre-profiled router skew JSON from Step 2")
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--batch-size-per-rank", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--redundant-per-layer", type=int, default=16)
    parser.add_argument("--num-domains", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--expert-backend", default="auto", choices=["auto", "vllm_fused", "grouped_mm", "torch_sorted"])
    parser.add_argument("--verify-precision", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-mode", default="joint", choices=["baseline", "tbo", "topo_eplb_adaptive", "joint"])
    parser.add_argument("--trace-dir", default="traces/ablation")
    parser.add_argument("--out-json", default="results/ablation_summary.json")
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

    # Load or compute router load statistics [L, E]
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
        max_redundant_per_layer=args.redundant_per_layer * 2,
    )

    configs: list[tuple[str, Any, str, bool]] = [
        ("baseline", base_map, "none", False),
        ("default_eplb", default_eplb_map, "uniform", False),
        ("topo_eplb_uniform", topo_uniform_map, "locality_cap", False),
        ("topo_eplb_adaptive", adaptive_res.physical_to_logical_maps, "locality_cap", False),
        ("tbo", base_map, "none", True),
        ("joint", adaptive_res.physical_to_logical_maps, "locality_cap", True),
    ]

    results: list[dict[str, Any]] = []
    baseline_out: torch.Tensor | None = None
    baseline_ms: float | None = None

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

        speedup = (baseline_ms / metrics["step_ms"]) if baseline_ms and metrics["step_ms"] > 0 else 1.0
        row: dict[str, Any] = {
            "mode": name,
            "use_tbo": use_tbo,
            "routing_mode": routing_mode,
            **metrics,
            "speedup_vs_baseline": round(speedup, 4),
        }
        if args.verify_precision and baseline_out is not None:
            eq = verify_numerical_equivalence(baseline_out, out_tensor)
            row["max_abs_diff"] = round(eq["max_abs_diff"], 6)
            row["mean_abs_diff"] = round(eq["mean_abs_diff"], 6)
            row["cosine_similarity"] = round(eq["cosine_similarity"], 7)

        results.append(row)
        if rank == 0:
            prec_str = (
                f" | MaxDiff={row['max_abs_diff']:.5f} CosSim={row['cosine_similarity']:.6f}"
                if "max_abs_diff" in row
                else ""
            )
            print(
                f"[{name:<20}] Step={row['step_ms']:7.2f} ms ({row['speedup_vs_baseline']:.3f}x) | "
                f"CrossSwitch={row['cross_domain_ratio']*100:5.2f}% | "
                f"SelfGPU={row['self_gpu_ratio']*100:5.2f}% | "
                f"RankMax/Mean={row['rank_max_over_mean']:.3f}{prec_str}",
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
                        "domain_sizes": list(engine.domain_sizes),
                        "redundant_per_layer": args.redundant_per_layer,
                        "adaptive_layer_budgets": adaptive_res.redundant_per_layer,
                    },
                    "results": results,
                },
                f,
                indent=2,
            )
        print(f"Saved ablation summary -> {args.out_json}", flush=True)

    if args.profile:
        prof_cfg = {c[0]: c for c in configs}[args.profile_mode]
        _, placement, routing_mode, use_tbo = prof_cfg
        engine.apply_placement(placement, routing_mode=routing_mode)
        export_kineto_trace_and_maybe_exit(
            step_fn=lambda: engine.forward_inference(hidden, use_tbo=use_tbo, telemetry=None),
            runtime=runtime,
            trace_dir=args.trace_dir,
            tag=f"qwen3_30b_{args.profile_mode}",
            rank=rank,
            active_steps=2,
            safe_exit=True,
        )

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
