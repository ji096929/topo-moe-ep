#!/usr/bin/env python3
"""Step 2: Profile 48-layer Qwen3-30B-A3B router hotspot skew on a real mixed-domain corpus.

Evaluates authentic Code / Math / Chinese / English prompts through the real
Qwen3-30B-A3B weights across all 8 EP ranks, collects exact per-layer and
per-domain logical expert routing counts, and prints + saves a complete skew
and baseline cross-switch traffic profile JSON.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from topo_moe_ep.moe_ep8_engine import (
    DeviceRuntime,
    MoEEP8Engine,
    Qwen3MoEConfig,
    init_distributed,
)
from topo_moe_ep.workload_builder import (
    build_mixed_domain_token_batch,
    save_skew_profile,
    summarize_router_skew,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile Qwen3-30B-A3B 48-layer router skew.")
    parser.add_argument("--model-dir", default="/dev/shm/models/Qwen3-30B-A3B")
    parser.add_argument("--synthetic-weights", action="store_true")
    parser.add_argument("--num-layers", type=int, default=None, help="Override layer count (default 48)")
    parser.add_argument("--batch-size-per-rank", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--num-batches", type=int, default=4)
    parser.add_argument("--num-domains", type=int, default=2)
    parser.add_argument("--expert-backend", default="auto", choices=["auto", "vllm_fused", "grouped_mm", "torch_sorted"])
    parser.add_argument("--out-json", default="results/qwen3_30b_router_skew.json")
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
        except Exception as exc:
            if rank == 0:
                print(f"[Warn] Tokenizer load failed ({exc}); using structured domain fallback.", flush=True)

    local_counts = torch.zeros((cfg.num_hidden_layers, cfg.num_experts), dtype=torch.int64)
    telemetry = {"logical_counts": local_counts}

    for b_idx in range(args.num_batches):
        input_ids, _ = build_mixed_domain_token_batch(
            tokenizer=tokenizer,
            batch_size=args.batch_size_per_rank,
            seq_len=args.seq_len,
            vocab_size=cfg.vocab_size,
            seed=1000 + b_idx * 97 + rank * 13,
        )
        hidden = engine.embed(input_ids)
        _ = engine.forward_inference(hidden, use_tbo=False, telemetry=telemetry)
    runtime.synchronize()

    # Aggregate global & per-domain routing counts across all ranks
    global_counts = local_counts.to(device=device)
    if dist.is_initialized() and world > 1:
        dist.all_reduce(global_counts, op=dist.ReduceOp.SUM)
    global_counts_cpu = global_counts.cpu()

    num_domains = len(engine.domain_sizes)
    my_dom = int(engine.rank_to_domain[rank])
    dom_counts = torch.zeros(
        (cfg.num_hidden_layers, num_domains, cfg.num_experts), dtype=torch.int64, device=device
    )
    dom_counts[:, my_dom, :] = local_counts.to(device=device)
    if dist.is_initialized() and world > 1:
        dist.all_reduce(dom_counts, op=dist.ReduceOp.SUM)
    dom_counts_cpu = dom_counts.cpu()

    if rank == 0:
        profile = summarize_router_skew(
            layer_expert_counts=global_counts_cpu,
            num_ranks=world,
            domain_sizes=engine.domain_sizes,
            layer_domain_counts=dom_counts_cpu,
        )
        profile["layer_domain_counts"] = dom_counts_cpu.tolist()
        save_skew_profile(profile, args.out_json)
        s = profile["summary"]
        print("\n=== Qwen3-30B-A3B Router Skew Profile ===", flush=True)
        print(
            f"Layers={cfg.num_hidden_layers}, Experts={cfg.num_experts}, World={world}, "
            f"Domains={engine.domain_sizes}",
            flush=True,
        )
        print(
            f"Mean Expert Max/Mean={s['mean_expert_max_over_mean']:.3f} "
            f"(Worst Layer={s['max_expert_max_over_mean']:.3f}), "
            f"Mean Gini={s['mean_gini']:.3f}, Mean Top-16 Share={s['mean_top16_share']*100:.1f}%",
            flush=True,
        )
        print(
            f"Baseline Rank Max/Mean={s['mean_baseline_rank_max_over_mean']:.3f} "
            f"(Worst={s['max_baseline_rank_max_over_mean']:.3f}), "
            f"Baseline Cross-Switch Ratio={s['mean_baseline_cross_domain_ratio']*100:.2f}%",
            flush=True,
        )
        print(f"Saved profile -> {args.out_json}", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
