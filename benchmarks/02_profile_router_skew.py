#!/usr/bin/env python3
"""Step 2: Profile 48-layer Qwen3-30B-A3B router hotspot skew on a real mixed-domain corpus.

Evaluates authentic Code / Math / Chinese / English prompts through the real
Qwen3-30B-A3B weights across all 8 EP ranks, collects exact per-layer and
per-domain logical expert routing counts, and prints + saves a complete skew
and baseline cross-switch traffic profile JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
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


def _profile_corpus(
    engine: MoEEP8Engine,
    cfg: Qwen3MoEConfig,
    tokenizer,
    rank: int,
    world: int,
    device: torch.device,
    runtime: DeviceRuntime,
    batch_size_per_rank: int,
    seq_len: int,
    num_batches: int,
    domain_mix: dict[str, float] | None,
    seed_base: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    local_counts = torch.zeros((cfg.num_hidden_layers, cfg.num_experts), dtype=torch.int64)
    telemetry = {"logical_counts": local_counts}
    for b_idx in range(num_batches):
        input_ids, _ = build_mixed_domain_token_batch(
            tokenizer=tokenizer,
            batch_size=batch_size_per_rank,
            seq_len=seq_len,
            vocab_size=cfg.vocab_size,
            domain_mix=domain_mix,
            seed=seed_base + b_idx * 97 + rank * 13,
        )
        hidden = engine.embed(input_ids)
        _ = engine.forward_inference(hidden, use_tbo=False, telemetry=telemetry)
    runtime.synchronize()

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
    return global_counts_cpu, dom_counts.cpu()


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
    parser.add_argument("--domain-drift-out-json", default=None, help="Optional JSON to save Domain A (Code+Math) vs Domain B (Zh+En) skew & drift")
    parser.add_argument("--drift-batches", type=int, default=2, help="Batches per domain for drift profiling")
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

    global_counts_cpu, dom_counts_cpu = _profile_corpus(
        engine=engine,
        cfg=cfg,
        tokenizer=tokenizer,
        rank=rank,
        world=world,
        device=device,
        runtime=runtime,
        batch_size_per_rank=args.batch_size_per_rank,
        seq_len=args.seq_len,
        num_batches=args.num_batches,
        domain_mix=None,
        seed_base=1000,
    )

    if rank == 0:
        profile = summarize_router_skew(
            layer_expert_counts=global_counts_cpu,
            num_ranks=world,
            domain_sizes=engine.domain_sizes,
            layer_domain_counts=dom_counts_cpu,
        )
        profile["layer_domain_counts"] = dom_counts_cpu.tolist()
        profile["sampling"] = {
            "batch_size_per_rank": args.batch_size_per_rank,
            "seq_len": args.seq_len,
            "num_batches": args.num_batches,
            "total_tokens": world * args.batch_size_per_rank * args.seq_len * args.num_batches,
            "tokenizer_loaded": tokenizer is not None,
        }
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

    if args.domain_drift_out_json:
        dom_a_counts, dom_a_dc = _profile_corpus(
            engine=engine,
            cfg=cfg,
            tokenizer=tokenizer,
            rank=rank,
            world=world,
            device=device,
            runtime=runtime,
            batch_size_per_rank=args.batch_size_per_rank,
            seq_len=args.seq_len,
            num_batches=args.drift_batches,
            domain_mix={"code": 0.5, "math": 0.5},
            seed_base=5000,
        )
        dom_b_counts, dom_b_dc = _profile_corpus(
            engine=engine,
            cfg=cfg,
            tokenizer=tokenizer,
            rank=rank,
            world=world,
            device=device,
            runtime=runtime,
            batch_size_per_rank=args.batch_size_per_rank,
            seq_len=args.seq_len,
            num_batches=args.drift_batches,
            domain_mix={"zh": 0.5, "en": 0.5},
            seed_base=9000,
        )
        if rank == 0:
            prof_a = summarize_router_skew(
                layer_expert_counts=dom_a_counts,
                num_ranks=world,
                domain_sizes=engine.domain_sizes,
                layer_domain_counts=dom_a_dc,
            )
            prof_b = summarize_router_skew(
                layer_expert_counts=dom_b_counts,
                num_ranks=world,
                domain_sizes=engine.domain_sizes,
                layer_domain_counts=dom_b_dc,
            )
            a_np = dom_a_counts.float().numpy()
            b_np = dom_b_counts.float().numpy()
            tv_list, cos_list, jaccard16_list = [], [], []
            for l_idx in range(cfg.num_hidden_layers):
                pa = a_np[l_idx] / max(float(a_np[l_idx].sum()), 1e-9)
                pb = b_np[l_idx] / max(float(b_np[l_idx].sum()), 1e-9)
                tv_list.append(float(0.5 * np.abs(pa - pb).sum()))
                cos = float(np.dot(pa, pb) / max(np.linalg.norm(pa) * np.linalg.norm(pb), 1e-12))
                cos_list.append(cos)
                top_a = set(np.argsort(-pa)[:16].tolist())
                top_b = set(np.argsort(-pb)[:16].tolist())
                jaccard16_list.append(len(top_a & top_b) / max(len(top_a | top_b), 1))
            drift_payload = {
                "domain_a_name": "code_math",
                "domain_b_name": "zh_en",
                "tokens_per_domain": world * args.batch_size_per_rank * args.seq_len * args.drift_batches,
                "drift_summary": {
                    "mean_tv_distance": round(float(np.mean(tv_list)), 4),
                    "max_tv_distance": round(float(np.max(tv_list)), 4),
                    "mean_cosine_similarity": round(float(np.mean(cos_list)), 4),
                    "min_cosine_similarity": round(float(np.min(cos_list)), 4),
                    "mean_top16_jaccard": round(float(np.mean(jaccard16_list)), 4),
                },
                "per_layer_drift": [
                    {"layer_idx": i, "tv_distance": round(tv_list[i], 4), "cosine_sim": round(cos_list[i], 4), "top16_jaccard": round(jaccard16_list[i], 4)}
                    for i in range(cfg.num_hidden_layers)
                ],
                "domain_a": prof_a,
                "domain_b": prof_b,
            }
            save_skew_profile(drift_payload, args.domain_drift_out_json)
            ds = drift_payload["drift_summary"]
            print("\n=== Domain Drift (Code+Math vs Zh+En) ===", flush=True)
            print(
                f"Mean TV={ds['mean_tv_distance']:.4f} (Max={ds['max_tv_distance']:.4f}), "
                f"Mean CosSim={ds['mean_cosine_similarity']:.4f} (Min={ds['min_cosine_similarity']:.4f}), "
                f"Mean Top-16 Jaccard={ds['mean_top16_jaccard']:.4f}",
                flush=True,
            )
            print(f"Saved domain drift profile -> {args.domain_drift_out_json}", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
