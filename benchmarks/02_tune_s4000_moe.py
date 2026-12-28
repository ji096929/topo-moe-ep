#!/usr/bin/env python3
"""
Two-stage Triton FusedMoE Autotuner for Qwen3-30B-A3B on MTT S4000 (mp_22).

Tunes BF16 FusedMoE (K=2048, N=768, top_k=8) for E in {16, 20, 24} across all 16
standard vLLM batch-size buckets (1..4096), verifies numerical correctness against
an FP32 PyTorch reference, compares against vLLM's default config (and records
S4000_ops.fused_moe_gemv for M<32), and saves standard vLLM JSON config files.
"""
import argparse
import csv
import json
import os
import time
import torch
import torch_musa
import triton

from vllm import _custom_ops as ops
from vllm.triton_utils import tl
from vllm.model_executor.layers.fused_moe.fused_moe import (
    _prepare_expert_assignment,
    invoke_fused_moe_triton_kernel,
    get_default_config,
)

try:
    from S4000_ops import fused_moe_gemv
except ImportError:
    fused_moe_gemv = None

BATCH_SIZES = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096]


def pytorch_moe_ref(x, w1, w2, topk_weights, topk_ids):
    M, K = x.shape
    E, two_N, _ = w1.shape
    N = two_N // 2
    out = torch.zeros((M, K), dtype=torch.float32, device=x.device)
    x_f = x.float()
    ti_cpu = topk_ids.cpu()
    for e in range(E):
        tok_idx, k_idx = (ti_cpu == e).nonzero(as_tuple=True)
        if tok_idx.numel() == 0:
            continue
        tok_gpu = tok_idx.to(x.device)
        k_gpu = k_idx.to(x.device)
        inp = x_f[tok_gpu]
        h = inp @ w1[e].float().t()
        act = torch.nn.functional.silu(h[:, :N]) * h[:, N:]
        y = act @ w2[e].float().t()
        y = y * topk_weights[tok_gpu, k_gpu].float().unsqueeze(-1)
        out[tok_gpu] += y
    return out.to(x.dtype)


def build_stage1_configs():
    cfgs = []
    for bm in [16, 32, 64, 128]:
        for bn in [32, 64, 128, 256]:
            if bm * bn > 16384:
                continue
            for bk in [16, 32, 64, 128]:
                if bk == 128 and bm * bn >= 8192:
                    continue
                if bk == 128 and bn == 256:
                    continue
                for nw in [1, 2, 4, 8]:
                    # Avoid guaranteed register-spill configs while keeping all promising regimes
                    if (bm * bn) // nw > 4096:
                        continue
                    if nw == 1 and bm * bn > 2048:
                        continue
                    if nw == 8 and bm * bn < 2048:
                        continue
                    cfgs.append({
                        "BLOCK_SIZE_M": bm,
                        "BLOCK_SIZE_N": bn,
                        "BLOCK_SIZE_K": bk,
                        "GROUP_SIZE_M": 1,
                        "num_warps": nw,
                        "num_stages": 2,
                    })
    return cfgs


def run_triton_moe(x, w1, w2, topk_weights, topk_ids, E, topk, cfg, c1, c2, c3, out):
    M = x.size(0)
    N = w2.size(2)
    st, ei, ntp = _prepare_expert_assignment(topk_ids, cfg, M, topk, E, None)
    invoke_fused_moe_triton_kernel(
        x, w1, c1, None, None, None, st, ei, ntp,
        False, topk, cfg, compute_type=tl.bfloat16,
        use_fp8_w8a8=False, use_int8_w8a8=False,
        use_int8_w8a16=False, use_int4_w4a16=False,
        per_channel_quant=False,
    )
    torch.ops._C.silu_and_mul(c2, c1.view(-1, 2 * N))
    invoke_fused_moe_triton_kernel(
        c2, w2, c3, None, None, topk_weights, st, ei, ntp,
        True, 1, cfg, compute_type=tl.bfloat16,
        use_fp8_w8a8=False, use_int8_w8a8=False,
        use_int8_w8a16=False, use_int4_w4a16=False,
        per_channel_quant=False,
    )
    ops.moe_sum(c3, out)


def bench_cfg(x, w1, w2, topk_weights, topk_ids, E, topk, cfg, c1, c2, c3, out, warmup, iters):
    # Pre-compute alignment outside timed loop? No! In vLLM _prepare_expert_assignment runs
    # every forward pass and depends on BLOCK_SIZE_M! Include it so timing matches real runtime.
    for _ in range(warmup):
        run_triton_moe(x, w1, w2, topk_weights, topk_ids, E, topk, cfg, c1, c2, c3, out)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        run_triton_moe(x, w1, w2, topk_weights, topk_ids, E, topk, cfg, c1, c2, c3, out)
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def bench_gemv(x, w1, w2, topk_weights, topk_ids, E, topk, cfg, c2, c3, out, warmup=5, iters=20):
    if fused_moe_gemv is None:
        return None
    M = x.size(0)
    def step():
        st, ei, ntp = _prepare_expert_assignment(topk_ids, cfg, M, topk, E, None)
        fused_moe_gemv(x, w1, c2, None, None, topk_weights, topk_ids, st, ei, ntp, False, topk, False, True)
        fused_moe_gemv(c2, w2, c3, None, None, topk_weights, topk_ids, st, ei, ntp, True, 1, False, False)
        ops.moe_sum(c3, out)
    for _ in range(warmup):
        step()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def cfg_key(cfg):
    return (
        cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"], cfg["BLOCK_SIZE_K"],
        cfg["GROUP_SIZE_M"], cfg["num_warps"], cfg["num_stages"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--E", type=int, required=True)
    parser.add_argument("--N", type=int, default=768)
    parser.add_argument("--K", type=int, default=2048)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--out_csv", required=True)
    args = parser.parse_args()

    torch.musa.set_device(args.gpu)
    device = f"musa:{args.gpu}"
    torch.manual_seed(42)

    E, N, K, topk = args.E, args.N, args.K, args.topk
    t_start = time.perf_counter()

    w1 = torch.randn(E, 2 * N, K, dtype=torch.bfloat16, device=device) * 0.02
    w2 = torch.randn(E, K, N, dtype=torch.bfloat16, device=device) * 0.02

    stage1_cfgs = build_stage1_configs()
    print(f"[E={E} GPU={args.gpu}] Stage 1 candidate count: {len(stage1_cfgs)}", flush=True)

    # Step 0: Compile & numerically verify all Stage 1 configs on M=64
    M_val = 64
    x_v = torch.randn(M_val, K, dtype=torch.bfloat16, device=device) * 0.1
    logits_v = torch.randn(M_val, E, dtype=torch.float32, device=device)
    tw_v, ti_v = torch.topk(torch.softmax(logits_v, dim=-1), topk, dim=-1)
    tw_v = (tw_v / tw_v.sum(dim=-1, keepdim=True)).to(torch.float32)
    ti_v = ti_v.to(torch.int32)
    ref_v = pytorch_moe_ref(x_v, w1, w2, tw_v, ti_v)

    c1_v = torch.empty((M_val, topk, 2 * N), dtype=torch.bfloat16, device=device)
    c2_v = torch.empty((M_val * topk, N), dtype=torch.bfloat16, device=device)
    c3_v = torch.empty((M_val, topk, K), dtype=torch.bfloat16, device=device)
    out_v = torch.empty_like(x_v)

    valid_cfgs = []
    for idx, cfg in enumerate(stage1_cfgs):
        try:
            out_v.zero_()
            run_triton_moe(x_v, w1, w2, tw_v, ti_v, E, topk, cfg, c1_v, c2_v, c3_v, out_v)
            torch.musa.synchronize()
            if not torch.isfinite(out_v).all():
                continue
            rel = (out_v.float() - ref_v.float()).norm().item() / (ref_v.float().norm().item() + 1e-6)
            if rel < 0.02:
                valid_cfgs.append(cfg)
            else:
                print(f"[E={E}] Reject bad numeric cfg {cfg}: rel={rel:.4f}", flush=True)
        except Exception as e:
            print(f"[E={E}] Skip invalid cfg {cfg}: {type(e).__name__}", flush=True)
    print(
        f"[E={E}] Compiled & validated {len(valid_cfgs)}/{len(stage1_cfgs)} Stage 1 configs "
        f"in {time.perf_counter() - t_start:.1f}s",
        flush=True,
    )

    # Pre-allocate inputs for all batch sizes
    inputs = {}
    for M in BATCH_SIZES:
        torch.manual_seed(1000 + M)
        x = torch.randn(M, K, dtype=torch.bfloat16, device=device) * 0.1
        logits = torch.randn(M, E, dtype=torch.float32, device=device)
        tw, ti = torch.topk(torch.softmax(logits, dim=-1), topk, dim=-1)
        tw = (tw / tw.sum(dim=-1, keepdim=True)).to(torch.float32)
        ti = ti.to(torch.int32)
        inputs[M] = (x, tw, ti)

    # Stage 1: Quick screen all valid configs per M -> keep Top-8 per M
    top_candidates_by_M = {}
    winner_tiles = set()
    for M in BATCH_SIZES:
        x, tw, ti = inputs[M]
        c1 = torch.empty((M, topk, 2 * N), dtype=torch.bfloat16, device=device)
        c2 = torch.empty((M * topk, N), dtype=torch.bfloat16, device=device)
        c3 = torch.empty((M, topk, K), dtype=torch.bfloat16, device=device)
        out = torch.empty_like(x)

        screen_iters = 4 if M <= 256 else (2 if M <= 1024 else 1)
        scored = []
        for cfg in valid_cfgs:
            # Skip obviously terrible huge-tile configs at huge M to save time
            if M >= 1024 and cfg["BLOCK_SIZE_K"] == 128:
                continue
            if M >= 1024 and cfg["BLOCK_SIZE_M"] == 128 and cfg["BLOCK_SIZE_N"] >= 128:
                continue
            dt = bench_cfg(x, w1, w2, tw, ti, E, topk, cfg, c1, c2, c3, out, warmup=1, iters=screen_iters)
            scored.append((dt, cfg))
        scored.sort(key=lambda t: t[0])
        top8 = [c for _, c in scored[:8]]
        top_candidates_by_M[M] = top8
        for c in top8[:3]:
            winner_tiles.add((c["BLOCK_SIZE_M"], c["BLOCK_SIZE_N"], c["BLOCK_SIZE_K"], c["num_warps"]))
        print(
            f"[E={E} M={M:4d}] Stage1 best={scored[0][0]:8.1f} us | "
            f"BM={top8[0]['BLOCK_SIZE_M']} BN={top8[0]['BLOCK_SIZE_N']} "
            f"BK={top8[0]['BLOCK_SIZE_K']} W={top8[0]['num_warps']}",
            flush=True,
        )

    # Stage 2: Expand top winner tiles over GROUP_SIZE_M in [1, 4, 8, 16, 32] and num_stages in [2, 3, 4, 5]
    print(f"[E={E}] Stage 2 refining {len(winner_tiles)} unique winning tiles...", flush=True)
    stage2_extra = []
    seen = {cfg_key(c) for c in valid_cfgs}
    for (bm, bn, bk, nw) in sorted(winner_tiles):
        for gm in [1, 4, 8, 16, 32]:
            for ns in [2, 3, 4, 5]:
                # Keep compile count compact: vary gm with ns=2, and vary ns with gm=1 and gm=8
                if ns != 2 and gm not in (1, 8):
                    continue
                cfg = {
                    "BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk,
                    "GROUP_SIZE_M": gm, "num_warps": nw, "num_stages": ns,
                }
                if cfg_key(cfg) not in seen:
                    seen.add(cfg_key(cfg))
                    stage2_extra.append(cfg)

    # Validate Stage 2 extra configs on M=64
    valid_stage2 = {}
    for cfg in stage2_extra:
        try:
            out_v.zero_()
            run_triton_moe(x_v, w1, w2, tw_v, ti_v, E, topk, cfg, c1_v, c2_v, c3_v, out_v)
            torch.musa.synchronize()
            if torch.isfinite(out_v).all():
                rel = (out_v.float() - ref_v.float()).norm().item() / (ref_v.float().norm().item() + 1e-6)
                if rel < 0.02:
                    tile = (cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"], cfg["BLOCK_SIZE_K"], cfg["num_warps"])
                    valid_stage2.setdefault(tile, []).append(cfg)
        except Exception:
            pass

    # Final accurate benchmark for every M: Top-8 from Stage 1 + Stage 2 refinements + Default
    final_json = {"triton_version": triton.__version__}
    csv_rows = []
    for M in BATCH_SIZES:
        x, tw, ti = inputs[M]
        c1 = torch.empty((M, topk, 2 * N), dtype=torch.bfloat16, device=device)
        c2 = torch.empty((M * topk, N), dtype=torch.bfloat16, device=device)
        c3 = torch.empty((M, topk, K), dtype=torch.bfloat16, device=device)
        out = torch.empty_like(x)

        warmup = 5 if M <= 512 else 3
        iters = 20 if M <= 256 else (12 if M <= 1024 else 6)

        def_cfg_raw = get_default_config(M, E, N, K, topk, None, None)
        def_cfg = {
            "BLOCK_SIZE_M": def_cfg_raw["BLOCK_SIZE_M"],
            "BLOCK_SIZE_N": def_cfg_raw["BLOCK_SIZE_N"],
            "BLOCK_SIZE_K": def_cfg_raw["BLOCK_SIZE_K"],
            "GROUP_SIZE_M": def_cfg_raw["GROUP_SIZE_M"],
            "num_warps": def_cfg_raw["num_warps"],
            "num_stages": def_cfg_raw["num_stages"],
        }
        default_us = bench_cfg(x, w1, w2, tw, ti, E, topk, def_cfg, c1, c2, c3, out, warmup=warmup, iters=iters)

        # Gather candidates for this M
        cands = list(top_candidates_by_M[M])
        for c in top_candidates_by_M[M][:3]:
            tile = (c["BLOCK_SIZE_M"], c["BLOCK_SIZE_N"], c["BLOCK_SIZE_K"], c["num_warps"])
            cands.extend(valid_stage2.get(tile, []))
        # Also include def_cfg so tuned is guaranteed <= default
        cands.append(def_cfg)
        # Deduplicate
        uniq_cands = []
        cseen = set()
        for c in cands:
            k = cfg_key(c)
            if k not in cseen:
                cseen.add(k)
                uniq_cands.append(c)

        best_us = float("inf")
        best_cfg = None
        for c in uniq_cands:
            dt = bench_cfg(x, w1, w2, tw, ti, E, topk, c, c1, c2, c3, out, warmup=warmup, iters=iters)
            if dt < best_us:
                best_us = dt
                best_cfg = c

        # Strict numerical check of final winner for this exact M
        ref = pytorch_moe_ref(x, w1, w2, tw, ti)
        out.zero_()
        run_triton_moe(x, w1, w2, tw, ti, E, topk, best_cfg, c1, c2, c3, out)
        torch.musa.synchronize()
        rel_err = (out.float() - ref.float()).norm().item() / (ref.float().norm().item() + 1e-6)
        assert torch.isfinite(out).all() and rel_err < 0.02, f"Numeric check failed at E={E} M={M}: rel={rel_err}"

        # Also measure S4000_ops.fused_moe_gemv for M < 32
        gemv_us = ""
        if M < 32 and fused_moe_gemv is not None:
            g_us = bench_gemv(x, w1, w2, tw, ti, E, topk, best_cfg, c2, c3, out, warmup=5, iters=20)
            gemv_us = round(g_us, 2)

        final_json[str(M)] = best_cfg
        speedup = default_us / best_us
        csv_rows.append({
            "E": E,
            "N": N,
            "K": K,
            "topk": topk,
            "M": M,
            "default_us": round(default_us, 2),
            "tuned_us": round(best_us, 2),
            "speedup": round(speedup, 3),
            "s4000_gemv_us": gemv_us,
            "rel_err_tuned": round(rel_err, 5),
            "default_cfg": json.dumps(def_cfg, separators=(",", ":")),
            "tuned_cfg": json.dumps(best_cfg, separators=(",", ":")),
        })
        print(
            f"[E={E} M={M:4d}] default={default_us:9.1f} us -> tuned={best_us:9.1f} us "
            f"({speedup:5.2f}x) | rel={rel_err:.5f} | gemv={gemv_us} | "
            f"BM={best_cfg['BLOCK_SIZE_M']} BN={best_cfg['BLOCK_SIZE_N']} "
            f"BK={best_cfg['BLOCK_SIZE_K']} GM={best_cfg['GROUP_SIZE_M']} "
            f"W={best_cfg['num_warps']} S={best_cfg['num_stages']}",
            flush=True,
        )

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(final_json, f, indent=2)
        f.write("\n")

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print(f"[E={E}] DONE in {time.perf_counter() - t_start:.1f}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
