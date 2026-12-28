#!/usr/bin/env python3
"""
Step 1: Hardware Compute & MCCL Communication Roofline Benchmark on 8x MTT S4000 (MCCX D800).

Measures:
  1. Per-GPU BF16/FP16 GEMM TFLOPS and memory bandwidth (copy throughput) across all 8 GPUs.
  2. MCCL collective bandwidth (AllReduce, ReduceScatter, AllGather, AlltoAll) across message
     sizes from MoE small packets (128KB, 512KB, 1MB, 4MB) to large training tensors (16MB..256MB).
  3. Controlled topology groups:
       - W=2 intra-switch (GPU 0,1 MPB)
       - W=2 cross-switch (GPU 0,4 NODE)
       - W=4 intra-switch (GPU 0,1,2,3 MPB)
       - W=4 cross-switch (GPU 0,1,4,5 2+2)
       - W=8 full dual-switch (GPU 0..7 4+4), comparing default MCCL vs tuned (BUFF8M+CH16).
"""
import argparse
import csv
import os
import time
import torch
import torch_musa  # noqa: F401
import torch.distributed as dist


def bench_compute_and_mem(out_csv: str):
    """Run on single process: measure per-GPU BF16 GEMM TFLOPS & HBM/GDDR6 copy GB/s."""
    n_gpus = torch.musa.device_count()
    rows = []
    for dev in range(n_gpus):
        torch.musa.set_device(dev)
        props = torch.musa.get_device_properties(dev)

        # 1. BF16 GEMM (4096^3 and 8192x4096x4096)
        gemm_res = {}
        for M, N, K in [(4096, 4096, 4096), (8192, 4096, 4096)]:
            a = torch.randn(M, K, dtype=torch.bfloat16, device=f"musa:{dev}")
            b = torch.randn(K, N, dtype=torch.bfloat16, device=f"musa:{dev}")
            for _ in range(10):
                _ = a @ b
            torch.musa.synchronize()
            t0 = time.perf_counter()
            iters = 50
            for _ in range(iters):
                _ = a @ b
            torch.musa.synchronize()
            dt = (time.perf_counter() - t0) / iters
            gemm_res[f"{M}x{N}x{K}"] = (2.0 * M * N * K) / dt / 1e12

        # 2. Memory bandwidth (256MB copy_ -> read 256MB + write 256MB = 512MB)
        n_bytes = 256 * 1024 * 1024
        src = torch.empty(n_bytes // 2, dtype=torch.bfloat16, device=f"musa:{dev}")
        dst = torch.empty_like(src)
        for _ in range(10):
            dst.copy_(src)
        torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            dst.copy_(src)
        torch.musa.synchronize()
        dt = (time.perf_counter() - t0) / 50
        mem_bw = (2.0 * n_bytes) / dt / 1e9

        row = {
            "gpu_id": dev,
            "name": props.name,
            "mp_count": props.multi_processor_count,
            "gemm_4096_tflops": round(gemm_res["4096x4096x4096"], 2),
            "gemm_8192x4096_tflops": round(gemm_res["8192x4096x4096"], 2),
            "gddr6_copy_bw_gbs": round(mem_bw, 2),
            "ridge_point_flops_per_byte": round(
                (gemm_res["8192x4096x4096"] * 1e12) / (mem_bw * 1e9), 2
            ),
        }
        rows.append(row)
        print(
            f"[GPU {dev}] GEMM(4096)={row['gemm_4096_tflops']:.2f} TF, "
            f"GEMM(8192x4096)={row['gemm_8192x4096_tflops']:.2f} TF, "
            f"MemBW={row['gddr6_copy_bw_gbs']:.2f} GB/s, "
            f"Ridge={row['ridge_point_flops_per_byte']:.1f} F/B",
            flush=True,
        )

    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def bench_mccl(tag: str, out_csv: str):
    dist.init_process_group(backend="mccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.musa.set_device(local_rank)

    sizes_kb = [128, 512, 1024, 4096, 16384, 65536, 131072, 262144]
    rows = []

    if rank == 0:
        print(
            f"\n=== MCCL Bench [{tag}] world={world} "
            f"BUFF={os.environ.get('MCCL_BUFFSIZE','default')} "
            f"CH={os.environ.get('MCCL_MIN_NCHANNELS','default')} ===",
            flush=True,
        )
        print(
            f"{'Op':<14}{'Size(KB)':>10}{'Time(ms)':>10}{'AlgBW(GB/s)':>13}{'BusBW(GB/s)':>13}",
            flush=True,
        )

    for sz_kb in sizes_kb:
        n_elems = ((sz_kb * 1024) // 2 // world) * world
        actual_bytes = n_elems * 2
        x = torch.randn(n_elems, dtype=torch.bfloat16, device=f"musa:{local_rank}")
        out = torch.empty_like(x)
        shard = torch.empty(n_elems // world, dtype=torch.bfloat16, device=f"musa:{local_rank}")

        iters = 30 if sz_kb <= 4096 else (15 if sz_kb <= 65536 else 8)
        ops = [
            ("AllReduce", lambda: dist.all_reduce(x), 2.0 * (world - 1) / world),
            ("ReduceScatter", lambda: dist.reduce_scatter_tensor(shard, x), (world - 1) / world),
            ("AllGather", lambda: dist.all_gather_into_tensor(out, shard), (world - 1) / world),
            ("AlltoAll", lambda: dist.all_to_all_single(out, x), (world - 1) / world),
        ]

        for op_name, fn, bus_factor in ops:
            for _ in range(3):
                fn()
            torch.musa.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.musa.synchronize()
            dur = (time.perf_counter() - t0) / iters

            alg_bw = actual_bytes / dur / 1e9
            bus_bw = alg_bw * bus_factor
            if rank == 0:
                print(
                    f"{op_name:<14}{sz_kb:>10}{dur*1e3:>10.3f}{alg_bw:>13.2f}{bus_bw:>13.2f}",
                    flush=True,
                )
                rows.append(
                    {
                        "tag": tag,
                        "world_size": world,
                        "op": op_name,
                        "size_kb": sz_kb,
                        "actual_bytes": actual_bytes,
                        "time_ms": round(dur * 1e3, 4),
                        "alg_bw_gbs": round(alg_bw, 3),
                        "bus_bw_gbs": round(bus_bw, 3),
                        "mccl_buffsize": os.environ.get("MCCL_BUFFSIZE", "default"),
                        "mccl_channels": os.environ.get("MCCL_MIN_NCHANNELS", "default"),
                    }
                )

    if rank == 0:
        out_dir = os.path.dirname(out_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        write_header = not os.path.exists(out_csv)
        with open(out_csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if write_header:
                w.writeheader()
            w.writerows(rows)

    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["compute", "mccl"], required=True)
    parser.add_argument("--tag", default="default")
    parser.add_argument("--out_csv", required=True)
    args = parser.parse_args()
    if args.mode == "compute":
        bench_compute_and_mem(args.out_csv)
    else:
        bench_mccl(args.tag, args.out_csv)


if __name__ == "__main__":
    main()
