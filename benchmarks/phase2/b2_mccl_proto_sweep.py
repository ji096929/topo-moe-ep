#!/usr/bin/env python3
"""B2 Step 1: MCCL Protocol & Algorithm Roofline Sweep on MTT S4000."""
import argparse
import csv
import os
import time
import torch
import torch_musa  # noqa: F401
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topo-group", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--sizes-mb", nargs="+", type=int, default=[16, 64, 256])
    parser.add_argument("--debug-only", action="store_true")
    args = parser.parse_args()

    dist.init_process_group(backend="mccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.musa.set_device(local_rank)

    if args.debug_only:
        n_elems = (64 * 1024 * 1024 // 2 // world) * world
        x = torch.randn(n_elems, dtype=torch.bfloat16, device=f"musa:{local_rank}")
        out = torch.empty_like(x)
        shard = torch.empty(n_elems // world, dtype=torch.bfloat16, device=f"musa:{local_rank}")
        dist.all_reduce(x)
        dist.reduce_scatter_tensor(shard, x)
        dist.all_gather_into_tensor(out, shard)
        dist.all_to_all_single(out, x)
        torch.musa.synchronize()
        dist.barrier()
        dist.destroy_process_group()
        return

    rows = []
    if rank == 0:
        print(
            f"\n=== [{args.topo_group} | {args.tag}] W={world} "
            f"PROTO={os.environ.get('MCCL_PROTO', 'default')} "
            f"ALGO={os.environ.get('MCCL_ALGO', 'default')} "
            f"BUFF={os.environ.get('MCCL_BUFFSIZE', 'default')} "
            f"CH={os.environ.get('MCCL_MIN_NCHANNELS', 'default')} ===",
            flush=True,
        )

    for sz_mb in args.sizes_mb:
        n_elems = ((sz_mb * 1024 * 1024) // 2 // world) * world
        actual_bytes = n_elems * 2
        x = torch.randn(n_elems, dtype=torch.bfloat16, device=f"musa:{local_rank}")
        out = torch.empty_like(x)
        shard = torch.empty(n_elems // world, dtype=torch.bfloat16, device=f"musa:{local_rank}")

        iters = 15 if sz_mb <= 64 else 8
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
                    f"  {op_name:<14} {sz_mb:>4}MB  {dur*1e3:>8.3f}ms  AlgBW={alg_bw:>6.2f}  BusBW={bus_bw:>6.2f} GB/s",
                    flush=True,
                )
                rows.append(
                    {
                        "topo_group": args.topo_group,
                        "tag": args.tag,
                        "world_size": world,
                        "op": op_name,
                        "size_mb": sz_mb,
                        "actual_bytes": actual_bytes,
                        "time_ms": round(dur * 1e3, 4),
                        "alg_bw_gbs": round(alg_bw, 3),
                        "bus_bw_gbs": round(bus_bw, 3),
                        "mccl_proto": os.environ.get("MCCL_PROTO", "default"),
                        "mccl_algo": os.environ.get("MCCL_ALGO", "default"),
                        "mccl_buffsize": os.environ.get("MCCL_BUFFSIZE", "default"),
                        "mccl_channels": os.environ.get("MCCL_MIN_NCHANNELS", "default"),
                    }
                )

    if rank == 0 and rows:
        out_dir = os.path.dirname(args.out_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        write_header = not os.path.exists(args.out_csv)
        with open(args.out_csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if write_header:
                w.writeheader()
            w.writerows(rows)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
