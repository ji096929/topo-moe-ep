# topo-moe-ep

Topology-Aware Expert Parallelism Load Balancing (Topo-EPLB), Load-Balanced Source-Aware Replica Routing, and Two-Batch Overlap (TBO) for hierarchical multi-GPU interconnects (e.g., 8x MTT S4000 dual PCIe 5.0 Switch 4+4 topology).

## Motivation

On single-node 8-GPU machines partitioned across two PCIe 5.0 switches (4+4 GPUs connected via a slower inter-switch Root Complex / NUMA fabric), Expert Parallelism (EP=8) on ungrouped Mixture-of-Experts models such as **Qwen3-30B-A3B** (`128` logical experts, `top_k=8`, `48` layers, `num_groups=1`) suffers from two compounding bottlenecks in standard vLLM EPLB:

1. **Topology-blind placement (`DefaultEplbPolicy`)**: When `num_nodes == 1` or `num_groups == 1`, vLLM falls back to flat greedy LPT packing. Even in hierarchical mode (`num_nodes > 1`), vLLM partitions logical experts disjointly across domains before replicating within each domain, trapping every replica of a hot expert inside a single switch island and forcing 100% of opposite-island tokens across the slow inter-switch link.
2. **Source-blind uniform replica hashing (`base_router.py`)**: vLLM's Knuth multiplicative hash distributes tokens uniformly across all physical replicas globally regardless of which switch island originated the token. Conversely, naive 100% local affinity creates severe **over-affinity stragglers** whenever local replica share is smaller than local demand share (e.g., 2 replicas on Switch 0 vs. 1 replica on Switch 1 under 50%/50% demand).

## System Architecture

```text
                       [ Real Mixed-Domain Corpus + 48-Layer Load Profiler ]
                                                |
                                                v
    +-----------------------------------------------------------------------------------+
    | 1. TopologyAwareEplbPolicy (100% compatible with vLLM AbstractEplbPolicy)         |
    |    - Cross-domain hot-expert replication (every Switch island covers hot experts) |
    |    - Domain-balanced & distinct-GPU packing                                       |
    |    - Migration-aware Hungarian bag-to-GPU matching + intra-GPU slot preservation  |
    |    - CRAFT-style per-layer adaptive redundant budget allocator                    |
    +-----------------------------------------------------------------------------------+
                                                |
                                 physical_to_logical_map [L, R]
                                                |
                                                v
    +-----------------------------------------------------------------------------------+
    | 2. SourceAwareReplicaMapper (Closed-Form Load-Balanced Locality Cap)              |
    |    - Exact hierarchical water-filling: Self-GPU -> Intra-Switch -> Cross-Switch   |
    |    - Provably achieves TV-minimal cross-Switch traffic AND exact 1/K replica load |
    |    - Zero-branch static per-rank LUT (CUDA/MUSA Graph safe)                       |
    |    - Drop-in LUT export for vLLM _eplb_map_and_record_i32_kernel (0 kernel diff)  |
    +-----------------------------------------------------------------------------------+
                                                |
                                                v
    +-----------------------------------------------------------------------------------+
    | 3. MoEEP8Engine & Controlled Ablation Suite (Qwen3-30B-A3B + Qwen3-8B Dense)      |
    |    - Per-rank lazy safetensors loader (no 8x 60GB host RAM duplication)           |
    |    - vLLM fused_experts (use_mp22_fused_moe / MUTLASS) + torch._grouped_mm        |
    |    - Two-Batch Overlap (TBO) async All-to-All on dedicated MCCL comm_stream       |
    |    - 48-layer inference + 12-layer differentiable forward/backward training loop    |
    |    - Exact numerical equivalence verification + safe Perfetto trace export        |
    |    - 8-GPU Qwen3-8B FSDP2 vs 2x4 HSDP + PyTorch DefaultStager Async DCP audit     |
    +-----------------------------------------------------------------------------------+
```

## Repository Layout

```text
topo-moe-ep/
├── README.md
├── pyproject.toml
├── .gitignore
├── docs/
│   └── hardware_env/            # 8x MTT S4000 mthreads-gmi, topology matrix & pip freeze
├── configs/
│   └── vllm_moe/                # Tuned vLLM FusedMoE Triton JSON configs (E=16/20/24, N=768)
├── results/
│   └── s4000_8gpu/              # Raw CSV benchmarks (compute/MCCL roofline, W8 sweep, MoE tuning)
├── src/topo_moe_ep/
│   ├── __init__.py
│   ├── vllm_eplb_topo.py        # TopologyAwareEplbPolicy + allocate_layer_budgets
│   ├── source_aware_router.py   # SourceAwareReplicaMapper + vLLM LUT & Triton helper
│   ├── workload_builder.py      # Mixed-domain corpus builder & 48-layer skew profiler
│   ├── moe_ep8_engine.py        # Qwen3-30B-A3B EP=8 engine (Baseline/TBO/Topo-EPLB/Joint)
│   └── fsdp_dcp_audit.py        # Qwen3-8B FSDP2 vs 2x4 HSDP & Async DCP audit engine
├── benchmarks/
│   ├── 01_mccl_roofline.py      # Compute + MCCL intra/cross-switch roofline benchmark
│   ├── 02_profile_router_skew.py# 48-layer Qwen3-30B-A3B real-corpus skew profiler
│   ├── 02_tune_s4000_moe.py     # Two-stage MTT S4000 FusedMoE Triton autotuner
│   ├── 03_bench_moe_ablation.py # Controlled EP=8 ablation + precision check + trace
│   ├── 04_bench_moe_train12l.py # 12-layer MoE EP=8 forward+backward TBO training loop
│   └── 05_bench_qwen8b_fsdp_dcp.py # 8-GPU Qwen3-8B FSDP2 vs HSDP + Async DCP check
├── patches/
│   └── vllm_topo_eplb_design.md # Upstream vLLM 0.29.1 PR patch specification
└── tests/
    ├── test_topo_eplb.py        # Unit tests for Topo-EPLB, migration & layer budgets
    └── test_source_aware_router.py # Unit tests for locality cap, balance & vLLM LUT
```

## Benchmark Results (8x MTT S4000 4+4 Dual PCIe 5.0 Switch)

> **Environment**: 8x Moore Threads **MTT S4000** (`mp_22`, 56 MPs, 48 GiB GDDR6, PCIe 5.0 x16, Driver `5.2.0-server`, `torch_musa 2.11.0.post1`, `triton 3.2.0`, `vllm 0.29.1.dev0.musa`), partitioned into two 4-GPU PCIe switch islands (`GPU 0–3` intra-switch `MPB`, `GPU 4–7` intra-switch `MPB`, cross-switch `NODE` within NUMA 0). Full hardware & package snapshots are archived in [docs/hardware_env/](docs/hardware_env/).
>
> Phase 1 hardware roofline, 2/4/8-GPU MCCL profiling, and S4000 FusedMoE Triton tuning results below are populated from real 8-GPU measurements; Sections 3–5 remain **TBD** pending completion of the full 48-layer / 12-layer / 8B runs.

### 1. Hardware Compute Roofline & 2/4/8-GPU MCCL Interconnect Roofline (`01_mccl_roofline.py`)

#### 1.1 Per-GPU Compute & Memory Roofline ([compute_roofline.csv](results/s4000_8gpu/compute_roofline.csv))

| Metric (Across GPU 0–7) | Mean | Min | Max | Notes |
| --- | :---: | :---: | :---: | --- |
| BF16 GEMM (4096×4096) | **76.00 TFLOPS** | 75.04 TFLOPS | 76.30 TFLOPS | Single-GPU compute ceiling (56 MPs) |
| BF16 GEMM (8192×4096) | **76.26 TFLOPS** | 74.69 TFLOPS | 77.04 TFLOPS | Reference GEMM for ridge point |
| GDDR6 Copy Bandwidth | **711.24 GB/s** | 710.98 GB/s | 711.75 GB/s | Device-to-device memory ceiling |
| Compute Ridge Point | **107.22 FLOPs/B** | 105.01 FLOPs/B | 108.34 FLOPs/B | `GEMM(8192×4096) / GDDR6 Copy BW` |

#### 1.2 2/4/8-GPU MCCL Collective BusBW ([mccl_roofline.csv](results/s4000_8gpu/mccl_roofline.csv))

Bus bandwidth (`bus_bw_gbs`, GB/s) at 4 MB (MoE dispatch regime), 128 MB (training gradient regime), and 256 MB (saturation):

| World / Topology / MCCL Config | AllReduce (4M / 128M / 256M) | AllGather (4M / 128M / 256M) | ReduceScatter (4M / 128M / 256M) | AlltoAll (4M / 128M / 256M) |
| --- | :---: | :---: | :---: | :---: |
| `W2` Intra-Switch `MPB` (default) | 7.17 / 8.03 / 8.06 | 4.69 / 5.48 / 5.50 | 5.26 / 6.20 / 6.24 | 10.41 / 35.13 / 36.72 |
| `W2` Intra-Switch `MPB` (`BUFF=8M, CH=16`) | 7.90 / 8.92 / 8.94 | 5.23 / 6.22 / 6.25 | 5.78 / 6.82 / 6.90 | 8.21 / 36.01 / **37.51** |
| `W2` Cross-Switch `NODE` (`BUFF=8M, CH=16`) | 7.91 / 8.90 / 8.93 | 5.24 / 6.22 / 6.25 | 5.70 / 6.82 / 6.90 | 7.82 / 26.92 / 28.07 |
| `W4` Intra-Switch `MPB` (`BUFF=8M, CH=16`) | 10.17 / 10.62 / 10.67 | 7.43 / 8.53 / 8.56 | 8.16 / 9.00 / 9.06 | 11.27 / 37.87 / **39.78** |
| `W4` Cross-Switch 2+2 (`BUFF=8M, CH=16`) | 10.20 / 10.62 / 10.68 | 7.42 / 8.53 / 8.56 | 8.12 / 8.99 / 9.06 | 10.51 / 22.75 / 24.03 |
| `W8` 4+4 Cross-Switch (default) | 6.04 / 5.75 / 5.75 | 4.77 / 4.88 / 4.88 | 5.22 / 5.07 / 5.08 | 10.46 / 15.79 / 15.72 |
| `W8` 4+4 Cross-Switch (`BUFF=8M, CH=16`) | 10.78 / 11.25 / 11.28 | 8.32 / 9.57 / 9.61 | 9.09 / 9.91 / 9.98 | 10.17 / 16.04 / **16.19** |
| **`W8` 4+4 Cross-Switch (`BUFF=8M, CH=28`)** | **13.71 / 17.37 / 17.61** | **11.35 / 15.77 / 15.97** | **12.03 / 15.81 / 16.09** | 10.22 / 15.93 / **16.21** |

#### 1.3 8-GPU MCCL Channel Sweep (`MCCL_BUFFSIZE=8MB`, 256 MB BusBW, [mccl_roofline_w8_sweep.csv](results/s4000_8gpu/mccl_roofline_w8_sweep.csv))

| `MCCL_CHANNELS` | AllReduce (GB/s) | AllGather (GB/s) | ReduceScatter (GB/s) | AlltoAll (GB/s) |
| :---: | :---: | :---: | :---: | :---: |
| `default` | 5.75 | 4.88 | 5.08 | 15.72 |
| `16` | 11.28 | 9.61 | 9.98 | 16.19 |
| `20` | 13.82 | 11.88 | 12.22 | 16.22 |
| `24` | 16.14 | 14.05 | 14.26 | 16.23 |
| **`28` (Peak)** | **17.61 (3.06×)** | **15.97 (3.27×)** | **16.09 (3.17×)** | **16.21 (flat)** |
| `29` | 16.08 | 14.90 | 14.80 | 16.21 |
| `30` | 14.58 | 13.87 | 13.41 | 16.20 |
| `31` | 13.37 | 12.92 | 12.22 | 16.20 |
| `32` | 12.45 | 12.17 | 11.25 | 16.20 |

**Key Interconnect Findings**:
- **`CH=28` Sweet Spot for Ring Collectives**: Setting `MCCL_BUFFSIZE=8MB` and `MCCL_CHANNELS=28` boosts 8-GPU `AllReduce` / `AllGather` / `ReduceScatter` by **3.06× / 3.27× / 3.17×** over default (17.61 / 15.97 / 16.09 GB/s @256 MB). Increasing channels past 28 monotonically degrades ring bandwidth (down to 12.45 GB/s at `CH=32`), and doubling buffer size to `16MB` provides no extra gain.
- **2.46× AlltoAll Cross-Switch Hard Wall**: Intra-switch 4-GPU `AlltoAll` reaches **39.78 GB/s** (@256 MB), whereas 8-GPU 4+4 cross-switch `AlltoAll` is flatly capped at **16.19–16.23 GB/s** across every channel/buffer setting (`CH=16..32`, `BUFF=8M/16M`) — a **2.46×** bandwidth drop (`39.78 / 16.19` at `CH=16`; `2.45×` at `CH=28`) imposed by the inter-switch `NODE` fabric. Environment tuning alone cannot break the EP=8 AlltoAll wall, directly motivating `Topo-EPLB` + `SourceAwareReplicaMapper` + `TBO`.

### 2. MTT S4000 FusedMoE Triton Config Tuning (`02_tune_s4000_moe.py`)

Two-stage Triton autotuning for Qwen3-30B-A3B BF16 FusedMoE (`N=768, K=2048, top_k=8`) across local expert counts `E ∈ {16, 20, 24}` (EP=8 base + redundant EPLB slots). Tuned vLLM JSON configs are archived in [configs/vllm_moe/](configs/vllm_moe/) and raw latency logs in [s4000_moe_config_tuning.csv](results/s4000_8gpu/s4000_moe_config_tuning.csv).

| Batch `M` | `E=16` Def → Tuned (μs) | `E=16` Speedup | `E=20` Def → Tuned (μs) | `E=20` Speedup | `E=24` Def → Tuned (μs) | `E=24` Speedup | `S4000_ops` GEMV (`E=16`, μs) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | 2,475.7 → 812.0 | **3.05×** | 2,459.1 → 813.1 | **3.02×** | 2,468.9 → 814.0 | **3.03×** | 315.9 |
| `2` | 4,222.9 → 1,324.6 | **3.19×** | 3,158.8 → 1,027.2 | **3.08×** | 3,548.4 → 1,080.1 | **3.29×** | 492.9 |
| `4` | 4,220.9 → 1,325.0 | **3.19×** | 4,391.0 → 1,329.7 | **3.30×** | 5,963.3 → 1,737.5 | **3.43×** | 811.7 |
| `8` | 4,389.5 → 1,329.8 | **3.30×** | 5,241.3 → 1,697.0 | **3.09×** | 6,412.4 → 2,076.5 | **3.09×** | 1,523.8 |
| `16` | 4,429.3 → 1,333.9 | **3.32×** | 5,434.2 → 1,702.3 | **3.19×** | 6,543.7 → 2,081.0 | **3.14×** | 2,956.2 |
| `24` | 4,432.4 → 1,336.3 | **3.32×** | 5,518.0 → 1,707.7 | **3.23×** | 6,480.7 → 2,097.4 | **3.09×** | 4,428.8 |
| `32` | 6,518.7 → 2,084.1 | **3.13×** | 5,604.4 → 1,711.7 | **3.27×** | 6,528.9 → 2,098.8 | **3.11×** | — |
| `48` | 6,273.9 → 2,423.7 | **2.59×** | 7,140.4 → 2,711.8 | **2.63×** | 8,539.8 → 2,732.9 | **3.12×** | — |
| `64` | 8,067.7 → 2,933.0 | **2.75×** | 7,220.3 → 2,989.8 | **2.42×** | 8,558.8 → 3,609.7 | **2.37×** | — |
| `96` | 8,484.8 → 3,944.9 | **2.15×** | 10,351.6 → 4,536.1 | **2.28×** | 9,147.0 → 4,439.5 | **2.06×** | — |
| `128` | 11,930.9 → 5,307.7 | **2.25×** | 10,072.5 → 5,125.8 | **1.97×** | 12,093.4 → 5,467.0 | **2.21×** | — |
| `256` | 52,422.3 → 8,757.7 | **5.99×** | 52,456.1 → 8,583.0 | **6.11×** | 63,627.1 → 9,756.6 | **6.52×** | — |
| `512` | 94,333.8 → 14,549.2 | **6.48×** | 99,410.1 → 15,750.1 | **6.31×** | 94,748.0 → 14,567.3 | **6.50×** | — |
| `1024` | 294,918.0 → 26,833.7 | **10.99×** | 329,475.0 → 26,813.4 | **12.29×** | 297,850.2 → 28,365.4 | **10.50×** | — |
| `2048` | 559,841.5 → 51,761.0 | **10.82×** | 589,780.9 → 51,438.0 | **11.47×** | 578,105.7 → 51,795.1 | **11.16×** | — |
| `4096` | 1,071,384.1 → 99,937.3 | **10.72×** | 1,123,705.0 → 101,030.7 | **11.12×** | 1,071,488.7 → 100,953.8 | **10.61×** | — |

- **Tuning Takeaways**: vLLM's default heuristic (`BLOCK_SIZE_K=64/128`, `num_warps=4/8`) severely underperforms on MTT S4000 (`mp_22`). Shifting to `BLOCK_SIZE_K=16` (`num_warps=1` for `M≤128`, `BLOCK_SIZE_M=64/128, BLOCK_SIZE_N=256/128, num_warps=4` for `M≥256`) delivers **1.97×–3.43×** speedup for `M≤128`, **5.99×–6.52×** for `M=256–512`, and **10.50×–12.29×** for `M=1024–4096`. Every tuned config passed strict FP32 reference validation (`rel_err = 0.00423–0.00454`). For ultra-small decode (`M≤4`), `S4000_ops.fused_moe_gemv` remains faster (`315.9–832.8 μs`), while tuned Triton overtakes GEMV starting at `M=8`.

### 3. Qwen3-30B-A3B EP=8 Controlled Ablation (`03_bench_moe_ablation.py`)

| Configuration | Cross-Switch Token Ratio | Rank Max/Mean Load | Step Latency (ms) | Speedup vs Baseline | Max Abs Diff / CosSim |
| --- | :---: | :---: | :---: | :---: | :---: |
| Baseline (Sync EP=8, No EPLB) | TBD | TBD | TBD | 1.00x | ref |
| vLLM `DefaultEplbPolicy` | TBD | TBD | TBD | TBD | TBD |
| `Topo-EPLB` (Uniform Budget) + Source-Aware | TBD | TBD | TBD | TBD | TBD |
| `Topo-EPLB` (CRAFT Adaptive) + Source-Aware | TBD | TBD | TBD | TBD | TBD |
| `TBO` (Two-Batch Async AlltoAll Overlap) | TBD | TBD | TBD | TBD | TBD |
| **Joint (`Topo-EPLB` + Source-Aware + `TBO`)** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** |

### 4. 12-Layer Homogenous MoE Training Loop (`04_bench_moe_train12l.py`)

| Mode | Forward+Backward Step (ms) | TBO Overlap Gain | Grad/Loss Alignment |
| --- | :---: | :---: | :---: |
| Sync EP=8 Training | TBD | 1.00x | ref |
| TBO Forward+Backward EP=8 | TBD | TBD | TBD |

### 5. Qwen3-8B Dense FSDP2 vs 2x4 HSDP & Native Async DCP (`05_bench_qwen8b_fsdp_dcp.py`)

| Configuration | Step Time (ms) | Tokens/s | Sync DCP Stall (ms) | Async `DefaultStager` Stall (ms) | 10-Step Resume Max Loss Diff |
| --- | :---: | :---: | :---: | :---: | :---: |
| FSDP2 (8-way 1D Mesh) | TBD | TBD | TBD | TBD | TBD |
| HSDP (2x4 Inter/Intra-Switch Mesh) | TBD | TBD | TBD | TBD | TBD |

## Quick Start

### Local Unit Tests (CPU, No GPU Required)

```bash
pip install -e ".[dev]"
pytest
```

### 8-GPU MTT S4000 Reproduction Commands

```bash
# 1. Profile 48-layer Qwen3-30B-A3B router skew on real mixed-domain corpus
torchrun --nproc_per_node=8 benchmarks/02_profile_router_skew.py \
    --model-dir /dev/shm/models/Qwen3-30B-A3B \
    --out-json results/qwen3_30b_router_skew.json

# 2. Controlled EP=8 ablation + numerical equivalence check + Perfetto trace
torchrun --nproc_per_node=8 benchmarks/03_bench_moe_ablation.py \
    --model-dir /dev/shm/models/Qwen3-30B-A3B \
    --skew-json results/qwen3_30b_router_skew.json \
    --redundant-per-layer 16 \
    --tokens-per-rank 1024 \
    --num-domains 2 \
    --verify-precision \
    --profile --trace-dir traces/ablation

# 3. 12-layer MoE EP=8 differentiable forward+backward TBO training benchmark
torchrun --nproc_per_node=8 benchmarks/04_bench_moe_train12l.py \
    --model-dir /dev/shm/models/Qwen3-30B-A3B \
    --num-layers 12 \
    --tokens-per-rank 512 \
    --steps 15

# 4. 8-GPU Qwen3-8B FSDP2 vs 2x4 HSDP + native DefaultStager Async DCP audit
torchrun --nproc_per_node=8 benchmarks/05_bench_qwen8b_fsdp_dcp.py \
    --ckpt-dir /dev/shm/dcp_audit_ckpts \
    --steps 20 --ckpt-step 10
```

## Upstream vLLM Integration

See [patches/vllm_topo_eplb_design.md](patches/vllm_topo_eplb_design.md) for the exact vLLM 0.29.1 integration design anchored to file paths and line numbers in `vllm/distributed/eplb/` and `vllm/model_executor/layers/fused_moe/router/base_router.py`.
