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

> Experimental numbers below will be populated after the 8-GPU MTT S4000 benchmark suite finishes.

### 1. Hardware & MCCL Interconnect Roofline (`01_mccl_roofline.py`)

| Metric | Intra-Switch (4 GPU, MPB) | Cross-Switch (8 GPU, 4+4) | Notes |
| --- | :---: | :---: | --- |
| Per-GPU BF16 GEMM (8192x4096) | TBD TFLOPS | TBD TFLOPS | Single-GPU compute ceiling |
| GDDR6 Copy Bandwidth | TBD GB/s | TBD GB/s | Ridge point: TBD FLOPs/B |
| AlltoAll BusBW (4 MB) | TBD GB/s | TBD GB/s | MoE dispatch packet regime |
| AllReduce BusBW (128 MB) | TBD GB/s | TBD GB/s | Training gradient regime |

### 2. Qwen3-30B-A3B EP=8 Controlled Ablation (`03_bench_moe_ablation.py`)

| Configuration | Cross-Switch Token Ratio | Rank Max/Mean Load | Step Latency (ms) | Speedup vs Baseline | Max Abs Diff / CosSim |
| --- | :---: | :---: | :---: | :---: | :---: |
| Baseline (Sync EP=8, No EPLB) | TBD | TBD | TBD | 1.00x | ref |
| vLLM `DefaultEplbPolicy` | TBD | TBD | TBD | TBD | TBD |
| `Topo-EPLB` (Uniform Budget) + Source-Aware | TBD | TBD | TBD | TBD | TBD |
| `Topo-EPLB` (CRAFT Adaptive) + Source-Aware | TBD | TBD | TBD | TBD | TBD |
| `TBO` (Two-Batch Async AlltoAll Overlap) | TBD | TBD | TBD | TBD | TBD |
| **Joint (`Topo-EPLB` + Source-Aware + `TBO`)** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** |

### 3. 12-Layer Homogenous MoE Training Loop (`04_bench_moe_train12l.py`)

| Mode | Forward+Backward Step (ms) | TBO Overlap Gain | Grad/Loss Alignment |
| --- | :---: | :---: | :---: |
| Sync EP=8 Training | TBD | 1.00x | ref |
| TBO Forward+Backward EP=8 | TBD | TBD | TBD |

### 4. Qwen3-8B Dense FSDP2 vs 2x4 HSDP & Native Async DCP (`05_bench_qwen8b_fsdp_dcp.py`)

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
