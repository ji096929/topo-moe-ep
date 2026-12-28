# topo-moe-ep

面向层级式多卡互联拓扑（如单机 8×MTT S4000 双 PCIe 5.0 Switch 4+4 拓扑）的**拓扑感知专家并行负载均衡（Topo-EPLB）**、**负载均衡的源感知副本路由（Source-Aware Replica Routing）**与**双微批通信计算重叠（Two-Batch Overlap, TBO）**框架。

## 背景与动机

在单机 8 卡、经由两颗 PCIe 5.0 Switch 划分为两个 4 卡互联域（4+4 GPU，Switch 间通过带宽较低的 Root Complex / NUMA 总线相连）的硬件平台上，对 **Qwen3-30B-A3B** 这类无分组（ungrouped）MoE 模型（`128` 个逻辑专家、`top_k=8`、`48` 层、`num_groups=1`）启用专家并行（EP=8）时，vLLM 标准 EPLB 会同时暴露出两类相互叠加的性能瓶颈：

1. **拓扑盲的专家放置策略（`DefaultEplbPolicy`）**：当 `num_nodes == 1` 或 `num_groups == 1` 时，vLLM 会退化为全局扁平贪心 LPT（Longest Processing Time）装箱，完全不感知机内双 Switch 边界。即便进入多节点层级模式（`num_nodes > 1`），vLLM 也会先将逻辑专家互斥地划分到各个节点，再在节点内部各自复制副本；这会导致单个热点专家的所有物理副本都被锁死在同一侧 Switch 域内，来自对侧 Switch 域的 token 必须 100% 跨越低速 Switch 间链路。
2. **源位置盲的全局均匀副本哈希（`base_router.py`）**：vLLM 采用 Knuth 乘法哈希，将 token 均匀分散到该逻辑专家的全部物理副本上，完全不考虑 token 源自哪一侧 Switch 域。反过来，若简单采用“100% 本域优先”的朴素策略，一旦本域副本数占比低于本域流量需求占比（例如 50%/50% 均等需求下，Switch 0 持有 2 个副本、Switch 1 仅持有 1 个副本），就会引发严重的**过度亲和拖尾（over-affinity straggler）**，造成本域单副本过载。

## 系统架构

```text
                       [ 真实混合领域语料 + 48 层负载采集器 ]
                                         |
                                         v
  +-------------------------------------------------------------------------------+
  | 1. TopologyAwareEplbPolicy (100% 兼容 vLLM AbstractEplbPolicy 接口)
  |    - 跨 Switch 域热点专家复制：确保两侧 Switch 域均覆盖热点专家
  |    - 域间负载均衡 + 同专家副本异卡装箱 (Domain-balanced & distinct-GPU packing)
  |    - 迁移感知的匈牙利算法 (Hungarian) GPU 槽包匹配 + 卡内槽位保留
  |    - CRAFT 风格的逐层自适应冗余副本预算分配器
  +-------------------------------------------------------------------------------+
                                         |
                           physical_to_logical_map [L, R]
                                         |
                                         v
  +-------------------------------------------------------------------------------+
  | 2. SourceAwareReplicaMapper (闭式解负载均衡本地化上限)
  |    - 精确分层注水分配：本卡 (Self-GPU) -> 同 Switch 域 -> 跨 Switch 域
  |    - 可证明同时达到理论最小 (TV 最优) 跨 Switch 流量与精确 1/K 副本负载均衡
  |    - 无分支静态单 Rank 查找表 (LUT)，完全兼容 CUDA/MUSA Graph
  |    - 可直接导出为 vLLM _eplb_map_and_record_i32_kernel 兼容 LUT (0 行 kernel 改动)
  +-------------------------------------------------------------------------------+
                                         |
                                         v
  +-------------------------------------------------------------------------------+
  | 3. MoEEP8Engine 与对照消融实验套件 (Qwen3-30B-A3B + Qwen3-8B Dense)
  |    - 按 Rank 懒加载 safetensors 权重 (避免 8 进程各占 60GB 主机内存导致 OOM)
  |    - 支持 vLLM fused_experts (use_mp22_fused_moe / MUTLASS) 与 torch._grouped_mm
  |    - 在独立 MCCL comm_stream 上实现双微批重叠 (TBO) 异步 AlltoAll
  |    - 覆盖 48 层推理 + 12 层可微前向/反向训练闭环
  |    - 严格数值等价性校验 + 安全的 Perfetto trace 导出
  |    - 8 卡 Qwen3-8B FSDP2 vs 2x4 HSDP 对比 + PyTorch DefaultStager Async DCP 审计
  +-------------------------------------------------------------------------------+
```

## 仓库目录结构

```text
topo-moe-ep/
├── README.md
├── pyproject.toml
├── .gitignore
├── docs/
│   └── hardware_env/            # 8×MTT S4000 mthreads-gmi 信息、互联拓扑矩阵与 pip freeze 快照
├── configs/
│   └── vllm_moe/                # 调优后的 vLLM FusedMoE Triton JSON 配置 (E=16/20/24, N=768)
├── results/
│   └── s4000_8gpu/              # 原始 CSV 实测数据 (算力/MCCL Roofline、W8 通道扫描、MoE 算子调优)
├── src/topo_moe_ep/
│   ├── __init__.py
│   ├── vllm_eplb_topo.py        # TopologyAwareEplbPolicy 策略与 allocate_layer_budgets 预算分配
│   ├── source_aware_router.py   # SourceAwareReplicaMapper 路由器、vLLM LUT 导出与 Triton 辅助实现
│   ├── workload_builder.py      # 混合领域语料构造器与 48 层路由偏斜采集器
│   ├── moe_ep8_engine.py        # Qwen3-30B-A3B EP=8 执行引擎 (Baseline/TBO/Topo-EPLB/Joint)
│   └── fsdp_dcp_audit.py        # Qwen3-8B FSDP2 vs 2x4 HSDP 与 Async DCP 审计引擎
├── benchmarks/
│   ├── 01_mccl_roofline.py      # 单卡算力/显存与 MCCL 域内/跨 Switch 互联 Roofline 基准测试
│   ├── 02_profile_router_skew.py# 48 层 Qwen3-30B-A3B 真实语料路由偏斜采集脚本
│   ├── 02_tune_s4000_moe.py     # 两阶段 MTT S4000 FusedMoE Triton 自动调优脚本
│   ├── 03_bench_moe_ablation.py # EP=8 对照消融实验 + 数值精度核验 + Perfetto trace 采集
│   ├── 04_bench_moe_train12l.py # 12 层 MoE EP=8 前向+反向 TBO 训练闭环基准测试
│   └── 05_bench_qwen8b_fsdp_dcp.py # 8 卡 Qwen3-8B FSDP2 vs HSDP + Async DCP 断点续训校验
├── patches/
│   └── vllm_topo_eplb_design.md # 上游 vLLM 0.29.1 PR 补丁设计说明书
└── tests/
    ├── test_topo_eplb.py        # Topo-EPLB 放置、迁移匹配与逐层预算分配单元测试
    └── test_source_aware_router.py # 本地化上限、负载均衡与 vLLM LUT 兼容性单元测试
```

## 基准实测结果（8×MTT S4000 4+4 双 PCIe 5.0 Switch）

> **测试环境**：8×摩尔线程 **MTT S4000**（`mp_22` 架构，56 个 MP，48 GiB GDDR6，PCIe 5.0 x16，驱动 `5.2.0-server`，`torch_musa 2.11.0.post1`，`triton 3.2.0`，`vllm 0.29.1.dev0.musa`），硬件拓扑划分为两个 4 卡 PCIe Switch 域（`GPU 0–3` 域内互联类型为 `MPB`，`GPU 4–7` 域内互联类型为 `MPB`，跨 Switch 互联类型为同一 NUMA 0 下的 `NODE`）。完整硬件状态与软件依赖快照归档于 [docs/hardware_env/](docs/hardware_env/)。
>
> 下文第 1–2 节的硬件 Roofline、2/4/8 卡 MCCL 互联摸底及 S4000 FusedMoE Triton 调优结果均来自 8 卡真机实测；第 3–5 节的 48 层推理消融、12 层训练闭环与 8B FSDP/HSDP 实验数据目前保持 **TBD**，待完整实验运行完毕后回填。

### 1. 硬件算力 Roofline 与 2/4/8 卡 MCCL 互联 Roofline（`01_mccl_roofline.py`）

#### 1.1 单卡计算与显存带宽 Roofline（[compute_roofline.csv](results/s4000_8gpu/compute_roofline.csv)）

| 指标（GPU 0–7 统计） | 均值 | 最小值 | 最大值 | 说明 |
| --- | :---: | :---: | :---: | --- |
| BF16 GEMM (4096×4096) | **76.00 TFLOPS** | 75.04 TFLOPS | 76.30 TFLOPS | 单卡算力上限（56 MPs） |
| BF16 GEMM (8192×4096) | **76.26 TFLOPS** | 74.69 TFLOPS | 77.04 TFLOPS | 计算脊点（ridge point）基准 GEMM |
| GDDR6 拷贝带宽 | **711.24 GB/s** | 710.98 GB/s | 711.75 GB/s | 卡内显存读写带宽上限 |
| 计算脊点（Compute Ridge Point） | **107.22 FLOPs/B** | 105.01 FLOPs/B | 108.34 FLOPs/B | `GEMM(8192×4096) / GDDR6 Copy BW` |

#### 1.2 2/4/8 卡 MCCL 集合通信总线带宽 BusBW（[mccl_roofline.csv](results/s4000_8gpu/mccl_roofline.csv)）

下表汇总了 4 MB（MoE dispatch 典型包长）、128 MB（训练梯度同步典型包长）与 256 MB（带宽饱和区）下的总线带宽（`bus_bw_gbs`，单位 GB/s）：

| 卡数 / 拓扑 / MCCL 配置 | AllReduce (4M / 128M / 256M) | AllGather (4M / 128M / 256M) | ReduceScatter (4M / 128M / 256M) | AlltoAll (4M / 128M / 256M) |
| --- | :---: | :---: | :---: | :---: |
| `W2` 域内 `MPB` (default) | 7.17 / 8.03 / 8.06 | 4.69 / 5.48 / 5.50 | 5.26 / 6.20 / 6.24 | 10.41 / 35.13 / 36.72 |
| `W2` 域内 `MPB` (`BUFF=8M, CH=16`) | 7.90 / 8.92 / 8.94 | 5.23 / 6.22 / 6.25 | 5.78 / 6.82 / 6.90 | 8.21 / 36.01 / **37.51** |
| `W2` 跨 Switch `NODE` (`BUFF=8M, CH=16`) | 7.91 / 8.90 / 8.93 | 5.24 / 6.22 / 6.25 | 5.70 / 6.82 / 6.90 | 7.82 / 26.92 / 28.07 |
| `W4` 域内 `MPB` (`BUFF=8M, CH=16`) | 10.17 / 10.62 / 10.67 | 7.43 / 8.53 / 8.56 | 8.16 / 9.00 / 9.06 | 11.27 / 37.87 / **39.78** |
| `W4` 跨 Switch 2+2 (`BUFF=8M, CH=16`) | 10.20 / 10.62 / 10.68 | 7.42 / 8.53 / 8.56 | 8.12 / 8.99 / 9.06 | 10.51 / 22.75 / 24.03 |
| `W8` 4+4 跨 Switch (default) | 6.04 / 5.75 / 5.75 | 4.77 / 4.88 / 4.88 | 5.22 / 5.07 / 5.08 | 10.46 / 15.79 / 15.72 |
| `W8` 4+4 跨 Switch (`BUFF=8M, CH=16`) | 10.78 / 11.25 / 11.28 | 8.32 / 9.57 / 9.61 | 9.09 / 9.91 / 9.98 | 10.17 / 16.04 / **16.19** |
| **`W8` 4+4 跨 Switch (`BUFF=8M, CH=28`)** | **13.71 / 17.37 / 17.61** | **11.35 / 15.77 / 15.97** | **12.03 / 15.81 / 16.09** | 10.22 / 15.93 / **16.21** |

#### 1.3 8 卡 MCCL 通道数扫描（`MCCL_BUFFSIZE=8MB`，256 MB BusBW，[mccl_roofline_w8_sweep.csv](results/s4000_8gpu/mccl_roofline_w8_sweep.csv)）

| `MCCL_CHANNELS` | AllReduce (GB/s) | AllGather (GB/s) | ReduceScatter (GB/s) | AlltoAll (GB/s) |
| :---: | :---: | :---: | :---: | :---: |
| `default` | 5.75 | 4.88 | 5.08 | 15.72 |
| `16` | 11.28 | 9.61 | 9.98 | 16.19 |
| `20` | 13.82 | 11.88 | 12.22 | 16.22 |
| `24` | 16.14 | 14.05 | 14.26 | 16.23 |
| **`28`（峰值）** | **17.61 (3.06×)** | **15.97 (3.27×)** | **16.09 (3.17×)** | **16.21（持平）** |
| `29` | 16.08 | 14.90 | 14.80 | 16.21 |
| `30` | 14.58 | 13.87 | 13.41 | 16.20 |
| `31` | 13.37 | 12.92 | 12.22 | 16.20 |
| `32` | 12.45 | 12.17 | 11.25 | 16.20 |

**关键互联结论**：
- **Ring 类集合通信的 `CH=28` 甜点区**：配置 `MCCL_BUFFSIZE=8MB` 与 `MCCL_CHANNELS=28` 后，8 卡 `AllReduce` / `AllGather` / `ReduceScatter` 在 256 MB 下的总线带宽较默认配置分别提升 **3.06× / 3.27× / 3.17×**（达到 17.61 / 15.97 / 16.09 GB/s）。通道数超过 28 后，Ring 带宽单调下滑（`CH=32` 时跌至 12.45 GB/s），而将缓冲区翻倍至 `16MB` 也无额外增益。
- **`AlltoAll` 跨 Switch 2.46× 硬件带宽墙**：同 Switch 域内 4 卡 `AlltoAll` 可达 **39.78 GB/s**（@256 MB），但 8 卡 4+4 跨 Switch `AlltoAll` 在全部通道与缓冲区组合下（`CH=16..32`、`BUFF=8M/16M`）均被死死压在 **16.19–16.23 GB/s**——受限于跨 Switch `NODE` 互联带宽，较域内直降 **2.46×**（`CH=16` 时 `39.78 / 16.19`；`CH=28` 时为 `2.45×`）。仅靠调优 MCCL 环境变量无法突破 EP=8 `AlltoAll` 带宽墙，这直接确立了引入 `Topo-EPLB` + `SourceAwareReplicaMapper` + `TBO` 的工程必要性。

### 2. MTT S4000 FusedMoE Triton 配置调优（`02_tune_s4000_moe.py`）

针对 Qwen3-30B-A3B 的 BF16 FusedMoE（`N=768, K=2048, top_k=8`），在单卡本地专家数 `E ∈ {16, 20, 24}`（对应 EP=8 基础专家槽位及叠加 EPLB 冗余副本后的槽位规模）上完成了两阶段 Triton 自动调优。调优生成的 vLLM JSON 配置归档于 [configs/vllm_moe/](configs/vllm_moe/)，原始时延数据见 [s4000_moe_config_tuning.csv](results/s4000_8gpu/s4000_moe_config_tuning.csv)。

| Batch `M` | `E=16` 默认 → 调优 (μs) | `E=16` 加速比 | `E=20` 默认 → 调优 (μs) | `E=20` 加速比 | `E=24` 默认 → 调优 (μs) | `E=24` 加速比 | `S4000_ops` GEMV (`E=16`, μs) |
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

- **调优结论**：vLLM 默认启发式配置（`BLOCK_SIZE_K=64/128`、`num_warps=4/8`）在 MTT S4000（`mp_22`）上性能严重偏低。切换至 `BLOCK_SIZE_K=16`（`M≤128` 时 `num_warps=1`；`M≥256` 时 `BLOCK_SIZE_M=64/128, BLOCK_SIZE_N=256/128, num_warps=4`）后，在 `M≤128` 区间获得 **1.97×–3.43×** 加速，在 `M=256–512` 区间获得 **5.99×–6.52×** 加速，在 `M=1024–4096` 区间获得 **10.50×–12.29×** 加速。全部调优配置均已通过严格的 FP32 参考精度验证（`rel_err = 0.00423–0.00454`）。在极小 batch 解码场景（`M≤4`）下，`S4000_ops.fused_moe_gemv` 仍占优势（`315.9–832.8 μs`）；从 `M=8` 开始，调优后的 Triton 算子全面反超 GEMV。

### 3. Qwen3-30B-A3B EP=8 对照消融实验（`03_bench_moe_ablation.py`）

| 实验配置 | 跨 Switch Token 占比 | 单卡负载 Max/Mean | 单步时延 (ms) | 相对基线加速比 | Max Abs Diff / CosSim |
| --- | :---: | :---: | :---: | :---: | :---: |
| Baseline（同步 EP=8，无 EPLB） | TBD | TBD | TBD | 1.00x | ref |
| vLLM `DefaultEplbPolicy` | TBD | TBD | TBD | TBD | TBD |
| `Topo-EPLB`（均匀预算）+ Source-Aware | TBD | TBD | TBD | TBD | TBD |
| `Topo-EPLB`（CRAFT 自适应预算）+ Source-Aware | TBD | TBD | TBD | TBD | TBD |
| `TBO`（双微批异步 AlltoAll 重叠） | TBD | TBD | TBD | TBD | TBD |
| **Joint（`Topo-EPLB` + Source-Aware + `TBO`）** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** |

### 4. 12 层同构 MoE 训练闭环（`04_bench_moe_train12l.py`）

| 运行模式 | 前向+反向单步耗时 (ms) | TBO 重叠加速比 | 梯度 / Loss 对齐情况 |
| --- | :---: | :---: | :---: |
| 同步 EP=8 训练 | TBD | 1.00x | ref |
| TBO 前向+反向 EP=8 训练 | TBD | TBD | TBD |

### 5. Qwen3-8B Dense FSDP2 vs 2×4 HSDP 与原生 Async DCP 审计（`05_bench_qwen8b_fsdp_dcp.py`）

| 实验配置 | 单步耗时 (ms) | 吞吐 (Tokens/s) | 同步 DCP 停顿 (ms) | 异步 `DefaultStager` 停顿 (ms) | 10 步续训最大 Loss 偏差 |
| --- | :---: | :---: | :---: | :---: | :---: |
| FSDP2（8 卡 1D Mesh） | TBD | TBD | TBD | TBD | TBD |
| HSDP（2×4 跨 Switch / 域内 Mesh） | TBD | TBD | TBD | TBD | TBD |

## 快速开始

### 本地单元测试（仅需 CPU，无需 GPU）

```bash
pip install -e ".[dev]"
pytest
```

### 8 卡 MTT S4000 复现命令

```bash
# 1. 在真实混合领域语料上采集 Qwen3-30B-A3B 全部 48 层的路由负载偏斜
torchrun --nproc_per_node=8 benchmarks/02_profile_router_skew.py \
    --model-dir /dev/shm/models/Qwen3-30B-A3B \
    --out-json results/qwen3_30b_router_skew.json

# 2. 运行 EP=8 对照消融实验 + 数值等价性校验 + Perfetto trace 导出
torchrun --nproc_per_node=8 benchmarks/03_bench_moe_ablation.py \
    --model-dir /dev/shm/models/Qwen3-30B-A3B \
    --skew-json results/qwen3_30b_router_skew.json \
    --redundant-per-layer 16 \
    --tokens-per-rank 1024 \
    --num-domains 2 \
    --verify-precision \
    --profile --trace-dir traces/ablation

# 3. 运行 12 层 MoE EP=8 可微前向+反向 TBO 训练基准测试
torchrun --nproc_per_node=8 benchmarks/04_bench_moe_train12l.py \
    --model-dir /dev/shm/models/Qwen3-30B-A3B \
    --num-layers 12 \
    --tokens-per-rank 512 \
    --steps 15

# 4. 运行 8 卡 Qwen3-8B FSDP2 vs 2x4 HSDP 对比及原生 DefaultStager Async DCP 审计
torchrun --nproc_per_node=8 benchmarks/05_bench_qwen8b_fsdp_dcp.py \
    --ckpt-dir /dev/shm/dcp_audit_ckpts \
    --steps 20 --ckpt-step 10
```

## 上游 vLLM 集成方案

完整的 vLLM 0.29.1 上游 PR 设计方案见 [patches/vllm_topo_eplb_design.md](patches/vllm_topo_eplb_design.md)，其中所有修改点均已精确锚定至 `vllm/distributed/eplb/` 与 `vllm/model_executor/layers/fused_moe/router/base_router.py` 的对应文件路径和行号。
