# topo-moe-ep

面向层级式多卡互联拓扑（以单机 8×MTT S4000 双 PCIe 5.0 Switch 4+4 拓扑为实测平台）的**拓扑感知专家并行负载均衡（Topo-EPLB）**、**负载均衡的源感知副本路由（Source-Aware Replica Routing）**、**双微批通信计算重叠（TBO）实证评测**与 **MUSA 原生 FSDP2/HSDP + 环形锁页池 Async DCP 审计框架**。

全部实验均在真实 8×MTT S4000（`mp_22` 架构，48 GiB GDDR6/卡）整机上基于真实 **Qwen3-30B-A3B**（48 层 128 专家）与 **Qwen3-8B**（36 层稠密模型）权重完成端到端实测与 Perfetto Trace 剖析。

---

## 核心实测成果一览

| 维度 | 核心实测发现与量化指标 | 原始证据文件 |
| :--- | :--- | :--- |
| **硬件互联摸底与 MCCL 调优** | 单卡 BF16 GEMM 峰值 `76.26 TFLOPS`、显存带宽 `711.24 GB/s`；8 卡 `MCCL_BUFFSIZE=8MB, CH=28` 使 `AllReduce / AllGather / ReduceScatter` 较默认提升 **`3.06× / 3.27× / 3.17×`**；但 `AlltoAll` 从 4 卡同 Switch `39.78 GB/s` 骤降至 8 卡跨 Switch `16.21 GB/s`（**`2.46×` 物理断崖**），调参纹丝不动 | [compute_roofline.csv](results/s4000_8gpu/compute_roofline.csv) / [mccl_roofline.csv](results/s4000_8gpu/mccl_roofline.csv) / [mccl_roofline_w8_sweep.csv](results/s4000_8gpu/mccl_roofline_w8_sweep.csv) |
| **FusedMoE Triton 调优** | 针对 `Qwen3-30B-A3B`（`N=768, K=2048`）生成 `E=16..24` 共 9 份 S4000 Triton JSON 配置，较默认启发式获 **`1.97×–12.29×`** 加速（`M=1024–4096` 达 `10.50×–12.29×`），通过 FP32 参考精度核验 | [s4000_moe_config_tuning.csv](results/s4000_8gpu/s4000_moe_config_tuning.csv) / [configs/vllm_moe/](configs/vllm_moe/) |
| **48 层真实路由偏斜与漂移** | 真实四领域语料采样 `65,536` tokens（48 层共 `2,516.6 万` 次路由）：专家负载 `Max/Mean` 均值 **`6.64×`**（L30 峰值 **`11.95×`**）、Gini `0.545`；代码+数学（Domain A）切至中英文（Domain B）平均总变差 **`TV=0.622`**、Top-16 重合度 **`Jaccard=0.093`** | [qwen3_30b_router_skew.json](results/s4000_8gpu/qwen3_30b_router_skew.json) / [qwen3_30b_router_skew_domains.json](results/s4000_8gpu/qwen3_30b_router_skew_domains.json) |
| **48 层 EP=8 推理消融** | `b8s512`（32K tok/步，`R=32`）下 `vLLM DefaultEplb` 跨 Switch 流量未降反升（`-0.12%`，仅 `1.008×`）；**`Topo-EPLB (CRAFT) + 源端亲和路由`** 削减 **`54.66%`** 跨 Switch 流量，端到端吞吐达 **`23,672.8 tok/s`**（**`1.260×` vs Baseline / `1.251×` vs vLLM Default**，输出 `CosSim=1.0000000`）；`b4s512` Perfetto 证实 MCCL 暴露 `AlltoAll` 由 `300.2 ms` 降至 `157.7 ms`（**`-47.5%`**） | [moe48l_ablation_b8s512.csv](results/s4000_8gpu/moe48l_ablation_b8s512.csv) / [moe48l_trace_breakdown.csv](results/s4000_8gpu/moe48l_trace_breakdown.csv) |
| **帕累托前沿与在线迁移** | 冗余槽位 `R=0→64`（`+0..+3.38 GB/卡`）跨 Switch 流量最高降 **`66.83%`**、吞吐达 **`1.182×`**（`b4s512`）；Domain A→B 在线迁移引入匈牙利槽位复用后，原位零拷贝槽位由 `88` 增至 **`1,826 / 7,680`（`20.75×`）**，48 层迁移仅 **`497.9 ms`**（`WDiff=0.0`），仅需 **`3.6 step`** 回本 | [moe48l_pareto_sweep.csv](results/s4000_8gpu/moe48l_pareto_sweep.csv) / [moe48l_online_migration.csv](results/s4000_8gpu/moe48l_online_migration.csv) |
| **两项反直觉硬件实证** | ① `mp_22` 双流 GEMM+MCCL 硬件重叠上限仅 **`6.1%–12.9%`**（与 `torch_musa` 禁用 `< mp_31` overlap 吻合），导致 12 层训练与 48 层推理 TBO 均为负收益（`0.64×–0.85×`）；② MCCL 2.11.4 强制 `RING_LL` 使 `2×4 HSDP` 净增 **`+3.54 s`**（2 步）跨 Switch `AllReduce`，端到端反比 8 卡 `FSDP2` 慢 **`+34.0%`** | [mp22_dual_stream_overlap.csv](results/s4000_8gpu/mp22_dual_stream_overlap.csv) / [moe12l_train_gmm_seq512.json](results/s4000_8gpu/moe12l_train_gmm_seq512.json) / [qwen8b_trace_breakdown.csv](results/s4000_8gpu/qwen8b_trace_breakdown.csv) |
| **91.56 GiB 原生 Async DCP 修复** | 定位并修复 PyTorch DCP 在 MUSA 下 `FileSystemWriter(thread_count=1)` 与 `DefaultStager(pin=True)` 双必崩问题；基于 **`512 MiB/卡` 固定环形锁页池 + `musa.Event` 写前守卫** 的 `MusaPinnedAsyncStager` 将前台触发停顿由 `10.96 s` 压至 **`48.3 ms`（降 `226.9×`）**、有效训练停顿压至 **`3.63 s`（降 `3.02×`）**，连续 10 步断点续训 **`MaxLossDiff = 0.0000000`** | [qwen8b_fsdp_dcp_final.json](results/s4000_8gpu/qwen8b_fsdp_dcp_final.json) / [docs/bugs_and_upstream_prs.md](docs/bugs_and_upstream_prs.md) |

---

## 背景与系统设计

在单机 8 卡双 PCIe 5.0 Switch（4+4 GPU，Switch 间经由带宽较低的 Root Complex / NUMA 总线互联）平台上，对 **Qwen3-30B-A3B** 这类无分组（`num_groups=1`）MoE 模型启用 `EP=8` 时，vLLM 原生 EPLB 存在两重结构性瓶颈：

1. **拓扑盲的专家放置（`DefaultEplbPolicy`）**：在 `num_nodes == 1` 或 `num_groups == 1` 时退化为全局扁平贪心 LPT 装箱，不感知机内双 Switch 边界；即便在多节点层级模式下，其先互斥划分专家再节点内复制的设计，也会将热点专家的全部物理副本锁死在同一侧 Switch 域，迫使对侧 Switch 的 token 100% 跨低速互联。
2. **源位置盲的均匀副本哈希（`base_router.py`）**：所有 EP Rank 共享相同的 `logical_to_physical_map`，通过 Knuth 乘法哈希在全部副本间均匀分发，完全丢弃域内局部性；而若采用朴素的“100% 本域优先（`naive_local`）”，在域内副本占比低于需求占比时又会引发单副本过载拖尾。

```text
                       [ 真实混合领域语料 + 48 层路由负载采集器 ]
                                         |
                                         v
  +-------------------------------------------------------------------------------+
  | 1. TopologyAwareEplbPolicy（100% 兼容 vLLM AbstractEplbPolicy 接口）
  |    - 跨 Switch 域热点专家覆盖：确保两侧 Switch 域均部署高频专家副本
  |    - 域间负载均衡 + 同专家异卡装箱（Domain-balanced & distinct-GPU packing）
  |    - 迁移感知的匈牙利算法（Hungarian）GPU 槽包匹配 + 卡内原位槽位复用
  |    - CRAFT 风格的逐层自适应冗余槽位预算分配器
  +-------------------------------------------------------------------------------+
                                         |
                           physical_to_logical_map [L, R]
                                         |
                                         v
  +-------------------------------------------------------------------------------+
  | 2. SourceAwareReplicaMapper（闭式解负载均衡本地化上限 locality_cap）
  |    - 三层精确注水分配：本卡 (Self-GPU) -> 同 Switch 域 -> 跨 Switch 域
  |    - 可证明同时达到理论最小（TV 最优）跨 Switch 流量与精确 1/K 副本负载均衡
  |    - 无分支单 Rank 静态 LUT，零额外 kernel 改动即可兼容 vLLM Triton 路由与 Graph
  +-------------------------------------------------------------------------------+
                                         |
                                         v
  +-------------------------------------------------------------------------------+
  | 3. 8 卡真机闭环评测与生产稳定性审计引擎
  |    - MoEEP8Engine：按 Rank 懒加载 safetensors，支持 48L 推理消融/帕累托/在线迁移 + 12L 训练
  |    - Qwen3-8B FSDP2 vs 2×4 HSDP 剖析 + 512 MiB 环形锁页池 MusaPinnedAsyncStager
  +-------------------------------------------------------------------------------+
```

---

## 详细实验结果与分析

> **测试环境**：8×摩尔线程 **MTT S4000**（`mp_22` 架构，56 MP，48 GiB GDDR6/卡，PCIe 5.0 x16，驱动 `5.2.0-server`，`torch_musa 2.11.0.post1`，`triton 3.2.0`，`vllm 0.29.1.dev0.musa`），硬件拓扑划分为两个 4 卡 PCIe Switch 域（`GPU 0–3` 与 `GPU 4–7` 域内为 `MPB`，跨 Switch 为同 NUMA 0 下的 `NODE`）。硬件与依赖快照归档于 [docs/hardware_env/](docs/hardware_env/)。

### 1. 硬件算力与 MCCL 互联屋顶线（`01_mccl_roofline.py`）

![MCCL 互联屋顶线与 8 卡通道扫描](docs/figures/fig1_mccl_roofline.png)

- **单卡算力与显存屋顶线（[compute_roofline.csv](results/s4000_8gpu/compute_roofline.csv)）**：8 卡均值 BF16 GEMM(`4096×4096`) **`76.00 TFLOPS`**、GEMM(`8192×4096`) **`76.26 TFLOPS`**（范围 `74.69–77.04`）、GDDR6 拷贝带宽 **`711.24 GB/s`**，计算脊点 **`107.22 FLOPs/B`**。
- **2/4/8 卡 MCCL 总线带宽（[mccl_roofline.csv](results/s4000_8gpu/mccl_roofline.csv) & [mccl_roofline_w8_sweep.csv](results/s4000_8gpu/mccl_roofline_w8_sweep.csv)）**：

| 卡数 / 拓扑 / MCCL 配置 | AllReduce (4M / 128M / 256M) | AllGather (4M / 128M / 256M) | ReduceScatter (4M / 128M / 256M) | AlltoAll (4M / 128M / 256M) |
| :--- | :---: | :---: | :---: | :---: |
| `W2` 域内 `MPB` (`BUFF=8M, CH=16`) | 7.90 / 8.92 / 8.94 | 5.23 / 6.22 / 6.25 | 5.78 / 6.82 / 6.90 | 8.21 / 36.01 / **37.51** |
| `W4` 域内 `MPB` (`BUFF=8M, CH=16`) | 10.17 / 10.62 / 10.67 | 7.43 / 8.53 / 8.56 | 8.16 / 9.00 / 9.06 | 11.27 / 37.87 / **39.78** |
| `W4` 跨 Switch 2+2 (`BUFF=8M, CH=16`) | 10.20 / 10.62 / 10.68 | 7.42 / 8.53 / 8.56 | 8.12 / 8.99 / 9.06 | 10.51 / 22.75 / 24.03 |
| `W8` 4+4 跨 Switch (default) | 6.04 / 5.75 / 5.75 | 4.77 / 4.88 / 4.88 | 5.22 / 5.07 / 5.08 | 10.46 / 15.79 / 15.72 |
| `W8` 4+4 跨 Switch (`BUFF=8M, CH=16`) | 10.78 / 11.25 / 11.28 | 8.32 / 9.57 / 9.61 | 9.09 / 9.91 / 9.98 | 10.17 / 16.04 / **16.19** |
| **`W8` 4+4 跨 Switch (`BUFF=8M, CH=28`)** | **13.71 / 17.37 / 17.61** | **11.35 / 15.77 / 15.97** | **12.03 / 15.81 / 16.09** | 10.22 / 15.93 / **16.21** |
| `W8` 4+4 跨 Switch (`BUFF=8M, CH=32`) | 10.64 / 12.23 / 12.45 | 9.33 / 11.98 / 12.17 | 9.15 / 11.09 / 11.25 | 10.21 / 15.91 / 16.20 |

> **关键互联发现**：① `CH=28` 是 8 卡 Ring 集合通信的唯一甜点峰值（较默认提升 `3.06×–3.27×`，高于 28 后单调回落）；② 4 卡域内 `AlltoAll`（`39.78 GB/s`）到 8 卡跨 Switch `AlltoAll`（`16.19–16.23 GB/s`）存在 **`2.46×`** 物理带宽断崖，单纯调参无法突破，必须从算法层削减跨 Switch 通信量。

---

### 2. MTT S4000 FusedMoE Triton 配置调优（`02_tune_s4000_moe.py`）

针对 Qwen3-30B-A3B 的 BF16 FusedMoE（`N=768, K=2048, top_k=8`），覆盖单卡本地专家数 `E=16..24`（EP=8 基础槽位及 EPLB 冗余槽位）生成 9 份完整调优配置（[configs/vllm_moe/](configs/vllm_moe/)，实测明细见 [s4000_moe_config_tuning.csv](results/s4000_8gpu/s4000_moe_config_tuning.csv)）：

| Batch `M` | `E=16` 默认 → 调优 (μs) | 加速比 | `E=20` 默认 → 调优 (μs) | 加速比 | `E=24` 默认 → 调优 (μs) | 加速比 | `S4000_ops` GEMV (`E=16`, μs) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | 2,475.7 → 812.0 | **3.05×** | 2,459.1 → 813.1 | **3.02×** | 2,468.9 → 814.0 | **3.03×** | 315.9 |
| `8` | 4,389.5 → 1,329.8 | **3.30×** | 5,241.3 → 1,697.0 | **3.09×** | 6,412.4 → 2,076.5 | **3.09×** | 1,523.8 |
| `64` | 8,067.7 → 2,933.0 | **2.75×** | 7,220.3 → 2,989.8 | **2.42×** | 8,558.8 → 3,609.7 | **2.37×** | — |
| `256` | 52,422.3 → 8,757.7 | **5.99×** | 52,456.1 → 8,583.0 | **6.11×** | 63,627.1 → 9,756.6 | **6.52×** | — |
| `1024` | 294,918.0 → 26,833.7 | **10.99×** | 329,475.0 → 26,813.4 | **12.29×** | 297,850.2 → 28,365.4 | **10.50×** | — |
| `4096` | 1,071,384.1 → 99,937.3 | **10.72×** | 1,123,705.0 → 101,030.7 | **11.12×** | 1,071,488.7 → 100,953.8 | **10.61×** | — |

> 同时在真实 48 层端到端集成中定位出 `vLLM-MUSA` `use_mp22_fused_moe=True` 与 `VLLM_TUNED_CONFIG_FOLDER` 的参数冲突（详见 [docs/bugs_and_upstream_prs.md](docs/bugs_and_upstream_prs.md)），并在 Prefill 规模下对比证实原生 MUSA `torch._grouped_mm`（`muBLAS`）比 Triton 更快 `7.7×–10.6×`，成为 48 层消融引擎的强计算基线。

---

### 3. 48 层 Qwen3-30B-A3B 真实路由偏斜与领域漂移（`02_profile_router_skew.py`）

![48 层路由偏斜与跨领域漂移](docs/figures/fig2_router_skew_and_drift.png)

基于真实 `Qwen3-30B-A3B` 权重与 `AutoTokenizer`，在混合语料（`65,536` tokens）及 Domain A（代码+数学，`32,768` tokens）vs Domain B（中文+英文，`32,768` tokens）上测绘全部 48 层路由统计（[qwen3_30b_router_skew.json](results/s4000_8gpu/qwen3_30b_router_skew.json)、[qwen3_30b_router_skew_domains.json](results/s4000_8gpu/qwen3_30b_router_skew_domains.json)）：

| 语料集合 | 专家 Max/Mean（均值 / 峰值） | 48 层 Gini 均值 | Top-16 专家占比均值 | 基线 Rank Max/Mean（均值 / 峰值） | 基线跨 Switch 流量占比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 混合四领域（65,536 tok） | **6.64× / 11.95×** (L30) | **0.545** | 42.2% | 1.458× / 1.882× | 50.02% |
| Domain A：代码+数学（32,768 tok） | **8.05× / 13.86×** | **0.671** | 55.6% | 1.557× / 2.353× | 50.11% |
| Domain B：中文+英文（32,768 tok） | **8.48× / 13.09×** | **0.661** | 53.0% | 1.631× / 2.266× | 49.99% |

- **剧烈跨领域漂移（Domain A → Domain B）**：48 层平均总变差距离 **`TV = 0.622`**（峰值 `0.691`）、平均余弦相似度仅 **`0.383`**（最低 `0.191`）、Top-16 热点专家交并比 **`Jaccard = 0.093`**——证明静态离线放置会在业务切域后迅速失效，必须支持低开销在线迁移。

---

### 4. 48 层 Qwen3-30B-A3B EP=8 受控消融与 Perfetto 分解（`03_bench_moe_ablation.py`）

![48 层 EP=8 消融吞吐与 Perfetto 分解](docs/figures/fig3_moe48l_ablation.png)

#### 4.1 三档 Batch 端到端受控消融对比（`R=32` 冗余槽位/层，每卡 20 物理专家）

完整结果见 [moe48l_ablation_b4s256.csv](results/s4000_8gpu/moe48l_ablation_b4s256.csv)、[moe48l_ablation_b4s512.csv](results/s4000_8gpu/moe48l_ablation_b4s512.csv) 与 [moe48l_ablation_b8s512.csv](results/s4000_8gpu/moe48l_ablation_b8s512.csv)。下表展示大批量主战场 **`b8s512`（32,768 tokens/步）** 完整指标及另外两档加速比汇总：

| 实验配置 | `b8s512` 跨 Switch 占比（降幅） | `b8s512` 往返跨 Switch (GB) | `b8s512` Rank Max/Mean | `b8s512` 步时 (ms) | `b8s512` 吞吐 (tok/s) | 加速比 (`b4s256` / `b4s512` / **`b8s512`**) | 相对 vLLM Default (`b8s512`) | 精度核验 (`CosSim` / `MaxDiff`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline`（无 EPLB） | 50.04% (ref) | 50.37 GB | 1.471× | 1,744.3 | 18,785.3 | 1.000× / 1.000× / **1.000×** | 0.993× | ref (`1.0000000` / `0.0`) |
| `vllm_default_eplb` | 50.10% (-0.12%) | 50.43 GB | 1.062× | 1,731.4 | 18,926.0 | 0.985× / 0.993× / **1.008×** | 1.000× | `1.0000000` / `0.0` |
| `topo_eplb_naive_local` | 21.18% (-57.67%) | 21.32 GB | 1.085× | 1,369.8 | 23,921.4 | 1.115× / 1.157× / **1.273×** | 1.264× | `1.0000000` / `0.0` |
| `topo_eplb_static` (`locality_cap`) | 22.97% (-54.10%) | 23.12 GB | 1.069× | 1,385.8 | 23,645.9 | 1.111× / 1.150× / **1.259×** | 1.249× | `1.0000000` / `0.0` |
| **`topo_eplb_craft` (`locality_cap`)** | **22.69% (-54.66%)** | **22.84 GB** | **1.069×** | **1,384.2** | **23,672.8** | **1.115× / 1.152× / 1.260×** | **1.251×** | **`1.0000000` / `0.0`** |
| `tbo_only`（双微批重叠） | 50.04% (0.00%) | 50.37 GB | 1.471× | 2,045.7 | 16,017.8 | 0.674× / 0.769× / **0.853×** | 0.846× | `0.9996257` / `20.44`* |
| `joint`（Topo + TBO） | 22.69% (-54.66%) | 22.84 GB | 1.069× | 1,784.3 | 18,364.3 | 0.699× / 0.842× / **0.978×** | 0.970× | `0.9996257` / `20.44`* |

> \*注：全部非 TBO 方案输出与 `baseline` 呈 **位级一致（`MaxAbsDiff = 0.0`, `CosSim = 1.0000000`）**；`tbo_only` 与 `joint` 对照相同微批切分的同步参考输出亦满足 `MaxAbsDiff = 0.0, CosSim = 1.0000000`（`20.44` 来自不同 batch 形状下 `grouped_mm` BF16 累加顺序差异，平均绝对误差仅 `0.030`）。此外，实测中 `naive_local` 虽在轻度过亲和下略快于 `locality_cap`（`+1.0%`），但单卡不均度更差（`step_rank_max_over_mean 1.023× vs 1.010×`），且在非对称副本场景会引发严重拖尾（单元测试可复现），故生产推荐带负载均衡守卫的 `topo_eplb_craft (locality_cap)`。

#### 4.2 `b4s512` 3 份 Perfetto Trace GPU 时间分解（[moe48l_trace_breakdown.csv](results/s4000_8gpu/moe48l_trace_breakdown.csv)）

| 模式（`b4s512`） | Trace 步时 (ms) | GPU 总忙 (ms) | GPU 计算 (ms) | **MCCL 暴露 `AlltoAll` (ms)** | 宿主 Launch/空泡 (ms) | 暴露通信占 GPU 忙比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 1,086.7 | 546.2 | 246.0 | **300.2** | 540.5 | 54.97% |
| `vllm_default_eplb` | 1,096.9 | 552.1 | 342.9 | 209.1 | 544.9 | 37.88% |
| **`topo_eplb_best`** | **967.6** | **415.0 (-24.0%)** | **257.2** | **157.7 (-47.5%)** | 552.7 | **38.01%** |

---

### 5. 显存换通信帕累托前沿与 Domain A→B 在线无损迁移

![显存换通信帕累托与在线迁移](docs/figures/fig4_pareto_and_migration.png)

- **显存换通信帕累托扫描（`b4s512`，[moe48l_pareto_sweep.csv](results/s4000_8gpu/moe48l_pareto_sweep.csv)）**：

| 冗余槽位 `R`/层 (`topo_eplb_craft`) | 单卡物理槽位 | 额外专家权重显存 (+GB/卡) | 跨 Switch 占比 | 跨 Switch 流量降幅 | 单步时延 (ms) | 相对 Baseline 加速比 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R = 0`（零额外显存） | 16 | +0.000 GB | 49.88% | -0.20% | 983.8 | 1.028× |
| `R = 8` | 17 | +0.422 GB | 37.82% | -24.33% | 924.4 | 1.094× |
| `R = 16` | 18 | +0.844 GB | 31.60% | -36.77% | 902.8 | 1.120× |
| **`R = 32`（性价比拐点）** | **20** | **+1.688 GB** | **23.55%** | **-52.88%** | **875.9** | **1.155×** |
| **`R = 64`（上限档）** | **24** | **+3.375 GB** | **16.58%** | **-66.83%** | **855.5** | **1.182×** |

- **Domain A→B 48 层真实在线迁移（[moe48l_online_migration.csv](results/s4000_8gpu/moe48l_online_migration.csv)）**：

| 迁移策略（48 层共 `7,680` 槽位） | 原位零拷贝槽位（占比） | 卡内 D2D 拷贝 | MCCL 跨卡权重 (GB) | 迁移总耗时 (ms) | 权重位级校验 (`WDiff`) | Domain B 每步提速 | 相对旧放置回本步数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive_no_slot_reuse` | 88 (1.15%) | 0 | 66.73 GB | 579.7 ms | `0.0` | 138.2 ms | 4.2 step |
| `unaligned_local_reuse` | 88 (1.15%) | 1,136 | 56.74 GB | 533.6 ms | `0.0` | 138.2 ms | 3.9 step |
| **`hungarian_slot_reuse`** | **1,826 (23.78%, `20.75×`)** | **0** | **51.45 GB (-22.9%)** | **497.9 ms (-14.1%)** | **`0.0`** | **138.2 ms** | **3.6 step** |

---

### 6. 反直觉硬件实证：12 层 MoE 训练 TBO 与 36 层 Qwen3-8B FSDP2 vs 2×4 HSDP

![mp_22 双流重叠天花板与 HSDP 通信分解](docs/figures/fig5_mp22_hardware_findings.png)

1. **实证 ①：`mp_22` 双流硬件重叠上限仅 `6.1%–12.9%`（[mp22_dual_stream_overlap.csv](results/s4000_8gpu/mp22_dual_stream_overlap.csv) & [moe12l_train_gmm_seq512.json](results/s4000_8gpu/moe12l_train_gmm_seq512.json)）**
   - 零开销双流并发微基准（`4×4096³ BF16 GEMM` + `64 MB MCCL AlltoAll`）在 `CH=2/4/8/28` 下并发重叠率仅 **`8.2% / 8.8% / 6.1% / 12.9%`**，与 `torch_musa` 源码（`fsdp/patch.py:217`）显式对 `< mp_31` 架构禁用 FSDP2 overlap 的底层机制完全一致。
   - 因此，12 层可微 MoE 训练（`04_bench_moe_train12l.py`）在 `torch_sorted (seq=128)`、`grouped_mm (seq=128)`、`grouped_mm (seq=512)` 三组配置下，TBO 均因 2× kernel/通信调用放大与重叠失效而呈负收益（`727.4→1139.2 ms [0.639×]`、`525.7→707.2 ms [0.744×]`、`943.3→1467.9 ms [0.643×]`），而 `seq=512` 下 Sync 与 TBO 梯度余弦相似度高达 **`0.9999859`**（`seq=128` 顺带挖出 `torch._grouped_mm` 0-token 空专家反向脏梯度缺陷）。
2. **实证 ②：36 层 Qwen3-8B `2×4 HSDP` 反慢于 `8卡 FSDP2` `+34.0%`（[qwen8b_trace_breakdown.csv](results/s4000_8gpu/qwen8b_trace_breakdown.csv)）**
   - Perfetto Trace（2 步累计）显示：`FSDP2` 单步 `5.11 s`（2 步 `10.23 s`，`ReduceScatter 3.42 s + AllGather 3.31 s`，MCCL 占壁钟 `65.9%`，重叠 `0.0%`）；`2×4 HSDP` 单步飙升至 `6.85 s`（2 步 `13.70 s`，**`+34.0%`**），根源在于 MCCL 2.11.4 对 Ring 集合通信强制采用 `RING_LL`（域内与跨 Switch 带宽无差异），HSDP 既未降低域内 `RS/AG` 耗时，反而额外付出 **`+3.54 s`** 跨 Switch `AllReduce`。

---

### 7. Qwen3-8B（91.56 GiB）MUSA 原生 Async DCP 停顿优化与 10 步续训审计

![Qwen3-8B 91.56 GiB Async DCP 停顿与 10 步续训对齐](docs/figures/fig6_qwen8b_async_dcp.png)

在 8 卡 36 层完整 Qwen3-8B（总参数 `8.19B`，GEMM 参数 `7.57B`，`bsz=2, seq=512`，FSDP2 稳态单步 `5,027.85 ms`、`1,629.3 tok/s`、`9.43 TFLOPS/卡`、`MFU=9.43%@100TF / 12.37%@76.26TF`，完整状态字典 **`91.56 GiB`**）上的 4 种 DCP 方案实测对比（[qwen8b_fsdp_dcp_final.json](results/s4000_8gpu/qwen8b_fsdp_dcp_final.json)）：

| DCP 落盘方案（91.56 GiB 完整模型+优化器） | 一次性池预分配 | 前台触发停顿 | 有效训练停顿 | D2H DMA / 暂存 | 后台总落盘 | 10 步断点续训对齐 (`MaxLossDiff`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 原生 `FileSystemWriter(thread_count=1)` | — | **直接崩溃** | — | — | — | `CheckpointException`（全 8 卡失败） |
| 原生 `DefaultStager(pin=True)` | — | **直接崩溃** | — | — | — | `AttributeError: no attribute 'cudart'` |
| **Sync DCP (`thread_count=4`)** | 0 ms | **10,959.1 ms** | **10,959.1 ms** | — | 10,959.1 ms | 正常（10.96 s 阻塞训练） |
| 降级原生 `DefaultStager(pin=False)` | 0 ms | 46.8 ms | — | 24,392.6 ms | 24,392.6 ms | 正常但无锁页慢 4.8×（3 步核验 `0.0`） |
| **`MusaPinnedAsyncStager` (512 MiB 环形锁页池)** | **201.4 ms** | **48.3 ms (`226.9×` 降幅)** | **3,625.1 ms (`3.02×` 降幅)** | **5,103.1 ms** (`46` flushes) | 53,913.8 ms（Step 12–20 零抖动） | **`0.0000000`（10 步逐点精确重合，零 Torn Read）** |

---

## 仓库目录结构

```text
topo-moe-ep/
├── README.md                              # 项目说明、核心实测图表与复现手册
├── pyproject.toml                         # 包配置与 pytest 依赖
├── analysis/
│   └── plot_all_figures.py                # 一键从 results/s4000_8gpu/ 复现全部 6 张高清中文图表
├── docs/
│   ├── figures/                           # 6 张 220-DPI 中文分析图 (fig1..fig6)
│   ├── hardware_env/                      # 8×MTT S4000 硬件拓扑矩阵、设备属性与 pip freeze 快照
│   ├── bugs_and_upstream_prs.md           # 7 个底层软硬件缺陷深度分析与上游 PR/Issue 蓝图
│   └── interview_prep_cn.md               # 中文简历写法、面试话术、10 道高频深挖题与 7 天吸收计划
├── configs/vllm_moe/                      # MTT S4000 Qwen3-30B-A3B FusedMoE Triton 配置 (E=16..24)
├── results/s4000_8gpu/                    # 全部 8 卡真机原始 CSV/JSON 指标与 Trace 结构化汇总
├── patches/vllm_topo_eplb_design.md       # 上游 vLLM 0.29.1 PR 最小侵入补丁方案
├── src/topo_moe_ep/
│   ├── vllm_eplb_topo.py                  # TopologyAwareEplbPolicy + 匈牙利迁移匹配 + CRAFT 预算分配
│   ├── source_aware_router.py             # SourceAwareReplicaMapper（三层注水 locality_cap + vLLM LUT）
│   ├── workload_builder.py                # 真实混合领域语料构造与 48 层路由偏斜/漂移采集器
│   ├── moe_ep8_engine.py                  # 8 卡 Qwen3-30B-A3B EP=8 引擎（48L 推理 + 12L 训练 + 在线迁移）
│   └── fsdp_dcp_audit.py                  # 8 卡 Qwen3-8B FSDP2/HSDP + 512 MiB 环形锁页池 Async DCP 引擎
├── benchmarks/                            # 01–05 全套端到端评测与自动化调优脚本
└── tests/                                 # 12 项 CPU 单元测试（覆盖反例、LUT 兼容、迁移与数值等价）
```

---

## 快速复现指南

### 1. 本地 CPU 单元测试与图表复现（无需 GPU）

```bash
pip install -e ".[dev]"
pytest -v
python analysis/plot_all_figures.py
```

### 2. 8 卡 MTT S4000 端到端实验复现

```bash
# 推荐开启强基线 MCCL 环境变量（CH=28, BUFF=8MB）
export MCCL_BUFFSIZE=8388608
export MCCL_MIN_NCHANNELS=28
export MCCL_MAX_NCHANNELS=28

# 1. 算力与 2/4/8 卡 MCCL 屋顶线摸底
torchrun --nproc_per_node=8 benchmarks/01_mccl_roofline.py

# 2. 真实 48 层 Qwen3-30B-A3B 路由偏斜与 Domain A/B 漂移测绘
torchrun --nproc_per_node=8 benchmarks/02_profile_router_skew.py \
    --model-dir /dev/shm/models/Qwen3-30B-A3B \
    --out-json results/s4000_8gpu/qwen3_30b_router_skew.json \
    --domain-out-json results/s4000_8gpu/qwen3_30b_router_skew_domains.json

# 3. 48 层 EP=8 受控消融（支持 --pareto-sweep 与 --online-migration）
torchrun --nproc_per_node=8 benchmarks/03_bench_moe_ablation.py \
    --model-dir /dev/shm/models/Qwen3-30B-A3B \
    --skew-json results/s4000_8gpu/qwen3_30b_router_skew.json \
    --batch-size-per-rank 8 --seq-len 512 --redundant-per-layer 32 \
    --out-json results/s4000_8gpu/moe48l_ablation_b8s512.json

# 4. 12 层 MoE 训练态 Sync vs TBO 闭环
torchrun --nproc_per_node=8 benchmarks/04_bench_moe_train12l.py \
    --expert-backend grouped_mm --batch-size-per-rank 4 --seq-len 512

# 5. 36 层 Qwen3-8B FSDP2 + 原生探针 + 512 MiB 环形锁页池 Async DCP 10 步无损续训审计
torchrun --nproc_per_node=8 benchmarks/05_bench_qwen8b_fsdp_dcp.py \
    --modes fsdp2 --num-layers 36 --batch-size-per-rank 2 --seq-len 512 \
    --run-native-probes --out-json results/s4000_8gpu/qwen8b_fsdp_dcp_final.json
```

---

## 延伸阅读

- **7 个底层软硬件缺陷与上游 PR 蓝图**：[docs/bugs_and_upstream_prs.md](docs/bugs_and_upstream_prs.md)
- **vLLM 0.29.1 源码级 PR 补丁设计**：[patches/vllm_topo_eplb_design.md](patches/vllm_topo_eplb_design.md)
- **中文简历写法、面试高频题与复盘手册**：[docs/interview_prep_cn.md](docs/interview_prep_cn.md)
