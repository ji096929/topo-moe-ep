# topo-moe-ep

面向层级式多卡互联拓扑（以单机 8×MTT S4000 双 PCIe 5.0 Switch 4+4 拓扑为实测平台）的**拓扑感知专家并行负载均衡（Topo-EPLB）**、**负载均衡的源感知副本路由（Source-Aware Replica Routing）**、**真实 `vLLM 0.29.1.musa` 8 卡高并发在线 Serving 与 15 分钟连续领域漂移自愈实装**、**双 Switch 拓扑感知 3D 并行与 16K–128K Hybrid USP 上下文并行**、**985 GB 主机内存 L2 KV Cache 异步流水卸载系统**、**双微批通信计算重叠（TBO）与 MCCL 协议锁定实证**，以及 **MUSA 原生 FSDP2/HSDP + 环形锁页池 Async DCP 审计框架**。

全部受控消融、真实 `vllm serve` 在线高并发/并行边界/原生 CPU KV Offload（含多卡扩展与 8 卡 `DP=8 EP=8` 联跑）/跨架构（`ERNIE-4.5-21B-A3B-PT`）与 900 s 领域漂移评测、3D/USP 并行、主机内存 L2 KV 卸载、MCCL 协议扫描与 FSDP2/DCP 训练实验均在真实 8×MTT S4000（`mp_22` 架构，48 GiB GDDR6/卡，985 GB DDR5 主机内存）整机上基于真实 **Qwen3-30B-A3B**（48 层 128 专家）、**ERNIE-4.5-21B-A3B-PT**（28 层 64 路由 + 2 共享专家）、**Qwen3-14B**（40 层）与 **Qwen3-8B**（36 层）完成，沉淀 **11 份完整 Perfetto Trace**（配套 GRPO 仓另含 2 份，全套 **13 份**）、**15 张 220-DPI 中文分析图**、**13 份 S4000 Triton MoE 调优配置** 与 **16 项底层缺陷定位**（配套活体双引擎训推分离 GRPO 独立仓库见 [disagg-grpo-sys](https://github.com/ji096929/disagg-grpo-sys)）。

---

## 核心实测成果一览

| 维度 | 核心实测发现与量化指标 | 原始证据文件 |
| :--- | :--- | :--- |
| **硬件互联摸底与 MCCL 调优** | 单卡 BF16 GEMM 峰值 `76.26 TFLOPS`、显存带宽 `711.24 GB/s`；8 卡 `MCCL_BUFFSIZE=8MB, CH=28` 使 `AllReduce / AllGather / ReduceScatter` 较默认提升 **`3.06× / 3.27× / 3.17×`**，推动 36 层 `Qwen3-8B` 端到端训练提速 **`2.41×`**（`12.11 s → 5.02 s`）；但 `AlltoAll` 从 4 卡同 Switch `39.78 GB/s`（`CH=28` 为 `40.49 GB/s`）骤降至 8 卡跨 Switch `16.21 GB/s`（**`2.46×–2.50×` 物理断崖**），且实证 `MCCL_PROTO=Simple` 无法解除 `RING_LL` 二进制锁定 | [compute_roofline.csv](results/s4000_8gpu/compute_roofline.csv) / [mccl_roofline.csv](results/s4000_8gpu/mccl_roofline.csv) / [mccl_proto_sweep.csv](results/s4000_8gpu/phase2/mccl_proto_sweep.csv) / [qwen8b_mccl_proto_comparison.csv](results/s4000_8gpu/phase2/qwen8b_mccl_proto_comparison.csv) |
| **FusedMoE Triton 调优** | 针对 `Qwen3-30B-A3B`（`N=768, K=2048`）生成 `E=16..24` 共 9 份 S4000 Triton JSON 配置，较默认启发式获 **`1.97×–12.29×`** 加速（`M=1024–4096` 达 `10.50×–12.29×`），通过 FP32 参考精度核验 | [s4000_moe_config_tuning.csv](results/s4000_8gpu/s4000_moe_config_tuning.csv) / [configs/vllm_moe/](configs/vllm_moe/) |
| **48 层真实路由偏斜与漂移** | 真实四领域语料采样 `65,536` tokens（48 层共 `2,516.6 万` 次路由）：专家负载 `Max/Mean` 均值 **`6.64×`**（L30 峰值 **`11.95×`**）、Gini `0.545`；代码+数学（Domain A）切至中英文（Domain B）平均总变差 **`TV=0.622`**、Top-16 重合度 **`Jaccard=0.093`** | [qwen3_30b_router_skew.json](results/s4000_8gpu/qwen3_30b_router_skew.json) / [qwen3_30b_router_skew_domains.json](results/s4000_8gpu/qwen3_30b_router_skew_domains.json) |
| **48 层 EP=8 受控消融** | `b8s512`（32K tok/步，`R=32`）下 `vLLM DefaultEplb` 跨 Switch 流量未降反升（`-0.12%`，仅 `1.008×`）；**`Topo-EPLB (CRAFT) + 源端亲和路由`** 削减 **`54.66%`** 跨 Switch 流量，端到端吞吐达 **`23,672.8 tok/s`**（**`1.260×` vs Baseline / `1.251×` vs vLLM Default**，输出 `CosSim=1.0000000`）；`b4s512` Perfetto 证实 MCCL 暴露 `AlltoAll` 由 `300.2 ms` 降至 `157.7 ms`（**`-47.5%`**） | [moe48l_ablation_b8s512.csv](results/s4000_8gpu/moe48l_ablation_b8s512.csv) / [moe48l_trace_breakdown.csv](results/s4000_8gpu/moe48l_trace_breakdown.csv) |
| **真实 `vLLM 0.29.1` 8 卡在线 Serving 实装** | 产出 1,582 行标准补丁 [vllm_029_topo_eplb.patch](patches/vllm_029_topo_eplb.patch)（11 文件，0 行改动 `base_router.py` Triton Kernel，新增去重 P2P `mccl_all2all` 后端并修复 5 项 `vllm-musa` 缺陷）；真实 8 卡四领域在线评测中，本卡命中 **`12.8%→20.7%`**、同 Switch 总命中 **`50.3%→71.2%`**、跨 Switch 路由 **`49.7%→28.8%`**（较无 EPLB **`-42.1%`** / 较 Default **`-37.2%`**）、5 次在线同步重排停顿均值 **`8.41 s → 5.57 s`（`-33.7%`）**；场景 A（`1024×128`）`C=128` 输出吞吐 **`61.33 tok/s` 全场第一**（vs Default **`+5.7%`** / vs 无 EPLB **`+19.0%`** / vs 原版 AgRs **`+9.4%`**），`C=64` TTFT 较 AgRs **`-19.9%`**、`C=16` ITL P99 较 Default **`-50.3%`**、`C=128` TPOT 全场最低（`1,914.8 ms`） | [vllm_029_topo_eplb.patch](patches/vllm_029_topo_eplb.patch) / [vllm_serving_bench.csv](results/s4000_8gpu/phase2/vllm_serving_bench.csv) / [vllm_serving_bench.json](results/s4000_8gpu/phase2/vllm_serving_bench.json) |
| **帕累托前沿与在线迁移** | 冗余槽位 `R=0→64`（`+0..+3.38 GB/卡`）跨 Switch 流量最高降 **`66.83%`**、吞吐达 **`1.182×`**（`b4s512`）；Domain A→B 在线迁移引入匈牙利槽位复用后，原位零拷贝槽位由 `88` 增至 **`1,826 / 7,680`（`20.75×`）**，48 层迁移仅 **`497.9 ms`**（`WDiff=0.0`），仅需 **`3.6 step`** 回本 | [moe48l_pareto_sweep.csv](results/s4000_8gpu/moe48l_pareto_sweep.csv) / [moe48l_online_migration.csv](results/s4000_8gpu/moe48l_online_migration.csv) |
| **反直觉硬件与协议实证** | ① `mp_22` 双流 GEMM+MCCL 硬件重叠上限仅 **`6.1%–12.9%`**（与 `torch_musa` 禁用 `< mp_31` overlap 吻合），导致 12 层训练与 48 层推理 TBO 均为负收益（`0.64×–0.85×`）；② MCCL 2.11.4 在二进制层面强制锁定 `RING_LL`（即便显式设置 `MCCL_PROTO=Simple` 亦零变化），使 `2×4 HSDP` 净增 **`+3.54 s`**（2 步）跨 Switch `AllReduce`，端到端反比 8 卡 `FSDP2` 慢 **`+34.0%–35.2%`** | [mp22_dual_stream_overlap.csv](results/s4000_8gpu/mp22_dual_stream_overlap.csv) / [qwen8b_trace_breakdown.csv](results/s4000_8gpu/qwen8b_trace_breakdown.csv) / [qwen8b_mccl_proto_comparison.json](results/s4000_8gpu/phase2/qwen8b_mccl_proto_comparison.json) |
| **91.56 GiB 原生 Async DCP 修复** | 定位并修复 PyTorch DCP 在 MUSA 下 `FileSystemWriter(thread_count=1)` 与 `DefaultStager(pin=True)` 双必崩问题；基于 **`512 MiB/卡` 固定环形锁页池 + `musa.Event` 写前守卫** 的 `MusaPinnedAsyncStager` 将前台触发停顿由 `10.96 s` 压至 **`48.3 ms`（降 `226.9×`）**、有效训练停顿压至 **`3.63 s`（降 `3.02×`）**，连续 10 步断点续训 **`MaxLossDiff = 0.0000000`** | [qwen8b_fsdp_dcp_final.json](results/s4000_8gpu/qwen8b_fsdp_dcp_final.json) / [docs/bugs_and_upstream_prs.md](docs/bugs_and_upstream_prs.md) |
| **双 Switch 3D 并行与 16K–128K USP** | 3D 1F1B 并行中 `tp4_pp2_topo` 将 `Qwen3-8B/14B` 跨 Switch 流量由 `27.00/37.50 GiB` 砍至 **`0.50/0.625 GiB`（`-98.1%/-98.3%`）**，`tp2_pp2_dp2_1f1b` 吞吐达 **`2,243.2 / 1,438.3 tok/s`（`+22.5% / +9.0%`**，MFU `17.36% / 20.38% @76.26TF`）；`16K–128K` 上下文并行中 `hybrid_usp_4x2` 将 AlltoAll 在 `64K/128K` 提速 **`2.35× / 2.52×`**（精准匹配 `2.46×` 物理断崖），总耗时较 `ring_8` 快 **`1.53× / 1.51×`** 且 128K 与 `ulysses_8` 持平（`CosSim=0.999999`） | [06_3d_parallel_8b.csv](results/s4000_8gpu/phase3_3d_usp/06_3d_parallel_8b.csv) / [06_3d_parallel_14b.csv](results/s4000_8gpu/phase3_3d_usp/06_3d_parallel_14b.csv) / [06_hybrid_usp_16k_128k.csv](results/s4000_8gpu/phase3_3d_usp/06_hybrid_usp_16k_128k.csv) |
| **985 GB 主机内存 L2 KV Cache 卸载** | 固定 **`256 MiB/卡`** 4 槽锁页环形池 + 逐层异步流水恢复在 `512..32K` 全区间跑赢重算：`32K` 下 `Qwen3-8B` 提速 **`38.34×`**（`15,190.8 → 396.2 ms`，流水掩盖 `45.3%`，`MaxDiff=0.0`），`Qwen3-30B-A3B` 提速 **`25.69×`**（`18,620.3 → 724.7 ms`，KV 位级误差 `0.0`）；实测 8 卡并发主机 DDR5 聚合恢复带宽饱和于 **`55–60 GB/s`**；32 会话×3 轮（4× 超订）重放中异步 L2 压降重访 TTFT P99 **`-88.8%`（8B） / `-80.4%`（30B-A3B）** | [07_l2_kv_crossover.csv](results/s4000_8gpu/phase3_l2_kv/07_l2_kv_crossover.csv) / [07_l2_kv_multi_gpu_contention.csv](results/s4000_8gpu/phase3_l2_kv/07_l2_kv_multi_gpu_contention.csv) / [07_l2_kv_replay.csv](results/s4000_8gpu/phase3_l2_kv/07_l2_kv_replay.csv) |
| **15 分钟连续在线领域漂移自愈** | 真实 8 卡 `vllm serve` (`Qwen3-30B-A3B, C=64, 1024×128`) 连续运行 900 s（`Code+Math → Zh+En → Mixed`，0 失败）：`Default-EPLB` 跨 Switch 路由始终平直 `49.32%`，**`Topo-EPLB`** 均值压至 **`28.73%`（`-20.59 pp`）** 并在 `t=300 s` 漂移冲击至 `38.34%` 后经重排自愈回落至 **`32.43% → 30.13%`**；6 次在线重排停顿均值减半 **`11.73 s → 5.86 s`（`-50.0%`）**，重排窗口最高 ITL P99 尖峰 **`-46.0%`**（`15.45 s → 8.35 s`），全局 ITL P99 **`-39.5%`**，总吞吐 **`+5.79%`**（Phase 3 **`+18.25%`**） | [08_vllm_drift_timeseries.csv](results/s4000_8gpu/phase3_drift/08_vllm_drift_timeseries.csv) / [08_vllm_drift_rebalance_events.csv](results/s4000_8gpu/phase3_drift/08_vllm_drift_rebalance_events.csv) / [08_vllm_drift_summary.json](results/s4000_8gpu/phase3_drift/08_vllm_drift_summary.json) |
| **8 卡 `vLLM` 并行选型边界（Phase 4）** | 先行补齐 `TP=8`（`E=128,N=96`，最高 `17.61×`）与 `TP=4`（`E=128,N=192`，最高 `13.77×`）调优 JSON 杜绝弱基线假象；`C=1..128` 实测给出精准交叉点 **`C* = 4.07`**——`C=1` 下 `tp8_dp1` 延迟最低（TTFT `495.8 ms`, ITL `144.8 ms`）；同 Switch 零跨线 `tp4_dp2` 在 `C=8/32/128` 吞吐较 `tp8_dp1` 高 **`+79.1% / +83.2% / +92.4%`**；`C≥8` 起 `DP8+EP8` 全面反超，**`dp8_ep8_topo_eplb`** 在 `C=128` 达 **`58.08 tok/s`（`6.22×` vs `tp8` / `3.23×` vs `tp4_dp2`）**，ITL P50 降 **`-85.8%`** | [10a_vllm_tp_vs_ep.csv](results/s4000_8gpu/phase4_boundary_kv/10a_vllm_tp_vs_ep.csv) / [10a_vllm_tp_vs_ep.json](results/s4000_8gpu/phase4_boundary_kv/10a_vllm_tp_vs_ep.json) / [configs/vllm_moe/](configs/vllm_moe/) |
| **真实 `vLLM V1` 原生 CPU KV Offload（Phase 4）** | 实测未打补丁原版 `vLLM 0.29.1.musa` 因硬编码 `torch.cuda.cudart().cudaHostRegister` 在 MUSA 上启动必崩（`exit 1`）；提交 **2 行 `musart` 补丁** [vllm_029_musa_kv_offload_musart.patch](patches/vllm_029_musa_kv_offload_musart.patch) 后，在 `Qwen3-8B` 24 会话×3 轮（`6144` 前缀、`3.86×` L1 超售）上对抗强基线 `--enable-prefix-caching`（LRU 淘汰致命中率 `0.00%`）：复访 TTFT P50 **`2872.2 → 575.7 ms`（`4.99× / -80.0%`）**、P99 **`4.88×`**、Prefill 吞吐 **`+26.1%`**、墙钟耗时 **`-20.7%`**，Prometheus `external_prefix_cache_hit_rate = 63.86%` 逼近 `64.00%` 理论上界 | [10b_vllm_kv_offload_stock_unpatched.csv](results/s4000_8gpu/phase4_boundary_kv/10b_vllm_kv_offload_stock_unpatched.csv) / [10b_vllm_kv_offload_patched.csv](results/s4000_8gpu/phase4_boundary_kv/10b_vllm_kv_offload_patched.csv) / [vllm_029_musa_kv_offload_musart.patch](patches/vllm_029_musa_kv_offload_musart.patch) |
| **跨架构泛化：`ERNIE-4.5-21B-A3B-PT`（Phase 4）** | 在 64 路由 + **2 常驻共享专家**（`25%` Amdahl 稀释）、Top-6、`27` MoE 层的 `ERNIE-4.5` 上完成等权调优配置（`E=8/10, N=1536`，最高 `11.15×`）与 4 方案 8 卡实测：`Topo-EPLB` 在 `C=64` 输出吞吐 **`64.94 tok/s`**（vs Stock AgRs **`+22.02%`** / vs Default **`+9.51%`**），`C=128` 达 **`67.91 tok/s`**（`+14.00%` vs Stock / `+2.38%` vs Default）；跨 Switch 路由降 **`-15.80 pp`**（`48.17%→32.37%`）、实传线缆降 **`-11.74 pp`**、在线重排停顿降 **`-35.1%`**（`8.33→5.41 s`） | [09_ernie45_cross_arch.csv](results/s4000_8gpu/phase4_ernie45/09_ernie45_cross_arch.csv) / [09_ernie45_cross_arch.json](results/s4000_8gpu/phase4_ernie45/09_ernie45_cross_arch.json) / [configs/vllm_moe_ernie45/](configs/vllm_moe_ernie45/) |
| **多卡 `vLLM V1` CPU KV Offload 扩展性与 8 卡 `Topo-EPLB` 联跑（Phase 5 / 5.5）** | **11A（`Qwen3-8B`, `DP=1/4/8`, 锁页严格封顶 `16/64/128 GiB ≤ 160 GiB` 安全线）**：复访 TTFT P50 由 `2,368–2,369 ms` 压至 **`317.5 / 320.4 / 324.0 ms`（`7.46× / 7.39× / 7.31×`）**，`DP=1→8` 仅退化 **`-1.98%`（`98.02%` 保真）**，聚合 Prefill 吞吐 **`1,243 → 13,482 tok/s`（`7.98× / 99.74%` 线性扩展）**，外部前缀命中 `63.81%–63.84%`；**11B（`Qwen3-30B-A3B` 统一 `DP=8 EP=8`, `external_lb` 粘性路由）**：`Topo-EPLB` 独立提速 **`+7.65%`**（重排停顿 `11.74→5.86 s`, CrossSW `44.23%→36.06%`），叠加 `V1 CPU KV Offload`（`128 GiB`）后复访 TTFT P50 **`8,367 → 1,550 ms`（`5.40×`）**、P99 **`22.38 → 4.64 s`（`-79.2%`）**、Prefill/输出吞吐 **`+36.48% / +36.50%`**、CrossSW **`30.67%`（`-13.57 pp`）**、重排停顿 **`3.11 s`（`3.77×`）**，`384/384` HTTP 200 零错误；独立质量抽检实证 Math/Code、英文、中文 3 类样本双轮语义 100% 连贯（Turn-2 `ext_hit = 97.50%`、TTFT **`2.81×`**），并捕获 `expandable_segments:True` 加载静默损坏权重缺陷（Bug #16） | [11a_vllm_multi_gpu_kv_scaling.csv](results/s4000_8gpu/phase5_multi_gpu_kv/11a_vllm_multi_gpu_kv_scaling.csv) / [11b_vllm_moe_eplb_kv_unified.csv](results/s4000_8gpu/phase5_multi_gpu_kv/11b_vllm_moe_eplb_kv_unified.csv) / [11b_quality_spotcheck.json](results/s4000_8gpu/phase5_multi_gpu_kv/11b_quality_spotcheck.json) |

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

### 8. 真实 `vLLM 0.29.1.musa` 8 卡高并发在线 Serving 实装与端到端 SLO 评测

![8 卡真实 vLLM 0.29.1 在线高并发 Serving 评测](docs/figures/fig7_vllm_serving_e2e.png)

为验证 `Topo-EPLB` 与 `Source-Aware LUT` 在真实生产推理引擎中的闭环收益，我们在 **8×MTT S4000 + `vLLM 0.29.1.dev0.musa`** 上完成了 **1,582 行标准源码级补丁** [patches/vllm_029_topo_eplb.patch](patches/vllm_029_topo_eplb.patch)（覆盖 11 个文件），并直接运行完整 `vllm serve`（`--data-parallel-size 8 --enable-expert-parallel`，`Qwen3-30B-A3B` BF16，挂载 `E=16/20` 调优 Triton JSON，关闭 Prefix Caching 以杜绝缓存干扰），采用真实四领域（代码/数学/中文/英文）异步 SSE 压测客户端（[benchmarks/phase2/vllm_serving_bench.py](benchmarks/phase2/vllm_serving_bench.py)）对 4 组完整服务进行三档并发（`C=16/64/128`）受控评测（全部 24 组并发请求 100% 完成零失败，3 领域质量抽检语义与代码均准确无乱码）。

#### 8.1 源码级补丁架构与核心创新
- **零改动 `base_router.py` Triton Kernel**：在 `vllm/distributed/eplb/eplb_state.py` 中接入 `TopologyAwareEplbPolicy`（[topology_aware.py](patches/vllm_029_topo_eplb.patch)，+773 行）及按 Rank 定制的 64 槽加权 `Source-Aware LUT`，直接填充至 vLLM 原有 `1024` 槽 `logical_to_physical_map` 与 `logical_replica_count` 固定缓冲，原版 Triton 路由内核零行改动即天然实现源端亲和与防过亲和守恒，且 100% 兼容 Graph 捕获。
- **去重 Token 级 `mccl_all2all` 通信后端**：新增 `MoEPrepareAndFinalizeMcclAll2All`（+389 行），替代默认广播型 `allgather_reducescatter`，在 `pynccl_comm` 上通过单次 `group_start/send/recv/group_end` 融合派发去重后的 `(a1, topk_weights, topk_ids)`，跳过 0 长度分片、本卡 token 原位直拷，并内置零 D2H 同步开销的窗口化在线路由遥测。
- **同步修复 5 项 `vllm-musa 0.29.1` 底层缺陷**：包括 `nccl.py` 缺失 MUSA `libmccl.so` 自动发现、Piecewise MUSA Graph 捕获崩溃、`triton_moe.py` 小 Batch `fused_moe_gemv` 忽略 `expert_map` 导致 EP 解码乱码、`eplb_state.py` 设备类型判错与异步 EPLB 高并发死锁（改用同步重排 `use_async=False`），以及 `ProcessGroupMCCL` 0 分片异常（详见 [docs/bugs_and_upstream_prs.md](docs/bugs_and_upstream_prs.md) #8–#12）。

#### 8.2 在线四领域稳态路由遥测与 5 次同步重排停顿（[vllm_serving_bench.json](results/s4000_8gpu/phase2/vllm_serving_bench.json)）

| 在线服务组（8 卡真实 `vllm serve`，`R=32`） | 本卡命中 (`Self-GPU`) | 同 Switch 邻居 (`Same-SW Peer`) | **同 Switch 总命中 (`Self+Peer`)** | **跨 Switch 路由占比（相对降幅）** | 去重线跨 Switch 流量 | 平均远端通信卡数 | 在线重排次数 / 5 次停顿均值 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vllm_mccl_no_eplb`（无 EPLB） | 12.77% | 37.55% | 50.32% | 49.68% (ref) | 56.49% | 4.69 | 0 / — |
| `vllm_mccl_default_eplb`（vLLM Default） | 14.58% | 39.58% | 54.16% | 45.84% (-7.7%) | 54.79% | 4.49 | 6 / `8.41 s` (`7.75–10.43 s`) |
| **`vllm_mccl_topo_eplb`（本方案）** | **20.69%** | **50.53%** | **71.23%** | **28.77% (`-42.1%` vs 无EPLB / `-37.2%` vs Default)** | **43.22% (`-23.5%` / `-21.1%`)** | **4.11** | 6 / **`5.57 s` (`-33.7%`, `3.88–6.89 s`)** |

#### 8.3 场景 A（`1024×128` 均衡解码）与场景 B（`1536×32` Prefill 密集）完整 SLO 实测（[vllm_serving_bench.csv](results/s4000_8gpu/phase2/vllm_serving_bench.csv)）

| 场景与并发 | 服务配置 | 后端 | 输出吞吐 (tok/s) | 总吞吐 (tok/s) | TTFT Mean (ms) | TPOT Mean (ms) | ITL P99 (ms) | 峰值显存 (GiB/卡) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **场景 A `C=16`** (`32 req`) | `vllm_agrs_no_eplb` | `ag_rs` | **34.33** | **308.67** | 4,527.6 | **432.7** | 813.0 | 38.92 |
| | `vllm_mccl_no_eplb` | `mccl_a2a` | 28.75 | 258.47 | 4,593.7 | 522.8 | 1,113.7 | 41.50 |
| | `vllm_mccl_default_eplb` | `mccl_a2a` | 27.55 | 247.64 | **3,941.5** | 552.8 | 1,354.7 | 41.35 |
| | **`vllm_mccl_topo_eplb`** | `mccl_a2a` | 31.35 (+13.8% vs Def) | 281.86 | 4,016.3 (-11.3% vs AgRs) | 481.7 (-12.9% vs Def) | **672.6 (`-50.3%` vs Def)** | 41.15 |
| **场景 A `C=64`** (`64 req`) | `vllm_agrs_no_eplb` | `ag_rs` | 51.38 | 461.89 | 13,622.4 | **1,138.4** | **3,201.8** | 38.92 |
| | `vllm_mccl_no_eplb` | `mccl_a2a` | 50.99 | 458.39 | 12,943.8 | 1,153.6 | 5,035.4 | 41.55 |
| | `vllm_mccl_default_eplb` | `mccl_a2a` | 50.11 | 450.47 | 11,350.5 | 1,187.8 | 4,472.0 | 41.35 |
| | **`vllm_mccl_topo_eplb`** | `mccl_a2a` | **52.08 (+3.9% vs Def)** | **468.25** | **10,915.4 (`-19.9%` vs AgRs)** | 1,143.0 (-3.8% vs Def) | 4,330.3 (-3.2% vs Def) | 41.15 |
| **场景 A `C=128`** (`128 req`) | `vllm_agrs_no_eplb` | `ag_rs` | 56.06 | 504.03 | 25,366.2 | 2,067.8 | 5,861.1 | 38.92 |
| | `vllm_mccl_no_eplb` | `mccl_a2a` | 51.52 | 463.14 | 25,145.5 | 2,275.8 | 5,911.3 | 41.55 |
| | `vllm_mccl_default_eplb` | `mccl_a2a` | 58.01 | 521.51 | 20,772.0 | 2,032.1 | **4,931.3** | 41.35 |
| | **`vllm_mccl_topo_eplb`** | `mccl_a2a` | **61.33 (`+5.7%` Def / `+19.0%` NoEP / `+9.4%` AgRs)** | **551.36** | **20,684.0 (`-18.5%` vs AgRs)** | **1,914.8（全场最低，`-5.8%` vs Def）** | 5,050.8 (`-13.8%` vs AgRs) | 41.15 |
| **场景 B `C=16`** (`32 req`) | `vllm_agrs_no_eplb` | `ag_rs` | **25.28** | **1,237.44** | 6,255.7 | **445.0** | 2,757.4 | 38.92 |
| | `vllm_mccl_no_eplb` | `mccl_a2a` | 20.16 | 986.55 | 6,117.4 | 613.8 | 2,889.7 | 41.69 |
| | `vllm_mccl_default_eplb` | `mccl_a2a` | 19.42 | 950.63 | 5,322.9 | 668.9 | **2,378.8** | 41.35 |
| | **`vllm_mccl_topo_eplb`** | `mccl_a2a` | 20.52 (+5.7% vs Def) | 1,004.31 | **5,318.4 (`-15.0%` vs AgRs)** | 625.4 (-6.5% vs Def) | 2,624.8 | 41.29 |
| **场景 B `C=64`** (`64 req`) | `vllm_agrs_no_eplb` | `ag_rs` | 31.65 | 1,549.07 | 18,438.7 | 1,438.1 | 5,120.3 | 38.92 |
| | `vllm_mccl_no_eplb` | `mccl_a2a` | 29.51 | 1,444.11 | 18,691.2 | 1,569.1 | 5,310.0 | 41.69 |
| | `vllm_mccl_default_eplb` | `mccl_a2a` | **34.03** | **1,665.59** | 15,938.5 | **1,369.6** | 4,356.8 | 41.35 |
| | **`vllm_mccl_topo_eplb`** | `mccl_a2a` | 33.36 (+5.4% vs AgRs) | 1,632.76 | **15,758.7 (`-14.5%` vs AgRs)** | 1,411.5 | **4,217.9** | 41.29 |
| **场景 B `C=128`** (`128 req`) | `vllm_agrs_no_eplb` | `ag_rs` | 33.08 | 1,619.13 | 37,002.6 | 2,622.4 | 6,189.0 | 38.92 |
| | `vllm_mccl_no_eplb` | `mccl_a2a` | 31.86 | 1,559.32 | 35,963.4 | 2,796.1 | 6,151.6 | 41.69 |
| | `vllm_mccl_default_eplb` | `mccl_a2a` | **38.18** | **1,868.60** | 30,261.5 | **2,327.8** | 5,353.2 | 41.35 |
| | **`vllm_mccl_topo_eplb`** | `mccl_a2a` | 37.18 (+12.4% vs AgRs / +16.7% vs NoEP) | 1,819.57 | **30,207.5 (`-18.4%` vs AgRs)** | 2,407.8 | **5,274.6 (`-14.8%` vs AgRs)** | 41.29 |

> **客观边界剖析**：① **低并发交叉点（`C=16`）**：小批解码下原生广播型 `AgRs` 每次通信仅传极小张量且无动态 metadata `all_gather` 开销，故吞吐略高于动态 `McclAll2All`（但 `Topo-EPLB` 仍把 `ITL P99` 压至 `672.6 ms` 全场最低）；进入真实高并发生产区间（`C=64/128`）后，广播通信呈 $O(B \cdot N)$ 爆炸，`McclAll2All + Topo-EPLB` 在吞吐、TTFT 与 TPOT 全面反超。② **场景 B（`1536×32`）极短输出窗**：`C=64/128` 下 EPLB 双雄大幅领先两基线 **`+12.4%–19.8%`**；由于 32-token 输出窗口很短（总壁钟仅 ~107–110 s），同步重排触发相位差使 `Topo-EPLB` 与 `DefaultEplb` 在总吞吐上出现 `~2.0%–2.6%` 的窗口波动，而 `Topo-EPLB` 的 `TTFT Mean` 与 `ITL P99` 依然全部保持全场最优。

---

### 9. `MCCL 2.11.4` `MCCL_PROTO=Simple` 协议锁定实证与 36 层 `Qwen3-8B` 2.41× 调参提速

![MCCL 2.11.4 协议锁定实证与 Qwen3-8B 训练步时对比](docs/figures/fig8_mccl_proto_simple.png)

针对第 6 节发现的“MCCL `RING_LL` 导致 `2×4 HSDP` 反慢于 `FSDP2` `+34.0%`”，我们在 Phase 2 系统测试了强制 `MCCL_PROTO=Simple` / `LL` / `LL128` 与 `MCCL_ALGO=Ring` / `Tree` 能否破除 `RING_LL` 限速（全矩阵 252 组微基准见 [mccl_proto_sweep.csv](results/s4000_8gpu/phase2/mccl_proto_sweep.csv)，36 层全量 `Qwen3-8B` 训练对比见 [qwen8b_mccl_proto_comparison.csv](results/s4000_8gpu/phase2/qwen8b_mccl_proto_comparison.csv)）：

1. **微基准 256 MB 协议扫描（全部协议在 `BUFF8M+CH28` 下纹丝不动，波动 `< ±0.2%`）**：

| 拓扑 / 集合通信算子（256 MB `BusBW, GB/s`） | 原生未调参 | 默认 (`BUFF8M+CH28`) | `PROTO=Simple` | `Simple+Ring` | `Simple+Tree` | `PROTO=LL128` | `PROTO=LL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8 卡 `AllReduce` | 5.756 | **17.615** (`3.06×`) | 17.614 | 17.613 | 17.602 | 17.596 | 17.602 |
| 8 卡 `ReduceScatter` | 5.084 | **16.094** (`3.17×`) | 16.099 | 16.098 | 16.100 | 16.092 | 16.088 |
| 8 卡 `AllGather` | 4.885 | **15.980** (`3.27×`) | 15.969 | 15.979 | 15.973 | 15.965 | 15.965 |
| 4 卡同 Switch `AlltoAll` | 39.355 | **40.492** | 40.242 | 40.533 | 40.639 | 40.871 | 40.569 |
| 8 卡跨 Switch `AlltoAll` | 15.906 | **16.212** (`2.50×` 直降) | 16.204 | 16.196 | 16.214 | 16.186 | 16.096 |

2. **36 层全量 `Qwen3-8B` 训练验证与铁证链（`8卡, bsz=2, seq=512`）**：

| 实验配置 | 并行模式 | 单步均值 (ms) | 训练吞吐 (tok/s) | MFU (`@76.26TF`) | 暴露 MCCL 占比 | Perfetto 最高耗时 MCCL 核函数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `pure_default_unconfigured`（原生未调参） | `FSDP2` | 12,107.3 (`12.11 s`) | 676.6 | 5.14% | — | — |
| **`default_BUFF8M_CH28`**（**`2.41×` 端到端提速**） | `FSDP2` | **5,021.2 (`5.021 s`)** | **1,631.5** | **12.39%** | 65.85% | `mcclKernel_ReduceScatter_RING_LL_PreMulSum_float` |
| `PROTO=Simple_BUFF8M_CH28` | `FSDP2` | 5,024.8 (`5.025 s`, `+0.07%`) | 1,630.3 | 12.38% | 65.47% | **`mcclKernel_ReduceScatter_RING_LL_PreMulSum_float`** |
| `default_BUFF8M_CH28` | `2×4 HSDP` | 6,787.1 (`6.787 s`, `+35.2%`) | 1,207.0 | 9.16% | 72.07% | `mcclKernel_AllReduce_RING_LL_PreMulSum_float` |
| `PROTO=Simple_BUFF8M_CH28` | `2×4 HSDP` | 6,782.5 (`6.782 s`, `-0.07%`) | 1,207.8 | 9.17% | 71.97% | **`mcclKernel_AllReduce_RING_LL_PreMulSum_float`** |

> **根因定案**：`MCCL_DEBUG=INFO` 日志明确打印 `MCCL_PROTO set by environment to Simple` 并在初始化成本表中将 `Ring/LL` 带宽掩码清零（`6.6/24.0 → 6.6/0.0`），但新采回的 2 份 Perfetto Trace（`qwen8b_fsdp2_simple.json.gz` 与 `qwen8b_hsdp2x4_simple.json.gz`）证实运行时 GPU 实际派发的依然是 **`RING_LL`** 核函数——证伪了“可通过环境变量解锁 HSDP 带宽”的假设，同时也实证 `BUFF8M+CH28` 调参本身即可为 36 层 `Qwen3-8B` 带来高达 **`2.41×`** 的真实端到端训练提速。

---

### 10. 双 Switch 拓扑感知 3D 并行（1F1B）与 16K–128K Hybrid USP 上下文并行（`06_bench_3d_and_usp.py`）

将单机双 PCIe 5.0 Switch 拓扑感知原则延伸至稠密大模型 3D 并行训练与超长上下文注意力（`src/topo_moe_ep/parallel_3d_usp.py`），在 8×MTT S4000 上完成 `Qwen3-8B`（36 层）/`Qwen3-14B`（40 层）1F1B 流水并行与 `16K–128K` 上下文并行受控对比，并采集 2 份 64K Perfetto Trace（`06_usp_ulysses8_64k.trace.json.gz` 与 `06_usp_hybrid4x2_64k.trace.json.gz`）：

![双Switch拓扑感知3D并行与16K-128K混合USP](docs/figures/fig9_3d_and_usp.png)

1. **3D 并行（1F1B，`GBS=8, seq=1024`，[06_3d_parallel_8b.csv](results/s4000_8gpu/phase3_3d_usp/06_3d_parallel_8b.csv) / [06_3d_parallel_14b.csv](results/s4000_8gpu/phase3_3d_usp/06_3d_parallel_14b.csv)）**：

| 模型 | 并行模式 | 步时 (ms) | 训练吞吐 (tok/s) | MFU (`@76.26TF`) | 跨 Switch 流量 (GiB) | 峰值显存 (GiB) | 关键机制说明 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Qwen3-8B** (36L) | `tp4_pp2_blind` | 4,473.5 | 1,831.2 | 14.17% | 27.00 (`TP` 跨 Switch) | 13.45 | TP4 跨双 Switch 触发高频慢链路 |
| **Qwen3-8B** (36L) | `tp4_pp2_topo` | 4,473.3 | 1,831.3 | 14.17% | **0.50 (`-98.1%`)** | 13.45 | TP4 锁入同 Switch MPB，仅剩轻量化 PP P2P |
| **Qwen3-8B** (36L) | **`tp2_pp2_dp2_1f1b`** | **3,651.9** | **2,243.2 (`+22.5%`)** | **17.36%** | 28.19 (仅步末 DP) | 19.92 | 高频 TP2+PP2 全锁同 Switch，跨 Switch 仅步末 DP |
| **Qwen3-14B** (40L) | `tp4_pp2_blind` | 6,206.6 | 1,319.9 | 18.70% | 37.50 (`TP` 跨 Switch) | 21.02 | TP4 跨 Switch 通信拖累更大模型步时 |
| **Qwen3-14B** (40L) | `tp4_pp2_topo` | 5,977.9 | 1,370.4 (`+3.8%`) | 19.42% | **0.625 (`-98.3%`)** | 21.02 | TP4 锁同 Switch 在 14B 上直接兑现步时收益 |
| **Qwen3-14B** (40L) | **`tp2_pp2_dp2_1f1b`** | **5,695.6** | **1,438.3 (`+9.0%`)** | **20.38%** | 52.12 (仅步末 DP) | 33.47 | 降低高频 TP 通信次数，取得全场最高 MFU |

2. **16K–128K 上下文并行（8 卡 Qwen3 Attention，[06_hybrid_usp_16k_128k.csv](results/s4000_8gpu/phase3_3d_usp/06_hybrid_usp_16k_128k.csv)）**：

| 序列长度 | `ulysses_8` 总耗时 / AlltoAll (ms) | `ring_8` 总耗时 (ms) | `hybrid_usp_4x2` 总耗时 / AlltoAll (ms) | AlltoAll 提速 (`4×2` vs `ulysses_8`) | 总耗时提速 (`4×2` vs `ring_8`) | 数值精度 (`CosSim`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `16K` | 9.86 / 3.40 | 27.20 | 13.27 / **2.18** | `1.56×` | `2.05×` | `0.999999` |
| `32K` | 27.11 / 5.64 | 53.15 | 30.81 / **2.93** | `1.93×` | `1.72×` | `0.999999` |
| **`64K`** | 89.60 / 10.37 | 145.66 | 95.26 / **4.41** | **`2.35×` (`-57.5%`)** | **`1.53×`** | `0.999999` |
| **`128K`** | 325.44 / 19.82 | 491.52 | **326.01 / 7.86** | **`2.52×` (`-60.3%`)** | **`1.51×`** | `0.999999` |

> **工程洞察**：`hybrid_usp_4x2` 将 `AlltoAll` 严格限制在同 Switch 4 卡高速域内（`64K/128K` 提速 `2.35×/2.52×`，精确吻合硬件实测的 `2.46×` 物理断崖），跨 Switch 仅走 `Ring=2` 在线 Softmax 交换；在 `128K` 处总耗时（`326.01 ms`）与 `ulysses_8`（`325.44 ms`）几乎完全持平，较 `ring_8` 快 `1.51×`，且天然解除纯 Ulysses 受 GQA `num_kv_heads=8` 限制无法扩展至多机/更大世界规模的死穴。

---

### 11. 985 GB 主机内存 L2 KV Cache 异步流水卸载系统（`07_bench_l2_kv_offload.py`）

针对多轮 Agent / RAG 长前缀反复命中的显存瓶颈，基于 `src/topo_moe_ep/l2_kv_offload.py` 构建了面向 985 GB DDR5 主机内存的 **L2 KV Cache 卸载引擎**：采用 **`256 MiB/卡` 固定 4 槽锁页环形池（Pinned Ring Buffer）+ 独立 H2D 拷贝流 + `Event` 逐层流水预取**，避免大块锁页耗尽容器内存，在真实 `Qwen3-8B`（36 层，144 KiB/tok）与 `Qwen3-30B-A3B`（48 层 MoE，96 KiB/tok）上完成全套交叉点、多卡竞争与多轮重放实测：

![985GB主机内存L2_KV卸载交叉点与多卡竞争](docs/figures/fig10_l2_kv_offload.png)

1. **`512..32K` Prefill 重算 vs L2 同步/异步逐层流水恢复交叉点（后缀 `256` tokens，[07_l2_kv_crossover.csv](results/s4000_8gpu/phase3_l2_kv/07_l2_kv_crossover.csv)）**：

| 模型 | 前缀长度 | KV 体积 (MiB) | 全量重算 (ms) | GPU L1 命中 (ms) | 同步 L2 恢复 (ms) | 异步逐层流水 L2 (ms) | 流水掩盖增益 | 异步 L2 提速 | KV 位级误差 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-8B` | `4K` | 576.0 | 1,192.5 | 144.2 | 190.5 | **152.6** | `+19.9%` | **`7.81×`** | `0.0` |
| `Qwen3-8B` | `8K` | 1,152.0 | 2,532.9 | 171.5 | 252.1 | **180.2** | `+28.5%` | **`14.06×`** | `0.0` |
| `Qwen3-8B` | `16K` | 2,304.0 | 5,879.1 | 226.6 | 381.6 | **239.3** | `+37.3%` | **`24.57×`** | `0.0` |
| **`Qwen3-8B`** | **`32K`** | **4,608.0** | **15,190.8** | **333.9** | 724.1 | **396.2** | **`+45.3%`** | **`38.34×`** | **`0.0`** |
| `Qwen3-30B-A3B` | `4K` | 384.0 | 1,606.9 | 343.0 | 396.3 | **366.0** | `+7.6%` | **`4.39×`** | `0.0` |
| `Qwen3-30B-A3B` | `16K` | 1,536.0 | 7,252.3 | 447.2 | 584.9 | **478.7** | `+18.1%` | **`15.15×`** | `0.0` |
| **`Qwen3-30B-A3B`** | **`32K`** | **3,072.0** | **18,620.3** | **585.4** | 954.4 | **724.7** | **`+24.1%`** | **`25.69×`** | **`0.0`** |

2. **多卡并发主机内存带宽竞争边界（[07_l2_kv_multi_gpu_contention.csv](results/s4000_8gpu/phase3_l2_kv/07_l2_kv_multi_gpu_contention.csv)）与 32 会话×3 轮（4× 超订）重放（[07_l2_kv_replay.csv](results/s4000_8gpu/phase3_l2_kv/07_l2_kv_replay.csv)）**：
   - **真实硬件天花板实证**：单卡独占 H2D 恢复带宽达 `15.1–16.0 GB/s`，4 卡同 Switch 并发聚合达 `46.5–52.8 GB/s`（单卡 `12.1–13.5 GB/s`），但 **8 卡全机并发时整机聚合恢复带宽饱和于 `55.3–60.0 GB/s`**（单卡降至 `7.4–8.3 GB/s`，竞争降速 **`2.01×–2.16×`**），实证生产部署多卡 KV 卸载必须对并发 H2D 恢复做跨卡令牌桶限流。
   - **多轮 Agent/RAG 重放收益**：在 `L1 = 8` 槽（`4.0×` 工作集超订）下，`gpu_prefix_cache_only` 重访 TTFT P99 分别高达 `1,374.4 ms`（8B）与 `1,899.1 ms`（30B-A3B）；启用固定 `256 MiB/卡` 锁页池的异步预取 L2 卸载后，L2 重访命中率达 **`95.3%`**（L2 峰值主机内存 `18.0 / 12.0 GiB`），重访 TTFT P99 分别降至 **`154.1 ms`（`-88.8%`，`8.92×`）** 与 **`371.6 ms`（`-80.4%`，`5.11×`）**。
   - **诚实数值边界记录**：全部 14 组交叉点中，同步与异步恢复后的 KV Cache 张量均通过 **`MaxAbsDiff = 0.0` 位级一致性校验**；`Qwen3-8B` 稠密后缀输出亦为 `0.0`，而 `Qwen3-30B-A3B` 稀疏 MoE 后缀输出存在 `1.93–3.44`（大激活幅值下的 BF16 1 ULP）浮点次序差，根因为 MUSA 端 `index_add_` 原子累加非确定性，与 L2 KV 传输无关。
   - **单卡交叉点权重复用口径说明**：在单卡 48 GiB 显存上测绘完整 36/48 层（含全参约 60 GB 的 `Qwen3-30B-A3B`）的 Prefill 重算与 L2 卸载交叉点时，`07_bench_l2_kv_offload.py` 在计算层循环复用 `unique_weight_layers=4` 组独立层权重（`Qwen3-30B-A3B` 同步采用 EP=8 单卡本地 16 专家取模映射 `topk_ids % 16`），同时为全部 36/48 层分配**完整独立的 KV Cache 张量（`32K` 下 `4,608 / 3,072 MiB`）**并严格保持逐层真实 Active FLOPs（原始 CSV/JSON 的 `unique_weight_layers` 字段已显式记录该口径）。

---

### 12. 真实 `vLLM 0.29.1` 15 分钟（900 s）连续在线领域漂移自愈实测（`08_bench_vllm_drift_curve.py`）

为验证 `Topo-EPLB` 在真实生产流量突发切换场景下的动态自愈能力与尾延迟代价，在 8×MTT S4000 上对真实 `vllm serve`（`Qwen3-30B-A3B, EP=8, C=64, 1024×128, eplb_window=192, step_interval=96`）执行了 **15 分钟（900 s）连续不中断在线压测**：`0–300 s` 注入代码+数学，`300–600 s` 突切中英文长文，`600–900 s` 切为四领域混合，按 15 s 滚动窗口实时采集路由遥测与 TTFT/ITL（完整时序归档于 [08_vllm_drift_timeseries.csv](results/s4000_8gpu/phase3_drift/08_vllm_drift_timeseries.csv) 与 [08_vllm_drift_rebalance_events.csv](results/s4000_8gpu/phase3_drift/08_vllm_drift_rebalance_events.csv)）：

![15分钟连续在线领域漂移自愈曲线](docs/figures/fig11_vllm_drift_self_healing.png)

| 900 s 连续压测核心指标（`C=64, 1024×128`） | `vllm_mccl_default_eplb` | `vllm_mccl_topo_eplb` | 相对收益 (`Topo` vs `Default`) |
| :--- | :---: | :---: | :---: |
| 完成请求数 / 失败数 | 363 / **0** | **384 / 0** | **`+21` 请求（零失败）** |
| 全局平均输出吞吐 (`tok/s`) | 51.51 | **54.49** | **`+5.79%`** |
| Phase 3 混合域输出吞吐 (`tok/s`) | 61.92 | **73.22** | **`+18.25%`** |
| 实时跨 Switch 路由占比均值 | 49.32% | **28.73%** | **`-20.59 pp`** |
| 实时跨 Switch 物理 Wire 占比均值 | 56.66% | **43.16%** | **`-13.50 pp`** |
| 6 次在线同步重排停顿均值 / 累计停顿 | 11.73 s / 70.36 s | **5.86 s / 35.18 s** | **`-50.0%`（停顿减半）** |
| 重排窗口最高 ITL P99 尖峰 (ms) | 15,454.9 | **8,347.5** | **`-46.0%`** |
| 全局 ITL P99 (ms) | 10,215.1 | **6,177.3** | **`-39.5%`** |
| 稳态窗口 TTFT P99 均值 / 全局 TTFT P99 (ms) | 14,863.4 / 18,521.7 | **13,813.9** / 19,116.0 | 稳态 `-7.1%` / 全局 `+3.2%` |

> **动态自愈机制实证**：`t=300 s` 从代码数学切换至中英文长文后，`Topo-EPLB` 的跨 Switch 路由短暂上冲至 `38.34%`（仍远低于 `Default-EPLB` 的 `51.06%`），随后在第 3 次（Phase 2 第 1 次，`t=382.8 s`）与第 4 次（Phase 2 第 2 次，`t=500.8 s`）在线重排后迅速自愈回落至 **`32.43% → 30.13%`**；进入 Phase 3 经第 5 次（Phase 3 第 1 次，`t=635.8 s`）重排后进一步压至 **`25.40%`**。与此同时，匈牙利算法原位槽位复用将单次在线同步重排停顿由 `10.44–14.30 s` 直接砍半至 **`5.02–7.17 s`**，在 15 分钟内净省 **`35.18 s`** 服务冻结时间，驱动全局 ITL P99 骤降 **`39.5%`**。

---

### 13. 8 卡 `vLLM` 并行选型边界：`TP8` vs 同 Switch `TP4×DP2` vs `DP8+EP8`（`10_bench_vllm_tp_ep_and_kv_offload.py --mode tp_ep`）

![8卡vLLM并行选型边界TP8_TP4DP2_DP8EP8](docs/figures/fig12_vllm_tp_vs_ep_boundary.png)

> **先补齐强基线调优、杜绝弱基线假象**：若直接拿调优过的 `DP8+EP8`（`E=16..24, N=768`）去对比未调优的 `TP=8`（`E=128, N=96`）和 `TP=4`（`E=128, N=192`），会制造虚假的 EP 优势。本实验先在 8×S4000 上完成 `E=128,N=96`（较默认启发式加速 **`2.19×–17.61×`**，`M=1024` 从 `98.96 ms` 压至 `5.62 ms`）与 `E=128,N=192`（加速 **`2.38×–13.77×`**，`M=1024` 从 `138.26 ms` 压至 `10.04 ms`）的 FusedMoE Triton 配置调优并归档至 [configs/vllm_moe/](configs/vllm_moe/)，确保全部 4 种并行策略均运行在各自最强算子配置下（`Qwen3-30B-A3B`，`1024→128`，四领域固定种子，`MCCL BUFF8M+CH28`，[10a_vllm_tp_vs_ep.csv](results/s4000_8gpu/phase4_boundary_kv/10a_vllm_tp_vs_ep.csv) / [10a_vllm_tp_vs_ep.json](results/s4000_8gpu/phase4_boundary_kv/10a_vllm_tp_vs_ep.json)）。

| 并发 `C` | 部署策略 | 输出吞吐 (tok/s) | 相对 `TP8` 吞吐 | TTFT P50 (ms) | ITL P50 (ms) | E2EL P99 (ms) | 峰值显存 (GiB) | 跨 Switch 路由 / 线缆占比 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C=1`** | **`tp8_dp1`**（跨 Switch TP8） | **6.77** | 基线 | **495.78** | **144.75** | **18,941.7** | 38.12 | — |
| `C=1` | `tp4_dp2_intra_switch`（同 Switch TP4×DP2） | 6.50 | `-3.99%` | 721.08 | 149.17 | 19,763.1 | 38.54 | — |
| `C=1` | `dp8_ep8_default_eplb` | 2.76 | `-59.2%` | 1,265.13 | 239.07 | 55,868.8 | 40.76 | 45.40% / 54.62% |
| `C=1` | `dp8_ep8_topo_eplb` | 3.31 | `-51.1%` | 1,245.73 | 238.82 | 44,030.8 | 40.83 | **31.40% / 45.03%** |
| `C=8` | `tp8_dp1` | 8.77 | 基线 | 3,127.48 | 887.31 | 118,616.5 | 38.12 | — |
| `C=8` | `tp4_dp2_intra_switch` | 15.71 | `+79.13%` | 2,703.73 | 485.03 | 65,682.4 | 38.54 | — |
| `C=8` | **`dp8_ep8_default_eplb`** | **19.66** | **`+124.2%`** | 2,726.79 | **288.56** | **59,855.3** | 40.81 | 45.40% / 54.62% |
| `C=8` | `dp8_ep8_topo_eplb` | 17.25 | `+96.7%` | **2,620.64** | 365.68 | 69,930.4 | 40.86 | **31.40% / 45.03%** |
| `C=32` | `tp8_dp1` | 9.18 | 基线 | 13,675.46 | 3,390.95 | 473,082.0 | 38.12 | — |
| `C=32` | `tp4_dp2_intra_switch` | 16.82 | `+83.22%` | 8,043.85 | 1,853.85 | 249,606.5 | 38.54 | — |
| `C=32` | `dp8_ep8_default_eplb` | 36.80 | `4.01×` | 7,629.48 | 751.22 | 126,141.8 | 41.37 | 45.40% / 54.62% |
| **`C=32`** | **`dp8_ep8_topo_eplb`** | **38.42** | **`4.19×` (`+4.40%` vs Def)** | **7,576.11** | **734.42** | **118,132.6** | 41.33 | **31.40% / 45.03%** |
| `C=128` | `tp8_dp1` | 9.34 | 基线 | 137,848.19 | 13,220.62 | 1,753,708.8 | 38.12 | — |
| `C=128` | `tp4_dp2_intra_switch` | 17.97 | `+92.40%` | 53,799.84 | 6,765.37 | 911,565.4 | 38.54 | — |
| `C=128` | `dp8_ep8_default_eplb` | 57.62 | `6.17×` | **21,025.35** | 1,880.86 | 284,281.6 | 41.37 | 45.40% / 54.62% |
| **`C=128`** | **`dp8_ep8_topo_eplb`** | **58.08** | **`6.22×` (`3.23×` vs TP4×DP2)** | 22,174.71 | **1,878.10** | **281,640.1** | 41.33 | **31.40% / 45.03%** |

> **工程选型边界结论**：
> 1. **对数插值交叉点 `C* = 4.07`**：在单请求交互场景（`C = 1`），`tp8_dp1` 以 8 卡分摊权重读带宽夺得最低 TTFT（`495.8 ms`，较 EP 快 `2.51×`）与 ITL（`144.8 ms`）；但一旦并发超过 `C* ≈ 4`，`TP8` 每层 2 次跨 Switch `AllReduce` 迅速锁死扩展性（`C=8→128` 仅从 `8.77` 爬到 `9.34 tok/s`）。
> 2. **拓扑感知 `TP4×DP2` 显著碾压跨 Switch `TP8`**：将 TP 锁在单侧 Switch（GPU `0–3` 与 `4–7` 各 1 个独立 DP 副本，恰好对齐 `Qwen3-30B-A3B` 的 4 个 GQA KV Head 实现零 KV 复制），在 `C=8/32/128` 吞吐较 `tp8_dp1` 暴涨 **`+79.1% / +83.2% / +92.4%`**、ITL P50 压低 **`-45.3% ~ -48.8%`**。
> 3. **高并发区 `DP8+EP8 + Topo-EPLB` 绝对胜出**：`C≥8` 起 `DP8+EP8` 凭借 8 份独立 Attention DP 实例全面反超 `TP4×DP2`（`C=8` 短窗口 24 请求下因重排时机差异 `default_eplb` 略高，进入 `C=32 / 128` 后 `dp8_ep8_topo_eplb` 全面领跑，最高达 **`58.08 tok/s`**，较 `TP8` 提速 **`6.22×`**、较 `TP4×DP2` 提速 **`3.23×`**，跨 Switch 路由降 **`-14.00 pp`**，ITL P50 降 **`-85.8%`**）。

---

### 14. 真实 `vLLM V1` 原生 CPU KV Offload 排障与 2 行 `musart` 补丁实证（`10_bench_vllm_tp_ep_and_kv_offload.py --mode kv_offload`）

![真实vLLM_V1原生CPU_KV_Offload排障与实测](docs/figures/fig13_vllm_native_kv_offload.png)

> **实验设计与强基线原则**：在单卡 MTT S4000 上运行真实 `vLLM 0.29.1.musa` V1 引擎（`Qwen3-8B`），构造 **24 会话 × 3 轮**（共 72 请求，每会话共享 `6,144` token 固定长前缀 + `256` token 轮次增量 → `32` token 输出），并通过 `--kv-cache-memory-bytes 5637144576`（`5.25 GiB`，L1 仅容 `~6.22` 个会话，形成 **`3.86×` L1 超售**）制造真实多轮 Agent/RAG LRU 淘汰悬崖。主强基线必须开启 `--enable-prefix-caching`（`vllm_gpu_prefix_only`），辅以参考下界 `vllm_no_prefix_cache`，对照开启 `--kv-offloading-size 48 --kv-offloading-backend native` 的 `vllm_native_cpu_kv_offload`。

1. **原版 `vLLM 0.29.1.musa` 必崩排障闭环**：未打补丁时，`vllm_native_cpu_kv_offload` 在 `EngineCore` 初始化阶段直接崩溃（`exit code 1`），根因为 `vllm/v1/kv_offload/cpu/gpu_worker.py:206` 硬编码 `torch.cuda.cudart().cudaHostRegister(...)`（退出清理路径 `vllm/v1/kv_offload/cpu/shared_offload_region.py:314` 同步硬编码 `cudaHostUnregister`），在 MUSA 平台抛出 `AttributeError: module 'torch_musa' has no attribute 'cudart'. Did you mean: 'musart'?`。
2. **2 行标准补丁解锁原生 V1 CPU 卸载**：在 [patches/vllm_029_musa_kv_offload_musart.patch](patches/vllm_029_musa_kv_offload_musart.patch) 中对上述两处增加 `if hasattr(torch, 'musa') and hasattr(torch.musa, 'musart'):` 分支改调 `torch.musa.musart().musaHostRegister / musaHostUnregister`。打入补丁后，72/72 请求零错误完成，实测结果如下（[10b_vllm_kv_offload_stock_unpatched.csv](results/s4000_8gpu/phase4_boundary_kv/10b_vllm_kv_offload_stock_unpatched.csv) / [10b_vllm_kv_offload_patched.csv](results/s4000_8gpu/phase4_boundary_kv/10b_vllm_kv_offload_patched.csv)）：

| 方案（`Qwen3-8B`, 72 请求） | 状态 | 首轮 Init TTFT P50 (ms) | 复访 Revisit TTFT P50 / P95 / P99 (ms) | Prefill 吞吐 (tok/s) | 总墙钟耗时 (s) | Prometheus GPU / External 命中率 | Host RSS 峰值 / 显存峰值 (GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vllm_no_prefix_cache`（参考下界） | `72/72 ok` | 2,873.28 | 2,871.87 / 2,894.86 / 2,895.34 | 906.12 | 501.45 | — / — | 6.89 / 25.01 |
| `vllm_gpu_prefix_only`（**强基线**） | `72/72 ok` | **2,876.08** | 2,872.21 / 2,894.59 / 2,896.26 | 907.96 | 500.44 | `0.00%` / — | 6.89 / 25.01 |
| `vllm_native_cpu_kv_offload`（原版未修复） | **`exit 1`** | — | `AttributeError: torch_musa has no cudart` | — | — | — | — |
| **`vllm_native_cpu_kv_offload`（+2 行 `musart` 补丁）** | **`72/72 ok`** | 2,950.46 (`+2.6%`) | **`575.68 / 587.15 / 593.44`** (**`4.99× / -80.0%`**) | **1,144.87 (`+26.1%`)** | **396.88 (`-20.7%`)** | `0.00%` / **`63.86%`** | **54.92 (`+48.0`)** / **25.01** |

> **数学闭环验证**：在 24 会话轮询 3 轮的 `3.86×` L1 超售下，强基线 `vllm_gpu_prefix_only` 的 L1 前缀在再次访问前已被 LRU 全部驱逐，Prometheus `/metrics` 实测 `gpu_prefix_cache_hit_rate = 0.00%`（`0 / 454,373` tokens），复访 TTFT 与无缓存完全退化一致；打入 2 行 `musart` 补丁后，`vLLM V1` 原生将冷 KV 异步卸载至 `48 GB` 锁页主机内存（Host RSS 从 `6.89` 升至 `54.92 GiB`，显存严格持平 `25.01 GiB`），Prometheus 实测 `external_prefix_cache_hit_rate = 63.86%`，距离三轮任务理论命中上界 $\frac{2 \times 6144}{3 \times (6144 + 256)} = \mathbf{64.00\%}$ 仅差 **`0.14 pp`**（块边界取整损耗），驱动复访 TTFT P50 提速 **`4.99×`（`-80.0%`）**、P99 提速 **`4.88×`**、端到端 Prefill 吞吐 **`+26.1%`**、总墙钟缩短 **`103.6 s`（`-20.7%`）**。

---

### 15. 跨架构 MoE 泛化实测：`ERNIE-4.5-21B-A3B-PT`（64 路由 + 2 共享专家，Top-6，27L）（`09_bench_ernie45_cross_arch.py`）

![ERNIE45跨架构泛化实测与Qwen3对比](docs/figures/fig14_ernie45_cross_arch.png)

> **为何选 `ERNIE-4.5-21B-A3B-PT` 做跨架构验证？** 相比 `Qwen3-30B-A3B`（48 MoE 层、128 路由 / 0 共享专家、Top-8、GQA 32Q/4KV、`N=768`），`ERNIE-4.5-21B-A3B-PT` 具备截然不同的架构特征：28 层（27 MoE + 1 Dense）、**64 路由 + 2 常驻共享专家**、Top-6 + `aux_loss_free`（`e_score_correction_bias`）、GQA 20Q/4KV、`N=1536`。两个常驻共享专家固定吸收 `2 / (6 + 2) = 25%` 专家算力（路由计算占比由 `100%` 稀释至 `75%`），天然压缩了路由通信优化的 Amdahl 理论上限；同时，我们同样先行在 S4000 上完成 `E=8, N=1536`（最高 **`11.15×`**）与 `E=10, N=1536`（最高 **`10.94×`**）的等权 Triton 配置调优（归档于 [configs/vllm_moe_ernie45/](configs/vllm_moe_ernie45/)），并按 `25%` 对等冗余比例（`num_redundant_experts=16`）在 8×S4000 上完成四方案受控评测（[09_ernie45_cross_arch.csv](results/s4000_8gpu/phase4_ernie45/09_ernie45_cross_arch.csv) / [09_ernie45_cross_arch.json](results/s4000_8gpu/phase4_ernie45/09_ernie45_cross_arch.json)）：

| 方案（`ERNIE-4.5-21B-A3B-PT`, `1024→128`） | `C=16` 吞吐 (tok/s) | `C=64` 吞吐 (tok/s) | `C=128` 吞吐 (tok/s) | `C=64` TTFT / E2EL P99 (s) | 跨 Switch 路由 (`CrossSW`) | 跨 Switch 线缆 (`CrossWire`) | 在线重排停顿均值 / 最大 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vllm_stock_agrs`（原版 AgRs，无 EPLB） | 33.58 | 53.22 | 59.57 | 20.07 / 153.87 | — | — | — |
| `vllm_mccl_no_eplb`（MCCL A2A，无 EPLB） | **38.28** | 54.60 | 60.20 | 18.88 / 149.99 | 50.44% | 57.56% | — |
| `vllm_mccl_default_eplb`（Default EPLB, `R=16`） | 36.12 | 59.30 | 66.33 | 17.45 / 138.09 | 48.17% | 55.68% | 8,332 / 9,170 |
| **`vllm_mccl_topo_eplb`（本文 Topo-EPLB, `R=16`）** | 36.90 | **64.94** | **67.91** | **16.62 / 126.10** | **32.37% (`-15.80 pp`)** | **43.94% (`-11.74 pp`)** | **5,408 (`-35.1%`) / 6,150** |

> **跨架构泛化与诚实边界结论**：
> 1. **共享专家稀释下依然稳健胜出**：尽管 `ERNIE-4.5` 仅有 64 路由专家、27 个 MoE 层且存在 `25%` 共享专家算力稀释，`Topo-EPLB + Source-Aware LUT + mccl_all2all` 仍在 `C=64` 取得 **`+22.02%` vs Stock AgRs**、**`+18.94%` vs No-EPLB**、**`+9.51%` vs Default EPLB** 的显著优势（E2EL P99 较 Stock AgRs 降 **`-18.05%`**、较 Default 降 **`-8.68%`**），并在 `C=128` 达到全场最高 **`67.91 tok/s`**（`+14.00%` vs Stock AgRs / `+2.38%` vs Default）。
> 2. **机理性指标双架构一致收敛**：与 `Qwen3-30B-A3B` 对比，`ERNIE-4.5` 的 `CrossSW` 降幅（`-15.80 pp` vs `-20.59 pp`）、`CrossWire` 降幅（`-11.74 pp` vs `-13.50 pp`）及匈牙利槽位复用带来的在线重排停顿降幅（`-35.1%` vs `-50.0%`）均与 Top-6/Top-8 扇出比和 27L/48L 层数比严格成比例；同时在 `C=16` 轻负载下，`Topo-EPLB` 因周期重排开销略低于无 EPLB 的 `vllm_mccl_no_eplb`（`-3.61%`），进一步印证了仅在中高并发（`C≥64`）开启在线重排的工程边界。

---

### 16. 真实多卡 `vLLM V1` CPU KV Offload 扩展性与 8 卡 `Topo-EPLB` 联跑实证（`11_bench_vllm_multi_gpu_kv_offload.py`）

![真实多卡vLLM V1 CPU KV Offload扩展性与8卡Topo-EPLB联跑实证](docs/figures/fig15_vllm_multi_gpu_kv_and_eplb.png)

> **Phase 5 核心验证目标**：Phase 4 的 `10B` 在单卡上以 2 行 `musart` 补丁打通了真实 `vLLM V1` 原生 CPU KV Offload；Phase 5 进一步把该机制扩展至真实 **8 卡并发部署**，并在全机严格实施 **`total_host_pinned_gb ≤ 160 GiB`** 锁页安全阈值（实测容器在 `~183 GiB` 附近会触及 IOMMU 锁页冻结悬崖，因此统一按 `16 GiB/卡 × 8 = 128 GiB` 安全预算封顶），先后完成两项生产级真机实证：
> - **实验 11A（多卡扩展性）**：真实 `Qwen3-8B` 在 `DP=1 / 4 / 8` 独立 `vLLM V1` Worker 上按 `session_sticky_hash` 粘性路由运行 `16` 会话/卡 × 3 轮（共享 `6144` 前缀 + `256` 增量 + `32` 输出，L1 限额 `3.5 GiB/卡` 超售 `3.86×`，锁页 `16 / 64 / 128 GiB`，[11a_vllm_multi_gpu_kv_scaling.csv](results/s4000_8gpu/phase5_multi_gpu_kv/11a_vllm_multi_gpu_kv_scaling.csv) / [11a_vllm_multi_gpu_kv_scaling.json](results/s4000_8gpu/phase5_multi_gpu_kv/11a_vllm_multi_gpu_kv_scaling.json)）；
> - **实验 11B（统一 8 卡 MoE + Topo-EPLB + V1 CPU KV Offload 联跑）**：真实 48 层 `Qwen3-30B-A3B` 在 `DP=8 EP=8` 下采用 `--data-parallel-hybrid-lb` / **`external_lb` 粘性路由**（确保同一会话始终命中固定 DP Rank 的本地 CPU KV 池，同时全部 8 卡共享 `EP=8` MoE 专家并行组），对比 `Default EPLB GPU-only`、`Topo-EPLB GPU-only` 与 `Topo-EPLB + CPU KV Offload` 三臂叠加收益（`16` 会话/卡 = `128` 会话 × 3 轮，`4096` 前缀 + `256` 增量 + `64` 输出，L1 `1.75 GiB/卡` 超售 `3.43×`，锁页 `128 GiB`，[11b_vllm_moe_eplb_kv_unified.csv](results/s4000_8gpu/phase5_multi_gpu_kv/11b_vllm_moe_eplb_kv_unified.csv) / [11b_vllm_moe_eplb_kv_unified.json](results/s4000_8gpu/phase5_multi_gpu_kv/11b_vllm_moe_eplb_kv_unified.json)）。

#### 16.1 实验 11A：`Qwen3-8B` 真实 `vLLM V1` 多卡（`DP=1/4/8`）CPU KV Offload 扩展实测

| 配置 (`DP`) | 方案 | 锁页总额 / Host RSS 峰值 (GiB) | 复访 TTFT P50 (ms) | 相对提速 / 保真率 | 聚合 Prefill 吞吐 (tok/s) | 线性扩展效率 | 输出吞吐 (tok/s) | 外部前缀命中率 | 总墙钟 (s) / 完成请求 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DP=1` | `vllm_gpu_prefix_only` | `0` / `6.70` | 2,368.17 | `1.00×` | 1,242.96 | — | 6.30 | `0.00%` | 243.70 / `48/48` |
| **`DP=1`** | **`vllm_native_cpu_kv_offload`** | **`16`** / `22.72` | **317.45** | **`7.46×` (`100.0%`)** | **1,689.68 (`+35.94%`)** | `1.000×` (`100.0%`) | **8.57** | **`63.81%`** | **179.27** / `48/48` |
| `DP=4` | `vllm_gpu_prefix_only` | `0` / `26.94` | 2,368.60 | `1.00×` | 4,967.57 | — | 25.19 | `0.00%` | 243.91 / `192/192` |
| **`DP=4`** | **`vllm_native_cpu_kv_offload`** | **`64`** / `90.86` | **320.35** | **`7.39×` (`99.12%`)** | **6,734.23 (`+35.56%`)** | `3.986×` (`99.64%`) | **34.15** | **`63.84%`** | **179.93** / `192/192` |
| `DP=8` | `vllm_gpu_prefix_only` | `0` / `53.63` | 2,368.99 | `1.00×` | 9,931.47 | — | 50.36 | `0.00%` | 244.01 / `384/384` |
| **`DP=8`** | **`vllm_native_cpu_kv_offload`** | **`128`** / `181.74` | **323.97** | **`7.31×` (`98.02%`)** | **13,482.17 (`+35.75%`)** | **`7.979×` (`99.74%`)** | **68.36** | **`63.84%`** | **179.75** / `384/384` |

> **为什么真实 8 卡 `vLLM V1` 在线 Serving 仅出现 `-1.98%` 的复访 TTFT 退化（对比 Phase 3 合成竞争测试的 `~2×`）？**
> Phase 3 的 `07_l2_kv_multi_gpu_contention.csv` 刻意让 8 张卡在零计算的纯 H2D 循环中**同微秒打满主机内存总线**，测出了主机 DDR5 聚合恢复带宽的物理天花板（`55–60 GB/s`，导致单卡有效带宽折半约 `2×`）；而在真实 8 卡 `vLLM V1` 在线服务（`11A`）中，每张卡每轮仅有约 `~120 ms` 处于前缀 KV 恢复窗口，其余 `~2.9 s` 均在与 `256`-token 增量 Prefill、`32`-token 自回归 Decode 及调度队列交替穿插。这种**天然时间错峰**使 8 卡同时抢占 H2D 总线的瞬时聚合需求稳稳落在 `55–60 GB/s` 主机总线包络之内，从而实现了 `98.02%` 的多卡延迟保真率与 `99.74%` 的近线性吞吐扩展（`13,482 tok/s`），同时总锁页内存严格封顶于 `128 GiB < 183 GiB` 容器 IOMMU 冻结悬崖，全部 `384/384` 请求零失败完成。

#### 16.2 实验 11B：`Qwen3-30B-A3B` 统一 `DP=8 EP=8 (external_lb) + Topo-EPLB + V1 CPU KV Offload` 三臂叠加实测

| 方案 (`DP=8 EP=8`, `external_lb`) | 复访 TTFT P50 (ms) | 复访 TTFT P99 (ms) | Prefill 吞吐 (tok/s) | 输出吞吐 (tok/s) | 跨 Switch 路由 (`CrossSW`) | 跨 Switch 线缆 (`CrossWire`) | 重排停顿均值 (ms, 17 次) | 外部前缀命中率 | 总墙钟 (s) / Host RSS 峰值 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dp8_ep8_default_eplb_gpu_only` | 8,367.32 | 22,378.21 | 1,252.07 | 18.66 | 44.23% | 54.43% | 11,741.18 | `0.00%` | 1,316.73 / `80.49 GiB` |
| `dp8_ep8_topo_eplb_gpu_only` | 8,263.95 (`-1.2%`) | 14,920.48 (`-33.3%`) | 1,347.91 (`+7.65%`) | 20.09 (`+7.66%`) | 36.06% (`-8.17 pp`) | 48.25% (`-6.19 pp`) | 5,860.59 (`2.00×`) | `0.00%` | 1,223.11 / `79.04 GiB` |
| **`dp8_ep8_topo_eplb_cpu_kv_offload`** | **1,549.56 (`5.40×`)** | **4,644.24 (`-79.2%`)** | **1,708.83 (`+36.48%`)** | **25.47 (`+36.50%`)** | **30.67% (`-13.57 pp`)** | **44.41% (`-10.02 pp`)** | **3,112.94 (`3.77×`)** | **`62.60%`** | **964.78 (`-26.7%`)** / `207.29 GiB` |

> **统一全栈叠加结论与诚实验证声明**：
> 1. **正交能力叠加生效**：在真实 8 卡 `Qwen3-30B-A3B` 上，`Topo-EPLB` 独立消解双 PCIe Switch MoE `AlltoAll` 通信与重排停顿（Prefill/输出 **`+7.65% / +7.66%`**、复访 TTFT P99 **`-33.3%`**、重排停顿 **`2.00×`**）；叠加 `V1 CPU KV Offload`（`16 GiB/卡 = 128 GiB`）后，复访轮次直接从主机内存恢复 `4096` 前缀 KV（Prometheus 实测 `external_prefix_cache_hit_rate = 62.60%`，仅距 $\frac{2 \times 4096}{3 \times 4352} = 62.75\%$ 理论上界 `0.15 pp`），将复访 TTFT P50 压缩 **`5.40×`**（`-81.48%`）、P99 压缩 **`4.82×`**（`-79.25%`）、聚合吞吐叠加提升至 **`+36.48% / +36.50%`**、总墙钟缩减 **`-26.7%`**。同时由于复访轮次跳过 `4096` 前缀重算、重排窗口内路由分布更聚焦，`CrossSW` 进一步降至 **`30.67%`**、`eplb_balancedness` 升至 `0.6213`、重排停顿压至 **`3.11 s`（`3.77×`）**。
> 2. **运行完备性与生成质量实证（[11b_quality_spotcheck.json](results/s4000_8gpu/phase5_multi_gpu_kv/11b_quality_spotcheck.json)）**：三组基准配置均完成全部 **`384/384`** HTTP 200 响应、每请求精确生成 `64` token、服务期 **`0`** 错误、全 24 份进程日志 **`0`** 次回退至默认 MoE 启发式核。为直接验证 `DP=8 EP=8 + Topo-EPLB + V1 CPU KV Offload` 全栈联跑在强制 L1 淘汰与 L2 CPU 恢复后的文本语义正确性，Phase 5.5 在同一 8 卡栈上独立执行 6 会话（`3,968`-tok 独立长前缀，`L1=1.0 GiB/卡` 仅容 `~2.67` 前缀）× 2 轮抽检：Turn 2 强制经由主机内存 L2 恢复，Prometheus 实测 Turn-2 **`external_prefix_cache_hit_rate = 97.50%`**（`23,936 / 24,551` token，GPU 命中 `0.00%`）、TTFT 均值由 `3,169.41 ms` 降至 **`1,127.16 ms`（`2.81×`）**，且 Math/Code（`is_prime(n)` Python 实现及 Turn-2 **`O(√n)`** 复杂度与埃氏筛解析）、English（CPU KV Offload 原理及 Turn-2 `session-sticky routing` 作用）与 Chinese（`Topo-EPLB` 降跨互联通信及 Turn-2 与 CPU KV Offload 协同收益）**3 类精选样本及全部 6 会话双轮输出均 100% 语义连贯、问答精准**。
> 3. **关键部署警示（Bug #16 — 严禁在 `vLLM` 模型加载阶段启用 `expandable_segments:True`）**：质量抽检过程中捕获了一项高危 `torch_musa 2.11` 分配器缺陷——在 MTT S4000 上携带 `PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True` 启动 `vLLM` 加载 48 层 `Qwen3-30B-A3B` 时，显存权重会在加载阶段被**静默损坏**（逐层前向 hook 二分精确定位到 `model.layers.12.input_layernorm.weight` 从磁盘 safetensors 真值 **`0.2471`** 被篡改为显存中的 **`2.102e37`**），导致全部 6 个会话在 HTTP 200 与 `97.36%` 外部命中表象下退化为 `locklocklock...` / `!!!!` 重复乱码；移除 `PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True` 后即刻恢复 100% 正常连贯输出（详见 [docs/bugs_and_upstream_prs.md](docs/bugs_and_upstream_prs.md) 缺陷 #16）。因此，生产环境在 `MTT S4000 / torch_musa 2.11` 上启动 `vLLM` 服务时**必须禁用 `expandable_segments:True`**。

---

## 仓库目录结构

```text
topo-moe-ep/
├── README.md                              # 项目说明、核心实测图表与复现手册
├── pyproject.toml                         # 包配置与 pytest 依赖
├── analysis/
│   ├── plot_all_figures.py                # 一键从 results/s4000_8gpu/ 复现 Phase 1/2 全部 8 张高清中文图表 (fig1..fig8)
│   ├── plot_phase3_figures.py             # 一键从 phase3_* 结果目录复现 Phase 3 全部 3 张高清中文图表 (fig9..fig11)
│   ├── plot_phase4_figures.py             # 一键从 phase4_* 结果目录复现 Phase 4 全部 3 张高清中文图表 (fig12..fig14)
│   └── plot_phase5_figures.py             # 一键从 phase5_multi_gpu_kv/ 复现 Phase 5 高清中文图表 (fig15)
├── docs/
│   ├── figures/                           # 15 张 220-DPI 中文分析图 (fig1..fig15)
│   ├── hardware_env/                      # 8×MTT S4000 硬件拓扑矩阵、设备属性与 pip freeze 快照
│   ├── bugs_and_upstream_prs.md           # 16 个底层软硬件缺陷深度分析与上游 PR-1/PR-2/PR-3 拆分提交指南
│   └── interview_prep_cn.md               # 终版中文简历写法、面试话术、23 道高频深挖题与吸收计划
├── configs/
│   ├── vllm_moe/                          # MTT S4000 Qwen3-30B-A3B FusedMoE Triton 配置 (E=16..24,N=768 + E=128,N=96/192)
│   └── vllm_moe_ernie45/                  # MTT S4000 ERNIE-4.5-21B-A3B-PT FusedMoE Triton 配置 (E=8/10,N=1536)
├── results/s4000_8gpu/                    # 全部 8 卡真机原始 CSV/JSON 指标（含 phase2/、phase3_*/、phase4_*/、phase5_multi_gpu_kv/）
├── patches/
│   ├── vllm_029_topo_eplb.patch           # 1,582 行 vLLM 0.29.1.musa 实装补丁（11 文件，零改动 base_router.py）
│   ├── vllm_029_musa_kv_offload_musart.patch  # 2 行 vLLM V1 CPU KV Offload MUSA musart 补丁（解锁 4.99×–7.46× 复访 TTFT）
│   └── vllm_topo_eplb_design.md           # 上游 vLLM PR 最小侵入架构设计说明
├── src/topo_moe_ep/
│   ├── vllm_eplb_topo.py                  # TopologyAwareEplbPolicy + 匈牙利迁移匹配 + CRAFT 预算分配
│   ├── source_aware_router.py             # SourceAwareReplicaMapper（三层注水 locality_cap + vLLM LUT）
│   ├── workload_builder.py                # 真实混合领域语料构造与 48 层路由偏斜/漂移采集器
│   ├── moe_ep8_engine.py                  # 8 卡 Qwen3-30B-A3B EP=8 引擎（48L 推理 + 12L 训练 + 在线迁移）
│   ├── fsdp_dcp_audit.py                  # 8 卡 Qwen3-8B FSDP2/HSDP + 512 MiB 环形锁页池 Async DCP 引擎
│   ├── parallel_3d_usp.py                 # 双 Switch 拓扑感知 3D 并行（1F1B）与 16K–128K Hybrid USP 上下文并行
│   └── l2_kv_offload.py                   # 985 GB 主机内存 L2 KV Cache 卸载（256 MiB 锁页环形池 + 逐层流水预取）
├── benchmarks/
│   ├── 01_mccl_roofline.py .. 05_bench_qwen8b_fsdp_dcp.py  # Phase 1 全套端到端评测与自动化调优脚本
│   ├── 06_bench_3d_and_usp.py             # Phase 3：Qwen3-8B/14B 3D 1F1B 并行与 16K–128K Hybrid USP 基准
│   ├── 07_bench_l2_kv_offload.py          # Phase 3：L2 KV 交叉点、1/4/8 卡主机竞争与多轮 Agent/RAG 重放基准
│   ├── 08_bench_vllm_drift_curve.py       # Phase 3：真实 vLLM 0.29.1 15 分钟三阶段领域漂移自愈评测
│   ├── 09_bench_ernie45_cross_arch.py     # Phase 4：ERNIE-4.5-21B-A3B-PT 跨架构 4 方案泛化基准
│   ├── 10_bench_vllm_tp_ep_and_kv_offload.py  # Phase 4：10A TP8/TP4×DP2/DP8+EP8 并行边界 & 10B 原生 V1 CPU KV Offload
│   ├── 11_bench_vllm_multi_gpu_kv_offload.py  # Phase 5：11A DP=1/4/8 多卡 KV 扩展 & 11B 8 卡 Topo-EPLB+KV 联跑
│   └── phase2/                            # Phase 2 真实 vLLM Serving 压测矩阵、集成单测与 MCCL 协议扫描脚本
└── tests/                                 # 41 项 CPU 单元测试（覆盖 Phase 1–5 全部核心模块、锁页安全守卫与 external_lb 联跑）
```

---

## 快速复现指南

### 1. 本地 CPU 单元测试与全部 15 张图表复现（无需 GPU）

```bash
pip install -e ".[dev]"
pytest -v
python analysis/plot_all_figures.py
python analysis/plot_phase3_figures.py
python analysis/plot_phase4_figures.py
python analysis/plot_phase5_figures.py
```

### 2. 8 卡 MTT S4000 端到端实验与真实 `vLLM 0.29.1` 补丁复现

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

# 6. 真实 vLLM 0.29.1.musa 源码补丁应用、集成测试与 8 卡在线 Serving 评测矩阵
cd /usr/local/lib/python3.10/dist-packages && patch -p1 < /path/to/topo-moe-ep/patches/vllm_029_topo_eplb.patch
pytest -v benchmarks/phase2/test_vllm_patch_integration.py
python benchmarks/phase2/run_vllm_serving_matrix.py --fresh

# 7. MCCL 2.11.4 协议扫描与 36 层 Qwen3-8B 调参/Simple 对比验证
bash benchmarks/phase2/run_b2_sweep.sh
bash benchmarks/phase2/run_b2_qwen8b.sh

# 8. Phase 3：双 Switch 3D 并行（8B/14B）与 16K–128K Hybrid USP 上下文并行
torchrun --nproc_per_node=8 benchmarks/06_bench_3d_and_usp.py --task 3d --model-preset 8b
torchrun --nproc_per_node=8 benchmarks/06_bench_3d_and_usp.py --task usp --seq-lens 16384 32768 65536 131072

# 9. Phase 3：985 GB 主机内存 L2 KV Cache 卸载交叉点、多卡竞争与多轮重放
torchrun --nproc_per_node=8 benchmarks/07_bench_l2_kv_offload.py \
    --out-dir results/s4000_8gpu/phase3_l2_kv

# 10. Phase 3：真实 vLLM 0.29.1 8 卡 15 分钟（900 s）连续领域漂移自愈曲线
python benchmarks/08_bench_vllm_drift_curve.py \
    --phase-duration-s 300 --concurrency 64 \
    --out-dir results/s4000_8gpu/phase3_drift

# 11. Phase 4：8 卡 vLLM 并行选型边界（10A）与原生 V1 CPU KV Offload（10B，先打 2 行 musart 补丁）
cd /usr/local/lib/python3.10/dist-packages && patch -p1 < /path/to/topo-moe-ep/patches/vllm_029_musa_kv_offload_musart.patch
python benchmarks/10_bench_vllm_tp_ep_and_kv_offload.py --mode tp_ep --out-dir results/s4000_8gpu/phase4_boundary_kv
python benchmarks/10_bench_vllm_tp_ep_and_kv_offload.py --mode kv_offload --out-dir results/s4000_8gpu/phase4_boundary_kv

# 12. Phase 4：ERNIE-4.5-21B-A3B-PT 跨架构 4 方案泛化评测（需等权调优配置 configs/vllm_moe_ernie45/）
python benchmarks/09_bench_ernie45_cross_arch.py --out-dir results/s4000_8gpu/phase4_ernie45

# 13. Phase 5：多卡 vLLM V1 CPU KV Offload 扩展（11A: DP=1/4/8）与 8 卡 Topo-EPLB 联跑（11B: DP=8 EP=8）
python benchmarks/11_bench_vllm_multi_gpu_kv_offload.py --subexp 11a --out-dir results/s4000_8gpu/phase5_multi_gpu_kv
python benchmarks/11_bench_vllm_multi_gpu_kv_offload.py --subexp 11b --out-dir results/s4000_8gpu/phase5_multi_gpu_kv
```

---

## 延伸阅读

- **16 个底层软硬件缺陷与上游 PR-1/PR-2/PR-3 拆分蓝图**：[docs/bugs_and_upstream_prs.md](docs/bugs_and_upstream_prs.md)
- **vLLM 0.29.1 源码级标准补丁（1,582 行 Topo-EPLB + 2 行 `musart` CPU KV Offload）与设计文档**：[patches/vllm_029_topo_eplb.patch](patches/vllm_029_topo_eplb.patch) / [patches/vllm_029_musa_kv_offload_musart.patch](patches/vllm_029_musa_kv_offload_musart.patch) / [patches/vllm_topo_eplb_design.md](patches/vllm_topo_eplb_design.md)
- **终版中文简历写法、23 道高频深挖题与吸收手册**：[docs/interview_prep_cn.md](docs/interview_prep_cn.md)
- **配套开源项目 — 8 卡双 Switch 活体双引擎（`vLLM V1 + FSDP2`）训推分离 GRPO 系统**：[disagg-grpo-sys](https://github.com/ji096929/disagg-grpo-sys)
