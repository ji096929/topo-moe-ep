# `topo-moe-ep` 终版中文简历写法、面试话术、13 道深挖题与 7 天吸收指南

> 本文档面向一线大厂（字节 Seed/火山引擎、阿里通义、腾讯混元、DeepSeek、Moonshot Kimi、MiniMax、智谱、华为、摩尔线程/GPU 厂等）AI Infra 岗位求职复盘。**文中全部数字均与 `results/s4000_8gpu/` 及 `results/s4000_8gpu/phase2/` 原始实测 CSV/JSON 严格一致**，经得起面试官逐层追问与现场看 Trace/补丁源码核验。

---

## 一、可直接复制粘贴的终版中文简历写法

### 版本 A：标准 4 点完全体版（推荐作为主项目写入简历，补齐多卡高并发 Serving 与上游源码级改造）

**Topo-MoE-EP：双 PCIe Switch 8 卡集群上的 vLLM MoE 拓扑感知专家并行与分布式训练稳定性优化**（个人项目，已开源 GitHub）
*技术栈：vLLM 0.29.1 / PyTorch 2.11 / Triton / FSDP2 / PyTorch DCP / MCCL / MUSA（8×MTT S4000 4+4 双 PCIe 5.0 Switch）*

- **真实 `vLLM 0.29.1` 8 卡高并发在线 Serving 源码级改造（1,582 行标准补丁）**：针对 8×S4000 双 PCIe 5.0 Switch 实测 `AlltoAll` 从 4 卡同 Switch `39.78–40.49 GB/s` 骤降至 8 卡跨 Switch `16.21 GB/s` 的 **`2.46×` 物理断崖**，在 `vLLM` 源码中独立实现兼容 `AbstractEplbPolicy` 的 `TopologyAwareEplbPolicy`（跨 Switch 热点覆盖 + CRAFT 逐层预算 + 匈牙利槽位复用）、**零改动 `base_router.py` Triton Kernel** 的按 Rank `Source-Aware LUT`（闭式三层注水 `locality_cap` 防过亲和），以及基于 `pynccl_comm` 的去重 P2P 后端 `mccl_all2all`；在真实四领域 8 卡 `vllm serve`（`Qwen3-30B-A3B, EP=8`）在线评测中，跨 Switch 路由占比由 `49.7%`（Default `45.8%`）压至 **`28.8%`（`-42.1%` / `-37.2%`）**、5 次在线同步重排停顿均值由 `8.41 s` 降至 **`5.57 s`（`-33.7%`）**；场景 A（`1024×128`）`C=128` 输出吞吐达 **`61.33 tok/s` 全场第一**（vs Default **`+5.7%`** / vs 无 EPLB **`+19.0%`** / vs 原版 AgRs **`+9.4%`**），`C=64/128` TTFT 均值较 AgRs 降 **`-19.9% / -18.5%`**、`C=16` ITL P99 较 Default 降 **`-50.3%`**、`C=128` TPOT 全场最低（`1,914.8 ms`）。
- **48 层受控消融、在线无损迁移与 S4000 Triton 调优**：在真实 48 层 `Qwen3-30B-A3B` 上测绘路由偏斜（专家 `Max/Mean` 均值 `6.64×`、L30 峰值 `11.95×`）与跨领域漂移（代码数学→中英文 `TV=0.622`、`Top-16 Jaccard=0.093`）；`b8s512` 消融中 `Topo-EPLB + Source-Aware` 削减 **`54.66%`** 跨 Switch 流量（`R=64` 帕累托达 `-66.83%`），端到端吞吐达 **`23,672.8 tok/s`**（相对无 EPLB **`1.260×`**、相对 `vLLM Default` **`1.251×`**，位级一致 `CosSim=1.0`），Perfetto 证实暴露 `AlltoAll` 降 **`-47.5%`**；Domain A→B 48 层在线迁移原位零拷贝槽位提 **`20.75×`**（`1,826/7,680`），耗时仅 **`497.9 ms`**（`WDiff=0.0`）、**`3.6 step`** 回本；另完成 S4000 `E=16..24` 共 9 份 FusedMoE Triton 配置调优（提速 **`1.97×–12.29×`**）。
- **反直觉硬件瓶颈与 MCCL 协议锁定实证**：8 卡 `MCCL_BUFFSIZE=8MB, CH=28` 调优使 Ring 集合通信提速 **`3.06×–3.27×`**，推动 36 层 `Qwen3-8B` FSDP2 端到端训练提速 **`2.41×`**（`12.11 s → 5.02 s`）；同时通过双流并发微基准、252 组 `MCCL_PROTO` 扫描与 9 份 Perfetto Trace 定量证伪两项常规直觉——证实 `mp_22` 双流 GEMM+MCCL 硬件重叠上限仅 **`6.1%–12.9%`**（解释 TBO `0.64×–0.85×` 负收益），且 `MCCL 2.11.4` 在二进制层面强制锁定 `RING_LL`（设置 `MCCL_PROTO=Simple` 成本表清零但 GPU 核函数与步时零变化），使 `2×4 HSDP` 净增 `+3.54 s` 跨 Switch `AllReduce`、反慢于 FSDP2 **`+34.0%–35.2%`**。
- **91.56 GiB MUSA 原生 Async DCP 改造与 12 项底层缺陷排障**：累计在 `vllm-musa 0.29.1` / `torch_musa` / `MCCL` / `muBLAS` / `PyTorch DCP` 栈定位并解决 **12 项底层缺陷**（含 `triton_moe` 小 Batch `fused_moe_gemv` 忽略 `expert_map` 致 EP 解码乱码、Piecewise MUSA Graph 捕获崩溃、Async EPLB 高并发死锁、`ProcessGroupMCCL` 0 分片污染、`muBLAS` BF16 `lm_head` 反向 INT32 溢出 SIGSEGV、`torch._grouped_mm` 0-token 脏梯度与 DCP 双必崩）；设计 **`512 MiB/卡` 固定环形锁页池 + `musa.Event` 写前守卫** 的 `MusaPinnedAsyncStager`，避免全量锁页锁死容器，将 `Qwen3-8B` `91.56 GiB` 落盘前台触发停顿由 `10.96 s` 压至 **`48.3 ms`（降 `226.9×`）**、有效停顿压至 **`3.63 s`（降 `3.02×`）**，10 步断点续训 **`MaxLossDiff = 0.0000000`**。

---

### 版本 B：精简 3 点完全体版（适合简历篇幅紧张、与其他项目并列时）

**Topo-MoE-EP：双 PCIe Switch 8 卡集群 vLLM MoE 拓扑感知并行与 Async DCP 稳定性优化**（GitHub 开源）

- **`vLLM 0.29.1` 源码级 Topo-EPLB 实装与 8 卡在线 Serving 提速**：针对 8×S4000 双 PCIe Switch `AlltoAll` `2.46×` 跨拓扑断崖，产出 1,582 行 `vLLM` 补丁实现 `TopologyAwareEplbPolicy`（跨域热点覆盖 + 匈牙利槽位复用）、零改动 `base_router.py` Triton Kernel 的按 Rank `Source-Aware LUT` 与去重 P2P `mccl_all2all` 后端；真实 8 卡 `Qwen3-30B-A3B` 在线 Serving 削减 **`37.2%`** 跨 Switch 路由（vs Default，`45.8%→28.8%`）、在线重排停顿降 **`-33.7%`**（`8.41→5.57 s`），`C=128` 吞吐达 **`61.33 tok/s` 全场第一**（`+5.7%` vs Default / `+19.0%` vs 无 EPLB / `+9.4%` vs 原版 AgRs）、TTFT 降 **`-18.5%`**；48 层受控消融提速 **`1.260×` / `1.251×`**（Perfetto 暴露 `AlltoAll` **`-47.5%`**）、在线迁移 `497.9 ms`（**`3.6 step`** 回本）。
- **底层调优、MCCL 协议锁定与反直觉并行实证**：完成 S4000 `E=16..24` FusedMoE Triton 配置调优（`1.97×–12.29×`）及 8 卡 `MCCL BUFF8M+CH28` 调优（Ring 提速 `3.06×–3.27×`，36 层 `Qwen3-8B` 训练提速 **`2.41×`**）；以双流微基准、252 组 `MCCL_PROTO` 扫描与 9 份 Perfetto Trace 实证 `mp_22` 双流重叠上限仅 **`6.1%–12.9%`**（TBO 负收益）且 `MCCL_PROTO=Simple` 无法解除 `RING_LL` 锁定（`2×4 HSDP` 反慢于 FSDP2 `+34.0%–35.2%`）。
- **12 项国产算力栈排障与 91.56 GiB 无损 Async DCP**：定位修复 `vllm-musa` 小 Batch GEMV 破坏 EP 输出、Async EPLB 死锁、`muBLAS` INT32 溢出 SIGSEGV、`grouped_mm` 0-token 脏梯度及 PyTorch DCP 双必崩；以 **`512 MiB/卡` 环形锁页池 + Event 写前守卫** 将 `Qwen3-8B` `91.56 GiB` 落盘前台停顿从 `10.96 s` 压至 **`48.3 ms`（降 `226.9×`）**、有效停顿压至 **`3.63 s`（降 `3.02×`）**，10 步续训 **`MaxLossDiff = 0.0000000`**。

---

## 二、面试自我介绍话术（无缝衔接全套履历）

### 1. 30 秒极速版（开场破冰）

> 面试官您好，我主攻大模型推理、分布式训练系统与底层算子优化。此前系统学习并手写过 CS336 分布式与 LLM 核心组件，在国产加速卡上做过 **昇腾 950 的 `csyrk` 算子优化**，以及在 **BW1000 / SGLang** 上完成了 **Qwen3.5-9B 单并发推理优化** 和 **Kimi-Linear-48B-A3B（线性注意力+MoE 混合架构）的推理适配**。近期我在 **8×MTT S4000（4+4 双 PCIe 5.0 Switch）** 整机上独立完成了开源项目 **`topo-moe-ep`**，并把方案以 1,582 行标准补丁实装进了真实 **`vLLM 0.29.1.musa`** 8 卡在线服务——针对 48 层 `Qwen3-30B-A3B` 解决了双 Switch `AlltoAll` 瓶颈（高并发 `C=128` 吞吐全场第一、`+5.7%` vs Default / `+9.4%` vs 原版 AgRs，跨 Switch 路由降 `37.2%`，在线重排停顿降 `33.7%`），在 36 层 `Qwen3-8B` 上完成了 MCCL `2.41×` 调参提速、`MCCL_PROTO=Simple` 锁定证伪与 91.56 GiB 零 Torn Read 异步 Checkpoint 改造，沉淀了 12 项底层软硬件缺陷排障与 9 份 Perfetto Trace。

### 2. 2 分钟结构化展开版（引导面试官追问你的强项）

> 面试官您好，我把自己过去这段时间在 AI Infra 方向的积累归纳为“从单算子、单卡推理延伸到多卡高并发 Serving 与训练闭环”的三段主线：
>
> 第一块是**底层算子与单机推理引擎适配**。在完成 CS336 从零手写 LLM 核心链路后，我在昇腾 950 上实现并优化了 `csyrk` 算子，深入理解了数据排布、片上缓存复用和流水掩盖；随后在 BW1000 + SGLang 上先后完成了 `Qwen3.5-9B` 单并发推理优化，以及 `Kimi-Linear-48B-A3B-Instruct` 这种线性注意力与 MoE 混合架构的推理适配。
>
> 第二块是**真实 `vLLM` 8 卡高并发 MoE 专家并行与拓扑感知路由改造**。在 8×MTT S4000 双 PCIe 5.0 Switch 整机上，我实测跨 Switch `AlltoAll` 带宽相比域内有 `2.46×` 物理断崖（`39.78 → 16.21 GB/s`），而 vLLM 标准 `DefaultEplbPolicy` 在单机无分组 MoE 下不感知 Switch 边界且采用全局均匀哈希，导致 48 层受控消融跨 Switch 流量不降反升、几乎零收益（`1.008×`）。为此我设计了 `TopologyAwareEplbPolicy`（跨域热点覆盖 + CRAFT + 匈牙利槽位复用）和三层注水闭式解 `SourceAwareReplicaMapper`，并以 **1,582 行补丁直接实装进 `vLLM 0.29.1.musa`**——巧妙利用按 Rank 定制的 64 槽加权 LUT，做到 **0 行改动 `base_router.py` Triton Kernel**，同时手写去重 P2P 的 `mccl_all2all` 后端取代广播型 `AgRs`。最终在 8 卡真实 `vllm serve` 四领域压测中，跨 Switch 路由从 `49.7%` 砍到 `28.8%`，在线同步重排停顿缩短 `33.7%`（`8.41 → 5.57 s`），`C=128` 输出吞吐 `61.33 tok/s` 全场第一（较 Default `+5.7%`、较原版 AgRs `+9.4%`、TTFT `-18.5%`）；受控消融 `b8s512` 更是达到 `1.260×` 加速、`497.9 ms` 跨领域迁移 `3.6 step` 回本。
>
> 第三块是**多卡训练态系统剖析与 12 项异构底层排障**。在 12 层 MoE 训练与 36 层 `Qwen3-8B`（FSDP2 vs `2×4 HSDP` + `91.56 GiB` Async DCP）上，我先通过 `MCCL BUFF8M+CH28` 把 8B 训练端到端提速了 `2.41×`，又用微基准、252 组协议扫描和 9 份 Perfetto Trace 严格证伪了两项纸面直觉（`mp_22` 双流重叠上限仅 `6.1%–12.9%` 导致 TBO 负收益，`MCCL 2.11.4` 虽解析 `MCCL_PROTO=Simple` 却二进制锁定 `RING_LL` 导致 HSDP 反慢 `+34%–35%`），并一路修通了 `vllm-musa` 小 Batch GEMV 破坏 EP 输出、Async EPLB 死锁、`muBLAS` INT32 溢出 SIGSEGV、`grouped_mm` 脏梯度和 PyTorch DCP 双必崩等 12 个底层坑，用 `512 MiB` 环形锁页池把 91.56 GiB 落盘前台停顿压到 `48.3 ms` 且 10 步续训 `MaxLossDiff = 0`。如果面试官对 vLLM 零 Kernel 改动路由改造、高并发 Serving 通信交叉点、MCCL 协议取证或 Async DCP 感兴趣，我可以展开详聊。

---

## 三、13 道一线大厂 AI Infra 面试官灵魂深挖题与满分作答要点

### 第 1 题：你们 `Qwen3-8B` 8 卡 FSDP2 训练的 MFU 是怎么算的？为什么只有 9.43% / 12.37%，瓶颈到底在哪里？
- **考察点**：是否真懂 MFU 口径（会不会拿纸面算力乱吹）、能否用 Trace 数据定量拆解低 MFU 根因。
- **离线证据**：`results/s4000_8gpu/qwen8b_fsdp_dcp_final.json`、`results/s4000_8gpu/compute_roofline.csv`、`results/s4000_8gpu/qwen8b_trace_breakdown.csv`、`03_perfetto_traces/qwen8b_fsdp2.json.gz`。
- **满分作答要点**：
  1. **精确口径**：采用标准 $6 \cdot N_{\text{gemm}} \cdot T_{\text{step}}$（剔除 Embedding 查表，仅统计 GEMM 参数 `7.568B`，总参数 `8.191B`），加上注意力前反向 $12 \cdot L \cdot S^2 \cdot d$ 项；`bsz=2, seq=512, 8卡` 单步 `8,192 tokens`，实测单步 `5,027.85 ms`（`1,629.3 tok/s`），折合每卡实测算力 **`9.433 TFLOPS`**。
  2. **双分母诚实汇报**：相对 S4000 标称 `100 TFLOPS` 是 **`9.43%`**，相对实测单卡 BF16 GEMM 屋顶线 `76.26 TFLOPS` 是 **`12.37%`**。
  3. **定量拆解低 MFU 根因（直接拿 Perfetto 说话）**：① 通信占绝对大头——`qwen8b_fsdp2.json.gz` 显示 MCCL `ReduceScatter + AllGather` 占壁钟 **`65.9%`**（单步 `3.37 s`），且因 `torch_musa` 禁用 `< mp_31` FSDP2 overlap，通信隐藏率为 **`0.0%`**；② `HostSync / 空泡` 占 **`23.6%`**；③ `bsz=2, seq=512` 仅 `1,024 tok/卡` 微批较小且开启 Activation Checkpointing，计算仅占 **`10.5%`**。若要提升 MFU，在现有硬件上应增大梯度累积步数（`micro-batch` 累积后再同步梯度，摊薄 `ReduceScatter`）并增大单卡 batch。

---

### 第 2 题：为什么 `vLLM DefaultEplbPolicy` 在 `Qwen3-30B-A3B` 上几乎没提速（`0.985×–1.008×`），明明它把单卡负载 Max/Mean 从 `1.471×` 降到了 `1.062×`？
- **考察点**：是否读过 vLLM EPLB 源码、能否区分“计算负载均衡”与“跨拓扑通信瓶颈”。
- **离线证据**：`results/s4000_8gpu/moe48l_ablation_b8s512.csv`、`results/s4000_8gpu/moe48l_trace_breakdown.csv`、`patches/vllm_topo_eplb_design.md`。
- **满分作答要点**：
  1. **源码级双原因**：在单机 8 卡且 `num_groups=1` 时，`DefaultEplbPolicy` 退化为扁平 LPT 装箱，不感知 4+4 PCIe Switch 边界；更重要的是 `base_router.py` 对所有副本采用全局均匀 Knuth 哈希，结果 50% 的流量仍然跨 Switch（实测 `50.04% → 50.10%`，不降反升 `0.12%`）。
  2. **Perfetto Trace 佐证（`b4s512`）**：虽然 `DefaultEplb` 确实把最慢卡等待导致的暴露通信从 `300.2 ms` 降到了 `209.1 ms`，但每卡物理专家槽位从 `16` 增至 `20` 后，其自身计算时间从 `246.0 ms` 升至 `342.9 ms`（受限于未消除跨 Switch 拥塞与更多槽位分桶开销），一增一减导致 GPU 总忙时间反而从 `546.2 ms` 微升至 `552.1 ms`，端到端几乎零收益。
  3. **对比凸显本质**：只有同步做“跨 Switch 热点覆盖 + 源端亲和路由”，才能把暴露 `AlltoAll` 进一步压到 `157.7 ms`（`-47.5%`），跨 Switch 往返流量从 `50.37 GB` 砍到 `22.84 GB`（`-54.66%`），从而兑现 **`1.260×`** 端到端收益。

---

### 第 3 题：为什么不直接“100% 本域优先（`naive_local`）”？三层注水 `locality_cap` 的数学核心是什么？而且我看你们 `b8s512` 表里 `naive_local`（`1.273×`）还比 `locality_cap`（`1.260×`）快一点，怎么解释？
- **考察点**：极其高频的算法边界追问，考察是否真正做过反例验证，以及面对实测细微反差是否实事求是。
- **离线证据**：`tests/test_source_aware_router.py`（`test_locality_cap_prevents_over_affinity_straggler_exact_counterexample`）、`src/topo_moe_ep/source_aware_router.py`、`results/s4000_8gpu/moe48l_ablation_b8s512.csv`。
- **满分作答要点**：
  1. **构造反例（过亲和拖尾）**：假设热点专家 $e$ 在 Switch 0 有 `2` 个副本、Switch 1 只有 `1` 个副本（总计 $K=3$ 副本），而两侧 Switch 发往 $e$ 的流量各占 `50%`。若采用 `naive_local`，Switch 1 的 `50%` 流量全压在单个本地副本上，而 Switch 0 的 `50%` 流量由 2 个副本分摊（各 `25%`），导致 Switch 1 副本负载是理论均值 `33.3%` 的 **`1.50×`**，形成严重计算木桶短板。
  2. **三层注水 `locality_cap` 闭式解**：每个副本的公平目标负载为 $1/K$。对来源 rank $r$（流量份额 $p_r$）而言，设本卡持有 $k_{\text{self}}$ 份、同 Switch 域持有 $k_{\text{dom}}$ 份（需求份额 $D_d$）：
     - 第一层（本卡）：仅吸收 $\min(p_r, k_{\text{self}}/K)$；
     - 第二层（同域剩余）：按本域容量上限 $\min(1, \frac{k_{\text{dom}}/K}{D_d})$ 将剩余本地份额注入同 Switch 其他副本；
     - 第三层（跨域溢出）：超出本域容量的部分精确溢出至对侧 Switch 未饱和副本。
     可严格证明这是在**零副本过载（所有副本负载精确 $1/K$）约束下，总变差（TV）意义上最小的跨 Switch 流量解**。
  3. **实事求是解释 `b8s512` 的 `1.273×` vs `1.260×`**：在 `b8s512` 实测中，S4000 跨 Switch 通信太慢（`16.21 GB/s`），而 `grouped_mm` 计算很快（`~6.3 ms/层`），导致少量“奇偶非对称（2+1 副本）”专家多留在本地的 `3.5%` 通信省时略大于它带来的轻微计算不均（`step_rank_max_over_mean 1.023× vs 1.010×`）。但在更强倾斜（如极度热点或领域非对称请求、或计算更重的模型/大词表）下，`naive_local` 的计算拖尾会迅速恶化，因此线上系统必须保留 `locality_cap`（或带可控松弛系数 $\alpha \ge 1$ 的软上限，在通信主导硬件上允许微调）。

---

### 第 4 题：匈牙利槽位复用算法具体怎么做的？为什么能把零拷贝槽位提升 `20.75×` 并在 `3.6 step` 回本？
- **考察点**：线上动态重排（Online Rebalancing）的工程闭环能力，以及对算法复杂度与通信代价的量化把控。
- **离线证据**：`src/topo_moe_ep/vllm_eplb_topo.py`、`benchmarks/03_bench_moe_ablation.py`、`results/s4000_8gpu/moe48l_online_migration.csv`。
- **满分作答要点**：
  1. **问题本质**：同一 Switch 域内的 4 张 GPU 在硬件拓扑上完全对称——只要确定了每张虚拟 GPU 分配哪 20 个专家（槽包），把 4 个槽包如何映射到物理 `GPU 0..3` 不影响任何负载均衡与跨 Switch 流量，但极大影响权重迁移量。
  2. **两级复用机制**：
     - **第一级（域内 GPU 级匈牙利匹配）**：对每个 Switch 域构建 $4 \times 4$ 收益矩阵 $W_{u,v} = |\text{OldPack}(u) \cap \text{NewPack}(v)|$（保留相同逻辑专家数），用 `scipy.optimize.linear_sum_assignment`（$O(G^3)$，微秒级）求最优双射，最大化同卡留存；
     - **第二级（卡内槽位原位对齐）**：对留在同一张 GPU 上的逻辑专家，强制写入其在旧 `physical_to_logical_map` 中原本所在的 slot 索引，直接实现 **0 字节拷贝（连本地 D2D 都省了）**；其余缺失专家通过 `dist.batch_isend_irecv` 优先从同 Switch 域内已有副本拉取，跳过 0 分片避开 MCCL Bug。
  3. **量化收益**：Domain A→B 48 层共 `7,680` 个物理槽位中，朴素重排仅巧合命中 `88` 个原位槽位（`1.15%`），迁移 `66.73 GB` 耗时 `579.7 ms`；匈牙利复用将原位零拷贝槽位拉升至 **`1,826` 个（`23.78%`，`20.75×`）**，MCCL 传输量降 `22.9%` 至 `51.45 GB`，耗时降至 **`497.9 ms`**（`WDiff = 0.0`）。因重排后 Domain B 单步从 `986.4 ms` 加速至 `848.2 ms`（每步省 `138.2 ms`），$497.9 / 138.2 \approx \mathbf{3.6\text{ step}}$ 即完全收回迁移成本。

---

### 第 5 题：TBO（双微批异步通信计算重叠）在 DeepSeek-V3 / H100 上是经典杀器，为什么在你的实验里反而变慢了（`0.64×–0.85×`）？你怎么确认不是自己代码写得有问题？
- **考察点**：批判性验证能力与归因严密性——不会把硬件限制误归为代码 bug，也不会盲吹方法。
- **离线证据**：`results/s4000_8gpu/mp22_dual_stream_overlap.csv`、`results/s4000_8gpu/moe12l_train_gmm_seq512.json`、`03_perfetto_traces/moe12l_train_sync.json.gz` & `moe12l_train_tbo.json.gz`。
- **满分作答要点**：
  1. **先排软件问题**：通过 3 层校验排除代码 bug——① 数值对齐：12 层训练 `seq=512` 下 Sync 与 TBO 梯度余弦 `0.9999859`，48 层推理与同切分同步基线 `MaxAbsDiff = 0.0`；② 事件依赖：严格使用独立 `comm_stream` + `Event.record/wait`，无主线程提前 `.synchronize()`；③ Perfetto 检查：`moe12l_train_tbo.json.gz` 清晰显示 `MCCL` 与 `Compute` 时间轴重叠率为 **`0.0%`**，同时 kernel 总数从 `16,504` 翻倍到 `32,370`，MCCL 调用从 `144` 翻倍到 `288`。
  2. **零开销微基准一锤定音**：写了一个剥离全部 Python/MoE 逻辑的极简脚本（`test_mp22_overlap.py`），仅在双 Stream 上并发提交 `4×4096³ BF16 GEMM` 与 `64 MB MCCL AlltoAll`，并扫描 `MCCL_NCHANNELS = 2 / 4 / 8 / 28`（降低通信占用 MP 比例以防算力抢占），结果全档位硬件重叠效率仅 **`6.1%–12.9%`**！
  3. **源码交叉印证**：我们在 `torch_musa/distributed/_composable/fsdp/patch.py:217` 看到官方显式硬编码 `The overlapping of FSDP2 was disabled on musa arch older than mp_31`，彻底印证这是 `mp_22` 架构硬件队列调度与并发隔离限制。这也导出了项目最核心的工程判断：**在低重叠硬件上，不要靠“藏通信”而要靠“砍通信”**。

---

### 第 6 题：很多分布式训练指南都推荐在双 4 卡拓扑上用 `2×4 HSDP` 替代 `8卡 FSDP2`，为什么你们实测 HSDP 反而慢了 `34.0%`？
- **考察点**：能否透过教科书直觉看到集合通信底层协议（`RING_LL` vs `SIMPLE/TREE`）与物理拓扑的真实交互。
- **离线证据**：`results/s4000_8gpu/mccl_roofline.csv`、`results/s4000_8gpu/qwen8b_trace_breakdown.csv`、`03_perfetto_traces/qwen8b_fsdp2.json.gz` & `qwen8b_hsdp2x4.json.gz`。
- **满分作答要点**：
  1. **教科书前提是什么**：HSDP 生效依赖两条前提——① 域内 `AllGather / ReduceScatter` 带宽远高于跨域（例如 NVLink 450 GB/s vs IB 50 GB/s，9× 差距）；② 跨副本的梯度 `AllReduce` 能和后向计算高度重叠隐藏。
  2. **本机两条前提全部崩塌**：
     - 看 `mccl_roofline.csv`：在 `MCCL 2.11.4` 下，4 卡同 Switch `AllGather / ReduceScatter` 与 4 卡跨 Switch 带宽完全相同（`8.56 vs 8.56 GB/s`、`9.06 vs 9.06 GB/s`），因为 Perfetto 核实 MCCL 对 Ring 集合通信强制走了低延迟小包协议 **`RING_LL`**，没吃满同 Switch P2P 带宽（唯有 `AlltoAll` 走 `RING_SIMPLE` P2P，拉开了 `2.46×` 差距）。
     - 看 `qwen8b_trace_breakdown.csv`：HSDP 的域内 `AG + RS`（`6.33 s`）几乎没比 FSDP2（`6.73 s`）快多少，却凭空多出 **`3.54 s`** 跨 Switch `AllReduce_RING_LL`，而且 `< mp_31` 禁用 overlap 导致它 100% 暴露在关键路径上，最终总耗时从 `10.23 s` 胀到 `13.70 s`（**`+34.0%`**）。
  3. **结论迁移**：在 NVLink+IB 多机 H100 集群上，两条前提均成立，HSDP 收益显著；但在单一协议限速且无重叠的机内 PCIe 集群上，应果断选用 `1D FSDP2`。

---

### 第 7 题：讲讲你们 `MusaPinnedAsyncStager` 的 512 MiB 环形锁页池设计。为什么不直接用 PyTorch 原生 `DefaultStager`？如何保证零 Torn Read？为什么前台触发是 `48.3 ms` 而有效停顿是 `3.63 s`？
- **考察点**：大规模训练容错与 Checkpoint 系统深度（PCIe DMA、Linux 页锁定限制、GPU Stream/Event 同步语义、并发一致性）。
- **离线证据**：`src/topo_moe_ep/fsdp_dcp_audit.py`（L240–480）、`results/s4000_8gpu/qwen8b_fsdp_dcp_final.json`。
- **满分作答要点**：
  1. **原生为什么不能用**：实测 3 重坑——① `FileSystemWriter(thread_count=1)` 因 `torch.cuda is torch_musa` 判错设备类型抛 `CheckpointException`；② `DefaultStager(pin=True)` 调 `torch.cuda.cudart()` 直接 `AttributeError` 崩溃；③ 降级 `pin=False` 导致暂存长达 `24.39 s`（Pageable 仅 `6.94 GB/s`），而全量预分配锁页（8 卡 `91.56–183.2 GiB`）耗尽容器锁页/IOMMU 限额直接锁死 `sshd`。
  2. **512 MiB 固定环形锁页池架构**：每卡只常驻 `2 × 256 MiB = 512 MiB` 锁页双缓冲（8 卡固定 `4.0 GiB`，与模型大小无关，$O(1)$ 内存开销，预分配仅 `201.4 ms`）。独立 `copy_stream` 以 PCIe 5.0 锁页 DMA（`~52.6 GB/s`）把 GPU 权重/优化器分片（`11.44 GiB/卡`，共 `46` 个 256 MiB 槽）流水拷贝进双缓冲，主机 4 线程池同时并行 `memcpy` 到可复用的普通主机内存缓存，再由后台 DCP 线程持久化到磁盘。
  3. **如何杜绝 Torn Read（撕裂读）**：`stage()` 在计算流记录 `ev_compute_done`，`copy_stream` 等待它后再搬运；搬完记录 `ev_copy_done`。紧接着在下一步（Step 11）调用 `optimizer.step()` 原地修改参数之前，执行 `guard_before_optimizer_step()` 让计算流等待 `ev_copy_done`。
  4. **精确区分“触发停顿 `48.3 ms`”与“有效停顿 `3.63 s`”**：`dcp.async_save` 返回只花了 `48.3 ms`（下发指令后立刻让 CPU/GPU 进入 Step 11 的前向和反向计算！），因此在 Step 11 到达 `optimizer.step()` 之前，前反向计算已经自然掩盖了约 `1.5 s` 的 D2H 流水（总 DMA `5.10 s`），只剩下 `3.63 s` 的剩余拷贝需要在 `optimizer.step()` 前等完（导致 Step 11 耗时 `8.60 s` 而非 `5.03 s`，差值即有效停顿 `3.63 s`，仍比 Sync DCP `10.96 s` 快 **`3.02×`**）。之后 53.9 s 磁盘刷写全在主机内存后台进行，Step 12–20 稳定 `5.03 s` 零抖动，10 步续训 `MaxLossDiff = 0.0000000`。

---

### 第 8 题：看你们 `b4s512` 的 Perfetto Trace，`Host Launch / 同步空泡` 占了 `540–552 ms`（约一半壁钟时间），为什么会这么高？为什么 `b8s512` 加速比反而更高？
- **考察点**：是否真正看懂了自己采出来的 Perfetto Trace，而不是只看总耗时数字。
- **离线证据**：`results/s4000_8gpu/moe48l_trace_breakdown.csv`、`results/s4000_8gpu/moe48l_ablation_b4s256.csv` / `b4s512.csv` / `b8s512.csv`。
- **满分作答要点**：
  1. **空泡来源**：48 层 MoE 在 Python 急切执行（Eager Mode）下，每层都要动态执行 Router 排序、split-count 元数据 `AlltoAll`、`tokens_per_expert` 传回 CPU（或 `torch.unique`/分组索引构造）以及数十个小算子 Launch，平均每层约 `11.3 ms` 的 Host 调度与同步空泡（48 层累计 `~545 ms`），且该固定开销与单步 token 数基本无关。
  2. **Amdahl 定律解释 Batch 放大的增益曲线**：随着 Batch 从 `b4s256`（8K tok）→ `b4s512`（16K tok）→ `b8s512`（32K tok）增大，固定 Host 空泡占比被摊薄，`AlltoAll` 跨 Switch 通信占比迅速上升，因此 `Topo-EPLB + 源端亲和路由` 的端到端加速比单调攀升：**`1.115× → 1.152× → 1.260×`**（若只看 GPU 忙碌时间，在 `b4s512` 上就已从 `546.2 ms` 降至 `415.0 ms`，净提速 **`1.316×`**）。
  3. **下一步工程消除手段**：在真实 vLLM Serving 引擎中，结合静态无分支 LUT（已天然支持 Graph Capture）、固定缓冲容量与 CUDA/MUSA Graph + C++ Fused Dispatch/Combine（DeepEP 风格）即可把这部分 Host 空泡压低一个数量级，进一步放大端到端加速比。

---

### 第 9 题：你在这个项目里一口气挖出了 12 个底层 Bug（`vllm-musa` 小 Batch GEMV 乱码、Async EPLB 死锁、`muBLAS` 溢出、`grouped_mm` 脏梯度等），你在国产卡/异构栈上是怎么快速定位这些诡异问题的？
- **考察点**：高级 AI Infra 工程师最核心的稀缺能力——系统性排障方法论（而不是靠猜）。
- **离线证据**：`docs/bugs_and_upstream_prs.md`、`05_raw_logs/` 下的二分诊断脚本与日志。
- **满分作答要点**：总结出四步可复用排障闭环并各举一例：
  1. **最小维度二分法（Bisection）**：遇到 `Qwen3-8B` FSDP2 反向 SIGSEGV 时，不是在 36 层 FSDP 代码里盲调，而是依次切掉 Activation Checkpointing、Mixed Precision、FSDP2，最后单卡隔离到 `lm_head` 并二分词表大小（`65536` 正常、`151936` 崩溃），算出 $151936 \times 4096 \times 4 > 2^{31}$ 一击命中 INT32 溢出。
  2. **同源异构对照法**：`seq=128` 梯度余弦跌到 `0.0267` 而 `seq=512` 是 `0.9999859`，立刻对比两者的唯一变量差异——空专家（0-token group）是否存在，10 行单卡脚本即抓出 `grouped_mm` 反向未清零 `dW`。
  3. **底层探针证伪法**：在写 `MusaPinnedAsyncStager` 前，先用探针 A/B/C 逐一运行 PyTorch 原生 API 记录精确报错栈与实测 D2H 带宽（`52.61 vs 6.94 GB/s`），再做架构设计。
  4. **全程可验证不变量（Invariant Gate）**：任何优化（EPLB、迁移、Async DCP）都绑定自动化精度门禁（`CosSim=1.0`, `WDiff=0.0`, `10-step MaxLossDiff=0.0`），绝不以牺牲正确性换性能。

---

### 第 10 题：你在 8×MTT S4000 上得出的这些结论，如果迁移到 NVIDIA 8×H100（多机 NVLink + IB）或者你们自己的 4×RTX 6000D（Blackwell PCIe 5.0 无 NVLink），哪些结论直接成立、哪些会反转？
- **考察点**：技术迁移视野与第一性原理思考，避免沦为“特定芯片调参侠”。
- **满分作答要点**：
  1. **直接成立且价值更大的结论**：
     - **Topo-EPLB + 三层注水 `locality_cap` + 匈牙利槽位复用**：只要存在“层级带宽差”（多机 H100 的 **NVLink 900 GB/s vs IB 400 Gbps** 差距高达 `18×`，比 S4000 的 `2.46×` 还要悬殊！；多 Switch PCIe 5.0 机器如双路 EPYC + 8×RTX 6000D 跨 NUMA/QPI 同样存在 2–3× 断崖），削减跨域流量、零 Kernel 改动单 Rank LUT 与 3.6 步回本的在线迁移收益将成倍放大。
     - **固定小容量环形锁页池 Async DCP**：在大规模集群（如千亿参数模型、高密度容器环境）下，$O(1)$ 锁页内存避免宿主机 `mlock`/IOMMU 抖动以及 Event 守卫防 Torn Read 同样是生产最佳实践。
  2. **会反转的结论（硬件代际差异）**：
     - **TBO（双微批重叠）**：在 H100（Hopper）与 RTX 6000D（Blackwell `sm_120`）上，拥有独立异步 Copy Engine / TMA 与细粒度 SM/Warp 调度隔离（如 DeepEP / NVSHMEM），双流重叠率可达 `60%–85%+`，因此 **TBO 会从负收益反转为强正收益**，并与 Topo-EPLB 产生“先砍跨机字节量、再把剩余域内通信藏进计算”的叠加红利。
     - **HSDP vs FSDP2**：在多机 H100 上 NCCL 域内走 NVLink `SIMPLE/NVLS` 而机间走 IB，HSDP（机内分片 + 机间异步 `AllReduce`）可大幅提速，不再受 `RING_LL` 单协议限制。

---

### 第 11 题：在真实 `vLLM 0.29.1` 8 卡在线 Serving 评测中，为什么低并发（`C=16`）下原生广播型 `AgRs` 比动态 `McclAll2All` 快 ~9%–19%，而高并发（`C=64/128`）下 `McclAll2All + Topo-EPLB` 全面反超？
- **考察点**：深度理解推理系统“延迟主导（Latency-bound）”与“带宽/通信量主导（Bandwidth-bound）”的并发交叉点（Crossover Point），以及真实生产 Serving 的通信后端选型能力。
- **离线证据**：`results/s4000_8gpu/phase2/vllm_serving_bench.csv`、`patches/vllm_029_topo_eplb.patch`（`mccl_all2all.py`）。
- **满分作答要点**：
  1. **通信复杂度差异（固定开销 vs 渐近带宽）**：
     - 原生 `allgather_reducescatter`（`AgRs`）采用**静态广播**：每层把本卡所有 token 广播给全部 8 张卡（通信字节量 $\propto 7 \cdot M \cdot H$），并在本地执行完整稀疏过滤后再 `ReduceScatter`。它的优点是**零动态元数据同步**（不需要先统计每个目标卡发多少 token，也不用把 `split_sizes` 做 `AllGather` + `D2H` 同步给 CPU 下发 P2P）。
     - 动态 `McclAll2All` 采用**去重 P2P 派发**：只给真正命中该卡专家的目标 Rank 发送唯一副本，配合 `Topo-EPLB` 平均只需发往 **`4.11`** 张远端卡且 **71.2%** 留在同 Switch 域内；但每层 Dispatch 前必须先执行一次小尺寸 `send_splits` `AllGather` + Host 侧调度循环下发非零 `send/recv`，存在固定的单步 Launch / 同步底噪。
  2. **低并发（`C=16`）为何 `AgRs` 占优**：在 `C=16` 下每张 DP 卡每个解码步仅处理 `2` 个 token（通信张量仅数 KB），此时总通信耗时完全被固定延迟主导（`α`-bound），`AgRs` 少一次 `split` 同步与分桶打包，故输出吞吐（`34.33 vs 28.75–31.35 tok/s`，场景 B `25.28 vs 20.16–20.52 tok/s`）领先 ~9%–19%（但注意 `Topo-EPLB` 即使在 `C=16` 仍凭更均衡的负载把 `ITL P99` 压至 `672.6 ms`，比 `Default` 降 **`50.3%`**）。
  3. **高并发（`C=64/128`）为何 `McclAll2All + Topo-EPLB` 全面反超**：当并发升至 `C=64/128`（含 Prefill chunk 与长队列）时，单步 token 数放大近一个量级，通信从延迟主导切换为**字节量/跨 Switch 带宽主导（`β`-bound）**。`AgRs` 无差别把每个 token 广播跨过低速 PCIe Switch（且无法享受 EPLB 的局部性红利），带宽瞬间打满；而 `McclAll2All + Topo-EPLB` 凭去重 P2P + 跨 Switch 路由 `-42.1%` 彻底拉开优势，在 `C=128` 做到输出吞吐 **`61.33 tok/s` 全场第一**（`+9.4%` vs `AgRs`、`+19.0%` vs `MCCL No-EPLB`、`+5.7%` vs `DefaultEplb`）、`TTFT` **`-18.5%`**、`TPOT` **`-7.4%`**。这也导出最优生产策略：**按单步 token 数阈值做混合路由——极小步走 `AgRs`，中高批自动切 `McclAll2All + Topo-EPLB`**。

---

### 第 12 题：你们如何做到“零改动 `vLLM` `base_router.py` Triton Kernel”却实现了按 Rank 定制的源端亲和防过亲和路由，并天然兼容 CUDA/MUSA Graph 捕获？
- **考察点**：大型开源框架的架构抽象能力、对 Triton Kernel 与 CUDA Graph 内存地址不变量的深刻理解。
- **离线证据**：`patches/vllm_029_topo_eplb.patch`（`eplb_state.py`、`topology_aware.py`）、`benchmarks/phase2/test_vllm_patch_integration.py`（`test_source_aware_lut_load_balance_and_unmodified_triton_router`）。
- **满分作答要点**：
  1. **看穿原版 Triton Kernel 的数据接口**：阅读 `vllm/model_executor/layers/fused_moe/router/base_router.py:19-62` 发现，原版 Triton 路由核函数对每个 `(token_idx, logical_expert e)` 做的事极其纯粹：查 `cnt = logical_replica_count[e]`，用 Knuth 哈希算出 `slot = hash(token_idx) % cnt`，再返回 `physical_id = logical_to_physical_map[e, slot]`。
  2. **利用“多重集（Multiset）展开”实现无侵入加权采样**：原版 `eplb_state.py` 在所有 Rank 上存入完全相同的去重列表（如 `[p0, p1, p2]`，`cnt=3`，等概率 $1/3$）。我们在 `compute_source_aware_logical_maps()` 中，为每个 `ep_rank` 独立计算闭式三层注水 `locality_cap` 的目标概率分布 $q_{r,e}(p)$，再通过最大余数法把该概率向量精确量化为 **`W=64`（`source_aware_lut_width=64`）个槽位的物理 ID 多重集**（例如本卡/同域副本占 48 槽、跨域副本占 16 槽），直接写入原版已预分配好的 `[num_layers, num_logical_experts, 1024]` 固定 GPU 缓冲，并把 `logical_replica_count[e]` 设为 `64`！
  3. **零风险兼容三大生产不变量**：
     - **零 Kernel 改动 & 零额外分支**：原版 `eplb_map_to_physical_and_record` Triton Kernel 一行不改，直接用原有 Knuth 哈希对 `64` 取模即等价于按 $q_{r,e}(p)$ 加权抽样，且我们已在 `test_vllm_patch_integration.py` 中在真实 MUSA GPU 上调用原版未改动的 Triton Kernel 验证所有映射满足 `p2l[phys_id] == logical_id` 且 8 卡聚合各副本负载不均度 `< 1.15`；
     - **不破坏 `physical_to_logical_map` 反向映射**：`EplbState` 权重搬运与负载统计逻辑零改动；
     - **100% 兼容 CUDA/MUSA Graph**：每次在线重排只是原地 `copy_()` 刷新预分配的 `[L, E, 1024]` 静态张量内容，设备指针与张量 shape 恒定不变，Graph 捕获与回放零失效。

---

### 第 13 题：为什么 `MCCL_DEBUG=INFO` 明确显示解析了 `MCCL_PROTO=Simple` 并把 `Ring/LL` 成本表清零，但性能丝毫未变？你是如何用证据链一锤定案的？
- **考察点**：底层通信库排障深度（不被日志表象欺骗，坚持“端到端实测 + Perfetto 硬件核函数”双盲核验）。
- **离线证据**：`results/s4000_8gpu/phase2/mccl_proto_sweep.csv`、`results/s4000_8gpu/phase2/qwen8b_mccl_proto_comparison.csv`、`phase2_results/logs/mccl_debug_Simple.log`、`phase2_results/traces/qwen8b_fsdp2_simple.json.gz` & `qwen8b_hsdp2x4_simple.json.gz`。
- **满分作答要点**：
  1. **为什么不能轻信环境变量与 `INFO` 日志**：设置 `MCCL_PROTO=Simple` 后，`mccl_debug_Simple.log` 确实打印了两行“看似生效”的日志：① `MCCL INFO MCCL_PROTO set by environment to Simple`；② 在初始化成本表 `Latency/AlgBw` 中，`Ring/LL` 从默认的 `6.6/24.0` 变成了 `6.6/0.0`（被掩码屏蔽），只剩 `Ring/Simple = 25.5/72.0`。很多工程师看到这里就会误以为 `Simple` 已经生效，或者归咎于“硬件带宽本来就这么低”。
  2. **三层交叉证据链彻底定案**：
     - **微基准交叉证伪**：在 `BUFF8M+CH28` 下系统扫描 `default / Simple / Simple+Ring / Simple+Tree / LL / LL128` 覆盖 4 卡同 Switch、4 卡跨 Switch 和 8 卡 256 MB 共 252 组测试，8 卡 `AllReduce` 全员死锁在 **`17.596–17.615 GB/s`**（波动 `< ±0.06%`），`ReduceScatter` 死锁在 **`16.088–16.100 GB/s`**——如果 `Simple` 或 `Tree` 真正切换了底层通信核函数，不可能跨 6 种协议/算法组合出现 `< 0.1%` 的绝对一致。
     - **端到端训练对照**：在 36 层全量 `Qwen3-8B` 上先证实调参本身极有效（原生未调参 `12.11 s` → `BUFF8M+CH28` `5.021 s`，**`2.41×` 提速**），再对比 `default` vs `PROTO=Simple`：FSDP2 `5.021 s vs 5.025 s`（`+0.07%`），`2×4 HSDP` `6.787 s vs 6.782 s`（`-0.07%`），彻底零变化。
     - **Perfetto GPU 核函数最终实锤**：直接解析新采的 `qwen8b_fsdp2_simple.json.gz` 与 `qwen8b_hsdp2x4_simple.json.gz`，GPU 时间轴上实际执行的 Top MCCL 核函数签名白纸黑字写着 **`mcclKernel_ReduceScatter_RING_LL_PreMulSum_float(mcclWorkElem)`** 与 **`mcclKernel_AllReduce_RING_LL_PreMulSum_float(mcclWorkElem)`**（暴露 MCCL 占比仍高达 `65.47% / 71.97%`）。
  3. **工程结论与面试加分点**：这证明 `MCCL 2.11.4` 仅在前端成本表解析层保留了 NCCL 的 `MCCL_PROTO` 环境变量接口，而运行时设备核函数派发已在二进制内部强制锁定 `RING_LL`。面对这类底层黑盒行为，**永远以实际落到 GPU 上的 Perfetto Kernel Name 为最终准绳**。

---

## 四、元旦后 7 天内化吸收计划与 `jh120`（4×RTX 6000D）接力路线

### 7 天离线吸收打卡表（脱离 8 卡机即可独立完成）

| 天数 | 吸收主题 | 核心动作与验收标准 |
| :---: | :--- | :--- |
| **Day 1** | 硬件屋顶线 + MCCL 协议剖析 | 精读 `README.md` 第 1–2、9 节与 `fig1`/`fig8`，能白板推导 BusBW 公式（$\frac{2(N-1)}{N}$ vs $\frac{N-1}{N}$）、讲清 `2.46×` 断崖与 `MCCL_PROTO=Simple` 锁定取证链 |
| **Day 2** | `TopologyAwareEplbPolicy` 与 `vLLM` 补丁精读 | 通读 `src/topo_moe_ep/vllm_eplb_topo.py` 与 `patches/vllm_029_topo_eplb.patch`（`topology_aware.py` + `mccl_all2all.py`），讲清跨 Switch 覆盖、匈牙利复用与去重 P2P 派发 |
| **Day 3** | `SourceAwareReplicaMapper` 与零 Kernel 改动 LUT | 通读 `source_aware_router.py`、`eplb_state.py` 补丁 hunk 与 `test_vllm_patch_integration.py`，3 分钟白板推导 `2+1` 过亲和反例、三层注水 `locality_cap` 与 64 槽多重集 LUT |
| **Day 4** | 全部 9 份 Perfetto Trace 实战复盘 | 在浏览器打开 `ui.perfetto.dev`，亲手载入离线包 `e:\files\ai_infra\s4000_deliverables\` 下全部 **9 份** `.json.gz`（含 `phase2_results/traces/` 2 份 `*_simple.json.gz`），亲眼定位 `mccl_exposed -47.5%`、TBO 零重叠和 `PROTO=Simple` 下仍跑 `RING_LL` |
| **Day 5** | Async DCP 与 12 个底层 Bug 排障复盘 | 精读 `fsdp_dcp_audit.py` 的 `MusaPinnedAsyncStager` 与 `docs/bugs_and_upstream_prs.md` 全部 12 项缺陷，能清晰画出双缓冲环形锁页池时序图并复述 5 个 `vllm-musa` 线上排障故事 |
| **Day 6** | 13 道灵魂题全真录音模拟 | 不看稿，按本文第三节 13 道题逐题录音作答（每题控制在 2 分钟内，说出原理 + 精准数字 + 边界反例，重点练熟 Q11–Q13 真实 Serving 与协议取证），回听纠偏 |
| **Day 7** | 简历定稿 + 开源门面与上游 PR 准备 | 按本文第一节终版完全体更新正式简历，检查 GitHub 仓库 8 张图表展示与 `vllm_029_topo_eplb.patch`，准备投递与 PR-1/PR-2 提交 |

### 自有 `jh120`（4×RTX 6000D Blackwell）接力与上游 PR 行动清单

1. **上游 PR-1（最高含金量 → `vllm-project/vllm`，纯硬件无关）**：
   - 在 `jh120`（4×RTX 6000D CUDA 环境下）拉取最新 `vllm` 主干，直接从 [patches/vllm_029_topo_eplb.patch](../patches/vllm_029_topo_eplb.patch) 拆出 `topology_aware.py` + `eplb_state.py` + `policy/__init__.py` + `config/parallel.py` + `abstract.py:32` Docstring 修正，跑通 GPU 单元测试与 4 卡 CUDA Graph 验证后提正式 PR。
2. **上游 PR-2（`vLLM-MUSA` / `torch_musa` 生态反馈）**：
   - 提交 `mccl_all2all.py` 去重 P2P 后端、`triton_moe.py`（Bug #10 `expert_map` 守卫）、`utils/nccl.py`（Bug #8 `libmccl.so` 自动发现）及 `configs/vllm_moe/E={16..24},N=768,device_name=MTT_S4000.json` 9 份调优配置 PR；
   - 向 `torch_musa` 提交附最小复现脚本的 4 份高质量 Issue（`grouped_mm` 0-token 脏梯度、`muBLAS` INT32 溢出、DCP `cudart`/设备名匹配、`MCCL_PROTO=Simple` 锁定 & Piecewise Graph / Async EPLB 死锁）。
3. **`jh120` 下一阶段求职加分项（补齐 CUDA Blackwell 热点）**：
   - 在 `4×RTX 6000D`（`334 GiB` 总显存，`sm_120`）上验证 **SGLang/vLLM V1 高并发 PD 分离 + Blackwell FP8/NVFP4 量化 + 真实 TBO 重叠正收益对比**，把“国产卡 vs NVIDIA Blackwell 跨平台对照实证”打造成简历独一无二的杀手锏。
