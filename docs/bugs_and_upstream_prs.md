# 8×MTT S4000 真机实测定位的 7 个底层缺陷与上游开源 PR/Issue 清单

本文档系统汇总在单机 8×摩尔线程 MTT S4000（`mp_22` 架构、驱动 `5.2.0-server`、`torch_musa 2.11.0.post1`、`MCCL 2.11.4`、`vllm 0.29.1.dev0.musa`、`PyTorch 2.11`）全栈实验过程中定位并实证的 **7 项真实底层缺陷与开源贡献素材**。每条均附现象、根因分析、最小复现指引与工程修复方案，可直接转化为上游 PR 或 Issue。

---

## 汇总索引

| # | 目标开源仓库 / 组件 | 问题定性 | 实测影响 | 本仓库对应实现 / 证据 |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `vllm-project/vllm` | 架构缺失 + Docstring 错误 | `DefaultEplbPolicy` 跨 Switch 流量不降反升（`-0.12%`），仅 `1.008×` | [vllm_eplb_topo.py](../src/topo_moe_ep/vllm_eplb_topo.py) / [vllm_topo_eplb_design.md](../patches/vllm_topo_eplb_design.md) |
| 2 | `vllm-musa` / `S4000_ops` | 缺失调优配置 + 后端分发冲突 | 默认 MoE Triton 慢至 `12.29×`；开启 `use_mp22_fused_moe` 加载调优 JSON 直接非法访存崩溃 | [configs/vllm_moe/](../configs/vllm_moe/) / [s4000_moe_config_tuning.csv](../results/s4000_8gpu/s4000_moe_config_tuning.csv) |
| 3 | `MooreThreads/torch_musa` | 算子反向正确性 Bug | `torch._grouped_mm` 反向遇 0-token 空专家残留脏梯度（`dw norm=39.20`），梯度余弦跌至 `0.0267` | [moe12l_train_gmm_seq128.json](../results/s4000_8gpu/moe12l_train_gmm_seq128.json) |
| 4 | `muBLAS` (`torch_musa`) | BF16 反向 GEMM INT32 溢出 | `vocab × K × 4 ≥ 2³¹`（如 Qwen3-8B `lm_head`）反向直接 SIGSEGV 崩溃 | [fsdp_dcp_audit.py](../src/topo_moe_ep/fsdp_dcp_audit.py) |
| 5 | `MCCL 2.11.4` (`torch_musa`) | 集合通信驱动双 Bug | `float64 ReduceOp.MAX` 恒返回 `1.000`；`all_to_all_single` 遇 0 分片报 `invalid argument` | [03_bench_moe_ablation.py](../benchmarks/03_bench_moe_ablation.py) |
| 6 | `pytorch/pytorch` + `torch_musa` | PyTorch DCP 在 MUSA 下双必崩 | 默认 `FileSystemWriter(thread_count=1)` 抛 `CheckpointException`；`DefaultStager(pin=True)` 缺 `cudart` 必崩 | [fsdp_dcp_audit.py](../src/topo_moe_ep/fsdp_dcp_audit.py) / [qwen8b_fsdp_dcp_final.json](../results/s4000_8gpu/qwen8b_fsdp_dcp_final.json) |
| 7 | `MCCL 2.11.4` + `mp_22` 硬件栈 | 协议与硬件重叠天花板实证 | `RING_LL` 使 `2×4 HSDP` 反慢 `+34.0%`；`mp_22` 双流重叠上限仅 `6.1%–12.9%` 使 TBO 负收益 | [mp22_dual_stream_overlap.csv](../results/s4000_8gpu/mp22_dual_stream_overlap.csv) / [qwen8b_trace_breakdown.csv](../results/s4000_8gpu/qwen8b_trace_breakdown.csv) |

---

## 1. `vLLM`：`TopologyAwareEplbPolicy` + 零 Kernel 改动源端亲和路由（PR 方案）

- **现象**：在 8×MTT S4000（4+4 双 PCIe 5.0 Switch）上运行 48 层 `Qwen3-30B-A3B`（`num_groups=1`），启用 `vLLM DefaultEplbPolicy`（`R=32`）后，单卡负载不均度虽从 `1.471×` 降至 `1.062×`，但跨 Switch 流量占比反而从 `50.04%` 略升至 `50.10%`（`-0.12%`），`b8s512` 端到端加速比仅 **`1.008×`**（`b4s256` / `b4s512` 甚至分别为 `0.985×` / `0.993×`）。
- **源码根因**（已逐行核验 `vllm 0.29.1.dev0.musa`）：
  1. `vllm/distributed/eplb/policy/default.py:310-319` 与 `eplb_state.py:806-807`：`num_nodes = get_node_count() == 1` 且 `num_groups == 1` 时退化为扁平 LPT 装箱；即使多节点也会先互斥切分逻辑专家再节点内复制，导致热点专家全部副本被锁死在单侧 Switch。
  2. `vllm/model_executor/layers/fused_moe/router/base_router.py:19-62`：所有 EP Rank 共用同一张 `logical_to_physical_map`，通过 Knuth 哈希把 token 均匀打散到全部副本，完全丢弃域内局部性。
  3. 顺带发现的注释错误：`vllm/distributed/eplb/policy/abstract.py:32` 将 `old_global_expert_indices` 注释为 `[layers, num_logical_experts]`，而 `eplb_state.py:831` 实际传入 `[layers, num_replicas]`。
- **最小复现指引**：运行 `pytest tests/test_topo_eplb.py tests/test_source_aware_router.py`（CPU 即可复现拓扑盲放置、过亲和拖尾反例与 LUT 兼容性）。
- **上游 PR 修复方案**（完整补丁设计见 [patches/vllm_topo_eplb_design.md](../patches/vllm_topo_eplb_design.md)）：
  1. 注册 `TopologyAwareEplbPolicy`（100% 遵循 `AbstractEplbPolicy` 签名），实现跨 Switch 域热点覆盖、同专家异卡装箱、CRAFT 逐层自适应预算与匈牙利槽位复用（零拷贝槽位提升 **`20.75×`**）。
  2. 在 `EplbState` 中将共享 `compute_logical_maps()` 替换为按 Rank 定制的 `SourceAwareReplicaMapper.build_vllm_compatible_lut()`（闭式三层注水 `locality_cap`），**0 行 Triton Kernel 改动** 即可在保持 `physical_to_logical_map` 不变量与 CUDA/MUSA Graph 兼容的前提下削减 `54.66%` 跨 Switch 流量，实现 **`1.260×`**（vs Baseline）/ **`1.251×`**（vs vLLM Default）加速。

---

## 2. `vLLM-MUSA`：`Qwen3-30B-A3B` S4000 Triton 配置缺失与 `use_mp22_fused_moe` 冲突

- **现象**：
  1. `vLLM-MUSA` 内置配置库缺少 `Qwen3-30B-A3B`（`N=768`）在 `MTT_S4000` 上的 `E=16..24` 调优 JSON，回退至默认启发式（`BLOCK_SIZE_K=64/128, num_warps=4/8`）导致 `M=1024..4096` 性能骤降 **`10.50×–12.29×`**。
  2. 当 `use_mp22_fused_moe = True` 且通过 `VLLM_TUNED_CONFIG_FOLDER` 挂载合法 Triton 调优 JSON 时，在 `M ≥ 32` 下框架会直接把为 Triton 调优的 `BLOCK_SIZE_N=256, BLOCK_SIZE_K=16` 透传给 C++ `S4000_ops.fused_moe_mutlass`，触发 **`MUSA error: illegal memory access / operation not permitted`**（无配置默认分支在 `M=2048` 亦出现挂死）。
- **根因**：`vllm/model_executor/layers/fused_moe/fused_moe.py` 在 `use_mp22_fused_moe=True` 分支复用了面向 Triton Kernel 的配置查询入口，未对 C++ `MUTLASS` 后端做合法 tile 约束校验或配置命名空间隔离。
- **最小复现指引**：在 S4000 上运行 `benchmarks/02_tune_s4000_moe.py` 导出 `E=16,N=768,device_name=MTT_S4000.json`，设置 `VLLM_TUNED_CONFIG_FOLDER` 后以 `use_mp22_fused_moe=True` 调用 `fused_experts(M=64)` 即可稳定复现。
- **修复与 PR 建议**：
  1. 向 `vLLM-MUSA` 提交本仓库已通过 FP32 参考核验（`rel_err = 0.00423–0.00454`）的 9 份配置：[configs/vllm_moe/E={16..24},N=768,device_name=MTT_S4000.json](../configs/vllm_moe/)。
  2. 在 `fused_moe.py` 中隔离 `use_mp22_fused_moe` 与 Triton 调优 JSON，并在大 Batch（Prefill）场景优先调度原生 MUSA `torch._grouped_mm`（`muBLAS`），实测单层耗时 `6.33–9.47 ms`，比调优 Triton 进一步快 `7.7×–10.6×`。

---

## 3. `torch_musa 2.11`：`torch._grouped_mm` 反向 0-Token 空专家残留脏梯度

- **现象**：在 12 层 MoE 端到端训练对比（`benchmarks/04_bench_moe_train12l.py`）中，使用 `torch._grouped_mm` 作为专家计算后端时：
  - `bsz=4, seq=512`（16,384 tok/步，全部局部专家均有 token 命中）：Sync 与 TBO 梯度余弦相似度 **`0.9999859`**，Loss 完全对齐；
  - `bsz=4, seq=128`（4,096 tok/步，TBO 微批拆分后个别冷门专家命中 0 个 token）：前向 Loss 差仅 `1.22e-5`，但反向权重梯度余弦相似度骤降至 **`0.0267256`**（见 [moe12l_train_gmm_seq128.json](../results/s4000_8gpu/moe12l_train_gmm_seq128.json)）。
- **根因**：单卡最小隔离复现证实，`torch_musa 2.11` 的 `torch._grouped_mm` 反向算子在某个 group 的 `offs[i] == offs[i-1]`（即 **0-token 空专家**）时，跳过该 group 的 GEMM 计算，但**未对预先 `empty()` 分配的输出 `dW[i]` 缓冲区清零**，导致 `dW[i]` 残留未初始化显存垃圾（实测空专家 `dw.norm() = 39.20`，而正确值必为 `0.0`；前向输出与输入梯度 `dx` 误差均为 `0.0`）。
- **最小复现指引**：
  ```python
  # 在 MTT S4000 (torch_musa 2.11) 单卡执行：
  x = torch.randn(32, 2048, device="musa", dtype=torch.bfloat16, requires_grad=True)
  w = torch.randn(4, 2048, 768, device="musa", dtype=torch.bfloat16, requires_grad=True)
  offs = torch.tensor([16, 16, 32, 32], device="musa", dtype=torch.int32)  # expert 1 & 3 为 0-token
  y = torch._grouped_mm(x, w, offs=offs)
  y.sum().backward()
  print("empty expert 1 dw norm:", w.grad[1].float().norm().item())  # 应为 0.0，实测非零垃圾值
  ```
- **修复建议**：
  - 上游 `torch_musa` 侧：在 `grouped_mm` 反向 `dW` 分配阶段改为 `torch.zeros_like(w)`，或在 kernel 内对空 group 显式写零。
  - 应用侧规避：训练态使用 `torch._grouped_mm` 时对空专家掩码清零 `dW[counts == 0] = 0`，或使用 `torch_sorted` 可微路径（实测 `seq=128` 梯度余弦 `0.9999631`）。

---

## 4. `muBLAS`：BF16 大词表 `lm_head` 反向 GEMM INT32 偏移溢出（SIGSEGV）

- **现象**：在 8 卡 `Qwen3-8B`（`vocab_size = 151,936`, `hidden_size = 4,096`）启用 FSDP2 + BF16 混合精度训练时，前向正常完成，但反向传播至 `lm_head` 权重梯度 `dW = dY^T @ X` 时直接触发底层 **`SIGSEGV`（段错误）** 崩溃并生成 `.mudmp` core dump。
- **根因**：二分法隔离模型各组件（独立测试 embedding、单层 Transformer、小词表 vs 全词表）后锁定：`lm_head` 反向 `dW` 在 `muBLAS` 内部以 32 位有符号整数计算字节偏移量，当 `vocab_size × hidden_size × 4 = 151,936 × 4,096 × 4 = 2,489,319,424 > 2³¹ - 1 (2,147,483,647)` 时发生 **INT32 符号溢出（回绕为负地址偏移）**，直接非法访存崩溃。
- **最小复现指引**：在 `MTT S4000` 单卡构造 `nn.Linear(4096, 151936, bias=False).to("musa", torch.bfloat16)`，输入 `(1024, 4096)` 执行前向 + `.sum().backward()` 即可触发 `SIGSEGV`；将输出维缩小至 `65536` 则完全正常。
- **修复方案**（已实装于 [src/topo_moe_ep/fsdp_dcp_audit.py](../src/topo_moe_ep/fsdp_dcp_audit.py)）：
  - 在 `Qwen3DenseModel.forward()` 中对 `lm_head.weight` 沿词表维按 `chunk_size ≤ 65,536` 分块调用 `F.linear` 再沿末维拼接（`torch.cat`），数学上与整块投影完全等价（零近似），将每次 `muBLAS` GEMM 偏移压回 `2³¹` 安全域内，100% 根除崩溃。
  - 上游 `muBLAS` 侧应将 GEMM 步长与线性偏移索引统一升级为 `int64_t`。

---

## 5. `MCCL 2.11.4`：`float64 ReduceOp.MAX` 恒返回 `1.0` 与 `all_to_all_single` 零分片报错

在 8 卡真机闭环评测与在线迁移开发中连续定位出两项 `MCCL` 集合通信缺陷：

### 5.1 `torch.float64` `dist.all_reduce(..., op=ReduceOp.MAX)` 恒返回 `1.000`
- **现象**：跨 8 卡归约各卡峰值显存（`11.7 GB`）或权重校验最大误差（`0.0`）时，若传入 `dtype=torch.float64` 张量并调用 `dist.all_reduce(t, op=dist.ReduceOp.MAX)`，无论输入值为 `0.0` 还是 `11.7`，输出均**恒为 `1.000`**。
- **修复**：归约张量改用 `torch.float32` 后准确返回真实最大值（已修复于 [benchmarks/03_bench_moe_ablation.py](../benchmarks/03_bench_moe_ablation.py) 及引擎全部跨卡归约路径）。

### 5.2 `dist.all_to_all_single` 零分片触发 `ProcessGroupMCCL.cpp:4898 invalid argument`
- **现象**：48 层在线权重迁移启用 `reuse_local=True`（跳过本卡对角线拷贝）后，发往本卡（`self -> self`）或无迁移需求卡对的 `split_size = 0`，直接触发 `ProcessGroupMCCL.cpp:4898 invalid argument`。
- **修复**：在 [benchmarks/03_bench_moe_ablation.py](../benchmarks/03_bench_moe_ablation.py)（L297）中将跨卡权重迁移改为 `dist.batch_isend_irecv`，仅向 `count > 0` 且 `peer != rank` 的通信对提交 P2P 收发操作，实现 48 层 7,680 槽位零报错、位级精确（`WDiff = 0.0`）的 `497.9 ms` 在线迁移。

---

## 6. `PyTorch DCP` 在 MUSA 下的双必崩缺陷与 512 MiB 环形锁页池修复

在 8 卡 36 层 `Qwen3-8B`（完整模型+优化器状态字典 **`91.56 GiB`**）上对 PyTorch 2.11 原生分布式检查点（DCP）进行系统探针审计，定位出 3 层连锁缺陷（探针输出归档于 [qwen8b_fsdp_dcp_final.json](../results/s4000_8gpu/qwen8b_fsdp_dcp_final.json)）：

1. **缺陷 A｜原生 `FileSystemWriter`（默认 `thread_count=1`）全 8 卡必崩**：
   - **根因**：`torch_musa` 将 `torch.cuda` 映射为自身（`torch.cuda is torch_musa == True`），导致 `torch/distributed/checkpoint/filesystem.py` 中 `_get_available_device_type()` 返回 `'cuda'`，而实际张量的 `tensor.device.type == 'musa'`。默认 `thread_count=1` 走 `_OverlappingCpuLoader._refill()` 时 `tensor.device.type == self.device_type` 判假，跳过 D2H 拷贝并在 `filesystem.py:440` 抛出 **`CheckpointException -> AssertionError: Tensor must be on CPU`**。
   - **修复**：显式传 `FileSystemWriter(..., thread_count=4)`（走 `_SerialCpuLoader` 执行 `.cpu()`），并在异步保存时指定混合通信后端 `backend="cpu:gloo,musa:mccl"`。
2. **缺陷 B｜原生 `DefaultStager(use_pinned_memory=True, use_async_staging=True)` 直接崩溃**：
   - **根因**：因 `torch.cuda.is_available() == True`，`DefaultStager` 进入 `torch/cuda/_pin_memory_utils.py:5` 调用 `torch.cuda.cudart().cudaHostRegister(...)`，但 `torch_musa` 暴露的是 `musart()` 而无 `cudart`，直接抛出 **`AttributeError: module 'torch_musa' has no attribute 'cudart'`**。
3. **缺陷 C｜降级 `pin=False` 龟速（`24.39 s`）且全量预分配锁页导致容器锁死**：
   - 降级 `DefaultStager(use_pinned_memory=False)` 虽可运行，但 Pageable 内存 D2H 带宽仅 `6.94 GB/s`，暂存 `91.56 GiB` 耗时长达 **`24.39 s`**；动态 `musaHostRegister` 亦需 `~1.06 s/GB`。
   - 若直接为全量状态预分配锁页内存（8 卡共 `91.56 GiB`，HSDP 下更达 `183.2 GiB`），会耗尽 Linux 容器的页锁定/IOMMU 限额，实测触发容器 `sshd` 无响应挂死。
- **工程级修复方案（`MusaPinnedAsyncStager`，见 [src/topo_moe_ep/fsdp_dcp_audit.py](../src/topo_moe_ep/fsdp_dcp_audit.py) L240–480）**：
  - **恒定 `O(1)` 内存的 512 MiB 环形锁页池**：每卡仅预分配 `2 × 256 MiB = 512 MiB` 锁页双缓冲（8 卡合计仅 `4.0 GiB`，预分配耗时 `201.4 ms`，与模型规模解耦），利用 PCIe 5.0 锁页 DMA（`~52.6 GB/s`，比 Pageable 快 `7.58×`）在独立 `copy_stream` 上分批泵送至可复用的普通主机内存缓存，再交由后台线程刷盘。
  - **显式硬件 Event 零 Torn Read 守卫**：通过 `ev_compute_done` / `ev_copy_done` 与 `guard_before_optimizer_step()` 严格序列化 D2H 拷贝与下一步 `optimizer.step()` 原地更新。
  - **实测战果**：前台触发停顿由 Sync DCP 的 `10,959.1 ms` 骤降至 **`48.3 ms`（降 `226.9×`）**，有效训练停顿（Step 11 守卫开销）降至 **`3,625.1 ms`（降 `3.02×`）**，后台 `53.9 s` 落盘期间 Step 12–20 步时稳定在 `5,025–5,032 ms` 零抖动，Step 11–20 连续 10 步断点续训 **`MaxLossDiff = 0.0000000`**。

---

## 7. `MCCL 2.11.4` 强制 `RING_LL` 协议与 `mp_22` 双流硬件重叠天花板实证

这两项虽属当前代际软硬件架构特性而非单纯代码 Bug，但对国产卡上的并行策略选型具有决定性影响，值得作为硬件/驱动演进建议向摩尔线程上游反馈：

1. **硬件重叠天花板（`mp_22` 架构）**：
   - 在 8×S4000 上运行零开销双流并发微基准（`4×4096³ BF16 GEMM` 与 `64 MB MCCL AlltoAll` 分别提交至独立 MUSA Stream），遍历 `MCCL_NCHANNELS = 2 / 4 / 8 / 28`，硬件重叠效率仅 **`8.2% / 8.8% / 6.1% / 12.9%`**（[mp22_dual_stream_overlap.csv](../results/s4000_8gpu/mp22_dual_stream_overlap.csv)）。
   - 该实测与 `torch_musa/distributed/_composable/fsdp/patch.py:217` 显式打印 `UserWarning: The overlapping of FSDP2 was disabled on musa arch older than mp_31` 完全吻合。
   - **架构启示**：在 `mp_22`（及类似缺乏异步通信引擎/SM 抢占隔离的硬件）上，不能盲目照搬 H100 的微批拆分重叠（TBO），而应优先通过 **Topo-EPLB + 源端亲和路由** 从源头削减通信字节量。
2. **`MCCL 2.11.4` 强制 `RING_LL` 导致 `2×4 HSDP` 负收益**：
   - Perfetto Trace 核实 `AllReduce / AllGather / ReduceScatter` 全部落入 `RING_LL` 协议，使 4 卡域内与 4 卡跨 Switch 带宽无显著差异（`10.67 vs 10.68 GB/s`），因此将 8 卡 `FSDP2` 改为 `2×4 HSDP` 并未加速域内分片通信，反而净增 **`+3.54 s`**（2 步）跨 Switch `AllReduce`，整体训练反慢 **`+34.0%`**（[qwen8b_trace_breakdown.csv](../results/s4000_8gpu/qwen8b_trace_breakdown.csv)）。
   - **上游建议**：在 MCCL 后续版本中为 PCIe Switch 内高带宽 P2P 拓扑开放 `RING_SIMPLE / TREE` 协议选择，释放多 Switch 机内 HSDP 与 FSDP2 的真实拓扑红利。
