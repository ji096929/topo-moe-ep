# 8×MTT S4000 真机实测定位的 16 个底层缺陷与上游开源 PR/Issue 清单

本文档系统汇总在单机 8×摩尔线程 MTT S4000（`mp_22` 架构、驱动 `5.2.0-server`、`torch_musa 2.11.0.post1`、`MCCL 2.11.4`、`vllm 0.29.1.dev0.musa`、`PyTorch 2.11`）Phase 1 底层评测、Phase 2 真实 `vLLM 0.29.1` 8 卡高并发在线 Serving 改造与 Phase 4–5.5 原生 V1 CPU KV Offload / 跨架构 / 活体 `vLLM` 训推双引擎与质量抽检全过程中定位并实证的 **16 项真实底层缺陷与开源贡献素材**（Phase 1 底层栈 7 项 + Phase 2 `vllm-musa 0.29.1` 5 项 + Phase 4–5.5 V1/MUSA 内核与分配器栈 4 项）。每条均附现象、根因分析、源码文件与行号、对应离线日志/独立最小复现验证证据及修复补丁/规避方案，文末附 [patches/vllm_029_topo_eplb.patch](../patches/vllm_029_topo_eplb.patch) 与 [patches/vllm_029_musa_kv_offload_musart.patch](../patches/vllm_029_musa_kv_offload_musart.patch) 的上游 PR 拆分提交指南。

---

## 汇总索引

| # | 目标开源仓库 / 组件 | 问题定性 | 实测影响 | 本仓库对应实现 / 证据 |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `vllm-project/vllm` | 架构缺失 + Docstring 错误 | `DefaultEplbPolicy` 跨 Switch 流量不降反升（`-0.12%`），仅 `1.008×`；实装 `Topo-EPLB` 在线跨 Switch `-37.2%`、`C=128` 吞吐 `+5.7%` | [vllm_029_topo_eplb.patch](../patches/vllm_029_topo_eplb.patch) / [vllm_eplb_topo.py](../src/topo_moe_ep/vllm_eplb_topo.py) |
| 2 | `vllm-musa` / `S4000_ops` | 缺失调优配置 + 后端分发冲突 | 默认 MoE Triton 慢至 `12.29×`；开启 `use_mp22_fused_moe` 加载调优 JSON 直接非法访存崩溃 | [configs/vllm_moe/](../configs/vllm_moe/) / [s4000_moe_config_tuning.csv](../results/s4000_8gpu/s4000_moe_config_tuning.csv) |
| 3 | `MooreThreads/torch_musa` | 算子反向正确性 Bug | `torch._grouped_mm` 反向遇 0-token 空专家残留脏梯度（`dw norm=39.20`），梯度余弦跌至 `0.0267` | [moe12l_train_gmm_seq128.json](../results/s4000_8gpu/moe12l_train_gmm_seq128.json) |
| 4 | `muBLAS` (`torch_musa`) | BF16 反向 GEMM INT32 溢出 | `vocab × K × 4 ≥ 2³¹`（如 Qwen3-8B `lm_head`）反向直接 SIGSEGV 崩溃 | [fsdp_dcp_audit.py](../src/topo_moe_ep/fsdp_dcp_audit.py) |
| 5 | `MCCL 2.11.4` (`torch_musa`) | 集合通信驱动双 Bug | `float64 ReduceOp.MAX` 恒返回 `1.000`；`all_to_all_single` 遇 0 分片报 `ProcessGroupMCCL.cpp:4898/4891 invalid argument` 并 `SIGABRT (-6)`（已独立 8 卡最小复现验证） | [03_bench_moe_ablation.py](../benchmarks/03_bench_moe_ablation.py) / 离线 `pr215_mccl_zero_split_repro.py` |
| 6 | `pytorch/pytorch` + `torch_musa` | PyTorch DCP 在 MUSA 下双必崩 | 默认 `FileSystemWriter(thread_count=1)` 抛 `CheckpointException`；`DefaultStager(pin=True)` 缺 `cudart` 必崩 | [fsdp_dcp_audit.py](../src/topo_moe_ep/fsdp_dcp_audit.py) / [qwen8b_fsdp_dcp_final.json](../results/s4000_8gpu/qwen8b_fsdp_dcp_final.json) |
| 7 | `MCCL 2.11.4` + `mp_22` 硬件栈 | 协议锁定与双流重叠天花板实证 | `MCCL_PROTO=Simple` 成本表掩码却二进制锁定 `RING_LL`，致 `2×4 HSDP` 反慢 `+34.0%–35.2%`；`mp_22` 双流重叠上限 `6.1%–12.9%` | [mccl_proto_sweep.csv](../results/s4000_8gpu/phase2/mccl_proto_sweep.csv) / [qwen8b_mccl_proto_comparison.csv](../results/s4000_8gpu/phase2/qwen8b_mccl_proto_comparison.csv) |
| **8** | **`vllm-musa 0.29.1`** (`utils/nccl.py`) | **MUSA `libmccl.so` 自动发现缺失** | 未手动设置 `VLLM_NCCL_SO_PATH` 时 `find_nccl_library()` 直接抛 `ValueError` 启动失败 | [vllm_029_topo_eplb.patch](../patches/vllm_029_topo_eplb.patch) / [test_vllm_patch_integration.py](../benchmarks/phase2/test_vllm_patch_integration.py) |
| **9** | **`vllm-musa 0.29.1` + `torch_musa`** | **Piecewise MUSA Graph 捕获必崩/超时** | 8 卡 DP+EP 默认 `capture_end()` 报 `MUSA error: invalid argument`；拆分捕获 51 档超时触发 `shm_broadcast` 失联 | 离线日志 `vllm_stock_no_eplb.log` / `vllm_piecewise_split.log` |
| **10** | **`vllm-musa 0.29.1`** (`triton_moe.py`) | **小 Batch `fused_moe_gemv` 忽略 `expert_map`** | `M ≤ 16` 解码路由至 S4000 GEMV，未初始化远端 EP 槽位，导致 EP=8 输出乱码/数值损坏 | [vllm_029_topo_eplb.patch](../patches/vllm_029_topo_eplb.patch) / 离线日志 `vllm_stock_no_eplb_eager.log` |
| **11** | **`vllm-musa 0.29.1`** (`eplb_state.py` + 异步调度) | **MUSA 设备索引缺失 + Async EPLB 死锁** | `device.type == "cuda"` 漏判 MUSA；开启 `use_async=True` 在 `C=64/128` 对 Default 与 Topo 均必发跨进程死锁 | [vllm_029_topo_eplb.patch](../patches/vllm_029_topo_eplb.patch) / 离线日志 `vllm_bench_*_async_deadlock.log` |
| **12** | **`vllm-musa 0.29.1` + `MCCL 2.11.4`** | **`ProcessGroupMCCL` 0 分片污染引发延迟崩溃** | MoE 动态 `AlltoAll` 触发 `ProcessGroupMCCL.cpp:4898 invalid argument`，继而在 `workspace.py` 爆 `MUSA error: operation not permitted` | [vllm_029_topo_eplb.patch](../patches/vllm_029_topo_eplb.patch) / 离线日志 `vllm_topo_mccl_a2a_test.log` |
| **13** | **`vllm-musa 0.29.1`** (`v1/kv_offload/cpu/`) | **V1 CPU KV Offload 硬编码 `torch.cuda.cudart()`** | 启动 `--kv-offloading-backend native` 必崩（`exit 1`, `AttributeError: torch_musa has no cudart`）；独立验证 `musaHostRegister/Unregister = 0`，2 行补丁解锁 **`4.99×–7.46×`** 复访 TTFT 与 8 卡 `99.74%` 线性扩展 | [vllm_029_musa_kv_offload_musart.patch](../patches/vllm_029_musa_kv_offload_musart.patch) / [10b_vllm_kv_offload_patched.csv](../results/s4000_8gpu/phase4_boundary_kv/10b_vllm_kv_offload_patched.csv) / 离线 `bug13_musart_repro.py` |
| **14** | **`vllm-musa 0.29.1`** (`flash_attn/vllm_interface.py`) | **`mp_22` MLA 路径忽略 `return_softmax_lse`** | 导致 `DeepSeek-V2-Lite` MLA 在 `mp_22` 无法正常返回 LSE 合并多块注意力，跨架构实验需选用标准 GQA-MoE（`ERNIE-4.5-21B-A3B-PT`） | Phase 4 跨架构预检实证 / [09_bench_ernie45_cross_arch.py](../benchmarks/09_bench_ernie45_cross_arch.py) |
| **15** | **`vllm-musa 0.29.1`** (`flash_attn/vllm_interface.py`) | **默认 `block_size=16` 触发 `16%32!=0` 静默回退 Python 循环** | `flash_attn/vllm_interface.py:L581-587/L84-87/L605-614` 静默吞错回退 `flash_attn_varlen_ref`；单卡独立复现 `bs=32` vs `16` 提速 **`7.51×`（`12.63→94.84 tok/s`）**，活体大并发 GRPO 达 **`18.5×–42×`** | 活体双引擎实证（`disagg-grpo-sys` `dual_engine.py:372`） / 离线 `bug15_blocksize16_repro.py` |
| **16** | **`torch_musa 2.11` + `vllm-musa 0.29.1`** | **`expandable_segments:True` 加载静默损坏显存权重** | 在 MTT S4000 上开启 `PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True` 加载 `Qwen3-30B-A3B` 时，`L12.input_layernorm.weight` 由磁盘 `0.2471` 静默损坏为显存 **`2.102e37`**，全部输出退化为 `locklocklock...` / `!!!!`；禁用后 100% 恢复连贯输出 | [11b_quality_spotcheck.json](../results/s4000_8gpu/phase5_multi_gpu_kv/11b_quality_spotcheck.json) / 离线 `11b_quality_spotcheck{,_clean}.log` |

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

### 5.2 `dist.all_to_all_single` 零分片触发 `ProcessGroupMCCL.cpp:4898/4891 invalid argument`（`SIGABRT`）
- **现象**：48 层在线权重迁移启用 `reuse_local=True`（跳过本卡对角线拷贝）或稀疏 MoE 路由出现全零收/发卡时，空张量指针（`0x0`）搭配 `count=0` 传入 `mcclSend/mcclRecv`，直接触发 `ProcessGroupMCCL.cpp:4898` 与 `ProcessGroupMCCL.cpp:4891 invalid argument` 并以不可捕获的 **`SIGABRT (-6)`** 强杀进程。
- **Phase 5.5 独立 8 卡最小复现实证**（离线脚本 `phase5_closer/repros/pr215_mccl_zero_split_repro.py` 及日志 `pr215_mccl_zero_split_repro.log`，`torch=2.11.0.post1, torch_musa=2.11.0.post1+b431668, MCCL 2.11.4`）：构造稀疏 8×8 MoE 分片矩阵（其中 Rank 0 `sum_recv=0, recv_ptr=0x0`、Rank 7 `sum_send=0, send_ptr=0x0`），Phase 1 调用 `dist.all_to_all_single` 立即复现 `ProcessGroupMCCL.cpp:4898` 与 `:4891 invalid argument` 及 `Signal 6 (SIGABRT)` 崩溃退出；Phase 2 在**完全相同矩阵**上改用跳过 0 分片的 `dist.batch_isend_irecv`，全 8 卡顺利通过且 **`Global MaxAbsDiff = 0.000000`**。
- **修复**：在 [benchmarks/03_bench_moe_ablation.py](../benchmarks/03_bench_moe_ablation.py)（L297）及 `mccl_all2all.py` 中将跨卡通信改为仅向 `count > 0` 且 `peer != rank` 的通信对提交 P2P 收发操作，实现 48 层 7,680 槽位零报错、位级精确（`WDiff = 0.0`）的 `497.9 ms` 在线迁移（对应上游 `MooreThreads/torch_musa#215`）。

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
2. **`MCCL 2.11.4` 二进制强制锁定 `RING_LL`（Phase 2 铁证定案）**：
   - Phase 1 Perfetto Trace 核实 `AllReduce / AllGather / ReduceScatter` 全部落入 `RING_LL` 协议，使 4 卡域内与 4 卡跨 Switch 带宽无显著差异，因此将 8 卡 `FSDP2` 改为 `2×4 HSDP` 并未加速域内分片通信，反而净增 **`+3.54 s`**（2 步）跨 Switch `AllReduce`，整体训练反慢 **`+34.0%`**（[qwen8b_trace_breakdown.csv](../results/s4000_8gpu/qwen8b_trace_breakdown.csv)）。
   - **Phase 2 破壁扫描与负结果定案**（[mccl_proto_sweep.csv](../results/s4000_8gpu/phase2/mccl_proto_sweep.csv)、[qwen8b_mccl_proto_comparison.csv](../results/s4000_8gpu/phase2/qwen8b_mccl_proto_comparison.csv)、离线日志 `mccl_debug_default.log` / `mccl_debug_Simple.log` / `mccl_debug_Simple_Ring.log` / `mccl_debug_LL128.log`）：
     - 在 `MCCL_BUFFSIZE=8MB, CH=28` 下遍历 `MCCL_PROTO={default, Simple, LL, LL128}` 与 `MCCL_ALGO={Ring, Tree}` 共 252 组测试，8 卡 256 MB `AllReduce` 带宽全部死锁在 **`17.596–17.615 GB/s`**（波动 `< ±0.06%`），36 层 `Qwen3-8B` FSDP2（`5.021 s vs 5.025 s`）与 `2×4 HSDP`（`6.787 s vs 6.782 s`）步时完全重合。
     - `MCCL_DEBUG=INFO` 显示前端确实解析了 `MCCL_PROTO=Simple` 并把成本表中 `Ring/LL` 带宽清零（`6.6/24.0 → 6.6/0.0`），但新采 2 份 Perfetto Trace（`phase2_results/traces/qwen8b_fsdp2_simple.json.gz` 与 `qwen8b_hsdp2x4_simple.json.gz`）证实运行时 GPU 仍派发 `mcclKernel_ReduceScatter_RING_LL_PreMulSum_float` / `mcclKernel_AllReduce_RING_LL_PreMulSum_float`（暴露 MCCL 占比 `65.47% / 71.97%`）。
   - **上游建议**：在 MCCL 后续版本中为 PCIe Switch 内高带宽 P2P 拓扑真正放开 `RING_SIMPLE / TREE` 运行时核函数派发，而非仅修改初始化成本表，从而释放多 Switch 机内 HSDP 与 FSDP2 的真实拓扑红利。

---

## 8. `vLLM-MUSA 0.29.1`：`vllm/utils/nccl.py` 缺少 MUSA `libmccl.so` 自动发现

- **现象**：在未手动 export `VLLM_NCCL_SO_PATH` 的默认环境中运行 `vllm serve --data-parallel-size 8 --enable-expert-parallel` 或调用 `find_nccl_library()` 时，vLLM 直接抛出 **`ValueError: NCCL only supports CUDA and ROCm backends.`** 导致初始化失败。
- **源码根因**：`vllm/utils/nccl.py:30-35` 仅判断了 `torch.version.cuda is not None`（加载 `libnccl.so.2`）和 `torch.version.hip is not None`（加载 `librccl.so.1`），完全遗漏了 `torch.musa` / `VLLM_TARGET_DEVICE == "musa"` 分支。
- **对应离线日志与测试**：对照日志 `vllm_stock_no_eplb.log` L197（依赖外设 `VLLM_NCCL_SO_PATH`）与补丁后集成测试 [benchmarks/phase2/test_vllm_patch_integration.py](../benchmarks/phase2/test_vllm_patch_integration.py)（`test_nccl_musa_auto_discovery`，显式清除 `VLLM_NCCL_SO_PATH` 后通过）。
- **修复补丁**（已实装于 [patches/vllm_029_topo_eplb.patch](../patches/vllm_029_topo_eplb.patch) `vllm/utils/nccl.py:33-46`）：新增 MUSA 平台分支，按 `MUSA_HOME/lib/libmccl.so` → `/usr/local/musa-5.2.0/lib/libmccl.so` → `libmccl.so.2` → `libmccl.so` 顺序自动探测动态库。

---

## 9. `vLLM-MUSA 0.29.1` + `torch_musa`：8 卡 DP+EP 下 Piecewise MUSA Graph 捕获必崩与超时

- **现象**：
  1. 在 8×MTT S4000 上以默认编译/图捕获配置启动 `vllm serve --data-parallel-size 8 --enable-expert-parallel`（`Qwen3-30B-A3B`），在初始化阶段 `determine_available_memory() -> profile_cudagraph_memory() -> capture(PIECEWISE)` 结束首档捕获时直接崩溃：
     `RuntimeError: MUSA error: invalid argument`（并伴随 `UserWarning: Funtions c10_retrieve_device_side_assertion_info() is not implemented now!`）。
  2. 尝试通过拆分 compilation/piecewise 图规避报错时，单个 batch 档位捕获耗时高达 `~15 s`（共 51 档，预计超过 12 分钟），仅捕获至 5/51 档即触发 `shm_broadcast.py:801` 60 秒共享内存广播超时挂死。
- **源码根因**：`vllm/compilation/cuda_graph.py:313` → `torch_musa/musa_graph/graphs.py:232` → `graphs.py:93`（`super().capture_end()`），`torch_musa` 当前版本的 MUSA Graph 流捕获与多卡 DP+EP `MCCL` 集合通信及 Piecewise 分段图生命周期存在驱动级兼容性缺陷。
- **对应离线日志**：`phase2_results/logs/vllm_stock_no_eplb.log`（L483–563）与 `phase2_results/logs/vllm_piecewise_split.log`（L480–484）。
- **工程规避方案**：8 卡 DP+EP 在线服务统一开启 `--enforce-eager`，在约 `135–138 s` 内稳定完成全 8 卡权重加载与服务就绪；同时我们的 `Source-Aware LUT` 保持 100% 静态张量地址不变，待上游 `torch_musa` 修复 Graph 捕获后无需改动任何路由代码即可无缝开启 Graph 加速。

---

## 10. `vLLM-MUSA 0.29.1`：`triton_moe.py` 小 Batch `S4000 fused_moe_gemv` 忽略 `expert_map` 导致 EP 解码乱码

- **现象**：开启 `--enforce-eager` 成功拉起原版 `vllm-musa 0.29.1` 8 卡 `DP=8 + EP=8` 服务后，Prefill 阶段输出正常，但一进入小批量 Decode（`M ≤ 16`），生成内容立刻退化为严重乱码/重复无意义字符。
- **源码根因**：`vllm/model_executor/layers/fused_moe/experts/triton_moe.py:233-244` 及 L432 的下游定制补丁 `MT-FIX-BF16-MOE-GEMV`（`_use_s4000_unquant_gemv()`）未接收 `expert_map` 参数。当 `EP=8` 且当前步 `num_tokens ≤ 16` 时，框架错误路由至 S4000 专用 `fused_moe_gemv`（日志打印 `MT-FIX-BF16-MOE-GEMV: using S4000 fused_moe_gemv for unquantized MoE (M=16/8/9)`），但该底层算子**不支持 `expert_map` 过滤**，直接跳过非本卡 EP 专家行而未清零 `intermediate_cache3` 缓冲区，导致后续 `ReduceScatter` / 归约把未初始化显存垃圾混入隐藏状态，彻底污染输出。
- **对应离线日志**：
  - 触发日志：`phase2_results/logs/vllm_stock_no_eplb_eager.log`（L424、L449、L867）；
  - 修复验证日志：`phase2_results/logs/vllm_no_eplb_fixed.log`、`phase2_results/logs/vllm_g1_no_eplb.log` 及全矩阵 4 组服务 3 领域质量抽检（[vllm_serving_bench.json](../results/s4000_8gpu/phase2/vllm_serving_bench.json) `quality_samples` 100% 正常）。
- **修复补丁**（已实装于 [patches/vllm_029_topo_eplb.patch](../patches/vllm_029_topo_eplb.patch) `vllm/model_executor/layers/fused_moe/experts/triton_moe.py:233-246,435`）：向 `_use_s4000_unquant_gemv()` 传入 `expert_map`，并在首行守卫 `if expert_map is not None: return False`，使 EP 模式下小 Batch 正确回落至支持 `expert_map` 且已挂载 S4000 调优 JSON 的 Triton `fused_experts` 路径。

---

## 11. `vLLM-MUSA 0.29.1`：`eplb_state.py` MUSA 设备索引漏判与 Async EPLB 高并发跨进程死锁

- **现象与两层根因**：
  1. **设备索引漏判（源码 Bug）**：`vllm/distributed/eplb/eplb_state.py:293-296` 硬编码 `if self.device.type == "cuda":`，在 MUSA 平台（`self.device.type == "musa"`）下直接跳过分支，导致 `self.cuda_device_index` 保持 `None`，异步 EPLB 后台工作线程无法绑定当前 GPU 设备。
  2. **Async EPLB 高并发跨进程死锁**：修复上述 `cuda_device_index` 并启用 `use_async=True`（后台使用 `TorchDistGlooStagedEplbCommunicator` 在线搬运权重，与前台 `MCCL AlltoAll` 及 V1 异步调度 `sample_tokens` 并发）后，8 卡 `DP=8 + EP=8` 在持续压测触发在线重排时，**无论是原版 `DefaultEplb` 还是 `Topo-EPLB` 均必然发生跨进程死锁**：
     - `vllm_mccl_default_eplb` 在 `decode_balanced C=64` 阶段彻底卡死，全部 DP EngineCore 打印 `shm_broadcast.py:801 No available shared memory broadcast block found in 60 seconds`，随后在 `vllm/v1/engine/core.py:1376` 抛出 **`TimeoutError: RPC call to sample_tokens timed out.`**，后续 5 档测试全部 `0/N` 失败；
     - `vllm_mccl_topo_eplb` 撑过前 5 档后在 `prefill_heavy C=128` 第 10 次重排时同样在 `shm_broadcast.py:801` 死锁（`EngineCore` 出现 `coordinator.py:406 out-of-order step` 告警后卡死），仅完成 `58/128` 请求（`TPOT Mean` 畸变至 `112,856 ms`）。
- **对应离线日志**：`phase2_results/logs/vllm_bench_vllm_mccl_default_eplb_async_deadlock.log`（L1586、L2015、L2938）、`phase2_results/logs/vllm_bench_vllm_mccl_topo_eplb_async_deadlock.log`（L2390–2404）、`phase2_results/logs/matrix_runner.log`（L92）及 `phase2_results/csv/vllm_serving_bench_async_backup.json`。
- **修复补丁与工程规避**：
  - 补丁 `vllm/distributed/eplb/eplb_state.py:303-306` 将设备判断修复为 `if self.device.type in ("cuda", "musa"):` 并统一走 `torch.accelerator.current_device_index()`；
  - 在 `vllm-musa 0.29.1` 尚未解决 Gloo 后台线程与 MCCL/MUSA 流并发死锁前，生产配置采用 **`use_async=False`（同步重排）**，并借助 `Topo-EPLB` 的匈牙利槽位复用将每次同步停顿由 `Default` 的 `8.41 s` 大幅压低至 **`5.57 s`（`-33.7%`）**，全矩阵 24 组并发 100% 零失败通过（见离线日志 `matrix_runner_sync_eplb.log`）。

---

## 12. `vLLM-MUSA 0.29.1` + `MCCL 2.11.4`：`ProcessGroupMCCL` 0 分片异常污染上下文触发延迟崩溃

- **现象**：在 `vLLM` 模块化 MoE 后端（`FusedMoEPrepareAndFinalizeModular`）中若通过 `torch.distributed` / `ProcessGroupMCCL` 执行动态 `All-to-All` 且存在 0 长度分片（在 `profile_run` 或稀疏路由下极易出现），底层 MCCL 立刻连续打印 7 行错误：
  `[Error] MCCL error in: /data/gh/git/torch_musa/torch_musa/csrc/distributed/ProcessGroupMCCL.cpp:4898, invalid argument, MCCL version 2.11.4`；
  随后该异步错误污染 MUSA 上下文，在下一处同步显存管理调用 `vllm/model_executor/layers/fused_moe/modular_kernel.py:1174 → vllm/v1/worker/workspace.py:206 → torch_musa._MUSAC._musa_emptyCache()` 处延迟抛出极具迷惑性的 **`RuntimeError: MUSA error: operation not permitted`**。
- **源码根因**：与缺陷 #5.2 同源，`ProcessGroupMCCL` 未对 0 字节分片做安全跳过，且异步错误未在通信调用点立即收敛，导致在 `workspace.py` 分配 MoE 临时显存时才爆出 `operation not permitted`。
- **对应离线日志**：
  - 崩溃日志：`phase2_results/logs/vllm_topo_mccl_a2a_test.log`（L330–336 & L523–539）；
  - 修复验证日志：`phase2_results/logs/vllm_topo_mccl_a2a_smoke.log` 及全部 4 组完整线上 Serving 日志（`vllm_bench_vllm_mccl_*.log`）。
- **修复补丁**（已实装于 [patches/vllm_029_topo_eplb.patch](../patches/vllm_029_topo_eplb.patch) `vllm/model_executor/layers/fused_moe/prepare_finalize/mccl_all2all.py`）：绕开 `torch.distributed.all_to_all_single`，在 `_pynccl_all_to_all_v_multi()` 中直接调用 vLLM `pynccl_comm` 的 `group_start() + send/recv + group_end()` 融合派发，**显式跳过 `send_count == 0` / `recv_count == 0` 的空分片，并对 `peer == ep_rank` 的本卡 token 执行设备内直接切片拷贝**，彻底消除 `ProcessGroupMCCL.cpp:4898` 与下游 `operation not permitted` 异常。

---

## 13. `vLLM-MUSA 0.29.1`：V1 原生 CPU KV Offload 硬编码 `torch.cuda.cudart()` 启动必崩（2 行 `musart` 修复）

- **现象**：在 8×MTT S4000 上启动真实 `vLLM 0.29.1.musa` V1 原生 CPU KV Offload（`--enable-prefix-caching --kv-offloading-size 48 --kv-offloading-backend native`）时，`EngineCore` 在初始化锁页共享内存池阶段直接崩溃退出（`exit code 1`）：
  `AttributeError: module 'torch_musa' has no attribute 'cudart'. Did you mean: 'musart'?`
- **源码根因**（精准定位两处成对硬编码）：
  1. `vllm/v1/kv_offload/cpu/gpu_worker.py:206`（`pin_mmap_region`）：直接调用 `torch.cuda.cudart().cudaHostRegister(base_ptr, region.total_size_bytes, 0)`；
  2. `vllm/v1/kv_offload/cpu/shared_offload_region.py:314`（销毁清理路径）：在 `current_platform.is_cuda_alike()` 分支下直接调用 `torch.cuda.cudart().cudaHostUnregister(base_ptr)`。
- **对应离线日志**：
  - 崩溃取证：`phase4_results/logs/vllm_10b_vllm_native_cpu_kv_offload.log`（L103–159）及 `results/s4000_8gpu/phase4_boundary_kv/10b_vllm_kv_offload_stock_unpatched.json`；
  - 修复验证：`phase4_results/logs/vllm_10b_vllm_native_cpu_kv_offload_patched.log` 及 `results/s4000_8gpu/phase4_boundary_kv/10b_vllm_kv_offload_patched.csv`。
- **修复补丁**（已归档至 [patches/vllm_029_musa_kv_offload_musart.patch](../patches/vllm_029_musa_kv_offload_musart.patch)，共 2 处条件分支）：
  ```python
  if hasattr(torch, 'musa') and hasattr(torch.musa, 'musart'):
      result = torch.musa.musart().musaHostRegister(base_ptr, region.total_size_bytes, 0)
  else:
      result = torch.cuda.cudart().cudaHostRegister(base_ptr, region.total_size_bytes, 0)
  ```
  （`shared_offload_region.py:314` 对应改调 `musaHostUnregister`）。
- **Phase 5.5 独立最小复现与多卡实证**（离线脚本 `phase5_closer/repros/bug13_musart_repro.py` 及日志 `bug13_musart_repro.log`）：在 `torch=2.11.0.post1, torch_musa=2.11.0.post1+b431668` 下实证 `hasattr(torch_musa, 'cudart') == False` 且 `torch.musa.cudart()` 必抛 `AttributeError`，而 `torch_musa.musart().musaHostRegister(ptr, 16 MiB, 0)` 与 `musaHostUnregister(ptr)` 均精确返回 **`<musaError.success: 0>`（`int=0`）**。打入 2 行补丁后，单卡 `Qwen3-8B`（`10B`）复访 TTFT P50 提速 **`4.99×`**（`2872.21 → 575.68 ms`，`external_prefix_cache_hit_rate = 63.86%`）；Phase 5 进一步推至 8 卡 `DP=1/4/8`（`11A`，锁页封顶 `128 GiB ≤ 160 GiB`）取得 **`7.46× / 7.39× / 7.31×`** 复访 TTFT 与 **`99.74%`** 线性扩展，并在 `Qwen3-30B-A3B DP=8 EP=8 + Topo-EPLB` 统一联跑（`11B`）叠加获 **`5.40×`** 复访 TTFT 与 **`+36.5%`** 吞吐。

---

## 14. `vLLM-MUSA 0.29.1`：`mp_22` MLA 路径 `flash_attn/vllm_interface.py` 忽略 `return_softmax_lse`

- **现象**：在 MTT S4000（`mp_22` 架构）上尝试加载采用 Multi-Head Latent Attention（MLA）的 `DeepSeek-V2-Lite` 作为跨架构 MoE 对照模型时，MLA 后端依赖底层 FlashAttention 接口返回 `softmax_lse`（Log-Sum-Exp 归一化因子）以执行多段 KV 合并，而 `vllm-musa` 封装的 `mp_22` `flash_attn/vllm_interface.py` 忽略了 `return_softmax_lse` 参数，导致 MLA 路径无法在 `mp_22` 上正确输出归一化状态。
- **工程影响与规避**：阻塞了 `mp_22` 上 MLA 系 MoE 的开箱运行；因此 Phase 4 跨架构 MoE 验证选用原生支持标准 GQA（20Q/4KV）且具备 **64 路由 + 2 常驻共享专家 + Top-6 + `e_score_correction_bias`** 差异化结构的 `ERNIE-4.5-21B-A3B-PT`，并建议向 `vllm-musa` 上游提报补齐 `mp22_flash_attn_varlen_func(..., return_softmax_lse=True)` 返回值支持。

---

## 15. `vLLM-MUSA 0.29.1`：默认 `block_size=16` 触发 `16 % 32 != 0` 静默回退纯 Python 循环

- **现象与精准源码定位**（实测文件 `/usr/local/lib/python3.10/dist-packages/flash_attn/vllm_interface.py`）：
  1. 在 MTT S4000（`mp_22` 架构）上通过 Python API 启动 `vLLM` 未显式指定 `block_size` 时，默认 `block_size=16`；
  2. `flash_attn/vllm_interface.py:L581-587`（及 `L593-599`）进入 `flash_attn_varlen_func` 的 `try:` 块并检测到 `page_size=16 not in (32, 64)`，随后调用 `_get_new_kv_cache(..., new_p_size=32)`；
  3. `flash_attn/vllm_interface.py:L84-87` 执行 `old_size % new_p_size != 0` 整除校验，直接抛出 `ValueError: new_p_size (32) must divide old page size (16)`；
  4. `flash_attn/vllm_interface.py:L605-614` 的 `except Exception as e:` 捕获该异常且**连告警 `print` 都被注释掉（`L613`）**，完全静默回退至纯 Python 逐序列循环 `flash_attn_varlen_ref`，无报错但推理吞吐暴跌。
- **Phase 5.5 独立最小复现实证与修复效果**（离线脚本 `phase5_closer/repros/bug15_blocksize16_repro.py` 及日志 `bug15_blocksize16_repro.log`，单卡 GPU 0 `Qwen3-8B`，4 条 prompt × 128 tok，`ignore_eos=True`，双隔离进程严格对照）：
  - `block_size=16`（默认）：`init = 74.611 s`，`gen_wall = 40.534 s`（512 tok），输出吞吐仅 **`12.631 tok/s`**；
  - `block_size=32`（修复）：`init = 39.578 s`，`gen_wall = 5.399 s`（512 tok），输出吞吐跃升至 **`94.837 tok/s`**（单卡 4 提示独立复现净提速 **`7.51×`**，且生成前缀完全一致）；
  - 在大并发 8 卡活体 `vLLM V1` GRPO Rollout（`disagg-grpo-sys/src/disagg_grpo/dual_engine.py:372` 显式设 `block_size=32`）下，相对纯 Python 逐序列循环回退的提速进一步放大至 **`18.5×–42×`**，推动活体 Rollout 聚合吞吐达 **`584.1–732.8 tok/s`**（较 Phase-3 原生 PyTorch Rollout 提速 **`2.07×–2.64×`**）。建议 `vllm-musa` 在 `MusaPlatform` 默认将 `block_size` 下限对齐至 `32` 并对回退纯 Python 路径输出显式告警。

---

## 16. `torch_musa 2.11`：`PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True` 在 `vLLM` 模型加载阶段静默损坏显存权重

- **现象**：在 Phase 5.5 对 `DP=8 EP=8 + Topo-EPLB + V1 CPU KV Offload` 统一栈（48 层 `Qwen3-30B-A3B`）执行 6 会话 × 2 轮生成质量抽检时，首次运行（携带 `PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True`）所有请求均返回 HTTP 200 且 Prometheus 显示 Turn-2 `external_prefix_cache_hit_rate = 97.36%`、TTFT 提速 `3.63×`，但**全部 6 个会话在 Turn 1 冷启动与 Turn 2 复访中均输出崩溃乱码**（Session 0–4 全为重复 `locklocklock...`，Session 5 全为 `!!!!...`，离线日志见 `phase5_closer/logs/11b_quality_spotcheck.log`）。
- **根因定位（逐层前向 Hook 二分取证）**：
  1. 排查确认 Turn 1（完全未触发 L2 CPU KV 恢复）即已产出乱码，排除了 `CPU KV Offload`、`Topo-EPLB` 路由表与 `block_size=32` 嫌疑；
  2. 对 48 层模型逐层挂载前向 hook 做二分排查，将首个激活发散点精确定位到 **Layer 12**；
  3. 直接比对磁盘 safetensors 分片与加载至 MTT S4000 显存中的 BF16 权重张量，证实 **`model.layers.12.input_layernorm.weight` 在磁盘上为正常真值 `0.2471`，而在启用 `expandable_segments:True` 加载入 MUSA 显存后被静默篡改为 `2.102e37`**——表明 `torch_musa 2.11` 的 `expandable_segments:True` 虚拟内存分段扩展分配器在 `vLLM` 多 GB 权重连续加载/切分路径下存在显存页映射/写回损坏 Bug。
- **修复与验收实证**（归档于 [11b_quality_spotcheck.json](../results/s4000_8gpu/phase5_multi_gpu_kv/11b_quality_spotcheck.json) 及离线日志 `phase5_closer/logs/11b_quality_spotcheck_clean.log`）：
  - **操作规范**：在 `MTT S4000 / torch_musa 2.11` 上运行 `vLLM` 加载模型时，**严禁设置 `PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True`**（已同步固化至 `run_11b_quality_spotcheck.py:L149` 警示注释）。
  - **恢复验证**：移除该环境变量后，完全同一套 8 卡 `DP=8 EP=8 + Topo-EPLB + V1 CPU KV Offload` 集群即刻恢复健康，Math/Code（`is_prime(n)` 实现 + `O(√n)` 复杂度与埃氏筛）、English（CPU KV Offload 与 `session-sticky routing`）及 Chinese（`Topo-EPLB` 与 CPU KV Offload 协同收益）**全部 6 会话 × 2 轮输出 100% 语义连贯准确**，同时保持 Turn-2 **`external_prefix_cache_hit_rate = 97.50%`** 与 **`2.81×` TTFT 提速**（`3,169.41 → 1,127.16 ms`）。建议向 `MooreThreads/torch_musa` 提报权重加载校验和对比最小复现 Issue。

---

## `patches/vllm_029_topo_eplb.patch` 上游 PR 拆分提交指南

完整 8 卡实测通过的标准补丁归档于 [patches/vllm_029_topo_eplb.patch](../patches/vllm_029_topo_eplb.patch)（共 **1,582 行**，涉及 **11 个文件**，其中 `base_router.py` Triton Kernel **0 行改动**）。为最大化上游合入成功率，建议按职责拆分为 **2 个独立 PR** 提交：

### 补丁文件变更明细与 PR 归属

| 文件路径（相对 `vllm/`） | 增 / 删行数 | 核心职责 | 归属 PR |
| :--- | :---: | :--- | :---: |
| `vllm/distributed/eplb/policy/topology_aware.py`（新增） | `+773 / -0` | `TopologyAwareEplbPolicy`（跨 Switch 覆盖 + 匈牙利槽位复用）+ `compute_source_aware_logical_maps()` + `estimate_routing_locality()` | **PR-1 (`vllm`)** |
| `vllm/distributed/eplb/eplb_state.py` | `+113 / -7` | 按 Rank 构建 Source-Aware LUT 写入固定 1024 槽缓冲 + 修复 `device.type in ("cuda", "musa")` | **PR-1 (`vllm`)** |
| `vllm/distributed/eplb/policy/__init__.py` | `+6 / -1` | 注册 `EPLB_POLICIES["topology_aware"]` | **PR-1 (`vllm`)** |
| `vllm/config/parallel.py` | `+16 / -3` | 扩展 `EPLBPolicyOption`、新增 `num_domains / use_source_aware_lut / source_aware_lut_width / prefer_self_gpu`（以及 `mccl_all2all` 选项归 PR-2） | **PR-1 / PR-2** |
| `vllm/model_executor/layers/fused_moe/prepare_finalize/mccl_all2all.py`（新增） | `+389 / -0` | 去重 Token 级 P2P `MoEPrepareAndFinalizeMcclAll2All`（`pynccl_comm` 跳过 0 分片 + 零同步窗口遥测） | **PR-2 (`vllm-musa`)** |
| `vllm/model_executor/layers/fused_moe/all2all_utils.py` | `+10 / -0` | 挂载 `make_moe_prepare_and_finalize_mccl_all2all()` | **PR-2 (`vllm-musa`)** |
| `vllm/model_executor/layers/fused_moe/config.py` | `+11 / -0` | 新增 `use_mccl_all2all_kernels` 属性 | **PR-2 (`vllm-musa`)** |
| `vllm/model_executor/layers/fused_moe/prepare_finalize/__init__.py` | `+6 / -0` | 导出 `MoEPrepareAndFinalizeMcclAll2All` | **PR-2 (`vllm-musa`)** |
| `vllm/distributed/device_communicators/cuda_communicator.py` | `+1 / -1` | 将 `"mccl_all2all"` 纳入 `AgRsAll2AllManager` 初始化分支 | **PR-2 (`vllm-musa`)** |
| `vllm/model_executor/layers/fused_moe/experts/triton_moe.py` | `+6 / -1` | 修复 Bug #10：`_use_s4000_unquant_gemv()` 增加 `if expert_map is not None: return False` | **PR-2 (`vllm-musa`)** |
| `vllm/utils/nccl.py` | `+13 / -1` | 修复 Bug #8：新增 MUSA 平台 `libmccl.so` 自动探测 | **PR-2 (`vllm-musa`)** |

### 推荐提交节奏
1. **PR-1（面向 `vllm-project/vllm` 上游，100% 硬件无关）**：
   - 标题：`[EPLB] Add TopologyAwareEplbPolicy and Zero-Kernel-Change Per-Rank Source-Aware LUT`
   - 范围：`topology_aware.py`、`eplb_state.py`、`policy/__init__.py`、`config/parallel.py`（仅 EPLB 配置字段）、顺带修正 `policy/abstract.py:32` Docstring，并附上 `tests/test_topo_eplb.py` + `tests/test_source_aware_router.py` + `benchmarks/phase2/test_vllm_patch_integration.py` 对应单测。
   - 验收卖点：0 行改动 Triton 路由内核，天然支持多 Switch PCIe 与多机 NVLink+IB 拓扑，在 8×S4000 真实 `vllm serve` 中跨 Switch 路由 `-37.2%`、在线重排停顿 `-33.7%`、`C=128` 吞吐 `+5.7%` vs `DefaultEplb`。
2. **PR-2（面向 `vllm-musa` / 摩尔线程开源生态）**：
   - 标题：`[MUSA][MoE-EP] Add deduplicated McclAll2All backend, fix S4000 EP GEMV & libmccl discovery, and add Qwen3-30B-A3B & ERNIE-4.5 tuned configs`
   - 范围：`mccl_all2all.py` 及后端注册文件、`triton_moe.py`（Bug #10 修复）、`utils/nccl.py`（Bug #8 修复）、以及 [configs/vllm_moe/](../configs/vllm_moe/) 11 份 `Qwen3-30B-A3B`（含 `E=16..24,N=768` 与 `E=128,N=96/192`）+ [configs/vllm_moe_ernie45/](../configs/vllm_moe_ernie45/) 2 份 `ERNIE-4.5`（`E=8/10,N=1536`）共 13 份 S4000 Triton 调优配置。
   - **PR-3（极简高合并率补丁 → `vllm-project/vllm` / `vllm-musa`）**：独立提交 [patches/vllm_029_musa_kv_offload_musart.patch](../patches/vllm_029_musa_kv_offload_musart.patch)（Bug #13，2 处 `cudart → musart` 兼容分支，解锁 `4.99×–7.46×` 复访 TTFT），并同步向 `vllm-musa` 提报 Bug #14（MLA `return_softmax_lse`）与 Bug #15（`MusaPlatform` 默认 `block_size=32` 防 `7.51×–42×` 静默 Python 回退）Issue；向 `torch_musa` 提报 5 份附最小复现脚本的 Issue（Bug #3 `grouped_mm` 0-token 脏梯度、Bug #4 `muBLAS` INT32 溢出、Bug #5 `PR #215` MCCL 0 分片 `SIGABRT`、Bug #6 DCP `cudart`/设备名匹配、Bug #7/#9/#11 `RING_LL` 锁定 & Piecewise Graph & Async EPLB 死锁，以及 **Bug #16 `expandable_segments:True` 加载静默损坏显存权重**）。
