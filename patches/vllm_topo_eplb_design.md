# 上游 vLLM PR 设计方案：拓扑感知 EPLB 与源感知副本路由

目标基线版本（已直接对照实机安装的 vLLM 源码逐行核验）：
`vllm 0.29.1.dev0+g98dff2a.d20260924.musa`（`/usr/local/lib/python3.10/dist-packages/vllm/`）。

---

## 1. vLLM 0.29.1 源码根因诊断

### 1.1 `DefaultEplbPolicy` 在单机多 Switch 主机上缺乏拓扑感知，且会将热点专家锁死在单一域内

- **文件**：`vllm/distributed/eplb/policy/default.py`
  - **第 310–319 行**：
    ```python
    if num_groups % num_nodes == 0:
        phy2log_np = cls.rebalance_experts_hierarchical(
            weight_np, num_replicas, num_groups, num_nodes, num_ranks
        )
    else:
        phy2log_np = cls.rebalance_experts_hierarchical(
            weight_np, num_replicas, 1, 1, num_ranks
        )
    ```
- **文件**：`vllm/distributed/eplb/eplb_state.py`，**第 806–807 行**：
  ```python
  num_nodes = get_node_count()
  num_gpus = ep_group.size()
  ```
- **失效模式 A（单机双 PCIe Switch，例如 8×MTT S4000 4+4 拓扑）**：`get_node_count()` 返回 `1`，而 Qwen3-30B-A3B 这类无分组模型的 `num_groups = 1`。因此 `DefaultEplbPolicy` 会退化为面向全部 8 张 GPU 的扁平 LPT 装箱，对 4+4 的 Switch 边界完全无感知。
- **失效模式 B（即便在 `num_nodes > 1` 场景下）**：在 `rebalance_experts_hierarchical`（**第 141–165 行**）中，第 1 步将逻辑专家组**互斥地**划分到不同节点，第 2 步再在各节点内部独立调用 `replicate_experts`。这导致单个热点逻辑专家的所有物理副本都被困在同一个域内，来自其他域并路由至该专家的全部 token 都必须跨越低速域间互联。
- **失效模式 C（权重迁移复用不足）**：`preserve_intragpu_slots`（**第 192–272 行**）仅为 LPT 装箱后恰好落回同一 GPU 编号的专家保留原有槽位。由于同一 Switch 域内各 GPU 在拓扑上完全对称，利用匈牙利算法将虚拟 GPU 槽包与 `old_global_expert_indices` 做最大重叠匹配后再分配物理 GPU 编号，可以在完全不影响负载均衡性的前提下消除大量不必要的跨卡权重拷贝。
- **附带发现的文档注释偏差（Docstring Mismatch）**：`vllm/distributed/eplb/policy/abstract.py:32` 将 `old_global_expert_indices` 的张量形状注释为 `[layers, num_logical_experts]`，但 `eplb_state.py:831` 实际传入的是 `eplb_model_state.physical_to_logical_map.cpu()`，其形状为 `[layers, num_replicas]`（`default.py:219` 同样按 `[layers, num_replicas]` 索引）。提交上游 PR 时应随新策略一并修正该注释。

### 1.2 `BaseRouter` 的全局均匀哈希放大了跨 Switch 流量

- **文件**：`vllm/model_executor/layers/fused_moe/router/base_router.py`，**第 19–62 行**：
  ```python
  KNUTH_MULTIPLIER = 2654435769
  token_idx = (offs // num_active_experts).to(tl.int64)
  hashed = (token_idx * KNUTH_MULTIPLIER) & 0xFFFFFFFF
  replica_idx = hashed % replica_count
  map_index = safe_expert_id * map_slots + replica_idx
  physical_id = tl.load(logical_to_physical_ptr + map_index, ...)
  ```
- **文件**：`vllm/distributed/eplb/eplb_state.py`，**第 1071–1097 行与 1193–1269 行**：
  `compute_logical_maps()` 在每个 EP rank 上生成完全相同的 `logical_to_physical_map` 和 `logical_replica_count`。因此每个 rank 都会在全局所有物理副本间执行均匀哈希，即便同一 Switch 域内已部署本地副本，也会丢弃拓扑局部性并把本可域内消化的流量发往对侧 Switch。

---

## 2. 最小化上游补丁方案

### Patch 1：注册 `TopologyAwareEplbPolicy`

1. **新增** `vllm/distributed/eplb/policy/topology_aware.py`（直接复用 `src/topo_moe_ep/vllm_eplb_topo.py` 中实现 `AbstractEplbPolicy.rebalance_experts` 接口的 `TopologyAwareEplbPolicy`）。
2. **修改** `vllm/config/parallel.py`：
   - **第 39 行**：扩展 `EPLBPolicyOption = Literal["default", "topology_aware"]`。
   - **第 59–100 行（`EPLBConfig`）**：新增以下配置项：
     ```python
     num_topology_domains: int | None = Field(default=None, ge=1)
     source_aware_routing: bool = False
     source_aware_lut_width: int = Field(default=16, ge=2)
     ```
   - **第 104 行（`_validate_eplb_config`）**：在 `use_async=True` 时允许选用 `"topology_aware"`：
     ```python
     if self.use_async and self.policy not in ("default", "topology_aware"):
     ```
3. **修改** `vllm/distributed/eplb/policy/__init__.py`：
   - **第 7–19 行**：导入 `TopologyAwareEplbPolicy`，并在 `EPLB_POLICIES` 中注册 `"topology_aware": TopologyAwareEplbPolicy`。

### Patch 2：基于单 Rank 加权 LUT 的零 Kernel 改动源感知路由

由于 `_eplb_map_and_record_i32_kernel`（`base_router.py:55-61`）执行的查表逻辑为：
```python
replica_idx = hashed % replica_count
physical_id = logical_to_physical_ptr[safe_expert_id * map_slots + replica_idx]
```
并按 `physical_id` 累加物理专家负载（**第 93 行**），随后 `eplb_state.py:771-780` 再通过（保持不变的）`physical_to_logical_map` 将物理负载聚合回逻辑专家负载，因此**无需修改任何 Triton kernel 代码**，即可完整部署带负载均衡本地化上限（Load-Balanced Locality Cap）的源感知路由：

1. **修改** `vllm/distributed/eplb/eplb_state.py`：
   - **第 390–420 行（`add_model`）**：当开启 `eplb_config.source_aware_routing` 时，将 `logical_to_physical_map` 的最后一维分配为 `max(num_redundant_experts + 1, eplb_config.source_aware_lut_width)`。
   - **第 825–832 行（`rearrange`）**：将 `num_domains = eplb_config.num_topology_domains or num_nodes` 传入 `TopologyAwareEplbPolicy.rebalance_experts(...)`。
   - **第 1079–1097 行（`update_mapping`）**、**第 1281–1312 行（`_commit_eplb_maps_for_layer`）**以及 **第 1315–1345 行（`_commit_eplb_maps`）**：
     当 `source_aware_routing=True` 时，将 `compute_logical_maps(src, num_logical_experts)` 替换为 `SourceAwareReplicaMapper.build_vllm_compatible_lut(src, num_logical_experts, ep_rank, ep_size, num_domains, lut_width)`，使每个 rank 各自向其 GPU 常驻的 `logical_to_physical_map` 与 `logical_replica_count` 写入针对本 rank 定制的、总变差最优且负载均衡的副本查找表。
   - **保持不变的系统不变量**：
     - `physical_to_logical_map` 在全部 rank 上保持完全一致 → `rearrange_expert_weights_inplace` 与 `scatter_add_` 负载聚合逻辑（`eplb_state.py:771`）100% 无需改动。
     - 张量形状与 kernel 启动路径完全不变 → CUDA / MUSA Graph 捕获 100% 保持兼容。
     - 运行时路由开销为 **0 条额外指令、0 次额外集合通信**。

### Patch 3（可选后续工作）：原生 `uint32` 阈值判定 Triton Kernel

若需要在不引入 `lut_width` 离散量化误差的前提下支持精确连续溢出概率（例如 `num_redundant_experts` 极小且不便加宽 `lut_width` 的场景），可在 `base_router.py:19-62` 中可选加载按 rank 定制的 `local_thresh_u32`、`local_map`、`remote_map`，并执行无分支判断 `tl.where(hashed < thresh, local_phy, remote_phy)`（参考实现见 `src/topo_moe_ep/source_aware_router.py`）。

---

## 3. 上游 PR 提交前核验清单

1. `pytest tests/test_topo_eplb.py tests/test_source_aware_router.py` 在 CPU 上 100% 通过。
2. `EplbState` 单元测试确认 `physical_to_logical_map` 不变量成立、`rearrange_expert_weights_inplace` 迁移量显著下降，且 `logical_to_physical_map` 形状完全兼容。
3. 8 卡 Qwen3-30B-A3B 端到端精度审计确认：相对 `DefaultEplbPolicy` 与无 EPLB 基线，输出满足 `CosineSimilarity > 0.99999`，且 BF16 `MaxAbsDiff` 保持在有界范围内。
