# Upstream vLLM PR Design: Topology-Aware EPLB & Source-Aware Replica Routing

Target baseline verified directly against installed vLLM version:
`vllm 0.29.1.dev0+g98dff2a.d20260924.musa` (`/usr/local/lib/python3.10/dist-packages/vllm/`).

---

## 1. Root-Cause Diagnosis in vLLM 0.29.1 Source

### 1.1 `DefaultEplbPolicy` is Topology-Blind on Intra-Node Multi-Switch Hosts and Traps Hot Experts Inside a Single Domain

- **File**: `vllm/distributed/eplb/policy/default.py`
  - **Lines 310-319**:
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
  - **File**: `vllm/distributed/eplb/eplb_state.py`, **Lines 806-807**:
    ```python
    num_nodes = get_node_count()
    num_gpus = ep_group.size()
    ```
  - **Failure Mode A (Single-node dual PCIe Switch, e.g., 8x MTT S4000 4+4)**: `get_node_count()` returns `1`, and ungrouped models such as Qwen3-30B-A3B have `num_groups = 1`. Thus `DefaultEplbPolicy` degrades to flat LPT packing across all 8 GPUs without any awareness of the 4+4 switch boundary.
  - **Failure Mode B (Even when `num_nodes > 1`)**: In `rebalance_experts_hierarchical` (**lines 141-165**), Step 1 partitions logical expert groups **disjointly** across nodes, and Step 2 calls `replicate_experts` **independently inside each node**. Consequently, all physical replicas of a hot logical expert are trapped inside a single domain. Every token routed to that expert from other domains must cross the slow inter-domain fabric.
  - **Failure Mode C (Partial migration reuse)**: `preserve_intragpu_slots` (**lines 192-272**) only preserves slots for experts that accidentally landed on the exact same GPU index after LPT packing. Because GPU indices within a switch domain are symmetric, permuting virtual GPU bags via Hungarian maximum-overlap matching against `old_global_expert_indices` eliminates a large fraction of unnecessary inter-GPU weight copies at zero cost to load balance.
  - **Minor Docstring Mismatch Noted**: `vllm/distributed/eplb/policy/abstract.py:32` documents `old_global_expert_indices` as `[layers, num_logical_experts]`, whereas `eplb_state.py:831` actually passes `eplb_model_state.physical_to_logical_map.cpu()` with shape `[layers, num_replicas]` (which `default.py:219` indexes by `[layers, num_replicas]`). The PR should fix this docstring alongside adding the new policy.

### 1.2 `BaseRouter` Uniform Global Hashing Amplifies Cross-Switch Traffic

- **File**: `vllm/model_executor/layers/fused_moe/router/base_router.py`, **Lines 19-62**:
  ```python
  KNUTH_MULTIPLIER = 2654435769
  token_idx = (offs // num_active_experts).to(tl.int64)
  hashed = (token_idx * KNUTH_MULTIPLIER) & 0xFFFFFFFF
  replica_idx = hashed % replica_count
  map_index = safe_expert_id * map_slots + replica_idx
  physical_id = tl.load(logical_to_physical_ptr + map_index, ...)
  ```
- **File**: `vllm/distributed/eplb/eplb_state.py`, **Lines 1071-1097 & 1193-1269**:
  `compute_logical_maps()` generates the exact same `logical_to_physical_map` and `logical_replica_count` on every EP rank. Every rank hashes uniformly over all replicas globally, discarding switch locality even when a local replica exists on the same switch island.

---

## 2. Proposed Minimal Upstream Patch Set

### Patch 1: Register `TopologyAwareEplbPolicy`

1. **Add** `vllm/distributed/eplb/policy/topology_aware.py` (copied directly from `src/topo_moe_ep/vllm_eplb_topo.py`'s `TopologyAwareEplbPolicy` implementing `AbstractEplbPolicy.rebalance_experts`).
2. **Edit** `vllm/config/parallel.py`:
   - **Line 39**: Extend `EPLBPolicyOption = Literal["default", "topology_aware"]`.
   - **Lines 59-100 (`EPLBConfig`)**: Add:
     ```python
     num_topology_domains: int | None = Field(default=None, ge=1)
     source_aware_routing: bool = False
     source_aware_lut_width: int = Field(default=16, ge=2)
     ```
   - **Line 104 (`_validate_eplb_config`)**: Allow `"topology_aware"` under `use_async=True`:
     ```python
     if self.use_async and self.policy not in ("default", "topology_aware"):
     ```
3. **Edit** `vllm/distributed/eplb/policy/__init__.py`:
   - **Lines 7-19**: Import `TopologyAwareEplbPolicy` and register `"topology_aware": TopologyAwareEplbPolicy` in `EPLB_POLICIES`.

### Patch 2: Zero-Kernel-Change Source-Aware Routing via Per-Rank Weighted LUT

Because `_eplb_map_and_record_i32_kernel` (`base_router.py:55-61`) performs:
```python
replica_idx = hashed % replica_count
physical_id = logical_to_physical_ptr[safe_expert_id * map_slots + replica_idx]
```
and records physical load per `physical_id` (**line 93**), which `eplb_state.py:771-780` aggregates back to logical load via `physical_to_logical_map` (unchanged!), **no modification to the Triton kernel is required** to deploy source-aware routing with Load-Balanced Locality Cap:

1. **Edit** `vllm/distributed/eplb/eplb_state.py`:
   - **Lines 390-420 (`add_model`)**: When `eplb_config.source_aware_routing` is enabled, allocate `logical_to_physical_map` with last dimension `max(num_redundant_experts + 1, eplb_config.source_aware_lut_width)`.
   - **Lines 825-832 (`rearrange`)**: Pass `num_domains = eplb_config.num_topology_domains or num_nodes` into `TopologyAwareEplbPolicy.rebalance_experts(...)`.
   - **Lines 1079-1097 (`update_mapping`)**, **1281-1312 (`_commit_eplb_maps_for_layer`)**, and **1315-1345 (`_commit_eplb_maps`)**:
     When `source_aware_routing=True`, replace `compute_logical_maps(src, num_logical_experts)` with `SourceAwareReplicaMapper.build_vllm_compatible_lut(src, num_logical_experts, ep_rank, ep_size, num_domains, lut_width)` so each rank installs its own rank-local, TV-optimal, load-balanced replica table into its GPU-resident `logical_to_physical_map` and `logical_replica_count`.
   - **Invariants Preserved**:
     - `physical_to_logical_map` stays identical across all ranks -> `rearrange_expert_weights_inplace` and `scatter_add_` load aggregation (`eplb_state.py:771`) remain 100% untouched.
     - CUDA / MUSA Graph capture remains 100% intact because tensor shapes and kernel dispatch are completely unchanged.
     - Runtime routing overhead is **0 extra instructions and 0 extra collective calls**.

### Patch 3 (Optional Future Work): Native `uint32` Threshold Triton Kernel

For exact continuous spill probabilities without `lut_width` quantization (e.g., when `num_redundant_experts` is very small and `lut_width` cannot be widened), `base_router.py:19-62` can optionally load per-rank `local_thresh_u32`, `local_map`, `remote_map` and evaluate a branchless `tl.where(hashed < thresh, local_phy, remote_phy)` (reference implementation provided in `src/topo_moe_ep/source_aware_router.py`).

---

## 3. Verification Checklist Before Submitting Upstream PR

1. `pytest tests/test_topo_eplb.py tests/test_source_aware_router.py` passes 100% on CPU.
2. `EplbState` unit test confirms `physical_to_logical_map` invariants, `rearrange_expert_weights_inplace` migration reduction, and `logical_to_physical_map` shape compatibility.
3. End-to-end 8-GPU Qwen3-30B-A3B precision audit confirms `CosineSimilarity > 0.99999` and bounded BF16 `MaxAbsDiff` against `DefaultEplbPolicy` and non-EPLB baseline.
