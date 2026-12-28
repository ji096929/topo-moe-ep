# SPDX-License-Identifier: Apache-2.0
"""8-GPU Qwen3-8B FSDP2 vs 2x4 HSDP & Native Async DCP Audit Engine.

Compares:
  1. 1D FSDP2 (8-way shard across both PCIe 5.0 switches).
  2. 2D HSDP (2x4 mesh: 4-way shard *inside* each fast PCIe 5.0 switch island,
     2-way gradient replication *across* the switch boundary).
  3. PyTorch native Distributed Checkpoint (DCP):
       - Synchronous ``dcp.save`` foreground stall time.
       - Asynchronous ``dcp.async_save`` with ``DefaultStager``
         (``use_pinned_memory=True, use_shared_memory=True,
         use_async_staging=True, use_non_blocking_copy=True``) foreground stall
         vs background flush latency.
  4. Strict 10-step resume loss alignment verification:
       - Continuous 20-step training saving Async DCP at step 10.
       - Fresh model + optimizer reload from checkpoint -> 10 resumed steps.
       - Per-step ``|L_cont[t] - L_resume[t]|`` alignment report.
"""

from __future__ import annotations

import gc
import json
import csv
import math
import os
import shutil
import time
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .moe_ep8_engine import (
    DeviceRuntime,
    Qwen3RMSNorm,
    build_rope_cache,
    export_kineto_trace_and_maybe_exit,
)

try:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from torch.distributed.tensor import DTensor
except ImportError:  # pragma: no cover
    init_device_mesh = None  # type: ignore[assignment]
    MixedPrecisionPolicy = None  # type: ignore[assignment]
    fully_shard = None  # type: ignore[assignment]
    DTensor = None  # type: ignore[assignment]

try:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.filesystem import FileSystemWriter
    from torch.distributed.checkpoint.staging import AsyncStager, DefaultStager, StagingOptions
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_state_dict,
        set_state_dict,
    )
    from torch.distributed.checkpoint.stateful import Stateful
except ImportError:  # pragma: no cover
    dcp = None  # type: ignore[assignment]
    FileSystemWriter = None  # type: ignore[assignment]
    AsyncStager = object  # type: ignore[assignment,misc]
    DefaultStager = None  # type: ignore[assignment]
    StagingOptions = None  # type: ignore[assignment]
    StateDictOptions = None  # type: ignore[assignment]
    get_state_dict = None  # type: ignore[assignment]
    set_state_dict = None  # type: ignore[assignment]
    Stateful = object  # type: ignore[assignment,misc]

from torch.utils.checkpoint import checkpoint as activation_checkpoint


@dataclass
class Qwen3DenseConfig:
    """Exact Qwen3-8B dense transformer architecture parameters."""

    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    vocab_size: int = 151936


class Qwen3DenseMLP(nn.Module):
    def __init__(self, cfg: Qwen3DenseConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3DenseAttention(nn.Module):
    def __init__(self, cfg: Qwen3DenseConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.kv_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seqlen, _ = hidden_states.shape
        q = self.q_norm(
            self.q_proj(hidden_states).view(bsz, seqlen, self.num_heads, self.head_dim)
        ).transpose(1, 2)
        k = self.k_norm(
            self.k_proj(hidden_states).view(bsz, seqlen, self.num_kv_heads, self.head_dim)
        ).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)

        def _rot(t: torch.Tensor) -> torch.Tensor:
            h = t.shape[-1] // 2
            return torch.cat((-t[..., h:], t[..., :h]), dim=-1)

        q = q * cos + _rot(q) * sin
        k = k * cos + _rot(k) * sin
        if self.kv_groups > 1:
            k = k.repeat_interleave(self.kv_groups, dim=1)
            v = v.repeat_interleave(self.kv_groups, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.num_heads * self.head_dim)
        return self.o_proj(out)


class Qwen3DenseDecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen3DenseConfig) -> None:
        super().__init__()
        self.input_layernorm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = Qwen3DenseAttention(cfg)
        self.post_attention_layernorm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = Qwen3DenseMLP(cfg)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), cos, sin
        )
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class Qwen3DenseForCausalLM(nn.Module):
    """Self-contained Qwen3-8B dense model built cleanly for FSDP2 / 2x4 HSDP."""

    def __init__(
        self,
        cfg: Qwen3DenseConfig,
        use_activation_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_activation_checkpointing = use_activation_checkpointing
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen3DenseDecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)]
        )
        self.norm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def init_deterministic_weights(self, seed: int = 1234) -> None:
        """Deterministic initialization identical on every rank prior to sharding."""
        torch.manual_seed(seed)
        std = 0.02
        for name, p in self.named_parameters():
            if "norm" in name:
                nn.init.ones_(p)
            else:
                nn.init.normal_(p, mean=0.0, std=std)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        _, seqlen, _ = x.shape
        cos, sin = build_rope_cache(
            seqlen, self.cfg.head_dim, self.cfg.rope_theta, x.device, x.dtype
        )
        for layer in self.layers:
            if self.use_activation_checkpointing and self.training:
                x = activation_checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x = layer(x, cos, sin)
        h = self.norm(x)
        w = self.lm_head.weight
        # Chunk lm_head along vocab dim (<=65536) to avoid muBLAS BF16 dW GEMM
        # 32-bit byte-offset overflow at N*K*4 >= 2^31 (N >= 131072, K=4096) on MTT S4000.
        if w.shape[0] > 65536 and h.device.type == "musa":
            return torch.cat([F.linear(h, wc) for wc in w.split(65536, dim=0)], dim=-1)
        return self.lm_head(h)


class FsdpAppState(Stateful):  # type: ignore[misc]
    """PyTorch DCP ``Stateful`` wrapper preserving FSDP2/HSDP model & AdamW state."""

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
        self.model = model
        self.optimizer = optimizer

    def state_dict(self) -> dict[str, Any]:
        model_sd, optim_sd = get_state_dict(self.model, self.optimizer)
        return {"model": model_sd, "optimizer": optim_sd}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        set_state_dict(
            self.model,
            self.optimizer,
            model_state_dict=state_dict["model"],
            optim_state_dict=state_dict["optimizer"],
        )


class MusaPinnedAsyncStager(AsyncStager):  # type: ignore[misc]
    """MUSA-native zero-torn-read Async DCP stager with a fixed 512 MiB ring pinned pool.

    Fixes three PyTorch 2.11 + ``torch_musa 2.11`` defects in ``DefaultStager``:
      1. ``torch.cuda._pin_memory_utils`` calls ``torch.cuda.cudart()`` which fails
         with ``AttributeError`` under ``torch_musa`` (which exposes ``musart()``).
      2. Dynamic ``musaHostRegister`` costs ~271 ms / 256 MB (~1.06 s/GB), and
         full-state pinned pre-allocation (~91.56 GiB across 8 ranks for 36L
         Qwen3-8B) exhausts container page-lock/IOMMU limits and freezes ``sshd``.
      3. Missing explicit compute->copy and copy->optimizer.step ``musa.Event``
         barriers allow torn reads when next-step ``optimizer.step()`` mutates
         parameters in-place before D2H staging completes.

    Architecture:
      - Fixed per-rank pinned double-buffer ring pool (default ``2 x 256 MiB =
        512 MiB`` per rank -> ``4.0 GiB`` total across 8 GPUs, constant O(1)
        regardless of model size).
      - Batched streaming D2H DMA (~52 GB/s PCIe 5.0) on a dedicated
        ``copy_stream`` overlapped with multi-threaded pinned->pageable host
        RAM ``memcpy`` into reusable ordinary CPU buffers (990 GiB host RAM).
      - Hardware ``ev_compute_done`` / ``ev_copy_done`` event barriers plus
        ``guard_before_optimizer_step()`` guaranteeing zero Torn Read.
      - In HSDP mode, ranks with ``dp_replicate > 0`` skip redundant D2H staging
        so only ``dp_replicate == 0`` (4 GPUs) perform staging and disk writes.
    """

    def __init__(
        self,
        device: torch.device,
        runtime: DeviceRuntime,
        ring_pool_mb: int = 512,
        num_slots: int = 2,
        memcpy_threads: int = 4,
        skip_staging: bool = False,
    ) -> None:
        self.device = device
        self.runtime = runtime
        self.ring_pool_mb = int(ring_pool_mb)
        self.num_slots = max(int(num_slots), 2)
        self.slot_bytes = (self.ring_pool_mb * 1024 * 1024) // self.num_slots
        self.memcpy_threads = max(int(memcpy_threads), 1)
        self.skip_staging = bool(skip_staging)

        self.copy_stream = runtime.new_stream(device)
        self.ev_compute_done = runtime.new_event(enable_timing=True)
        self.ev_copy_done = runtime.new_event(enable_timing=True)
        self._slot_events = [runtime.new_event() for _ in range(self.num_slots)]
        self._ring_slots: list[torch.Tensor] = []
        self._cpu_cache: dict[str, torch.Tensor] = {}
        self._stage_executor = ThreadPoolExecutor(max_workers=1)
        self._memcpy_executor = ThreadPoolExecutor(max_workers=self.memcpy_threads)
        self._dma_enqueued = threading.Event()
        self._has_pending_copy = False
        self.last_d2h_dma_ms = 0.0
        self.last_stage_total_ms = 0.0
        self.last_ring_flushes = 0
        self.last_staged_bytes = 0

    def _ensure_ring_pool(self) -> None:
        if self._ring_slots or self.skip_staging:
            return
        use_pin = self.runtime.device_type in ("musa", "cuda")
        self._ring_slots = [
            torch.empty((self.slot_bytes,), dtype=torch.uint8, device="cpu", pin_memory=use_pin)
            for _ in range(self.num_slots)
        ]

    def _get_or_alloc_pageable(self, key: str, local: torch.Tensor) -> torch.Tensor:
        buf = self._cpu_cache.get(key)
        if buf is None or buf.shape != local.shape or buf.dtype != local.dtype:
            buf = torch.empty(local.shape, dtype=local.dtype, device="cpu", pin_memory=False)
            self._cpu_cache[key] = buf
        return buf

    def preallocate(self, state_dict: dict[str, Any]) -> float:
        """One-time allocation of fixed 512 MiB pinned ring pool + reusable pageable CPU buffers."""
        t0 = time.perf_counter()
        self._ensure_ring_pool()
        if self.skip_staging:
            return (time.perf_counter() - t0) * 1e3

        def _walk(obj: Any, prefix: str) -> None:
            if DTensor is not None and isinstance(obj, DTensor):
                loc = obj._local_tensor.detach()
                if loc.device.type != "cpu":
                    self._get_or_alloc_pageable(prefix, loc)
            elif isinstance(obj, torch.Tensor):
                if obj.device.type != "cpu":
                    self._get_or_alloc_pageable(prefix, obj.detach())
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    _walk(v, f"{prefix}.{k}")
            elif isinstance(obj, (list, tuple)):
                for i, v in enumerate(obj):
                    _walk(v, f"{prefix}[{i}]")

        _walk(state_dict, "root")
        return (time.perf_counter() - t0) * 1e3

    def stage(self, state_dict: dict[str, Any], **kwargs: Any) -> Future:
        self._ensure_ring_pool()
        compute_stream = self.runtime.current_stream(self.device)
        work_items: list[tuple[torch.Tensor, torch.Tensor]] = []
        total_bytes = 0

        def _offload(obj: Any, prefix: str) -> Any:
            nonlocal total_bytes
            if DTensor is not None and isinstance(obj, DTensor):
                loc = obj._local_tensor.detach()
                if loc.device.type == "cpu":
                    cpu_loc = loc.clone()
                elif self.skip_staging:
                    cpu_loc = self._get_or_alloc_pageable(prefix, loc)
                else:
                    if not loc.is_contiguous():
                        loc = loc.contiguous()
                    cpu_loc = self._get_or_alloc_pageable(prefix, loc)
                    if loc.numel() > 0:
                        work_items.append((loc, cpu_loc))
                        total_bytes += loc.numel() * loc.element_size()
                return DTensor(cpu_loc, obj._spec, requires_grad=False)
            if isinstance(obj, torch.Tensor):
                t = obj.detach()
                if t.device.type == "cpu":
                    return t.clone()
                if self.skip_staging:
                    return self._get_or_alloc_pageable(prefix, t)
                if not t.is_contiguous():
                    t = t.contiguous()
                cpu_t = self._get_or_alloc_pageable(prefix, t)
                if t.numel() > 0:
                    work_items.append((t, cpu_t))
                    total_bytes += t.numel() * t.element_size()
                return cpu_t
            if isinstance(obj, dict):
                return {k: _offload(v, f"{prefix}.{k}") for k, v in obj.items()}
            if isinstance(obj, list):
                return [_offload(v, f"{prefix}[{i}]") for i, v in enumerate(obj)]
            if isinstance(obj, tuple):
                return tuple(_offload(v, f"{prefix}[{i}]") for i, v in enumerate(obj))
            return obj

        staged = _offload(state_dict, "root")
        self.last_staged_bytes = total_bytes

        if self.skip_staging or not work_items:
            self._has_pending_copy = False
            self._dma_enqueued.set()
            fut: Future = Future()
            fut.set_result(staged)
            return fut

        if self.ev_compute_done is not None and compute_stream is not None:
            self.ev_compute_done.record(compute_stream)
        self._dma_enqueued.clear()
        self._has_pending_copy = True
        dev_idx = self.device.index if self.device.index is not None else 0

        def _drain_slot(
            ev: Any,
            pinned_slot: torch.Tensor,
            slices: list[tuple[torch.Tensor, int, int]],
        ) -> None:
            if self.runtime.device_type in ("musa", "cuda"):
                self.runtime.set_device(dev_idx)
            if ev is not None:
                ev.synchronize()
            for cpu_u8_slice, off, nbytes in slices:
                cpu_u8_slice.copy_(pinned_slot[off : off + nbytes])

        def _ring_pump() -> Any:
            t_pump0 = time.perf_counter()
            if self.runtime.device_type in ("musa", "cuda"):
                self.runtime.set_device(dev_idx)

            batches: list[list[tuple[torch.Tensor, torch.Tensor, int, int]]] = []
            cur_batch: list[tuple[torch.Tensor, torch.Tensor, int, int]] = []
            cur_off = 0
            slot_cap = self.slot_bytes
            for gpu_t, cpu_t in work_items:
                g_u8 = gpu_t.reshape(-1).view(torch.uint8)
                c_u8 = cpu_t.reshape(-1).view(torch.uint8)
                n_tot = int(g_u8.numel())
                pos = 0
                while pos < n_tot:
                    avail = slot_cap - cur_off
                    if avail <= 0:
                        batches.append(cur_batch)
                        cur_batch = []
                        cur_off = 0
                        avail = slot_cap
                    take = min(n_tot - pos, avail)
                    cur_batch.append(
                        (g_u8[pos : pos + take], c_u8[pos : pos + take], cur_off, take)
                    )
                    cur_off += take
                    pos += take
            if cur_batch:
                batches.append(cur_batch)

            slot_futs: list[Future | None] = [None] * self.num_slots
            if self.ev_compute_done is not None and self.copy_stream is not None:
                self.copy_stream.wait_event(self.ev_compute_done)

            for b_idx, batch in enumerate(batches):
                s = b_idx % self.num_slots
                prev_f = slot_futs[s]
                if prev_f is not None:
                    prev_f.result()
                pinned_slot = self._ring_slots[s]
                ev = self._slot_events[s]
                cpu_slices: list[tuple[torch.Tensor, int, int]] = []
                with self.runtime.stream_context(self.copy_stream):
                    for g_slice, c_slice, off, nbytes in batch:
                        pinned_slot[off : off + nbytes].copy_(g_slice, non_blocking=True)
                        cpu_slices.append((c_slice, off, nbytes))
                    if ev is not None and self.copy_stream is not None:
                        ev.record(self.copy_stream)
                slot_futs[s] = self._memcpy_executor.submit(_drain_slot, ev, pinned_slot, cpu_slices)

            with self.runtime.stream_context(self.copy_stream):
                if self.ev_copy_done is not None and self.copy_stream is not None:
                    self.ev_copy_done.record(self.copy_stream)
            self._dma_enqueued.set()

            for f in slot_futs:
                if f is not None:
                    f.result()
            if self.ev_copy_done is not None:
                self.ev_copy_done.synchronize()
                if self.ev_compute_done is not None:
                    try:
                        self.last_d2h_dma_ms = float(
                            self.ev_compute_done.elapsed_time(self.ev_copy_done)
                        )
                    except Exception:
                        self.last_d2h_dma_ms = 0.0
            self.last_ring_flushes = len(batches)
            self.last_stage_total_ms = (time.perf_counter() - t_pump0) * 1e3
            return staged

        return self._stage_executor.submit(_ring_pump)

    def guard_before_optimizer_step(self) -> None:
        """GPU-side stream wait ensuring D2H DMA finishes before in-place AdamW mutation."""
        if self._has_pending_copy:
            self._dma_enqueued.wait()
            compute_stream = self.runtime.current_stream(self.device)
            if self.ev_copy_done is not None and compute_stream is not None:
                compute_stream.wait_event(self.ev_copy_done)
            self._has_pending_copy = False

    def close(self) -> None:
        self._stage_executor.shutdown(wait=True)
        self._memcpy_executor.shutdown(wait=True)
        self._ring_slots.clear()
        self._cpu_cache.clear()


def build_sharded_qwen8b(
    cfg: Qwen3DenseConfig,
    parallel_mode: str,
    runtime: DeviceRuntime,
    device: torch.device,
    world_size: int,
    seed: int = 1234,
    lr: float = 1e-4,
    activation_checkpointing: bool = True,
    param_dtype: torch.dtype = torch.bfloat16,
) -> tuple[nn.Module, torch.optim.Optimizer]:
    """Instantiate Qwen3-8B and apply 1D FSDP2 or 2x4 HSDP via ``fully_shard``."""
    def _init_mod_deterministic(mod: nn.Module, mod_seed: int) -> None:
        mod.to_empty(device=device)
        gen = torch.Generator(device=device)
        gen.manual_seed(mod_seed)
        with torch.no_grad():
            for name, p in mod.named_parameters():
                if "norm" in name:
                    p.fill_(1.0)
                else:
                    p.normal_(0.0, 0.02, generator=gen)

    if dist.is_initialized() and world_size > 1:
        if fully_shard is None or init_device_mesh is None:
            raise RuntimeError("PyTorch FSDP2 (fully_shard & init_device_mesh) is unavailable")
        if parallel_mode == "fsdp2":
            mesh = init_device_mesh(
                runtime.device_type, (world_size,), mesh_dim_names=("dp_shard",)
            )
        elif parallel_mode == "hsdp_2x4":
            if world_size % 2 != 0 or world_size < 2:
                raise ValueError(f"hsdp_2x4 requires even world_size >= 2, got {world_size}")
            mesh = init_device_mesh(
                runtime.device_type,
                (2, world_size // 2),
                mesh_dim_names=("dp_replicate", "dp_shard"),
            )
        else:
            raise ValueError(f"Unknown parallel_mode: {parallel_mode!r}")

        mp_policy = MixedPrecisionPolicy(
            param_dtype=param_dtype,
            reduce_dtype=torch.float32,
        )
        # Layer-by-layer meta -> device init -> fully_shard avoids 33 GB pre-shard VRAM spike
        with torch.device("meta"):
            model = Qwen3DenseForCausalLM(
                cfg, use_activation_checkpointing=activation_checkpointing
            )
        for idx, layer in enumerate(model.layers):
            _init_mod_deterministic(layer, seed + idx + 1)
            fully_shard(layer, mesh=mesh, mp_policy=mp_policy)
        _init_mod_deterministic(model.embed_tokens, seed + 1000)
        _init_mod_deterministic(model.norm, seed + 1001)
        _init_mod_deterministic(model.lm_head, seed + 1002)
        fully_shard(model, mesh=mesh, mp_policy=mp_policy)
    else:
        model = Qwen3DenseForCausalLM(
            cfg, use_activation_checkpointing=activation_checkpointing
        )
        model.init_deterministic_weights(seed=seed)
        model = model.to(device)
        model = model.to(dtype=param_dtype)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, foreach=False
    )
    return model, optimizer


def deterministic_batch(
    step_idx: int,
    rank: int,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic per-(step, rank) token batch so resumed runs see identical inputs."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(900000 + step_idx * 1009 + rank * 37)
    tokens = torch.randint(0, vocab_size, (batch_size, seq_len + 1), generator=gen)
    return tokens[:, :-1].to(device), tokens[:, 1:].to(device)


@dataclass
class FsdpDcpAuditReport:
    parallel_mode: str
    world_size: int
    num_layers: int
    total_params: int
    gemm_params: int
    batch_size_per_rank: int
    seq_len: int
    mean_step_ms: float
    tokens_per_sec: float
    achieved_tflops_per_gpu: float
    mfu_100tf_pct: float
    mfu_76_26tf_pct: float
    peak_mem_allocated_gb: float
    peak_mem_reserved_gb: float
    sync_dcp_ckpt_gb: float
    sync_dcp_stall_ms: float
    async_dcp_stager_type: str
    async_dcp_prealloc_ms: float
    async_dcp_foreground_stall_ms: float
    async_dcp_d2h_dma_ms: float
    step_after_ckpt_ms: float
    async_dcp_effective_stall_ms: float
    async_dcp_total_flush_ms: float
    stall_reduction_ratio: float
    effective_stall_reduction_ratio: float
    native_default_writer_error: str
    native_default_stager_pinned_error: str
    native_unpinned_stager_audit: dict[str, Any]
    continuous_losses: list[float]
    resumed_losses: list[float]
    resume_per_step_abs_diff: list[float]
    resume_max_abs_diff: float
    resume_aligned: bool
    step_times_ms: list[float]


def run_fsdp_dcp_audit(
    parallel_mode: str,
    cfg: Qwen3DenseConfig,
    runtime: DeviceRuntime,
    rank: int,
    world_size: int,
    device: torch.device,
    ckpt_root: str,
    batch_size: int = 2,
    seq_len: int = 512,
    total_steps: int = 20,
    ckpt_step: int = 10,
    warmup_steps: int = 3,
    activation_checkpointing: bool = True,
    loss_tol: float = 1e-5,
    run_native_bug_audit: bool = False,
    writer_threads: int = 4,
) -> FsdpDcpAuditReport:
    """Run full FSDP2 / 2x4 HSDP throughput + Sync vs Async DefaultStager DCP + 10-step resume audit."""
    if dcp is None:
        raise RuntimeError("torch.distributed.checkpoint is unavailable")

    def _cleanup_dir(path: str) -> None:
        if dist.is_initialized():
            dist.barrier()
        if rank == 0 and os.path.exists(path):
            shutil.rmtree(path, ignore_errors=True)
        if dist.is_initialized():
            dist.barrier()

    def _release_gpu_memory(tag: str) -> None:
        gc.collect()
        if runtime.device_type == "musa":
            torch.musa.synchronize()
            torch.musa.empty_cache()
            alloc_gb = torch.musa.memory_allocated(device) / (1024**3)
            if rank == 0:
                print(f"  [Progress {parallel_mode}] After {tag} cleanup: torch_alloc={alloc_gb:.2f} GiB", flush=True)
        elif runtime.device_type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    def _dir_size_gb(path: str) -> float:
        total_b = 0
        if os.path.isdir(path):
            for root_p, _, files in os.walk(path):
                for fn in files:
                    fp = os.path.join(root_p, fn)
                    if os.path.isfile(fp):
                        total_b += os.path.getsize(fp)
        return total_b / (1024**3)

    sync_dir = os.path.join(ckpt_root, f"{parallel_mode}_sync")
    async_dir = os.path.join(ckpt_root, f"{parallel_mode}_async")
    native_err_dir = os.path.join(ckpt_root, f"{parallel_mode}_native_probe")
    native_unpinned_dir = os.path.join(ckpt_root, f"{parallel_mode}_native_unpinned")
    if rank == 0:
        for path in (sync_dir, async_dir, native_err_dir, native_unpinned_dir):
            if os.path.exists(path):
                shutil.rmtree(path)
        os.makedirs(sync_dir, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    model, optimizer = build_sharded_qwen8b(
        cfg=cfg,
        parallel_mode=parallel_mode,
        runtime=runtime,
        device=device,
        world_size=world_size,
        seed=1234,
        activation_checkpointing=activation_checkpointing,
    )
    app_state = FsdpAppState(model, optimizer)
    total_params = sum(p.numel() for p in model.parameters())
    embed_params = cfg.vocab_size * cfg.hidden_size
    gemm_params = total_params - embed_params

    # 1. Measure baseline Sync DCP stall once before the 20-step deterministic run
    def _one_step(
        m: nn.Module,
        opt: torch.optim.Optimizer,
        step_i: int,
        stager_guard: MusaPinnedAsyncStager | None = None,
    ) -> float:
        x_ids, y_ids = deterministic_batch(
            step_i, rank, batch_size, seq_len, cfg.vocab_size, device
        )
        opt.zero_grad(set_to_none=True)
        logits = m(x_ids)
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size).float(), y_ids.reshape(-1))
        loss.backward()
        if stager_guard is not None:
            stager_guard.guard_before_optimizer_step()
        opt.step()
        val = loss.detach().clone()
        if dist.is_initialized():
            dist.all_reduce(val, op=dist.ReduceOp.AVG)
        return float(val.item())

    # Warmup (using negative step indices so main 0..total_steps-1 trajectory stays clean)
    for w in range(warmup_steps):
        _one_step(model, optimizer, -100 - w)
    runtime.synchronize()
    if dist.is_initialized():
        dist.barrier()

    native_default_writer_error = "not_probed"
    native_default_stager_pinned_error = "not_probed"
    native_unpinned_audit: dict[str, Any] = {}

    if run_native_bug_audit:
        # Probe A: Default FileSystemWriter (thread_count=1) on MUSA
        if rank == 0:
            os.makedirs(native_err_dir, exist_ok=True)
        if dist.is_initialized():
            dist.barrier()
        try:
            dcp.save(state_dict={"app": app_state}, checkpoint_id=native_err_dir)
            native_default_writer_error = "PASSED_UNEXPECTEDLY"
        except BaseException as e:
            native_default_writer_error = f"{type(e).__name__}: {str(e)[:320]}"
        _cleanup_dir(native_err_dir)
        if rank == 0:
            print(f"  [Progress {parallel_mode}] Probe A captured: {native_default_writer_error.splitlines()[0]}", flush=True)

        # Probe B: Native DefaultStager(use_pinned_memory=True, use_async_staging=True)
        if rank == 0:
            os.makedirs(native_err_dir, exist_ok=True)
        if dist.is_initialized():
            dist.barrier()
        nat_stager = DefaultStager(
            StagingOptions(
                use_pinned_memory=True,
                use_shared_memory=True,
                use_async_staging=True,
                use_non_blocking_copy=True,
            )
        )
        try:
            fut_probe = dcp.async_save(
                state_dict={"app": app_state},
                storage_writer=FileSystemWriter(native_err_dir, thread_count=writer_threads),
                async_stager=nat_stager,
            )
            if hasattr(fut_probe, "upload_completion"):
                fut_probe.upload_completion.result()
            else:
                fut_probe.result()
            native_default_stager_pinned_error = "PASSED"
        except BaseException as e:
            native_default_stager_pinned_error = f"{type(e).__name__}: {str(e)[:320]}"
        finally:
            nat_stager.close()
        _cleanup_dir(native_err_dir)
        if rank == 0:
            print(f"  [Progress {parallel_mode}] Probe B captured: {native_default_stager_pinned_error.splitlines()[0]}", flush=True)

    t_sync0 = time.perf_counter()
    dcp.save(
        state_dict={"app": app_state},
        storage_writer=FileSystemWriter(sync_dir, thread_count=writer_threads),
    )
    runtime.synchronize()
    if dist.is_initialized():
        dist.barrier()
    sync_dcp_stall_ms = (time.perf_counter() - t_sync0) * 1e3
    sync_dcp_ckpt_gb = _dir_size_gb(sync_dir) if rank == 0 else 0.0
    if rank == 0:
        print(f"  [Progress {parallel_mode}] Sync DCP done: {sync_dcp_stall_ms:.1f} ms ({sync_dcp_ckpt_gb:.2f} GB)", flush=True)
    # Immediately release /dev/shm so disk usage stays bounded
    _cleanup_dir(sync_dir)

    # Probe C (optional): Degraded Native DefaultStager(use_pinned_memory=False, use_async_staging=True)
    # without staging_completion guard to test real Torn-Read / slow pageable staging on 36L Qwen3-8B
    if run_native_bug_audit:
        if rank == 0:
            os.makedirs(native_unpinned_dir, exist_ok=True)
        if dist.is_initialized():
            dist.barrier()
        unpinned_stager = DefaultStager(
            StagingOptions(
                use_pinned_memory=False,
                use_shared_memory=True,
                use_async_staging=True,
                use_non_blocking_copy=True,
            )
        )
        runtime.synchronize()
        if dist.is_initialized():
            dist.barrier()
        tu0 = time.perf_counter()
        fut_u = dcp.async_save(
            state_dict={"app": app_state},
            storage_writer=FileSystemWriter(native_unpinned_dir, thread_count=writer_threads),
            async_stager=unpinned_stager,
        )
        u_fg_ms = (time.perf_counter() - tu0) * 1e3
        u_stage_done_now = fut_u.staging_completion.done() if hasattr(fut_u, "staging_completion") else True
        # Immediately run 3 training steps (in-place AdamW mutation!) while unpinned staging runs
        u_cont = [_one_step(model, optimizer, 500 + k) for k in range(3)]
        if hasattr(fut_u, "staging_completion"):
            fut_u.staging_completion.result()
            u_stage_ms = (time.perf_counter() - tu0) * 1e3
        else:
            u_stage_ms = u_fg_ms
        if hasattr(fut_u, "upload_completion"):
            fut_u.upload_completion.result()
        else:
            fut_u.result()
        u_flush_ms = (time.perf_counter() - tu0) * 1e3
        unpinned_stager.close()
        if dist.is_initialized():
            dist.barrier()
        # Reload and compare 3 steps to detect Torn Read!
        del model, optimizer, app_state
        if runtime.device_type == "musa":
            torch.musa.empty_cache()
        m_u, opt_u = build_sharded_qwen8b(
            cfg=cfg,
            parallel_mode=parallel_mode,
            runtime=runtime,
            device=device,
            world_size=world_size,
            seed=8888,
            activation_checkpointing=activation_checkpointing,
        )
        dcp.load(state_dict={"app": FsdpAppState(m_u, opt_u)}, checkpoint_id=native_unpinned_dir)
        if dist.is_initialized():
            dist.barrier()
        u_res = [_one_step(m_u, opt_u, 500 + k) for k in range(3)]
        u_diffs = [abs(a - b) for a, b in zip(u_cont, u_res)]
        native_unpinned_audit = {
            "fg_trigger_ms": round(u_fg_ms, 3),
            "staging_done_immediately": bool(u_stage_done_now),
            "staging_completion_ms": round(u_stage_ms, 3),
            "total_flush_ms": round(u_flush_ms, 3),
            "cont_losses": [round(x, 6) for x in u_cont],
            "resumed_losses": [round(x, 6) for x in u_res],
            "per_step_abs_diff": [round(x, 7) for x in u_diffs],
            "max_abs_diff": round(max(u_diffs), 7),
            "torn_read_detected": bool(max(u_diffs) > loss_tol),
        }
        if rank == 0:
            print(f"  [Progress {parallel_mode}] Probe C (unpinned) done: {native_unpinned_audit}", flush=True)
        del m_u, opt_u
        _cleanup_dir(native_unpinned_dir)
        _release_gpu_memory("probe_c")
        model, optimizer = build_sharded_qwen8b(
            cfg=cfg,
            parallel_mode=parallel_mode,
            runtime=runtime,
            device=device,
            world_size=world_size,
            seed=1234,
            activation_checkpointing=activation_checkpointing,
        )
        app_state = FsdpAppState(model, optimizer)
        for w in range(warmup_steps):
            _one_step(model, optimizer, -200 - w)
        runtime.synchronize()
        if dist.is_initialized():
            dist.barrier()

    if rank == 0:
        os.makedirs(async_dir, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    hsdp_skip_stage = (parallel_mode == "hsdp_2x4") and (rank >= world_size // 2)
    stager = MusaPinnedAsyncStager(
        device=device,
        runtime=runtime,
        ring_pool_mb=512,
        num_slots=2,
        memcpy_threads=4,
        skip_staging=hsdp_skip_stage,
    )
    prealloc_ms = stager.preallocate({"app": app_state.state_dict()})
    if rank == 0:
        print(f"  [Progress {parallel_mode}] 512 MiB Ring Pinned Pool + pageable cache ready: {prealloc_ms:.1f} ms; starting 20-step loop", flush=True)
    if runtime.device_type == "musa":
        torch.musa.reset_peak_memory_stats(device)
    elif runtime.device_type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    async_future: Any = None
    async_start_t = 0.0
    async_fg_stall_ms = 0.0
    async_total_flush_ms = 0.0
    step_after_ckpt_ms = 0.0

    continuous_losses: list[float] = []
    step_times_ms: list[float] = []
    all_step_times_ms: list[float] = []

    for step_idx in range(total_steps):
        runtime.synchronize()
        t0 = time.perf_counter()
        loss_val = _one_step(model, optimizer, step_idx, stager_guard=stager)
        runtime.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1e3
        continuous_losses.append(loss_val)
        all_step_times_ms.append(round(dt_ms, 3))
        if step_idx == ckpt_step:
            step_after_ckpt_ms = dt_ms
        elif step_idx != ckpt_step - 1:
            step_times_ms.append(dt_ms)

        if step_idx == ckpt_step - 1:
            async_start_t = time.perf_counter()
            async_future = dcp.async_save(
                state_dict={"app": app_state},
                storage_writer=FileSystemWriter(async_dir, thread_count=writer_threads),
                async_stager=stager,
            )
            async_fg_stall_ms = (time.perf_counter() - async_start_t) * 1e3

    # Wait for Async DCP background flush to finish
    if async_future is not None:
        if hasattr(async_future, "upload_completion"):
            async_future.upload_completion.result()
        else:
            async_future.result()
        async_total_flush_ms = (time.perf_counter() - async_start_t) * 1e3
    if dist.is_initialized():
        dist.barrier()

    if rank == 0:
        print(
            f"  [Progress {parallel_mode}] RingPool AsyncDCP done: fg={async_fg_stall_ms:.2f}ms, "
            f"dma={stager.last_d2h_dma_ms:.1f}ms, ring_pump={stager.last_stage_total_ms:.1f}ms "
            f"({stager.last_staged_bytes/(1024**3):.2f} GiB/rank, {stager.last_ring_flushes} flushes), "
            f"total_flush={async_total_flush_ms:.1f}ms",
            flush=True,
        )
    peak_alloc_gb = (
        torch.musa.max_memory_allocated(device) / (1024**3)
        if runtime.device_type == "musa"
        else (torch.cuda.max_memory_allocated(device) / (1024**3) if runtime.device_type == "cuda" else 0.0)
    )
    peak_res_gb = (
        torch.musa.max_memory_reserved(device) / (1024**3)
        if runtime.device_type == "musa"
        else (torch.cuda.max_memory_reserved(device) / (1024**3) if runtime.device_type == "cuda" else 0.0)
    )
    d2h_dma_ms = stager.last_d2h_dma_ms
    stager.close()

    # 2. Resume from async checkpoint and run steps [ckpt_step .. total_steps-1]
    del model, optimizer, app_state, async_future
    _release_gpu_memory("20step_before_resume")

    resumed_model, resumed_opt = build_sharded_qwen8b(
        cfg=cfg,
        parallel_mode=parallel_mode,
        runtime=runtime,
        device=device,
        world_size=world_size,
        seed=9999,  # intentionally different initial seed to prove checkpoint reload works!
        activation_checkpointing=activation_checkpointing,
    )
    resumed_state = FsdpAppState(resumed_model, resumed_opt)
    dcp.load(state_dict={"app": resumed_state}, checkpoint_id=async_dir)
    if dist.is_initialized():
        dist.barrier()

    resumed_losses: list[float] = []
    for step_idx in range(ckpt_step, total_steps):
        loss_val = _one_step(resumed_model, resumed_opt, step_idx)
        resumed_losses.append(loss_val)

    del resumed_model, resumed_opt, resumed_state
    _cleanup_dir(async_dir)
    _release_gpu_memory("resume_done")

    cont_tail = continuous_losses[ckpt_step:total_steps]
    diffs = [abs(a - b) for a, b in zip(cont_tail, resumed_losses)]
    max_diff = max(diffs) if diffs else 0.0
    mean_step_ms = sum(step_times_ms) / max(len(step_times_ms), 1)
    tokens_per_step = world_size * batch_size * seq_len
    tokens_per_sec = tokens_per_step / (mean_step_ms / 1e3) if mean_step_ms > 0 else 0.0
    # Standard PaLM/Megatron-LM MFU: 6 * N_gemm + 12 * L * (H_q * head_dim) * S FLOPs/token
    flops_per_token = 6.0 * gemm_params + 12.0 * cfg.num_hidden_layers * (cfg.num_attention_heads * cfg.head_dim) * seq_len
    achieved_tflops_per_gpu = (tokens_per_sec / max(world_size, 1)) * flops_per_token / 1e12
    mfu_100tf = achieved_tflops_per_gpu / 100.0 * 100.0
    mfu_76_26tf = achieved_tflops_per_gpu / 76.26 * 100.0
    effective_stall_ms = async_fg_stall_ms + max(0.0, step_after_ckpt_ms - mean_step_ms)
    stall_reduction = sync_dcp_stall_ms / max(async_fg_stall_ms, 1e-6)
    effective_stall_reduction = sync_dcp_stall_ms / max(effective_stall_ms, 1e-6)

    return FsdpDcpAuditReport(
        parallel_mode=parallel_mode,
        world_size=world_size,
        num_layers=cfg.num_hidden_layers,
        total_params=total_params,
        gemm_params=gemm_params,
        batch_size_per_rank=batch_size,
        seq_len=seq_len,
        mean_step_ms=round(mean_step_ms, 3),
        tokens_per_sec=round(tokens_per_sec, 1),
        achieved_tflops_per_gpu=round(achieved_tflops_per_gpu, 3),
        mfu_100tf_pct=round(mfu_100tf, 2),
        mfu_76_26tf_pct=round(mfu_76_26tf, 2),
        peak_mem_allocated_gb=round(peak_alloc_gb, 3),
        peak_mem_reserved_gb=round(peak_res_gb, 3),
        sync_dcp_ckpt_gb=round(sync_dcp_ckpt_gb, 3),
        sync_dcp_stall_ms=round(sync_dcp_stall_ms, 3),
        async_dcp_stager_type="MusaPinnedAsyncStager(512MiB_ring_pinned_pool+musa_event_guard)",
        async_dcp_prealloc_ms=round(prealloc_ms, 3),
        async_dcp_foreground_stall_ms=round(async_fg_stall_ms, 3),
        async_dcp_d2h_dma_ms=round(d2h_dma_ms, 3),
        step_after_ckpt_ms=round(step_after_ckpt_ms, 3),
        async_dcp_effective_stall_ms=round(effective_stall_ms, 3),
        async_dcp_total_flush_ms=round(async_total_flush_ms, 3),
        stall_reduction_ratio=round(stall_reduction, 3),
        effective_stall_reduction_ratio=round(effective_stall_reduction, 3),
        native_default_writer_error=native_default_writer_error,
        native_default_stager_pinned_error=native_default_stager_pinned_error,
        native_unpinned_stager_audit=native_unpinned_audit,
        continuous_losses=[round(x, 6) for x in continuous_losses],
        resumed_losses=[round(x, 6) for x in resumed_losses],
        resume_per_step_abs_diff=[round(x, 7) for x in diffs],
        resume_max_abs_diff=round(max_diff, 7),
        resume_aligned=(max_diff <= loss_tol),
        step_times_ms=all_step_times_ms,
    )


def profile_fsdp_steady_state(
    parallel_mode: str,
    cfg: Qwen3DenseConfig,
    runtime: DeviceRuntime,
    rank: int,
    world_size: int,
    device: torch.device,
    trace_gz_path: str,
    batch_size: int = 2,
    seq_len: int = 512,
    warmup_steps: int = 3,
    active_steps: int = 2,
    activation_checkpointing: bool = True,
) -> None:
    """Capture 2-step steady-state Perfetto trace for FSDP2 or 2x4 HSDP and exit safely."""
    model, optimizer = build_sharded_qwen8b(
        cfg=cfg,
        parallel_mode=parallel_mode,
        runtime=runtime,
        device=device,
        world_size=world_size,
        seed=1234,
        activation_checkpointing=activation_checkpointing,
    )
    step_counter = [0]

    def _step() -> None:
        i = step_counter[0]
        step_counter[0] += 1
        x_ids, y_ids = deterministic_batch(i, rank, batch_size, seq_len, cfg.vocab_size, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_ids)
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size).float(), y_ids.reshape(-1))
        loss.backward()
        optimizer.step()

    for _ in range(warmup_steps):
        _step()
    export_kineto_trace_and_maybe_exit(
        step_fn=_step,
        runtime=runtime,
        trace_dir=os.path.dirname(trace_gz_path) or ".",
        tag=f"qwen8b_{parallel_mode}",
        rank=rank,
        active_steps=active_steps,
        safe_exit=True,
        exact_gz_path=trace_gz_path,
    )


def save_audit_reports(reports: list[FsdpDcpAuditReport], out_json: str, out_csv: str | None = None) -> None:
    out_dir = os.path.dirname(out_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in reports], f, indent=2)
    if out_csv is None:
        out_csv = out_json[:-5] + ".csv" if out_json.endswith(".json") else out_json + ".csv"
    csv_fields = [
        "parallel_mode", "world_size", "num_layers", "total_params", "gemm_params",
        "batch_size_per_rank", "seq_len", "mean_step_ms", "tokens_per_sec",
        "achieved_tflops_per_gpu", "mfu_100tf_pct", "mfu_76_26tf_pct",
        "peak_mem_allocated_gb", "peak_mem_reserved_gb", "sync_dcp_ckpt_gb",
        "sync_dcp_stall_ms", "async_dcp_stager_type", "async_dcp_prealloc_ms",
        "async_dcp_foreground_stall_ms", "async_dcp_d2h_dma_ms",
        "step_after_ckpt_ms", "async_dcp_effective_stall_ms",
        "async_dcp_total_flush_ms", "stall_reduction_ratio",
        "effective_stall_reduction_ratio", "resume_max_abs_diff", "resume_aligned",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in reports:
            d = asdict(r)
            w.writerow({k: d[k] for k in csv_fields})
