# SPDX-License-Identifier: Apache-2.0
"""Host RAM L2 KV Cache Offload Engine with Bounded Pinned Ring Buffer Staging.

Designed for multi-GPU MTT S4000 (MUSA), CUDA, and CPU environments with large
pageable host RAM (e.g., 985 GiB host DDR5) and strict container page-lock /
IOMMU limits:

  1. ``PinnedRingBuffer`` enforces a hard per-GPU pinned memory ceiling
     (default 256 MiB, hard cap <= 512 MiB per GPU, O(1) independent of L2
     pool size) to completely prevent the container IOMMU / ``sshd`` freeze
     observed when registering large host memory regions via
     ``musaHostRegister``.
  2. ``HostL2KVCachePool`` stores KV blocks in ordinary pageable host RAM
     (``pin_memory=False``) indexed by deterministic SHA-256 prefix hash with
     O(1) LRU eviction and strict byte-budget enforcement.
  3. Three execution paths are supported with bitwise-identical KV transfer
     (``MaxAbsDiff == 0.0``):
       - ``offload_sync`` / ``restore_sync``: chunked synchronous D2H / H2D
         through the fixed pinned ring buffer.
       - ``restore_async_layer_pipelined``: multi-slot pinned staging on a
         dedicated accelerator copy stream overlapping layer ``l + 1`` H2D
         restore with layer ``l`` real attention + MLP/MoE suffix compute,
         guarded by explicit per-slot and per-layer stream events.
  4. Analytical roofline model (``compute_kv_bytes_per_token``,
     ``compute_prefill_flops``, ``estimate_crossover_tokens``) for
     ``Qwen3-8B`` and ``Qwen3-30B-A3B``.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .moe_ep8_engine import DeviceRuntime, Qwen3RMSNorm, build_rope_cache

HARD_MAX_PINNED_MB: int = 512
_PARALLEL_MEMCPY_THRESHOLD_BYTES: int = 4 * 1024 * 1024  # 4 MiB


# ---------------------------------------------------------------------------
# Model KV Geometry & Analytical Roofline Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelKVSpec:
    """Exact Transformer / MoE KV cache and compute geometry."""

    name: str
    num_layers: int
    hidden_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    dtype_bytes: int = 2  # BF16 / FP16
    is_moe: bool = False
    num_experts: int = 1
    top_k: int = 1
    local_experts_per_gpu: int = 1
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0


QWEN3_8B_KV_SPEC = ModelKVSpec(
    name="qwen3_8b",
    num_layers=36,
    hidden_size=4096,
    num_q_heads=32,
    num_kv_heads=8,
    head_dim=128,
    intermediate_size=12288,
    dtype_bytes=2,
    is_moe=False,
    num_experts=1,
    top_k=1,
    local_experts_per_gpu=1,
)

QWEN3_30B_A3B_KV_SPEC = ModelKVSpec(
    name="qwen3_30b_a3b",
    num_layers=48,
    hidden_size=2048,
    num_q_heads=32,
    num_kv_heads=4,
    head_dim=128,
    intermediate_size=768,
    dtype_bytes=2,
    is_moe=True,
    num_experts=128,
    top_k=8,
    local_experts_per_gpu=16,  # EP=8: 128 / 8 = 16 local experts per GPU
)

MODEL_KV_SPECS: dict[str, ModelKVSpec] = {
    "qwen3_8b": QWEN3_8B_KV_SPEC,
    "8b": QWEN3_8B_KV_SPEC,
    "qwen3_30b_a3b": QWEN3_30B_A3B_KV_SPEC,
    "30b_a3b": QWEN3_30B_A3B_KV_SPEC,
}


def get_model_kv_spec(
    name: str,
    num_layers_override: int | None = None,
    dtype_bytes: int | None = None,
) -> ModelKVSpec:
    """Resolve a named model KV spec with optional layer/dtype override."""
    key = name.strip().lower().replace("-", "_")
    if key not in MODEL_KV_SPECS:
        raise ValueError(f"Unknown model spec {name!r}; expected one of {sorted(MODEL_KV_SPECS)}")
    base = MODEL_KV_SPECS[key]
    if num_layers_override is None and dtype_bytes is None:
        return base
    return ModelKVSpec(
        name=base.name,
        num_layers=int(num_layers_override) if num_layers_override is not None else base.num_layers,
        hidden_size=base.hidden_size,
        num_q_heads=base.num_q_heads,
        num_kv_heads=base.num_kv_heads,
        head_dim=base.head_dim,
        intermediate_size=base.intermediate_size,
        dtype_bytes=int(dtype_bytes) if dtype_bytes is not None else base.dtype_bytes,
        is_moe=base.is_moe,
        num_experts=base.num_experts,
        top_k=base.top_k,
        local_experts_per_gpu=base.local_experts_per_gpu,
        rms_norm_eps=base.rms_norm_eps,
        rope_theta=base.rope_theta,
    )


def compute_kv_bytes_per_token(spec: ModelKVSpec) -> int:
    """Return total K+V bytes per token across all layers."""
    return int(spec.num_layers * 2 * spec.num_kv_heads * spec.head_dim * spec.dtype_bytes)


def compute_kv_bytes_per_layer_token(spec: ModelKVSpec) -> int:
    """Return K+V bytes per token for a single layer."""
    return int(2 * spec.num_kv_heads * spec.head_dim * spec.dtype_bytes)


def compute_kv_total_bytes(spec: ModelKVSpec, seq_len: int, batch_size: int = 1) -> int:
    """Return total KV footprint in bytes for ``batch_size`` sequences of ``seq_len`` tokens."""
    if seq_len < 0 or batch_size < 0:
        raise ValueError("seq_len and batch_size must be non-negative")
    return int(compute_kv_bytes_per_token(spec) * seq_len * batch_size)


def compute_prefill_flops(
    spec: ModelKVSpec,
    seq_len: int,
    batch_size: int = 1,
) -> dict[str, float]:
    """Compute exact linear + causal-attention prefill FLOPs for a sequence."""
    if seq_len <= 0 or batch_size <= 0:
        return {
            "linear_flops_per_token": 0.0,
            "linear_flops": 0.0,
            "attention_flops": 0.0,
            "total_flops": 0.0,
        }
    h = spec.hidden_size
    q_dim = spec.num_q_heads * spec.head_dim
    kv_dim = spec.num_kv_heads * spec.head_dim

    # Q, K, V, O projections: 2 FLOPs per MAC
    attn_proj_params_per_layer = h * (q_dim + 2 * kv_dim + q_dim)
    # SwiGLU FFN: gate, up, down = 3 * H * I (multiplied by active top_k for MoE)
    active_ffn_mult = spec.top_k if spec.is_moe else 1
    ffn_params_per_layer = active_ffn_mult * 3 * h * spec.intermediate_size
    router_params_per_layer = (h * spec.num_experts) if spec.is_moe else 0

    linear_flops_per_token = float(
        spec.num_layers * 2 * (attn_proj_params_per_layer + ffn_params_per_layer + router_params_per_layer)
    )
    linear_flops = linear_flops_per_token * float(seq_len * batch_size)

    # Causal attention QK^T and PV: 4 * H_q * D * S^2 * 0.5 (causal triangle) per layer
    attention_flops = float(
        spec.num_layers * batch_size * 2.0 * spec.num_q_heads * spec.head_dim * float(seq_len) * float(seq_len)
    )
    return {
        "linear_flops_per_token": linear_flops_per_token,
        "linear_flops": linear_flops,
        "attention_flops": attention_flops,
        "total_flops": linear_flops + attention_flops,
    }


@dataclass
class CrossoverEstimate:
    """Analytical roofline comparison between Prefill Recompute and L2 Host Restore."""

    model_name: str
    kv_bytes_per_token: int
    linear_flops_per_token: float
    arithmetic_intensity_linear_flops_per_byte: float
    effective_tflops: float
    effective_restore_gbs: float
    compute_launch_ms: float
    restore_launch_ms: float
    recompute_linear_us_per_tok: float
    restore_us_per_tok: float
    crossover_tokens: float | None
    offload_wins_asymptotically: bool
    crossover_regime: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_crossover_tokens(
    spec: ModelKVSpec,
    effective_tflops: float = 50.0,
    effective_restore_gbs: float = 36.0,
    compute_launch_ms: float = 2.0,
    restore_launch_ms: float = 6.0,
    compute_tp_scale: float = 1.0,
) -> CrossoverEstimate:
    """Solve ``T_recompute(S) == T_restore(S)`` analytically for sequence length ``S``.

    Models:
      - ``T_recompute(S) = compute_launch_s + (a * S^2 + b_comp * S)``
      - ``T_restore(S)   = restore_launch_s + b_rest * S``
    where ``a > 0`` comes from quadratic causal attention FLOPs.

    Because ``a > 0``, recompute always grows quadratically at very large ``S``,
    so L2 offload always wins asymptotically for finite positive ``BW``. The
    crossover ``S*`` captures the real threshold where L2 restore overtakes
    recompute (accounting for fixed transfer/launch overhead as well as slow
    contended restore bandwidth when ``b_rest > b_comp``).
    """
    if effective_tflops <= 0 or effective_restore_gbs <= 0 or compute_tp_scale <= 0:
        raise ValueError("effective_tflops, effective_restore_gbs, and compute_tp_scale must be > 0")

    kv_bpt = compute_kv_bytes_per_token(spec)
    fl_1 = compute_prefill_flops(spec, seq_len=1, batch_size=1)
    lin_fpt = fl_1["linear_flops_per_token"]

    eff_flops_per_s = effective_tflops * 1e12 * compute_tp_scale
    eff_bytes_per_s = effective_restore_gbs * 1e9

    # T_recompute(S) - T_restore(S) = a * S^2 + b * S + c = 0 (in seconds)
    a = float(spec.num_layers * 2.0 * spec.num_q_heads * spec.head_dim) / eff_flops_per_s
    b_comp = lin_fpt / eff_flops_per_s
    b_rest = float(kv_bpt) / eff_bytes_per_s
    b = b_comp - b_rest
    c = (compute_launch_ms - restore_launch_ms) * 1e-3

    disc = b * b - 4.0 * a * c
    crossover: float | None
    if c >= 0.0 and b >= 0.0:
        crossover = 0.0
        regime = "offload_always_faster"
    elif disc < 0.0:
        crossover = None
        regime = "recompute_faster_all_s"
    else:
        root = (-b + math.sqrt(disc)) / (2.0 * a)
        crossover = max(0.0, float(root))
        if b < 0.0:
            regime = "bandwidth_limited_quadratic_crossover"
        else:
            regime = "launch_overhead_crossover"

    return CrossoverEstimate(
        model_name=spec.name,
        kv_bytes_per_token=kv_bpt,
        linear_flops_per_token=lin_fpt,
        arithmetic_intensity_linear_flops_per_byte=lin_fpt / max(kv_bpt, 1),
        effective_tflops=float(effective_tflops),
        effective_restore_gbs=float(effective_restore_gbs),
        compute_launch_ms=float(compute_launch_ms),
        restore_launch_ms=float(restore_launch_ms),
        recompute_linear_us_per_tok=b_comp * 1e6,
        restore_us_per_tok=b_rest * 1e6,
        crossover_tokens=crossover,
        offload_wins_asymptotically=True,
        crossover_regime=regime,
    )


# ---------------------------------------------------------------------------
# Deterministic Prefix Hashing & Bitwise Verification
# ---------------------------------------------------------------------------


def compute_prefix_hash(prefix_data: bytes | Sequence[int] | torch.Tensor | str) -> str:
    """Compute a deterministic SHA-256 hex digest for a prompt/prefix key."""
    h = hashlib.sha256()
    if isinstance(prefix_data, str):
        h.update(prefix_data.encode("utf-8"))
    elif isinstance(prefix_data, bytes):
        h.update(prefix_data)
    elif isinstance(prefix_data, torch.Tensor):
        t_cpu = prefix_data.detach().cpu().contiguous()
        h.update(str(tuple(t_cpu.shape)).encode("ascii"))
        h.update(str(t_cpu.dtype).encode("ascii"))
        h.update(t_cpu.view(torch.uint8).numpy().tobytes())
    else:
        arr = torch.tensor(list(prefix_data), dtype=torch.int64)
        h.update(arr.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def verify_kv_bitwise_equal(
    orig_k: Sequence[torch.Tensor],
    orig_v: Sequence[torch.Tensor],
    restored_k: Sequence[torch.Tensor],
    restored_v: Sequence[torch.Tensor],
) -> dict[str, Any]:
    """Verify exact bitwise equivalence (``MaxAbsDiff == 0.0``) across all KV layers."""
    if len(orig_k) != len(restored_k) or len(orig_v) != len(restored_v):
        raise ValueError("Layer count mismatch in KV equivalence check")

    max_abs_diff = 0.0
    bitwise_exact = True
    total_elements = 0

    for ok, rk, ov, rv in zip(orig_k, restored_k, orig_v, restored_v):
        ok_c = ok.detach().cpu().contiguous()
        rk_c = rk.detach().cpu().contiguous()
        ov_c = ov.detach().cpu().contiguous()
        rv_c = rv.detach().cpu().contiguous()

        if ok_c.shape != rk_c.shape or ok_c.dtype != rk_c.dtype:
            bitwise_exact = False
            max_abs_diff = float("inf")
            continue
        if ov_c.shape != rv_c.shape or ov_c.dtype != rv_c.dtype:
            bitwise_exact = False
            max_abs_diff = float("inf")
            continue

        k_eq = bool(torch.equal(ok_c.reshape(-1).view(torch.uint8), rk_c.reshape(-1).view(torch.uint8)))
        v_eq = bool(torch.equal(ov_c.reshape(-1).view(torch.uint8), rv_c.reshape(-1).view(torch.uint8)))
        if not (k_eq and v_eq):
            bitwise_exact = False
            k_diff = float((ok_c.float() - rk_c.float()).abs().max().item()) if ok_c.numel() else 0.0
            v_diff = float((ov_c.float() - rv_c.float()).abs().max().item()) if ov_c.numel() else 0.0
            max_abs_diff = max(max_abs_diff, k_diff, v_diff)
        total_elements += int(ok_c.numel() + ov_c.numel())

    return {
        "max_abs_diff": max_abs_diff,
        "bitwise_exact": bitwise_exact,
        "num_layers": len(orig_k),
        "total_elements": total_elements,
    }


# ---------------------------------------------------------------------------
# Fixed-Size Bounded Pinned Ring Buffer (Anti-IOMMU-Freeze Pattern)
# ---------------------------------------------------------------------------


class PinnedRingBuffer:
    """Fixed-size pinned host staging ring buffer strictly capped <= 512 MiB/GPU.

    Follows the same IOMMU-safe pattern proven in ``MusaPinnedAsyncStager``:
      - Pre-allocates ``num_slots`` fixed pinned ``uint8`` buffers once at
        startup (default ``256 MiB`` total, hard cap ``<= 512 MiB`` per GPU).
      - Transfers arbitrary-size tensors by chunking into ``<= slot_bytes``
        pieces so pinned memory remains O(1) even when the pageable L2 KV store
        holds hundreds of GiB across 985 GiB host RAM.
      - Uses per-slot accelerator events (``slot_events[s]``) so a pinned slot
        is never overwritten by CPU ``memcpy`` before its previous DMA finishes.
      - All accelerator stream/event operations stay on the calling thread;
        optional ``ThreadPoolExecutor`` threads perform strictly pure-CPU
        ``uint8`` slice copies to saturate DDR5 without MUSA/CUDA thread-context
        hazards.
    """

    def __init__(
        self,
        device: torch.device,
        runtime: DeviceRuntime | None = None,
        pool_mb: float = 256.0,
        num_slots: int = 2,
        memcpy_threads: int = 4,
        max_pinned_mb: float = float(HARD_MAX_PINNED_MB),
    ) -> None:
        if max_pinned_mb <= 0 or max_pinned_mb > HARD_MAX_PINNED_MB:
            raise ValueError(
                f"max_pinned_mb must be in (0, {HARD_MAX_PINNED_MB}], got {max_pinned_mb}"
            )
        if pool_mb <= 0:
            raise ValueError(f"pool_mb must be > 0, got {pool_mb}")
        if pool_mb > max_pinned_mb:
            raise ValueError(
                f"Requested pinned pool_mb={pool_mb} MiB exceeds safety cap "
                f"max_pinned_mb={max_pinned_mb} MiB (prevents container IOMMU freeze)."
            )
        if num_slots < 2:
            raise ValueError(f"num_slots must be >= 2 for double-buffered staging, got {num_slots}")

        self.device = device
        self.runtime = runtime if runtime is not None else DeviceRuntime(device.type)
        self.pool_mb = float(pool_mb)
        self.max_pinned_mb = float(max_pinned_mb)
        self.num_slots = int(num_slots)
        self.memcpy_threads = max(int(memcpy_threads), 1)

        total_bytes = int(round(self.pool_mb * 1024 * 1024))
        # Align each slot down to 4 KiB page boundary while keeping slot_bytes >= 4096
        raw_slot = total_bytes // self.num_slots
        self.slot_bytes = max((raw_slot // 4096) * 4096, 4096)
        self.pool_bytes = self.slot_bytes * self.num_slots
        if self.pool_bytes > int(self.max_pinned_mb * 1024 * 1024):
            raise ValueError(
                f"Aligned pinned pool ({self.pool_bytes} B) exceeds {self.max_pinned_mb} MiB cap"
            )

        self.use_pinned = self.runtime.device_type in ("musa", "cuda") and device.type in ("musa", "cuda")
        self.copy_stream = self.runtime.new_stream(device) if self.use_pinned else None
        self._slots: list[torch.Tensor] = [
            torch.empty((self.slot_bytes,), dtype=torch.uint8, device="cpu", pin_memory=self.use_pinned)
            for _ in range(self.num_slots)
        ]
        self._slot_events: list[Any] = [
            self.runtime.new_event() if self.use_pinned else None for _ in range(self.num_slots)
        ]
        self._slot_in_flight: list[bool] = [False] * self.num_slots
        self._cursor: int = 0
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=self.memcpy_threads) if self.memcpy_threads > 1 else None
        )

        # Accounting / telemetry
        self.allocated_pinned_bytes: int = self.pool_bytes if self.use_pinned else 0
        self.peak_pinned_bytes: int = self.allocated_pinned_bytes
        self.total_h2d_bytes: int = 0
        self.total_d2h_bytes: int = 0
        self.total_chunks_transferred: int = 0
        self._closed: bool = False

    def _cpu_copy_u8(self, dst_u8: torch.Tensor, src_u8: torch.Tensor) -> None:
        """Pure-CPU uint8 copy with optional multi-threaded slice fan-out for >= 4 MiB."""
        nbytes = int(src_u8.numel())
        if nbytes == 0:
            return
        if self._executor is None or nbytes < _PARALLEL_MEMCPY_THRESHOLD_BYTES:
            dst_u8.copy_(src_u8)
            return
        n_workers = min(self.memcpy_threads, max(1, nbytes // (1024 * 1024)))
        if n_workers <= 1:
            dst_u8.copy_(src_u8)
            return
        step = (nbytes + n_workers - 1) // n_workers

        def _worker(lo: int, hi: int) -> None:
            dst_u8[lo:hi].copy_(src_u8[lo:hi])

        futs = []
        for w in range(n_workers):
            lo = w * step
            if lo >= nbytes:
                break
            hi = min(lo + step, nbytes)
            futs.append(self._executor.submit(_worker, lo, hi))
        for f in futs:
            f.result()

    def _wait_slot_free(self, slot_idx: int) -> None:
        if self._slot_in_flight[slot_idx]:
            ev = self._slot_events[slot_idx]
            if ev is not None:
                ev.synchronize()
            self._slot_in_flight[slot_idx] = False

    def _acquire_slot(self) -> int:
        s = self._cursor % self.num_slots
        self._cursor += 1
        self._wait_slot_free(s)
        return s

    def synchronize_all_slots(self) -> None:
        """Wait for all pending DMA operations across all ring slots."""
        for s in range(self.num_slots):
            self._wait_slot_free(s)

    def d2h_tensor_to_cpu(
        self,
        gpu_tensor: torch.Tensor,
        dst_cpu: torch.Tensor | None = None,
        compute_stream: Any = None,
    ) -> torch.Tensor:
        """Copy an arbitrary-size GPU/CPU tensor into ordinary pageable host RAM via ring chunks."""
        if self._closed:
            raise RuntimeError("PinnedRingBuffer has been closed")
        src = gpu_tensor.detach().contiguous()
        if dst_cpu is None:
            dst = torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=False)
        else:
            if dst_cpu.device.type != "cpu" or dst_cpu.shape != src.shape or dst_cpu.dtype != src.dtype:
                raise ValueError("dst_cpu must match src shape/dtype on CPU")
            dst = dst_cpu

        nbytes = src.numel() * src.element_size()
        if nbytes == 0:
            return dst

        src_u8 = src.reshape(-1).view(torch.uint8)
        dst_u8 = dst.reshape(-1).view(torch.uint8)

        if src.device.type == "cpu" or not self.use_pinned:
            # CPU-only path: still exercise chunking through ring slots for exact parity
            pos = 0
            while pos < nbytes:
                take = min(nbytes - pos, self.slot_bytes)
                s = self._acquire_slot()
                slot_view = self._slots[s][:take]
                self._cpu_copy_u8(slot_view, src_u8[pos : pos + take])
                self._cpu_copy_u8(dst_u8[pos : pos + take], slot_view)
                pos += take
                self.total_chunks_transferred += 1
            self.total_d2h_bytes += nbytes
            return dst

        # Accelerator D2H: wait for producer compute stream on copy_stream
        if compute_stream is None:
            compute_stream = self.runtime.current_stream(self.device)
        ev_prod = self.runtime.new_event()
        if ev_prod is not None and compute_stream is not None and self.copy_stream is not None:
            ev_prod.record(compute_stream)
            self.copy_stream.wait_event(ev_prod)

        # Pipelined double-buffered D2H: enqueue chunk k DMA on copy_stream while
        # draining chunk k-1 from the other pinned slot into pageable RAM.
        pending_drain: tuple[int, int, int] | None = None  # (slot_idx, pos, take)
        pos = 0
        while pos < nbytes:
            take = min(nbytes - pos, self.slot_bytes)
            s = self._acquire_slot()
            slot_view = self._slots[s][:take]
            with self.runtime.stream_context(self.copy_stream):
                slot_view.copy_(src_u8[pos : pos + take], non_blocking=True)
                ev = self._slot_events[s]
                if ev is not None and self.copy_stream is not None:
                    ev.record(self.copy_stream)
            self._slot_in_flight[s] = True
            self.total_chunks_transferred += 1

            if pending_drain is not None:
                p_s, p_pos, p_take = pending_drain
                self._wait_slot_free(p_s)
                self._cpu_copy_u8(dst_u8[p_pos : p_pos + p_take], self._slots[p_s][:p_take])
            pending_drain = (s, pos, take)
            pos += take

        if pending_drain is not None:
            p_s, p_pos, p_take = pending_drain
            self._wait_slot_free(p_s)
            self._cpu_copy_u8(dst_u8[p_pos : p_pos + p_take], self._slots[p_s][:p_take])

        self.total_d2h_bytes += nbytes
        return dst

    def enqueue_h2d_tensor_async(
        self,
        cpu_tensor: torch.Tensor,
        dst_gpu: torch.Tensor,
    ) -> Any:
        """Enqueue chunked pageable-CPU -> pinned -> GPU DMA on ``copy_stream``.

        Returns an event recorded on ``copy_stream`` after the last chunk is
        submitted (or ``None`` on CPU). Callers on ``compute_stream`` MUST wait
        on the returned event before reading ``dst_gpu``.
        """
        if self._closed:
            raise RuntimeError("PinnedRingBuffer has been closed")
        src = cpu_tensor.detach().contiguous()
        if src.device.type != "cpu":
            raise ValueError("cpu_tensor must reside on CPU")
        if dst_gpu.shape != src.shape or dst_gpu.dtype != src.dtype:
            raise ValueError("dst_gpu shape/dtype mismatch with cpu_tensor")
        if not dst_gpu.is_contiguous():
            raise ValueError("dst_gpu must be contiguous for raw uint8 DMA copy")

        nbytes = src.numel() * src.element_size()
        if nbytes == 0:
            return None

        src_u8 = src.reshape(-1).view(torch.uint8)
        dst_u8 = dst_gpu.reshape(-1).view(torch.uint8)

        pos = 0
        while pos < nbytes:
            take = min(nbytes - pos, self.slot_bytes)
            s = self._acquire_slot()
            slot_view = self._slots[s][:take]
            # Step 1: Pure-CPU pageable -> pinned copy (slot s is guaranteed free)
            self._cpu_copy_u8(slot_view, src_u8[pos : pos + take])
            # Step 2: Async H2D DMA on copy_stream
            if self.use_pinned and dst_gpu.device.type in ("musa", "cuda"):
                with self.runtime.stream_context(self.copy_stream):
                    dst_u8[pos : pos + take].copy_(slot_view, non_blocking=True)
                    ev = self._slot_events[s]
                    if ev is not None and self.copy_stream is not None:
                        ev.record(self.copy_stream)
                self._slot_in_flight[s] = True
            else:
                self._cpu_copy_u8(dst_u8[pos : pos + take], slot_view)
            pos += take
            self.total_chunks_transferred += 1

        self.total_h2d_bytes += nbytes
        if self.use_pinned and dst_gpu.device.type in ("musa", "cuda") and self.copy_stream is not None:
            done_ev = self.runtime.new_event()
            if done_ev is not None:
                done_ev.record(self.copy_stream)
            return done_ev
        return None

    def h2d_cpu_to_gpu_sync(
        self,
        cpu_tensor: torch.Tensor,
        dst_gpu: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Synchronously copy a pageable CPU tensor to ``self.device`` via ring chunks."""
        if dst_gpu is None:
            dst_gpu = torch.empty(cpu_tensor.shape, dtype=cpu_tensor.dtype, device=self.device)
        ev = self.enqueue_h2d_tensor_async(cpu_tensor, dst_gpu)
        if ev is not None:
            ev.synchronize()
        self.synchronize_all_slots()
        return dst_gpu

    def close(self) -> None:
        if self._closed:
            return
        self.synchronize_all_slots()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        self._slots.clear()
        self._slot_events.clear()
        self._slot_in_flight.clear()
        self.allocated_pinned_bytes = 0
        self._closed = True


# ---------------------------------------------------------------------------
# Pageable Host RAM L2 KV Cache Pool (LRU + Prefix Deduplication)
# ---------------------------------------------------------------------------


@dataclass
class TransferMetrics:
    """Measured latency and effective throughput of an offload or restore call."""

    mode: str
    prefix_hash: str
    num_layers: int
    total_bytes: int
    elapsed_ms: float
    effective_gbs: float
    pinned_peak_mib: float
    evictions_triggered: int = 0


@dataclass
class PipelinedRestoreMetrics:
    """Measured latency breakdown of async layer-pipelined H2D restore + compute."""

    prefix_hash: str
    num_layers: int
    total_bytes: int
    total_ms: float
    first_layer_wait_ms: float
    compute_plus_overlap_ms: float
    effective_gbs: float
    pinned_peak_mib: float
    prefetch_depth: int


@dataclass
class _L2Entry:
    prefix_hash: str
    k_layers: list[torch.Tensor]
    v_layers: list[torch.Tensor]
    nbytes: int
    seq_len: int
    created_at: float


class HostL2KVCachePool:
    """Pageable Host RAM L2 KV cache indexed by prefix hash with LRU eviction.

    Stores arbitrarily large KV working sets in ordinary pageable host RAM
    (``pin_memory=False``) while funneling all PCIe H2D/D2H traffic through a
    strictly bounded ``PinnedRingBuffer`` (<= 512 MiB/GPU).
    """

    def __init__(
        self,
        ring_buffer: PinnedRingBuffer,
        max_host_bytes: int = 256 * 1024**3,
    ) -> None:
        if max_host_bytes <= 0:
            raise ValueError(f"max_host_bytes must be > 0, got {max_host_bytes}")
        self.ring = ring_buffer
        self.max_host_bytes = int(max_host_bytes)
        self._entries: OrderedDict[str, _L2Entry] = OrderedDict()
        self._used_bytes: int = 0
        self.total_hits: int = 0
        self.total_misses: int = 0
        self.total_evictions: int = 0
        self.total_dedup_hits: int = 0

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    @property
    def num_entries(self) -> int:
        return len(self._entries)

    def contains(self, prefix_hash: str) -> bool:
        return prefix_hash in self._entries

    def keys(self) -> list[str]:
        return list(self._entries.keys())

    def get_entry_bytes(self, prefix_hash: str) -> int:
        entry = self._entries.get(prefix_hash)
        return entry.nbytes if entry is not None else 0

    def _evict_for_space(self, incoming_bytes: int, protected_key: str | None = None) -> int:
        if incoming_bytes > self.max_host_bytes:
            raise MemoryError(
                f"Single KV entry ({incoming_bytes} B) exceeds L2 pool budget ({self.max_host_bytes} B)"
            )
        evicted = 0
        while self._used_bytes + incoming_bytes > self.max_host_bytes and self._entries:
            oldest_key = next(iter(self._entries))
            if oldest_key == protected_key:
                if len(self._entries) == 1:
                    break
                self._entries.move_to_end(oldest_key)
                oldest_key = next(iter(self._entries))
            entry = self._entries.pop(oldest_key)
            self._used_bytes -= entry.nbytes
            evicted += 1
            self.total_evictions += 1
        return evicted

    def remove(self, prefix_hash: str) -> bool:
        entry = self._entries.pop(prefix_hash, None)
        if entry is None:
            return False
        self._used_bytes -= entry.nbytes
        return True

    def clear(self) -> None:
        self._entries.clear()
        self._used_bytes = 0

    def offload_sync(
        self,
        prefix_hash: str,
        k_layers: Sequence[torch.Tensor],
        v_layers: Sequence[torch.Tensor],
        compute_stream: Any = None,
        overwrite: bool = False,
    ) -> TransferMetrics:
        """Synchronously offload per-layer K/V tensors from GPU to pageable Host RAM L2."""
        if len(k_layers) != len(v_layers) or len(k_layers) == 0:
            raise ValueError("k_layers and v_layers must be non-empty sequences of equal length")

        # Prefix deduplication: if already stored and overwrite=False, touch LRU and skip DMA
        if prefix_hash in self._entries and not overwrite:
            self._entries.move_to_end(prefix_hash)
            self.total_dedup_hits += 1
            entry = self._entries[prefix_hash]
            return TransferMetrics(
                mode="offload_dedup_skip",
                prefix_hash=prefix_hash,
                num_layers=len(entry.k_layers),
                total_bytes=0,
                elapsed_ms=0.0,
                effective_gbs=0.0,
                pinned_peak_mib=self.ring.peak_pinned_bytes / (1024.0 * 1024.0),
                evictions_triggered=0,
            )

        total_bytes = sum(
            int(k.numel() * k.element_size() + v.numel() * v.element_size())
            for k, v in zip(k_layers, v_layers)
        )
        if prefix_hash in self._entries:
            old = self._entries.pop(prefix_hash)
            self._used_bytes -= old.nbytes
        evictions = self._evict_for_space(total_bytes)

        t0 = time.perf_counter()
        cpu_k: list[torch.Tensor] = []
        cpu_v: list[torch.Tensor] = []
        for k, v in zip(k_layers, v_layers):
            cpu_k.append(self.ring.d2h_tensor_to_cpu(k, compute_stream=compute_stream))
            cpu_v.append(self.ring.d2h_tensor_to_cpu(v, compute_stream=compute_stream))
        self.ring.synchronize_all_slots()
        elapsed_s = time.perf_counter() - t0

        seq_len = int(k_layers[0].shape[-2]) if k_layers[0].ndim >= 2 else int(k_layers[0].numel())
        self._entries[prefix_hash] = _L2Entry(
            prefix_hash=prefix_hash,
            k_layers=cpu_k,
            v_layers=cpu_v,
            nbytes=total_bytes,
            seq_len=seq_len,
            created_at=time.time(),
        )
        self._used_bytes += total_bytes

        gbs = (total_bytes / 1e9) / max(elapsed_s, 1e-9)
        return TransferMetrics(
            mode="offload_sync",
            prefix_hash=prefix_hash,
            num_layers=len(k_layers),
            total_bytes=total_bytes,
            elapsed_ms=elapsed_s * 1e3,
            effective_gbs=gbs,
            pinned_peak_mib=self.ring.peak_pinned_bytes / (1024.0 * 1024.0),
            evictions_triggered=evictions,
        )

    def restore_sync(
        self,
        prefix_hash: str,
        device: torch.device | None = None,
        target_k_layers: Sequence[torch.Tensor] | None = None,
        target_v_layers: Sequence[torch.Tensor] | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], TransferMetrics]:
        """Synchronously restore all layers of a cached prefix from Host RAM L2 to GPU."""
        entry = self._entries.get(prefix_hash)
        if entry is None:
            self.total_misses += 1
            raise KeyError(f"Prefix {prefix_hash!r} not found in HostL2KVCachePool")
        self._entries.move_to_end(prefix_hash)
        self.total_hits += 1

        dst_dev = device if device is not None else self.ring.device
        num_layers = len(entry.k_layers)
        if target_k_layers is None:
            gpu_k = [
                torch.empty(k.shape, dtype=k.dtype, device=dst_dev) for k in entry.k_layers
            ]
        else:
            gpu_k = list(target_k_layers)
        if target_v_layers is None:
            gpu_v = [
                torch.empty(v.shape, dtype=v.dtype, device=dst_dev) for v in entry.v_layers
            ]
        else:
            gpu_v = list(target_v_layers)

        self.ring.runtime.synchronize()
        t0 = time.perf_counter()
        last_ev = None
        for l_idx in range(num_layers):
            self.ring.enqueue_h2d_tensor_async(entry.k_layers[l_idx], gpu_k[l_idx])
            last_ev = self.ring.enqueue_h2d_tensor_async(entry.v_layers[l_idx], gpu_v[l_idx])
        if last_ev is not None:
            last_ev.synchronize()
        self.ring.synchronize_all_slots()
        elapsed_s = time.perf_counter() - t0

        gbs = (entry.nbytes / 1e9) / max(elapsed_s, 1e-9)
        metrics = TransferMetrics(
            mode="restore_sync",
            prefix_hash=prefix_hash,
            num_layers=num_layers,
            total_bytes=entry.nbytes,
            elapsed_ms=elapsed_s * 1e3,
            effective_gbs=gbs,
            pinned_peak_mib=self.ring.peak_pinned_bytes / (1024.0 * 1024.0),
        )
        return gpu_k, gpu_v, metrics

    def restore_async_layer_pipelined(
        self,
        prefix_hash: str,
        layer_compute_fn: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        initial_hidden: torch.Tensor,
        device: torch.device | None = None,
        prefetch_depth: int = 1,
        target_k_layers: Sequence[torch.Tensor] | None = None,
        target_v_layers: Sequence[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor], PipelinedRestoreMetrics]:
        """Overlap layer ``l + prefetch_depth`` H2D restore with layer ``l`` GPU compute.

        Execution timeline:
          1. Pre-allocate destination GPU K/V buffers (or reuse caller-supplied
             buffers) so there is zero allocator stall inside the layer loop.
          2. Enqueue layer ``0 .. min(prefetch_depth, L-1)`` H2D transfers onto
             ``ring.copy_stream`` through the fixed pinned ring buffer.
          3. For each layer ``l = 0 .. L - 1``:
               - Wait on ``layer_ready_events[l]`` on ``compute_stream`` (GPU-side
                 stream wait, zero host sync!).
               - Run ``hidden = layer_compute_fn(l, hidden, gpu_k[l], gpu_v[l])``
                 on ``compute_stream``.
               - Immediately enqueue layer ``l + prefetch_depth + 1`` H2D onto
                 ``copy_stream`` so CPU memcpy + PCIe DMA run concurrently with
                 ``compute_stream`` executing layer ``l``.
          4. Synchronize accelerator once at the end and return exact output +
             restored KV tensors + timing telemetry.
        """
        entry = self._entries.get(prefix_hash)
        if entry is None:
            self.total_misses += 1
            raise KeyError(f"Prefix {prefix_hash!r} not found in HostL2KVCachePool")
        self._entries.move_to_end(prefix_hash)
        self.total_hits += 1

        dst_dev = device if device is not None else self.ring.device
        num_layers = len(entry.k_layers)
        depth = max(int(prefetch_depth), 1)

        if target_k_layers is None:
            gpu_k = [torch.empty(k.shape, dtype=k.dtype, device=dst_dev) for k in entry.k_layers]
        else:
            gpu_k = list(target_k_layers)
        if target_v_layers is None:
            gpu_v = [torch.empty(v.shape, dtype=v.dtype, device=dst_dev) for v in entry.v_layers]
        else:
            gpu_v = list(target_v_layers)

        compute_stream = self.ring.runtime.current_stream(dst_dev)
        layer_ready_events: list[Any] = [None] * num_layers
        enqueued_up_to = -1

        def _enqueue_layer(l_idx: int) -> None:
            nonlocal enqueued_up_to
            if l_idx >= num_layers or l_idx <= enqueued_up_to:
                return
            self.ring.enqueue_h2d_tensor_async(entry.k_layers[l_idx], gpu_k[l_idx])
            ev_v = self.ring.enqueue_h2d_tensor_async(entry.v_layers[l_idx], gpu_v[l_idx])
            layer_ready_events[l_idx] = ev_v
            enqueued_up_to = l_idx

        self.ring.runtime.synchronize()
        t0 = time.perf_counter()

        # Prime layer 0 first so compute can start as soon as layer 0 lands
        _enqueue_layer(0)
        t_first_enq = time.perf_counter()

        hidden = initial_hidden
        for l_idx in range(num_layers):
            # Ensure layer l is enqueued (safety for depth=0/edge cases)
            if l_idx > enqueued_up_to:
                _enqueue_layer(l_idx)

            # GPU-side wait: compute_stream waits ONLY for layer l's K/V H2D
            ev_l = layer_ready_events[l_idx]
            if ev_l is not None and compute_stream is not None:
                compute_stream.wait_event(ev_l)

            # Launch layer l compute on compute_stream (non-blocking on GPU!)
            hidden = layer_compute_fn(l_idx, hidden, gpu_k[l_idx], gpu_v[l_idx])

            # While GPU executes layer l on compute_stream, pump next layer(s) on copy_stream
            target_prefetch = min(num_layers - 1, l_idx + depth)
            while enqueued_up_to < target_prefetch:
                _enqueue_layer(enqueued_up_to + 1)

        self.ring.runtime.synchronize()
        self.ring.synchronize_all_slots()
        t_end = time.perf_counter()

        total_s = t_end - t0
        first_wait_ms = (t_first_enq - t0) * 1e3
        metrics = PipelinedRestoreMetrics(
            prefix_hash=prefix_hash,
            num_layers=num_layers,
            total_bytes=entry.nbytes,
            total_ms=total_s * 1e3,
            first_layer_wait_ms=first_wait_ms,
            compute_plus_overlap_ms=(t_end - t_first_enq) * 1e3,
            effective_gbs=(entry.nbytes / 1e9) / max(total_s, 1e-9),
            pinned_peak_mib=self.ring.peak_pinned_bytes / (1024.0 * 1024.0),
            prefetch_depth=depth,
        )
        return hidden, gpu_k, gpu_v, metrics


# ---------------------------------------------------------------------------
# GPU L1 LRU Prefix Cache (for Realistic Multi-Turn Eviction Replay)
# ---------------------------------------------------------------------------


@dataclass
class _L1Entry:
    prefix_hash: str
    k_layers: list[torch.Tensor]
    v_layers: list[torch.Tensor]
    nbytes: int


class GPUKVCacheL1Pool:
    """Real GPU HBM LRU KV prefix cache with optional L2 eviction offload."""

    def __init__(
        self,
        max_gpu_bytes: int,
        l2_pool: HostL2KVCachePool | None = None,
    ) -> None:
        if max_gpu_bytes <= 0:
            raise ValueError(f"max_gpu_bytes must be > 0, got {max_gpu_bytes}")
        self.max_gpu_bytes = int(max_gpu_bytes)
        self.l2_pool = l2_pool
        self._entries: OrderedDict[str, _L1Entry] = OrderedDict()
        self._used_bytes: int = 0
        self.total_hits: int = 0
        self.total_misses: int = 0
        self.total_evictions: int = 0
        self.total_eviction_offload_ms: float = 0.0

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    @property
    def num_entries(self) -> int:
        return len(self._entries)

    def get(self, prefix_hash: str) -> tuple[list[torch.Tensor], list[torch.Tensor]] | None:
        entry = self._entries.get(prefix_hash)
        if entry is None:
            self.total_misses += 1
            return None
        self._entries.move_to_end(prefix_hash)
        self.total_hits += 1
        return entry.k_layers, entry.v_layers

    def put(
        self,
        prefix_hash: str,
        k_layers: list[torch.Tensor],
        v_layers: list[torch.Tensor],
        offload_evicted: bool = False,
    ) -> tuple[int, float]:
        """Insert KV into GPU L1, evicting LRU entries (and optionally offloading to L2)."""
        nbytes = sum(
            int(k.numel() * k.element_size() + v.numel() * v.element_size())
            for k, v in zip(k_layers, v_layers)
        )
        if nbytes > self.max_gpu_bytes:
            raise MemoryError(
                f"Single KV entry ({nbytes} B) exceeds GPU L1 budget ({self.max_gpu_bytes} B)"
            )
        if prefix_hash in self._entries:
            old = self._entries.pop(prefix_hash)
            self._used_bytes -= old.nbytes

        evictions = 0
        offload_ms = 0.0
        while self._used_bytes + nbytes > self.max_gpu_bytes and self._entries:
            _, victim = self._entries.popitem(last=False)
            self._used_bytes -= victim.nbytes
            evictions += 1
            self.total_evictions += 1
            if offload_evicted and self.l2_pool is not None:
                m = self.l2_pool.offload_sync(victim.prefix_hash, victim.k_layers, victim.v_layers)
                offload_ms += m.elapsed_ms
                self.total_eviction_offload_ms += m.elapsed_ms
            # Explicitly drop GPU tensor references immediately
            victim.k_layers.clear()
            victim.v_layers.clear()

        self._entries[prefix_hash] = _L1Entry(
            prefix_hash=prefix_hash,
            k_layers=k_layers,
            v_layers=v_layers,
            nbytes=nbytes,
        )
        self._used_bytes += nbytes
        return evictions, offload_ms

    def clear(self) -> None:
        self._entries.clear()
        self._used_bytes = 0


# ---------------------------------------------------------------------------
# Real Transformer / MoE Prefill Compute Blocks (Qwen3-8B & Qwen3-30B-A3B)
# ---------------------------------------------------------------------------


def _apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    rot = torch.cat((-x[..., h:], x[..., :h]), dim=-1)
    return (x * cos + rot * sin).to(x.dtype)


class Qwen3GQAAttentionKV(nn.Module):
    """Real Qwen3 GQA Attention with QK-Norm, RoPE, and chunked/suffix KV cache support."""

    def __init__(self, spec: ModelKVSpec, attn_chunk_size: int = 2048) -> None:
        super().__init__()
        self.num_q_heads = spec.num_q_heads
        self.num_kv_heads = spec.num_kv_heads
        self.head_dim = spec.head_dim
        self.kv_groups = spec.num_q_heads // spec.num_kv_heads
        self.attn_chunk_size = max(int(attn_chunk_size), 64)

        self.q_proj = nn.Linear(spec.hidden_size, self.num_q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(spec.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(spec.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_q_heads * self.head_dim, spec.hidden_size, bias=False)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=spec.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=spec.rms_norm_eps)

    def _expand_kv(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.kv_groups == 1:
            return k, v
        return (
            k.repeat_interleave(self.kv_groups, dim=1),
            v.repeat_interleave(self.kv_groups, dim=1),
        )

    def forward_full_prefill(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run full causal prefill and return ``(attn_out, k_cache, v_cache)``.

        Uses chunked causal Q-blocks (``attn_chunk_size``) so 16K–32K prefill
        never OOMs even if a backend falls back from Flash SDPA to math SDPA.
        """
        bsz, seqlen, _ = hidden_states.shape
        q = self.q_norm(
            self.q_proj(hidden_states).view(bsz, seqlen, self.num_q_heads, self.head_dim)
        ).transpose(1, 2)
        k = self.k_norm(
            self.k_proj(hidden_states).view(bsz, seqlen, self.num_kv_heads, self.head_dim)
        ).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rotary_emb(q, cos[:, :, :seqlen, :], sin[:, :, :seqlen, :])
        k = _apply_rotary_emb(k, cos[:, :, :seqlen, :], sin[:, :, :seqlen, :])

        k_cache = k.contiguous()
        v_cache = v.contiguous()

        if seqlen <= self.attn_chunk_size:
            k_exp, v_exp = self._expand_kv(k_cache, v_cache)
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        else:
            # Chunked causal prefill: exact causal equivalence with O(chunk * S) memory
            out_chunks: list[torch.Tensor] = []
            for start in range(0, seqlen, self.attn_chunk_size):
                end = min(start + self.attn_chunk_size, seqlen)
                q_blk = q[:, :, start:end, :]
                k_blk, v_blk = self._expand_kv(k_cache[:, :, :end, :], v_cache[:, :, :end, :])
                q_len = end - start
                if start == 0:
                    blk_out = F.scaled_dot_product_attention(q_blk, k_blk, v_blk, is_causal=True)
                else:
                    # Query positions [start..end) attend to all [0..start) plus causal [start..end)
                    q_pos = torch.arange(start, end, device=hidden_states.device)[:, None]
                    k_pos = torch.arange(0, end, device=hidden_states.device)[None, :]
                    mask = k_pos <= q_pos  # bool mask: True = attend
                    blk_out = F.scaled_dot_product_attention(
                        q_blk, k_blk, v_blk, attn_mask=mask.view(1, 1, q_len, end), is_causal=False
                    )
                out_chunks.append(blk_out)
            out = torch.cat(out_chunks, dim=2)

        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.num_q_heads * self.head_dim)
        return self.o_proj(out), k_cache, v_cache

    def forward_suffix_with_prefix_kv(
        self,
        suffix_hidden: torch.Tensor,
        k_prefix: torch.Tensor,
        v_prefix: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Run suffix prefill attending to ``[k_prefix, k_suffix]`` without recomputing prefix."""
        bsz, suff_len, _ = suffix_hidden.shape
        pref_len = k_prefix.shape[2]
        tot_len = pref_len + suff_len

        q = self.q_norm(
            self.q_proj(suffix_hidden).view(bsz, suff_len, self.num_q_heads, self.head_dim)
        ).transpose(1, 2)
        k_new = self.k_norm(
            self.k_proj(suffix_hidden).view(bsz, suff_len, self.num_kv_heads, self.head_dim)
        ).transpose(1, 2)
        v_new = self.v_proj(suffix_hidden).view(bsz, suff_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos_s = cos[:, :, pref_len:tot_len, :]
        sin_s = sin[:, :, pref_len:tot_len, :]
        q = _apply_rotary_emb(q, cos_s, sin_s)
        k_new = _apply_rotary_emb(k_new, cos_s, sin_s)

        k_all = torch.cat([k_prefix, k_new], dim=2)
        v_all = torch.cat([v_prefix, v_new], dim=2)
        k_exp, v_exp = self._expand_kv(k_all, v_all)

        if suff_len == 1:
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)
        else:
            q_pos = torch.arange(pref_len, tot_len, device=suffix_hidden.device)[:, None]
            k_pos = torch.arange(0, tot_len, device=suffix_hidden.device)[None, :]
            mask = (k_pos <= q_pos).view(1, 1, suff_len, tot_len)
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask, is_causal=False)

        out = out.transpose(1, 2).contiguous().view(bsz, suff_len, self.num_q_heads * self.head_dim)
        return self.o_proj(out)


class Qwen3DenseFFN(nn.Module):
    """Exact Qwen3-8B SwiGLU dense MLP."""

    def __init__(self, spec: ModelKVSpec) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(spec.hidden_size, spec.intermediate_size, bias=False)
        self.up_proj = nn.Linear(spec.hidden_size, spec.intermediate_size, bias=False)
        self.down_proj = nn.Linear(spec.intermediate_size, spec.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3SparseMoEFFN(nn.Module):
    """Real Qwen3-30B-A3B Top-8 SwiGLU MoE block with authentic active expert GEMMs.

    Uses ``local_experts_per_gpu`` (16 experts matching EP=8 sharding) and maps
    routed ``top_k=8`` assignments across them so single-GPU VRAM stays well
    within 48 GB while executing the exact active MoE FLOPs & memory accesses
    per token (``8 * 3 * H * I_moe`` MACs + real Top-8 router & permutation).
    """

    def __init__(self, spec: ModelKVSpec) -> None:
        super().__init__()
        self.hidden_size = spec.hidden_size
        self.intermediate_size = spec.intermediate_size
        self.num_experts = spec.num_experts
        self.local_experts = max(spec.local_experts_per_gpu, 1)
        self.top_k = spec.top_k

        self.gate = nn.Linear(spec.hidden_size, spec.num_experts, bias=False)
        # Packed 3D expert weights [E_local, 2*I, H] and [E_local, H, I]
        self.w13 = nn.Parameter(
            torch.empty(self.local_experts, 2 * self.intermediate_size, self.hidden_size)
        )
        self.w2 = nn.Parameter(
            torch.empty(self.local_experts, self.hidden_size, self.intermediate_size)
        )
        nn.init.normal_(self.w13, mean=0.0, std=0.02)
        nn.init.normal_(self.w2, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, h = x.shape
        x_flat = x.reshape(-1, h)
        n_tok = x_flat.shape[0]

        logits = self.gate(x_flat)
        topk_vals, topk_ids = torch.topk(logits, k=self.top_k, dim=-1)
        topk_weights = F.softmax(topk_vals.float(), dim=-1).to(x.dtype)

        # Map global expert IDs onto local expert bank to preserve exact top_k=8 FLOPs
        local_ids = (topk_ids % self.local_experts).reshape(-1)
        flat_weights = topk_weights.reshape(-1)
        tok_indices = torch.arange(n_tok, device=x.device).repeat_interleave(self.top_k)

        order = torch.argsort(local_ids)
        sorted_e = local_ids[order]
        sorted_tok = tok_indices[order]
        sorted_w = flat_weights[order]
        sorted_x = x_flat[sorted_tok]

        counts = torch.bincount(sorted_e, minlength=self.local_experts).tolist()
        out_sorted = torch.empty_like(sorted_x)
        offset = 0
        for e_idx, cnt in enumerate(counts):
            if cnt == 0:
                continue
            end = offset + cnt
            xe = sorted_x[offset:end]
            # SwiGLU: gate_up = xe @ w13[e].T -> split -> silu(gate) * up -> @ w2[e].T
            gu = F.linear(xe, self.w13[e_idx])
            gate_part, up_part = gu.chunk(2, dim=-1)
            act = F.silu(gate_part) * up_part
            ye = F.linear(act, self.w2[e_idx])
            out_sorted[offset:end] = ye * sorted_w[offset:end].unsqueeze(-1)
            offset = end

        out = torch.zeros_like(x_flat)
        out.index_add_(0, sorted_tok, out_sorted)
        return out.view(bsz, seqlen, h)


class Qwen3KVBenchLayer(nn.Module):
    """Single Transformer or MoE decoder layer supporting full & suffix-KV prefill."""

    def __init__(self, spec: ModelKVSpec, attn_chunk_size: int = 2048) -> None:
        super().__init__()
        self.input_layernorm = Qwen3RMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.self_attn = Qwen3GQAAttentionKV(spec, attn_chunk_size=attn_chunk_size)
        self.post_attention_layernorm = Qwen3RMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.ffn: nn.Module = Qwen3SparseMoEFFN(spec) if spec.is_moe else Qwen3DenseFFN(spec)

    def forward_full_prefill(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out, k_cache, v_cache = self.self_attn.forward_full_prefill(
            self.input_layernorm(hidden_states), cos, sin
        )
        hidden_states = hidden_states + attn_out
        hidden_states = hidden_states + self.ffn(self.post_attention_layernorm(hidden_states))
        return hidden_states, k_cache, v_cache

    def forward_suffix_with_prefix_kv(
        self,
        suffix_hidden: torch.Tensor,
        k_prefix: torch.Tensor,
        v_prefix: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        attn_out = self.self_attn.forward_suffix_with_prefix_kv(
            self.input_layernorm(suffix_hidden), k_prefix, v_prefix, cos, sin
        )
        suffix_hidden = suffix_hidden + attn_out
        suffix_hidden = suffix_hidden + self.ffn(self.post_attention_layernorm(suffix_hidden))
        return suffix_hidden


class KVPrefillBenchmarkModel(nn.Module):
    """Multi-layer Qwen3-8B / Qwen3-30B-A3B benchmark engine with real GPU kernels.

    Allocates ``unique_weight_layers`` distinct decoder blocks (default 4, which
    exceeds GPU L2 cache by >10x so every layer pass streams weights from GDDR6
    identically to full-depth weights, while leaving >40 GiB VRAM headroom for
    32K KV caches and multi-session L1 replay on 48 GB S4000) and loops across
    all ``spec.num_layers`` layers, producing ``spec.num_layers`` distinct K/V
    cache tensors.
    """

    def __init__(
        self,
        spec: ModelKVSpec,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        unique_weight_layers: int = 4,
        attn_chunk_size: int = 2048,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.device = device
        self.dtype = dtype
        self.unique_weight_layers = max(1, min(int(unique_weight_layers), spec.num_layers))

        torch.manual_seed(seed)
        self.blocks = nn.ModuleList(
            [Qwen3KVBenchLayer(spec, attn_chunk_size=attn_chunk_size) for _ in range(self.unique_weight_layers)]
        )
        self.to(device=device, dtype=dtype)
        self.eval()
        self._rope_cache: tuple[int, torch.Tensor, torch.Tensor] | None = None

    def _get_rope(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._rope_cache is None or self._rope_cache[0] < seq_len:
            cos, sin = build_rope_cache(
                seq_len=seq_len,
                head_dim=self.spec.head_dim,
                rope_theta=self.spec.rope_theta,
                device=self.device,
                dtype=self.dtype,
            )
            self._rope_cache = (seq_len, cos, sin)
        _, cos, sin = self._rope_cache
        return cos[:, :, :seq_len, :], sin[:, :, :seq_len, :]

    @torch.inference_mode()
    def prefill_full(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Run full prefill over all ``spec.num_layers`` layers, returning distinct K/V per layer."""
        seq_len = int(hidden_states.shape[1])
        cos, sin = self._get_rope(seq_len)
        h = hidden_states
        k_layers: list[torch.Tensor] = []
        v_layers: list[torch.Tensor] = []
        for l_idx in range(self.spec.num_layers):
            blk = self.blocks[l_idx % self.unique_weight_layers]
            h, k_l, v_l = blk.forward_full_prefill(h, cos, sin)
            k_layers.append(k_l)
            v_layers.append(v_l)
        return h, k_layers, v_layers

    @torch.inference_mode()
    def forward_layer_with_prefix_kv(
        self,
        layer_idx: int,
        suffix_hidden: torch.Tensor,
        k_prefix: torch.Tensor,
        v_prefix: torch.Tensor,
    ) -> torch.Tensor:
        """Execute a single layer's suffix prefill given restored ``k_prefix, v_prefix``."""
        tot_len = int(k_prefix.shape[2] + suffix_hidden.shape[1])
        cos, sin = self._get_rope(tot_len)
        blk = self.blocks[layer_idx % self.unique_weight_layers]
        return blk.forward_suffix_with_prefix_kv(suffix_hidden, k_prefix, v_prefix, cos, sin)

    @torch.inference_mode()
    def prefill_suffix_with_kv(
        self,
        suffix_hidden: torch.Tensor,
        k_prefix_layers: Sequence[torch.Tensor],
        v_prefix_layers: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Run suffix prefill across all layers using GPU-resident prefix KV cache."""
        h = suffix_hidden
        for l_idx in range(self.spec.num_layers):
            h = self.forward_layer_with_prefix_kv(
                l_idx, h, k_prefix_layers[l_idx], v_prefix_layers[l_idx]
            )
        return h


__all__ = [
    "CrossoverEstimate",
    "GPUKVCacheL1Pool",
    "HARD_MAX_PINNED_MB",
    "HostL2KVCachePool",
    "KVPrefillBenchmarkModel",
    "MODEL_KV_SPECS",
    "ModelKVSpec",
    "PinnedRingBuffer",
    "PipelinedRestoreMetrics",
    "QWEN3_30B_A3B_KV_SPEC",
    "QWEN3_8B_KV_SPEC",
    "TransferMetrics",
    "compute_kv_bytes_per_layer_token",
    "compute_kv_bytes_per_token",
    "compute_kv_total_bytes",
    "compute_prefix_hash",
    "compute_prefill_flops",
    "estimate_crossover_tokens",
    "get_model_kv_spec",
    "verify_kv_bitwise_equal",
]
