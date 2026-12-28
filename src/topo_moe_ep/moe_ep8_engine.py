# SPDX-License-Identifier: Apache-2.0
"""8-GPU Qwen3-30B-A3B Expert Parallelism (EP=8) Engine.

Supports:
  - Lazy per-rank ``safetensors`` loading from ``/dev/shm/models/Qwen3-30B-A3B``
    (supports both per-expert keys and fused 3D expert keys, loading only the
    logical experts resident on each rank to avoid 8x host RAM blowup).
  - Real Qwen3-MoE architecture (GQA 32Q/4KV, QK-Norm, RoPE, Top-8 Router with
    ``norm_topk_prob``, SwiGLU experts).
  - Multiple local expert compute backends:
      * ``vllm_fused``: calls ``vllm.model_executor.layers.fused_moe.fused_moe.fused_experts``
        (automatically dispatches to ``use_mp22_fused_moe`` / MUTLASS on MTT S4000).
      * ``grouped_mm``: calls ``torch._grouped_mm`` when available with safe fallback.
      * ``torch_sorted``: out-of-place sorted per-expert GEMM (exact reference &
        fully differentiable for 12-layer training mode).
  - 4 controlled execution modes (+ ``default_eplb`` ablation):
      1. ``baseline``: contiguous sharding, synchronous All-to-All.
      2. ``tbo``: contiguous sharding, Two-Batch Overlap async All-to-All on a
         dedicated collective stream.
      3. ``topo_eplb`` / ``default_eplb``: EPLB placement + Source-Aware or
         uniform Knuth-hash routing, synchronous All-to-All.
      4. ``joint``: ``Topo-EPLB`` + Source-Aware routing + ``TBO`` overlap.
  - 12-layer homogenous differentiable MoE training loop (sync vs TBO forward+backward).
  - Strict numerical equivalence verification across modes.
  - Safe Kineto Perfetto trace export (2-3 steady-state steps -> ``.trace.json.gz``)
    followed by optional ``os._exit(0)`` to bypass the ``torch_musa`` profiler
    teardown hang bug.
"""

from __future__ import annotations

import contextlib
import glob
import gzip
import json
import math
import os
import shutil
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .source_aware_router import RankRoutingTable, SourceAwareReplicaMapper
from .vllm_eplb_topo import build_rank_to_domain, resolve_domain_sizes

try:
    import torch_musa  # noqa: F401
except ImportError:
    torch_musa = None  # type: ignore[assignment]

try:
    from safetensors import safe_open
except ImportError:
    safe_open = None  # type: ignore[assignment]

try:
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        fused_experts as _vllm_fused_experts,
        use_mp22_fused_moe as _vllm_use_mp22,
    )
except Exception:
    MoEActivation = None  # type: ignore[assignment]
    _vllm_fused_experts = None
    _vllm_use_mp22 = False


# ---------------------------------------------------------------------------
# Device & Distributed Runtime Abstraction (MUSA / CUDA / CPU)
# ---------------------------------------------------------------------------


class DeviceRuntime:
    """Unified accelerator abstraction across MTT S4000 (MUSA), CUDA, and CPU."""

    def __init__(self, device_type: str | None = None) -> None:
        if device_type is not None:
            self.device_type = device_type
        elif hasattr(torch, "musa") and torch.musa.is_available():
            self.device_type = "musa"
        elif torch.cuda.is_available():
            self.device_type = "cuda"
        else:
            self.device_type = "cpu"

    @property
    def backend_name(self) -> str:
        if self.device_type == "musa":
            return "mccl"
        if self.device_type == "cuda":
            return "nccl"
        return "gloo"

    def device(self, local_rank: int = 0) -> torch.device:
        if self.device_type == "cpu":
            return torch.device("cpu")
        return torch.device(f"{self.device_type}:{local_rank}")

    def set_device(self, local_rank: int) -> None:
        if self.device_type == "musa":
            torch.musa.set_device(local_rank)
        elif self.device_type == "cuda":
            torch.cuda.set_device(local_rank)

    def synchronize(self) -> None:
        if self.device_type == "musa":
            torch.musa.synchronize()
        elif self.device_type == "cuda":
            torch.cuda.synchronize()

    def new_stream(self, device: torch.device) -> Any:
        if self.device_type == "musa":
            return torch.musa.Stream(device=device)
        if self.device_type == "cuda":
            return torch.cuda.Stream(device=device)
        return None

    def current_stream(self, device: torch.device) -> Any:
        if self.device_type == "musa":
            return torch.musa.current_stream(device=device)
        if self.device_type == "cuda":
            return torch.cuda.current_stream(device=device)
        return None

    def new_event(self, enable_timing: bool = False) -> Any:
        if self.device_type == "musa":
            return torch.musa.Event(enable_timing=enable_timing)
        if self.device_type == "cuda":
            return torch.cuda.Event(enable_timing=enable_timing)
        return None

    def stream_context(self, stream: Any) -> Any:
        if stream is None:
            return contextlib.nullcontext()
        if self.device_type == "musa":
            return torch.musa.stream(stream)
        if self.device_type == "cuda":
            return torch.cuda.stream(stream)
        return contextlib.nullcontext()

    def record_stream(self, tensor: torch.Tensor, stream: Any) -> None:
        if stream is not None and self.device_type in ("musa", "cuda"):
            tensor.record_stream(stream)

    def profiler_activities(self) -> list[Any]:
        acts = [torch.profiler.ProfilerActivity.CPU]
        if self.device_type == "musa" and hasattr(torch.profiler.ProfilerActivity, "MUSA"):
            acts.append(torch.profiler.ProfilerActivity.MUSA)
        elif self.device_type == "cuda":
            acts.append(torch.profiler.ProfilerActivity.CUDA)
        return acts


def init_distributed(
    runtime: DeviceRuntime,
    need_cpu_backend: bool = False,
) -> tuple[int, int, int, torch.device]:
    """Initialize process group if launched under torchrun; else return single-rank CPU/GPU."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        runtime.set_device(local_rank)
        backend = runtime.backend_name
        if need_cpu_backend and runtime.device_type in ("musa", "cuda"):
            backend = f"cpu:gloo,{runtime.device_type}:{runtime.backend_name}"
        dist.init_process_group(backend=backend)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    runtime.set_device(local_rank)
    return rank, world, local_rank, runtime.device(local_rank)


# ---------------------------------------------------------------------------
# Qwen3-30B-A3B Model Config & Lazy Per-Rank Safetensors Loader
# ---------------------------------------------------------------------------


@dataclass
class Qwen3MoEConfig:
    hidden_size: int = 2048
    moe_intermediate_size: int = 768
    num_experts: int = 128
    num_experts_per_tok: int = 8
    num_hidden_layers: int = 48
    num_attention_heads: int = 32
    num_key_value_heads: int = 4
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    norm_topk_prob: bool = True
    vocab_size: int = 151936

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | None,
        num_layers_override: int | None = None,
    ) -> Qwen3MoEConfig:
        cfg = cls()
        if model_dir is not None:
            cfg_path = os.path.join(model_dir, "config.json")
            if os.path.isfile(cfg_path):
                with open(cfg_path, encoding="utf-8") as f:
                    raw = json.load(f)
                cfg = cls(
                    hidden_size=int(raw.get("hidden_size", cfg.hidden_size)),
                    moe_intermediate_size=int(
                        raw.get("moe_intermediate_size", cfg.moe_intermediate_size)
                    ),
                    num_experts=int(raw.get("num_experts", cfg.num_experts)),
                    num_experts_per_tok=int(
                        raw.get("num_experts_per_tok", cfg.num_experts_per_tok)
                    ),
                    num_hidden_layers=int(
                        raw.get("num_hidden_layers", cfg.num_hidden_layers)
                    ),
                    num_attention_heads=int(
                        raw.get("num_attention_heads", cfg.num_attention_heads)
                    ),
                    num_key_value_heads=int(
                        raw.get("num_key_value_heads", cfg.num_key_value_heads)
                    ),
                    head_dim=int(raw.get("head_dim", cfg.head_dim)),
                    rms_norm_eps=float(raw.get("rms_norm_eps", cfg.rms_norm_eps)),
                    rope_theta=float(raw.get("rope_theta", cfg.rope_theta)),
                    norm_topk_prob=bool(raw.get("norm_topk_prob", cfg.norm_topk_prob)),
                    vocab_size=int(raw.get("vocab_size", cfg.vocab_size)),
                )
        if num_layers_override is not None:
            cfg.num_hidden_layers = int(num_layers_override)
        return cfg


class LazyQwen3MoESafetensorsLoader:
    """Memory-efficient per-rank safetensors weight loader for Qwen3-30B-A3B.

    Reads only ``model.safetensors.index.json`` (or safetensors header metadata)
    and fetches ONLY the tensor slices needed by the current rank. Supports both:
      - HuggingFace 4.51 per-expert layout:
        ``model.layers.{l}.mlp.experts.{e}.{gate,up,down}_proj.weight``
      - Transformers 5.x fused 3D expert layout:
        ``model.layers.{l}.mlp.experts.{gate_up_proj,down_proj}``
    """

    def __init__(self, model_dir: str) -> None:
        if safe_open is None:
            raise ImportError("safetensors is required to load real Qwen3-30B-A3B weights")
        self.model_dir = model_dir
        self.weight_map: dict[str, str] = {}
        index_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.isfile(index_path):
            with open(index_path, encoding="utf-8") as f:
                self.weight_map = json.load(f)["weight_map"]
        else:
            shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
            if not shards:
                raise FileNotFoundError(
                    f"No completed .safetensors files or index found in {model_dir}"
                )
            for shard_path in shards:
                fname = os.path.basename(shard_path)
                with safe_open(shard_path, framework="pt", device="cpu") as sf:
                    for key in sf.keys():
                        self.weight_map[key] = fname
        self._handles: dict[str, Any] = {}

    def _get_handle(self, filename: str) -> Any:
        if filename not in self._handles:
            full_path = os.path.join(self.model_dir, filename)
            self._handles[filename] = safe_open(full_path, framework="pt", device="cpu")
        return self._handles[filename]

    def has_key(self, key: str) -> bool:
        return key in self.weight_map

    def get_tensor(self, key: str, dtype: torch.dtype | None = None) -> torch.Tensor:
        fname = self.weight_map[key]
        t = self._get_handle(fname).get_tensor(key)
        return t.to(dtype) if dtype is not None else t

    def get_tensor_slice(
        self, key: str, idx: int, dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        fname = self.weight_map[key]
        t = self._get_handle(fname).get_slice(key)[idx]
        return t.to(dtype) if dtype is not None else t

    def load_layer_experts(
        self,
        layer_idx: int,
        logical_expert_ids: Sequence[int],
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load ONLY the specified logical experts for ``layer_idx``.

        Returns contiguous ``(w1, w2)`` in vLLM ``fused_experts`` layout:
          - ``w1``: ``[E_local, 2 * I, H]`` with ``gate_proj`` in ``[:, :I, :]``
            and ``up_proj`` in ``[:, I:, :]``.
          - ``w2``: ``[E_local, H, I]`` (``down_proj``).
        """
        prefix = f"model.layers.{layer_idx}.mlp.experts"
        fused_gu_key = f"{prefix}.gate_up_proj"
        fused_down_key = f"{prefix}.down_proj"

        w1_list: list[torch.Tensor] = []
        w2_list: list[torch.Tensor] = []
        cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        if self.has_key(fused_gu_key) and self.has_key(fused_down_key):
            for e in logical_expert_ids:
                ei = int(e)
                if ei not in cache:
                    gu = self.get_tensor_slice(fused_gu_key, ei, dtype=dtype).contiguous()
                    dn = self.get_tensor_slice(fused_down_key, ei, dtype=dtype).contiguous()
                    cache[ei] = (gu, dn)
                gu, dn = cache[ei]
                w1_list.append(gu.clone())
                w2_list.append(dn.clone())
        else:
            for e in logical_expert_ids:
                ei = int(e)
                if ei not in cache:
                    gate = self.get_tensor(
                        f"{prefix}.{ei}.gate_proj.weight", dtype=dtype
                    )
                    up = self.get_tensor(f"{prefix}.{ei}.up_proj.weight", dtype=dtype)
                    down = self.get_tensor(
                        f"{prefix}.{ei}.down_proj.weight", dtype=dtype
                    )
                    cache[ei] = (torch.cat([gate, up], dim=0).contiguous(), down.contiguous())
                gu, dn = cache[ei]
                w1_list.append(gu.clone())
                w2_list.append(dn.clone())

        return torch.stack(w1_list, dim=0).contiguous(), torch.stack(w2_list, dim=0).contiguous()


def _synthetic_expert_weights(
    layer_idx: int,
    logical_expert_ids: Sequence[int],
    hidden_size: int,
    intermediate_size: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic logical-ID-seeded weights so replicas are bit-identical across ranks."""
    scale = 1.0 / math.sqrt(hidden_size)
    w1_list: list[torch.Tensor] = []
    w2_list: list[torch.Tensor] = []
    for e in logical_expert_ids:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(100003 * (layer_idx + 1) + 7919 * (int(e) + 1))
        w1_e = torch.randn(2 * intermediate_size, hidden_size, generator=gen) * scale
        w2_e = torch.randn(hidden_size, intermediate_size, generator=gen) * scale
        w1_list.append(w1_e.to(dtype))
        w2_list.append(w2_e.to(dtype))
    return torch.stack(w1_list, dim=0).contiguous(), torch.stack(w2_list, dim=0).contiguous()


# ---------------------------------------------------------------------------
# Qwen3-MoE Core Layers & Expert Kernel Dispatch
# ---------------------------------------------------------------------------


class Qwen3RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        normed = xf * torch.rsqrt(var + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


def _apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    def _rotate_half(t: torch.Tensor) -> torch.Tensor:
        half = t.shape[-1] // 2
        return torch.cat((-t[..., half:], t[..., :half]), dim=-1)

    q_out = (q * cos) + (_rotate_half(q) * sin)
    k_out = (k * cos) + (_rotate_half(k) * sin)
    return q_out, k_out


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    rope_theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(dtype)[None, None, :, :]
    sin = emb.sin().to(dtype)[None, None, :, :]
    return cos, sin


class Qwen3AttentionBlock(nn.Module):
    """Exact Qwen3 GQA Attention with per-head QK-Norm and RoPE."""

    def __init__(self, cfg: Qwen3MoEConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.kv_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False, dtype=dtype)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.q_norm.weight.data = self.q_norm.weight.data.to(dtype)
        self.k_norm.weight.data = self.k_norm.weight.data.to(dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seqlen, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seqlen, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(bsz, seqlen, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(bsz, seqlen, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)  # [B, Hq, S, D]
        k = self.k_norm(k).transpose(1, 2)  # [B, Hkv, S, D]
        v = v.transpose(1, 2)
        q, k = _apply_rotary_emb(q, k, cos, sin)

        if self.kv_groups > 1:
            k = k.repeat_interleave(self.kv_groups, dim=1)
            v = v.repeat_interleave(self.kv_groups, dim=1)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


def compute_local_experts(
    recv_x: torch.Tensor,
    recv_local_ids: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    backend: str = "auto",
    require_grad: bool = False,
) -> torch.Tensor:
    """Execute local SwiGLU experts on received token-expert rows.

    Args:
        recv_x: ``[M_recv, H]`` received activations.
        recv_local_ids: ``[M_recv]`` integer local expert slot indices in ``[0, E_local)``.
        w1: ``[E_local, 2 * I, H]`` stacked ``[gate_proj; up_proj]`` weights.
        w2: ``[E_local, H, I]`` ``down_proj`` weights.
        backend: ``"auto"``, ``"vllm_fused"``, ``"grouped_mm"``, or ``"torch_sorted"``.
        require_grad: if True, selects a differentiable autograd path.
    """
    m_recv = recv_x.shape[0]
    if m_recv == 0:
        return torch.empty_like(recv_x)

    e_local, two_inter, _ = w1.shape
    inter = two_inter // 2

    chosen = backend
    if chosen == "auto":
        if (
            recv_x.device.type == "musa"
            and hasattr(torch, "_grouped_mm")
            and recv_x.dtype == torch.bfloat16
        ):
            chosen = "grouped_mm"
        elif (not require_grad) and (_vllm_fused_experts is not None) and recv_x.device.type in ("musa", "cuda"):
            chosen = "vllm_fused"
        elif hasattr(torch, "_grouped_mm") and recv_x.device.type in ("musa", "cuda") and recv_x.dtype == torch.bfloat16:
            chosen = "grouped_mm"
        else:
            chosen = "torch_sorted"

    if chosen == "vllm_fused" and (not require_grad) and (_vllm_fused_experts is not None):
        if recv_x.device.type == "musa" and os.environ.get("VLLM_TUNED_CONFIG_FOLDER"):
            from vllm.model_executor.layers.fused_moe import fused_moe as _vllm_fm
            _vllm_fm.use_mp22_fused_moe = False
        ones_w = torch.ones((m_recv, 1), device=recv_x.device, dtype=torch.float32)
        topk_ids_i32 = recv_local_ids.unsqueeze(1).to(torch.int32).contiguous()
        return _vllm_fused_experts(
            hidden_states=recv_x.contiguous(),
            w1=w1,
            w2=w2,
            topk_weights=ones_w,
            topk_ids=topk_ids_i32,
            activation=MoEActivation.SILU,
            apply_router_weight_on_input=False,
        )

    # Sort received tokens by local expert ID for contiguous grouped execution
    order = torch.argsort(recv_local_ids, stable=True)
    sorted_x = recv_x.index_select(0, order)
    sorted_ids = recv_local_ids.index_select(0, order)
    counts = torch.bincount(sorted_ids.to(torch.int64), minlength=e_local)

    if chosen == "grouped_mm" and hasattr(torch, "_grouped_mm"):
        try:
            offs = counts.cumsum(0).to(torch.int32)
            # torch._grouped_mm expects A:[M, K], B:[E, K, N] -> [M, N]
            h1 = torch._grouped_mm(sorted_x.contiguous(), w1.transpose(1, 2), offs=offs)
            gate, up = h1.split(inter, dim=-1)
            act = F.silu(gate) * up
            sorted_out = torch._grouped_mm(act.contiguous(), w2.transpose(1, 2), offs=offs)
            inv_order = torch.empty_like(order)
            inv_order[order] = torch.arange(m_recv, device=order.device, dtype=order.dtype)
            return sorted_out.index_select(0, inv_order)
        except Exception:
            # Graceful fallback if backend lacks grouped_mm autograd or alignment
            pass

    # Out-of-place sorted per-active-expert GEMM (100% autograd-safe & exact reference)
    counts_list = counts.tolist()
    out_chunks: list[torch.Tensor] = []
    offset = 0
    for local_e, cnt in enumerate(counts_list):
        if cnt == 0:
            continue
        blk = sorted_x[offset : offset + cnt]
        offset += cnt
        h1 = F.linear(blk, w1[local_e])
        gate, up = h1.split(inter, dim=-1)
        act = F.silu(gate) * up
        out_chunks.append(F.linear(act, w2[local_e]))

    sorted_out = torch.cat(out_chunks, dim=0)
    inv_order = torch.empty_like(order)
    inv_order[order] = torch.arange(m_recv, device=order.device, dtype=order.dtype)
    return sorted_out.index_select(0, inv_order)


# ---------------------------------------------------------------------------
# EP=8 Differentiable All-to-All Primitive
# ---------------------------------------------------------------------------


class _DifferentiableAllToAll(torch.autograd.Function):
    """Autograd-safe variable-split ``all_to_all_single`` for EP training."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        output_splits: list[int],
        input_splits: list[int],
        group: Any,
    ) -> torch.Tensor:
        ctx.input_splits = input_splits
        ctx.output_splits = output_splits
        ctx.group = group
        if not dist.is_initialized() or dist.get_world_size(group) == 1:
            return x.clone()
        total_out = int(sum(output_splits))
        out = torch.empty((total_out, *x.shape[1:]), device=x.device, dtype=x.dtype)
        dist.all_to_all_single(
            out,
            x.contiguous(),
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
            group=group,
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:  # type: ignore[override]
        if not dist.is_initialized() or dist.get_world_size(ctx.group) == 1:
            return grad_output.clone(), None, None, None
        total_in = int(sum(ctx.input_splits))
        grad_in = torch.empty(
            (total_in, *grad_output.shape[1:]),
            device=grad_output.device,
            dtype=grad_output.dtype,
        )
        dist.all_to_all_single(
            grad_in,
            grad_output.contiguous(),
            output_split_sizes=ctx.input_splits,
            input_split_sizes=ctx.output_splits,
            group=ctx.group,
        )
        return grad_in, None, None, None


# ---------------------------------------------------------------------------
# EP=8 MoE Layer (Sync & Two-Batch Overlap Inference + Training Support)
# ---------------------------------------------------------------------------


@dataclass
class _LocalPackContext:
    packed_x: torch.Tensor
    packed_local_ids: torch.Tensor
    send_counts: torch.Tensor
    order: torch.Tensor
    topk_weights: torch.Tensor
    num_tokens: int
    top_k: int
    hidden_size: int
    orig_shape: tuple[int, ...]
    residual: torch.Tensor


@dataclass
class _DispatchContext:
    packed_x: torch.Tensor
    packed_local_ids: torch.Tensor
    send_splits: list[int]
    recv_splits: list[int]
    order: torch.Tensor
    topk_weights: torch.Tensor
    num_tokens: int
    top_k: int
    hidden_size: int
    orig_shape: tuple[int, ...]
    residual: torch.Tensor


@dataclass
class _TboTrainSaved:
    x_in: torch.Tensor
    packed_x: torch.Tensor
    residual: torch.Tensor
    topk_weights: torch.Tensor
    recv_x_leaf: torch.Tensor
    exp_out: torch.Tensor
    comb_x_leaf: torch.Tensor
    y_out: torch.Tensor
    send_splits: list[int]
    recv_splits: list[int]


class Qwen3MoEEP8Layer(nn.Module):
    """Single Qwen3-MoE decoder layer with EP=8 dispatch/combine & TBO hooks."""

    def __init__(
        self,
        layer_idx: int,
        cfg: Qwen3MoEConfig,
        rank: int,
        world_size: int,
        dtype: torch.dtype,
        include_attention: bool = True,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.rank = rank
        self.world_size = world_size
        self.dtype = dtype
        self.include_attention = include_attention

        self.input_layernorm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.input_layernorm.weight.data = self.input_layernorm.weight.data.to(dtype)
        self.post_attention_layernorm.weight.data = self.post_attention_layernorm.weight.data.to(dtype)

        self.self_attn = Qwen3AttentionBlock(cfg, dtype=dtype) if include_attention else None
        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False, dtype=dtype)

        # Populated via set_local_experts()
        self.w1 = nn.Parameter(
            torch.empty(0, 2 * cfg.moe_intermediate_size, cfg.hidden_size, dtype=dtype)
        )
        self.w2 = nn.Parameter(
            torch.empty(0, cfg.hidden_size, cfg.moe_intermediate_size, dtype=dtype)
        )
        self.slots_per_gpu: int = cfg.num_experts // world_size
        self.routing_table: RankRoutingTable | None = None
        self.use_vllm_lut: bool = False

    def set_local_experts(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        routing_table: RankRoutingTable | None = None,
        use_vllm_lut: bool = False,
    ) -> None:
        self.w1 = nn.Parameter(w1.contiguous())
        self.w2 = nn.Parameter(w2.contiguous())
        self.slots_per_gpu = int(w1.shape[0])
        self.routing_table = routing_table
        self.use_vllm_lut = use_vllm_lut

    def route_tokens(
        self,
        x_2d: torch.Tensor,
        token_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run Qwen3 Top-K router and optional EPLB physical mapping.

        Returns ``(topk_weights, phys_ids, logical_ids)``.
        """
        logits = self.gate(x_2d)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        topk_weights, logical_ids = torch.topk(probs, self.cfg.num_experts_per_tok, dim=-1)
        if self.cfg.norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        topk_weights = topk_weights.to(x_2d.dtype)

        if self.routing_table is not None:
            phys_ids = SourceAwareReplicaMapper.map_tokens(
                logical_ids,
                self.routing_table,
                token_offset=token_offset,
                use_vllm_lut=self.use_vllm_lut,
            )
        else:
            phys_ids = logical_ids
        return topk_weights, phys_ids, logical_ids

    def prepare_local_pack(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        token_offset: int = 0,
        telemetry: dict[str, Any] | None = None,
        rank_to_domain: np.ndarray | None = None,
    ) -> _LocalPackContext:
        """Purely local Attention + Norm + Router + Dispatch pack (ZERO collectives)."""
        if self.self_attn is not None and cos is not None and sin is not None:
            normed_attn = self.input_layernorm(hidden_states)
            hidden_states = hidden_states + self.self_attn(normed_attn, cos, sin)

        residual = hidden_states
        moe_in = self.post_attention_layernorm(hidden_states)
        orig_shape = tuple(moe_in.shape)
        x_2d = moe_in.reshape(-1, self.cfg.hidden_size)
        num_tokens, hidden_size = x_2d.shape
        top_k = self.cfg.num_experts_per_tok

        topk_weights, phys_ids, logical_ids = self.route_tokens(x_2d, token_offset=token_offset)
        flat_phys = phys_ids.reshape(-1).to(torch.int64)
        dest_ranks = flat_phys // self.slots_per_gpu
        local_slot_ids = flat_phys % self.slots_per_gpu

        if telemetry is not None:
            if "logical_counts" in telemetry:
                l_cnt = torch.bincount(
                    logical_ids.reshape(-1).to(torch.int64), minlength=self.cfg.num_experts
                )
                telemetry["logical_counts"][self.layer_idx] += l_cnt.cpu()
            total_disp = int(flat_phys.numel())
            telemetry["total_dispatches"] = telemetry.get("total_dispatches", 0) + total_disp
            self_hits = int((dest_ranks == self.rank).sum().item())
            telemetry["self_gpu_dispatches"] = telemetry.get("self_gpu_dispatches", 0) + self_hits
            if rank_to_domain is not None:
                r2d = torch.as_tensor(rank_to_domain, device=dest_ranks.device, dtype=torch.int64)
                dest_doms = r2d[dest_ranks]
                my_dom = int(rank_to_domain[self.rank])
                cross = int((dest_doms != my_dom).sum().item())
                telemetry["cross_domain_dispatches"] = (
                    telemetry.get("cross_domain_dispatches", 0) + cross
                )

        order = torch.argsort(dest_ranks, stable=True)
        token_indices = order // top_k
        packed_x = x_2d.index_select(0, token_indices).contiguous()
        packed_local_ids = local_slot_ids.index_select(0, order).to(torch.int32).contiguous()
        send_counts = torch.bincount(dest_ranks, minlength=self.world_size).to(torch.int64)

        return _LocalPackContext(
            packed_x=packed_x,
            packed_local_ids=packed_local_ids,
            send_counts=send_counts,
            order=order,
            topk_weights=topk_weights,
            num_tokens=num_tokens,
            top_k=top_k,
            hidden_size=hidden_size,
            orig_shape=orig_shape,
            residual=residual,
        )

    def _finalize_dispatch_ctx(
        self,
        pack: _LocalPackContext,
        send_splits: list[int],
        recv_splits: list[int],
        telemetry: dict[str, Any] | None = None,
    ) -> _DispatchContext:
        if telemetry is not None:
            telemetry["recv_tokens_per_layer"] = telemetry.get("recv_tokens_per_layer", {})
            telemetry["recv_tokens_per_layer"][self.layer_idx] = (
                telemetry["recv_tokens_per_layer"].get(self.layer_idx, 0) + int(sum(recv_splits))
            )
        return _DispatchContext(
            packed_x=pack.packed_x,
            packed_local_ids=pack.packed_local_ids,
            send_splits=send_splits,
            recv_splits=recv_splits,
            order=pack.order,
            topk_weights=pack.topk_weights,
            num_tokens=pack.num_tokens,
            top_k=pack.top_k,
            hidden_size=pack.hidden_size,
            orig_shape=pack.orig_shape,
            residual=pack.residual,
        )

    def prepare_moe_dispatch(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        token_offset: int = 0,
        telemetry: dict[str, Any] | None = None,
        rank_to_domain: np.ndarray | None = None,
    ) -> _DispatchContext:
        """Synchronous prepare + split-count exchange (used in Sync mode)."""
        pack = self.prepare_local_pack(
            hidden_states=hidden_states,
            cos=cos,
            sin=sin,
            token_offset=token_offset,
            telemetry=telemetry,
            rank_to_domain=rank_to_domain,
        )
        if dist.is_initialized() and self.world_size > 1:
            recv_counts = torch.empty_like(pack.send_counts)
            dist.all_to_all_single(recv_counts, pack.send_counts)
            send_splits = pack.send_counts.tolist()
            recv_splits = recv_counts.tolist()
        else:
            send_splits = [int(pack.send_counts[0].item())]
            recv_splits = list(send_splits)
        return self._finalize_dispatch_ctx(pack, send_splits, recv_splits, telemetry=telemetry)

    def finish_moe_combine(
        self,
        combined_packed: torch.Tensor,
        ctx: _DispatchContext | _LocalPackContext,
    ) -> torch.Tensor:
        """Unpermute combined tokens, apply router weights, and add residual."""
        inv_order = torch.empty_like(ctx.order)
        inv_order[ctx.order] = torch.arange(
            ctx.order.numel(), device=ctx.order.device, dtype=ctx.order.dtype
        )
        unpermuted = combined_packed.index_select(0, inv_order).view(
            ctx.num_tokens, ctx.top_k, ctx.hidden_size
        )
        weighted = (unpermuted * ctx.topk_weights.unsqueeze(-1)).sum(dim=1)
        return ctx.residual + weighted.view(ctx.orig_shape)

    def forward_sync(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        expert_backend: str = "auto",
        require_grad: bool = False,
        telemetry: dict[str, Any] | None = None,
        rank_to_domain: np.ndarray | None = None,
    ) -> torch.Tensor:
        ctx = self.prepare_moe_dispatch(
            hidden_states=hidden_states,
            cos=cos,
            sin=sin,
            token_offset=0,
            telemetry=telemetry,
            rank_to_domain=rank_to_domain,
        )
        total_recv = int(sum(ctx.recv_splits))
        if dist.is_initialized() and self.world_size > 1:
            if require_grad:
                recv_x = _DifferentiableAllToAll.apply(
                    ctx.packed_x, ctx.recv_splits, ctx.send_splits, None
                )
            else:
                recv_x = torch.empty(
                    (total_recv, ctx.hidden_size),
                    device=ctx.packed_x.device,
                    dtype=ctx.packed_x.dtype,
                )
                dist.all_to_all_single(
                    recv_x,
                    ctx.packed_x,
                    output_split_sizes=ctx.recv_splits,
                    input_split_sizes=ctx.send_splits,
                )
            recv_ids = torch.empty(
                (total_recv,), device=ctx.packed_local_ids.device, dtype=ctx.packed_local_ids.dtype
            )
            dist.all_to_all_single(
                recv_ids,
                ctx.packed_local_ids,
                output_split_sizes=ctx.recv_splits,
                input_split_sizes=ctx.send_splits,
            )
        else:
            recv_x = ctx.packed_x
            recv_ids = ctx.packed_local_ids

        expert_out = compute_local_experts(
            recv_x=recv_x,
            recv_local_ids=recv_ids,
            w1=self.w1,
            w2=self.w2,
            backend=expert_backend,
            require_grad=require_grad,
        )

        if dist.is_initialized() and self.world_size > 1:
            if require_grad:
                combined = _DifferentiableAllToAll.apply(
                    expert_out, ctx.send_splits, ctx.recv_splits, None
                )
            else:
                combined = torch.empty_like(ctx.packed_x)
                dist.all_to_all_single(
                    combined,
                    expert_out.contiguous(),
                    output_split_sizes=ctx.send_splits,
                    input_split_sizes=ctx.recv_splits,
                )
        else:
            combined = expert_out

        return self.finish_moe_combine(combined, ctx)

    def forward_tbo(
        self,
        mb0: torch.Tensor,
        mb1: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        runtime: DeviceRuntime,
        comm_stream: Any,
        expert_backend: str = "auto",
        telemetry: dict[str, Any] | None = None,
        rank_to_domain: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Deadlock-free Two-Batch Overlap (TBO) inference step.

        ALL MCCL collectives (split counts + Dispatch + Combine) execute strictly
        in deterministic FIFO order on the single ``comm_stream`` (zero multi-stream
        communicator hazard), while compute stages run concurrently on ``compute_stream``:
          1. Compute: mb0 Attn+Router+Pack
          2. Comm:    mb0 counts A2A
          3. Compute: mb1 Attn+Router+Pack         [OVERLAPPED with mb0 counts]
          4. Comm:    mb0 Dispatch A2A + mb1 counts A2A
          5. Compute: mb0 Local FusedMoE           [OVERLAPPED with mb1 counts/Dispatch]
          6. Comm:    mb1 Dispatch A2A + mb0 Combine A2A
          7. Compute: mb1 Local FusedMoE           [OVERLAPPED with mb0 Combine]
          8. Comm:    mb1 Combine A2A
          9. Compute: mb0 & mb1 Unpack + Residual  [OVERLAPPED with mb1 Combine]
        """
        compute_stream = runtime.current_stream(mb0.device)
        use_dist = dist.is_initialized() and self.world_size > 1
        mb0_tokens = int(mb0.numel() // self.cfg.hidden_size)

        # 1. mb0 purely local prepare on compute_stream
        pack0 = self.prepare_local_pack(
            hidden_states=mb0,
            cos=cos,
            sin=sin,
            token_offset=0,
            telemetry=telemetry,
            rank_to_domain=rank_to_domain,
        )
        ev0_pack = runtime.new_event()
        if ev0_pack is not None:
            ev0_pack.record(compute_stream)

        # 2. Launch mb0 counts exchange on comm_stream
        ev0_cnt = runtime.new_event()
        if use_dist:
            recv_counts0 = torch.empty_like(pack0.send_counts)
            with runtime.stream_context(comm_stream):
                if ev0_pack is not None and comm_stream is not None:
                    comm_stream.wait_event(ev0_pack)
                w0_cnt = dist.all_to_all_single(recv_counts0, pack0.send_counts, async_op=True)
                w0_cnt.wait()
                runtime.record_stream(pack0.send_counts, comm_stream)
                runtime.record_stream(recv_counts0, comm_stream)
                if ev0_cnt is not None:
                    ev0_cnt.record(comm_stream)
        else:
            recv_counts0 = pack0.send_counts
            w0_cnt = None

        # 3 (OVERLAPPED): enqueue mb1 purely local prepare on compute_stream BEFORE waiting ev0_cnt
        pack1 = self.prepare_local_pack(
            hidden_states=mb1,
            cos=cos,
            sin=sin,
            token_offset=mb0_tokens,
            telemetry=telemetry,
            rank_to_domain=rank_to_domain,
        )
        ev1_pack = runtime.new_event()
        if ev1_pack is not None:
            ev1_pack.record(compute_stream)

        # 4. Read mb0 split counts & enqueue mb0 Dispatch + mb1 counts on comm_stream
        ev0_disp = runtime.new_event()
        ev1_cnt = runtime.new_event()
        if use_dist:
            if ev0_cnt is not None:
                ev0_cnt.synchronize()
            else:
                w0_cnt.wait()
            send_splits0 = pack0.send_counts.tolist()
            recv_splits0 = recv_counts0.tolist()
            total_recv0 = int(sum(recv_splits0))
            recv_x0 = torch.empty((total_recv0, pack0.hidden_size), device=mb0.device, dtype=mb0.dtype)
            recv_ids0 = torch.empty(
                (total_recv0,), device=mb0.device, dtype=pack0.packed_local_ids.dtype
            )
            recv_counts1 = torch.empty_like(pack1.send_counts)
            with runtime.stream_context(comm_stream):
                w0_x = dist.all_to_all_single(
                    recv_x0,
                    pack0.packed_x,
                    output_split_sizes=recv_splits0,
                    input_split_sizes=send_splits0,
                    async_op=True,
                )
                w0_id = dist.all_to_all_single(
                    recv_ids0,
                    pack0.packed_local_ids,
                    output_split_sizes=recv_splits0,
                    input_split_sizes=send_splits0,
                    async_op=True,
                )
                w0_x.wait()
                w0_id.wait()
                runtime.record_stream(pack0.packed_x, comm_stream)
                runtime.record_stream(pack0.packed_local_ids, comm_stream)
                runtime.record_stream(recv_x0, comm_stream)
                runtime.record_stream(recv_ids0, comm_stream)
                if ev0_disp is not None:
                    ev0_disp.record(comm_stream)
                if ev1_pack is not None and comm_stream is not None:
                    comm_stream.wait_event(ev1_pack)
                w1_cnt = dist.all_to_all_single(recv_counts1, pack1.send_counts, async_op=True)
                w1_cnt.wait()
                runtime.record_stream(pack1.send_counts, comm_stream)
                runtime.record_stream(recv_counts1, comm_stream)
                if ev1_cnt is not None:
                    ev1_cnt.record(comm_stream)
        else:
            send_splits0 = [int(pack0.send_counts[0].item())]
            recv_splits0 = list(send_splits0)
            recv_x0, recv_ids0 = pack0.packed_x, pack0.packed_local_ids
            recv_counts1 = pack1.send_counts
            w0_x = w0_id = w1_cnt = None

        ctx0 = self._finalize_dispatch_ctx(pack0, send_splits0, recv_splits0, telemetry=telemetry)

        # 5 (OVERLAPPED): enqueue mb0 local FusedMoE on compute_stream BEFORE waiting ev1_cnt
        if use_dist:
            if ev0_disp is not None and compute_stream is not None:
                compute_stream.wait_event(ev0_disp)
            else:
                w0_x.wait()
                w0_id.wait()
        expert_out0 = compute_local_experts(
            recv_x=recv_x0,
            recv_local_ids=recv_ids0,
            w1=self.w1,
            w2=self.w2,
            backend=expert_backend,
            require_grad=False,
        )
        ev0_comp = runtime.new_event()
        if ev0_comp is not None:
            ev0_comp.record(compute_stream)

        # 6. Read mb1 split counts & enqueue mb1 Dispatch + mb0 Combine on comm_stream
        ev1_disp = runtime.new_event()
        ev0_comb = runtime.new_event()
        if use_dist:
            if ev1_cnt is not None:
                ev1_cnt.synchronize()
            else:
                w1_cnt.wait()
            send_splits1 = pack1.send_counts.tolist()
            recv_splits1 = recv_counts1.tolist()
            total_recv1 = int(sum(recv_splits1))
            recv_x1 = torch.empty((total_recv1, pack1.hidden_size), device=mb1.device, dtype=mb1.dtype)
            recv_ids1 = torch.empty(
                (total_recv1,), device=mb1.device, dtype=pack1.packed_local_ids.dtype
            )
            combined0 = torch.empty_like(pack0.packed_x)
            send_exp0 = expert_out0.contiguous()
            with runtime.stream_context(comm_stream):
                w1_x = dist.all_to_all_single(
                    recv_x1,
                    pack1.packed_x,
                    output_split_sizes=recv_splits1,
                    input_split_sizes=send_splits1,
                    async_op=True,
                )
                w1_id = dist.all_to_all_single(
                    recv_ids1,
                    pack1.packed_local_ids,
                    output_split_sizes=recv_splits1,
                    input_split_sizes=send_splits1,
                    async_op=True,
                )
                w1_x.wait()
                w1_id.wait()
                runtime.record_stream(pack1.packed_x, comm_stream)
                runtime.record_stream(pack1.packed_local_ids, comm_stream)
                runtime.record_stream(recv_x1, comm_stream)
                runtime.record_stream(recv_ids1, comm_stream)
                if ev1_disp is not None:
                    ev1_disp.record(comm_stream)
                if ev0_comp is not None and comm_stream is not None:
                    comm_stream.wait_event(ev0_comp)
                w0_comb = dist.all_to_all_single(
                    combined0,
                    send_exp0,
                    output_split_sizes=send_splits0,
                    input_split_sizes=recv_splits0,
                    async_op=True,
                )
                w0_comb.wait()
                runtime.record_stream(send_exp0, comm_stream)
                runtime.record_stream(combined0, comm_stream)
                if ev0_comb is not None:
                    ev0_comb.record(comm_stream)
        else:
            send_splits1 = [int(pack1.send_counts[0].item())]
            recv_splits1 = list(send_splits1)
            recv_x1, recv_ids1 = pack1.packed_x, pack1.packed_local_ids
            combined0 = expert_out0
            w1_x = w1_id = w0_comb = None

        ctx1 = self._finalize_dispatch_ctx(pack1, send_splits1, recv_splits1, telemetry=telemetry)

        # 7 (OVERLAPPED with mb0 Combine): mb1 local FusedMoE on compute_stream
        if use_dist:
            if ev1_disp is not None and compute_stream is not None:
                compute_stream.wait_event(ev1_disp)
            else:
                w1_x.wait()
                w1_id.wait()
        expert_out1 = compute_local_experts(
            recv_x=recv_x1,
            recv_local_ids=recv_ids1,
            w1=self.w1,
            w2=self.w2,
            backend=expert_backend,
            require_grad=False,
        )
        ev1_comp = runtime.new_event()
        if ev1_comp is not None:
            ev1_comp.record(compute_stream)

        # 8. Launch mb1 Combine on comm_stream
        ev1_comb = runtime.new_event()
        if use_dist:
            combined1 = torch.empty_like(pack1.packed_x)
            send_exp1 = expert_out1.contiguous()
            with runtime.stream_context(comm_stream):
                if ev1_comp is not None and comm_stream is not None:
                    comm_stream.wait_event(ev1_comp)
                w1_comb = dist.all_to_all_single(
                    combined1,
                    send_exp1,
                    output_split_sizes=send_splits1,
                    input_split_sizes=recv_splits1,
                    async_op=True,
                )
                w1_comb.wait()
                runtime.record_stream(send_exp1, comm_stream)
                runtime.record_stream(combined1, comm_stream)
                if ev1_comb is not None:
                    ev1_comb.record(comm_stream)
        else:
            combined1 = expert_out1
            w1_comb = None

        # 9 (OVERLAPPED with mb1 Combine): unpack mb0, then unpack mb1
        if use_dist:
            if ev0_comb is not None and compute_stream is not None:
                compute_stream.wait_event(ev0_comb)
            else:
                w0_comb.wait()
        out0 = self.finish_moe_combine(combined0, ctx0)

        if use_dist:
            if ev1_comb is not None and compute_stream is not None:
                compute_stream.wait_event(ev1_comb)
            else:
                w1_comb.wait()
        out1 = self.finish_moe_combine(combined1, ctx1)
        return out0, out1

    def forward_tbo_train(
        self,
        mb0: torch.Tensor,
        mb1: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        runtime: DeviceRuntime,
        comm_stream: Any,
        expert_backend: str = "torch_sorted",
    ) -> tuple[torch.Tensor, torch.Tensor, _TboTrainSaved, _TboTrainSaved]:
        """Differentiable TBO forward overlapping Dispatch/Combine on ``comm_stream``.

        Splits the layer autograd graph cleanly at the two All-to-All boundaries
        (``recv_x_leaf`` and ``comb_x_leaf``) so ``backward_tbo_train`` can
        overlap Combine-Grad and Dispatch-Grad All-to-Alls with Expert & Attn
        backward GEMMs while computing bit-exact gradients.
        """
        compute_stream = runtime.current_stream(mb0.device)
        use_dist = dist.is_initialized() and self.world_size > 1
        mb0_tokens = int(mb0.numel() // self.cfg.hidden_size)

        mb0_in = mb0.detach().requires_grad_(True)
        mb1_in = mb1.detach().requires_grad_(True)

        # 1. mb0 pre-dispatch local graph
        pack0 = self.prepare_local_pack(mb0_in, cos=cos, sin=sin, token_offset=0)
        ev0_pack = runtime.new_event()
        if ev0_pack is not None:
            ev0_pack.record(compute_stream)

        # 2. mb0 counts A2A on comm_stream
        ev0_cnt = runtime.new_event()
        if use_dist:
            recv_counts0 = torch.empty_like(pack0.send_counts)
            with runtime.stream_context(comm_stream):
                if ev0_pack is not None and comm_stream is not None:
                    comm_stream.wait_event(ev0_pack)
                w0_cnt = dist.all_to_all_single(recv_counts0, pack0.send_counts, async_op=True)
                w0_cnt.wait()
                runtime.record_stream(pack0.send_counts, comm_stream)
                runtime.record_stream(recv_counts0, comm_stream)
                if ev0_cnt is not None:
                    ev0_cnt.record(comm_stream)
        else:
            recv_counts0 = pack0.send_counts
            w0_cnt = None

        # 3. mb1 pre-dispatch local graph (overlapped)
        pack1 = self.prepare_local_pack(mb1_in, cos=cos, sin=sin, token_offset=mb0_tokens)
        ev1_pack = runtime.new_event()
        if ev1_pack is not None:
            ev1_pack.record(compute_stream)

        # 4. mb0 Dispatch + mb1 counts on comm_stream
        ev0_disp = runtime.new_event()
        ev1_cnt = runtime.new_event()
        if use_dist:
            if ev0_cnt is not None:
                ev0_cnt.synchronize()
            else:
                w0_cnt.wait()
            send_splits0 = pack0.send_counts.tolist()
            recv_splits0 = recv_counts0.tolist()
            total_recv0 = int(sum(recv_splits0))
            recv_x0_buf = torch.empty((total_recv0, pack0.hidden_size), device=mb0.device, dtype=mb0.dtype)
            recv_ids0 = torch.empty((total_recv0,), device=mb0.device, dtype=pack0.packed_local_ids.dtype)
            recv_counts1 = torch.empty_like(pack1.send_counts)
            send_x0 = pack0.packed_x.detach().contiguous()
            with runtime.stream_context(comm_stream):
                w0_x = dist.all_to_all_single(
                    recv_x0_buf,
                    send_x0,
                    output_split_sizes=recv_splits0,
                    input_split_sizes=send_splits0,
                    async_op=True,
                )
                w0_id = dist.all_to_all_single(
                    recv_ids0,
                    pack0.packed_local_ids,
                    output_split_sizes=recv_splits0,
                    input_split_sizes=send_splits0,
                    async_op=True,
                )
                w0_x.wait()
                w0_id.wait()
                runtime.record_stream(send_x0, comm_stream)
                runtime.record_stream(pack0.packed_local_ids, comm_stream)
                runtime.record_stream(recv_x0_buf, comm_stream)
                runtime.record_stream(recv_ids0, comm_stream)
                if ev0_disp is not None:
                    ev0_disp.record(comm_stream)
                if ev1_pack is not None and comm_stream is not None:
                    comm_stream.wait_event(ev1_pack)
                w1_cnt = dist.all_to_all_single(recv_counts1, pack1.send_counts, async_op=True)
                w1_cnt.wait()
                runtime.record_stream(pack1.send_counts, comm_stream)
                runtime.record_stream(recv_counts1, comm_stream)
                if ev1_cnt is not None:
                    ev1_cnt.record(comm_stream)
        else:
            send_splits0 = [int(pack0.send_counts[0].item())]
            recv_splits0 = list(send_splits0)
            recv_x0_buf = pack0.packed_x.detach().clone()
            recv_ids0 = pack0.packed_local_ids
            recv_counts1 = pack1.send_counts
            w0_x = w0_id = w1_cnt = None

        # 5. mb0 local experts forward (overlapped)
        if use_dist:
            if ev0_disp is not None and compute_stream is not None:
                compute_stream.wait_event(ev0_disp)
            else:
                w0_x.wait()
                w0_id.wait()
        recv_x0_leaf = recv_x0_buf.detach().requires_grad_(True)
        exp_out0 = compute_local_experts(
            recv_x=recv_x0_leaf,
            recv_local_ids=recv_ids0,
            w1=self.w1,
            w2=self.w2,
            backend=expert_backend,
            require_grad=True,
        )
        ev0_comp = runtime.new_event()
        if ev0_comp is not None:
            ev0_comp.record(compute_stream)

        # 6. mb1 Dispatch + mb0 Combine on comm_stream
        ev1_disp = runtime.new_event()
        ev0_comb = runtime.new_event()
        if use_dist:
            if ev1_cnt is not None:
                ev1_cnt.synchronize()
            else:
                w1_cnt.wait()
            send_splits1 = pack1.send_counts.tolist()
            recv_splits1 = recv_counts1.tolist()
            total_recv1 = int(sum(recv_splits1))
            recv_x1_buf = torch.empty((total_recv1, pack1.hidden_size), device=mb1.device, dtype=mb1.dtype)
            recv_ids1 = torch.empty((total_recv1,), device=mb1.device, dtype=pack1.packed_local_ids.dtype)
            comb0_buf = torch.empty_like(pack0.packed_x)
            send_x1 = pack1.packed_x.detach().contiguous()
            send_exp0 = exp_out0.detach().contiguous()
            with runtime.stream_context(comm_stream):
                w1_x = dist.all_to_all_single(
                    recv_x1_buf,
                    send_x1,
                    output_split_sizes=recv_splits1,
                    input_split_sizes=send_splits1,
                    async_op=True,
                )
                w1_id = dist.all_to_all_single(
                    recv_ids1,
                    pack1.packed_local_ids,
                    output_split_sizes=recv_splits1,
                    input_split_sizes=send_splits1,
                    async_op=True,
                )
                w1_x.wait()
                w1_id.wait()
                runtime.record_stream(send_x1, comm_stream)
                runtime.record_stream(pack1.packed_local_ids, comm_stream)
                runtime.record_stream(recv_x1_buf, comm_stream)
                runtime.record_stream(recv_ids1, comm_stream)
                if ev1_disp is not None:
                    ev1_disp.record(comm_stream)
                if ev0_comp is not None and comm_stream is not None:
                    comm_stream.wait_event(ev0_comp)
                w0_comb = dist.all_to_all_single(
                    comb0_buf,
                    send_exp0,
                    output_split_sizes=send_splits0,
                    input_split_sizes=recv_splits0,
                    async_op=True,
                )
                w0_comb.wait()
                runtime.record_stream(send_exp0, comm_stream)
                runtime.record_stream(comb0_buf, comm_stream)
                if ev0_comb is not None:
                    ev0_comb.record(comm_stream)
        else:
            send_splits1 = [int(pack1.send_counts[0].item())]
            recv_splits1 = list(send_splits1)
            recv_x1_buf = pack1.packed_x.detach().clone()
            recv_ids1 = pack1.packed_local_ids
            comb0_buf = exp_out0.detach().clone()
            w1_x = w1_id = w0_comb = None

        # 7. mb1 local experts forward (overlapped with mb0 Combine)
        if use_dist:
            if ev1_disp is not None and compute_stream is not None:
                compute_stream.wait_event(ev1_disp)
            else:
                w1_x.wait()
                w1_id.wait()
        recv_x1_leaf = recv_x1_buf.detach().requires_grad_(True)
        exp_out1 = compute_local_experts(
            recv_x=recv_x1_leaf,
            recv_local_ids=recv_ids1,
            w1=self.w1,
            w2=self.w2,
            backend=expert_backend,
            require_grad=True,
        )
        ev1_comp = runtime.new_event()
        if ev1_comp is not None:
            ev1_comp.record(compute_stream)

        # 8. mb1 Combine on comm_stream
        ev1_comb = runtime.new_event()
        if use_dist:
            comb1_buf = torch.empty_like(pack1.packed_x)
            send_exp1 = exp_out1.detach().contiguous()
            with runtime.stream_context(comm_stream):
                if ev1_comp is not None and comm_stream is not None:
                    comm_stream.wait_event(ev1_comp)
                w1_comb = dist.all_to_all_single(
                    comb1_buf,
                    send_exp1,
                    output_split_sizes=send_splits1,
                    input_split_sizes=recv_splits1,
                    async_op=True,
                )
                w1_comb.wait()
                runtime.record_stream(send_exp1, comm_stream)
                runtime.record_stream(comb1_buf, comm_stream)
                if ev1_comb is not None:
                    ev1_comb.record(comm_stream)
        else:
            comb1_buf = exp_out1.detach().clone()
            w1_comb = None

        # 9. Finalize mb0 & mb1 post-combine local graphs
        if use_dist:
            if ev0_comb is not None and compute_stream is not None:
                compute_stream.wait_event(ev0_comb)
            else:
                w0_comb.wait()
        comb0_leaf = comb0_buf.detach().requires_grad_(True)
        res0_leaf = pack0.residual.detach().requires_grad_(True)
        tw0_leaf = pack0.topk_weights.detach().requires_grad_(True)
        y0 = self._combine_from_leaves(comb0_leaf, res0_leaf, tw0_leaf, pack0)

        if use_dist:
            if ev1_comb is not None and compute_stream is not None:
                compute_stream.wait_event(ev1_comb)
            else:
                w1_comb.wait()
        comb1_leaf = comb1_buf.detach().requires_grad_(True)
        res1_leaf = pack1.residual.detach().requires_grad_(True)
        tw1_leaf = pack1.topk_weights.detach().requires_grad_(True)
        y1 = self._combine_from_leaves(comb1_leaf, res1_leaf, tw1_leaf, pack1)

        s0 = _TboTrainSaved(
            x_in=mb0_in,
            packed_x=pack0.packed_x,
            residual=pack0.residual,
            topk_weights=pack0.topk_weights,
            recv_x_leaf=recv_x0_leaf,
            exp_out=exp_out0,
            comb_x_leaf=comb0_leaf,
            y_out=y0,
            send_splits=send_splits0,
            recv_splits=recv_splits0,
        )
        s0._res_leaf = res0_leaf  # type: ignore[attr-defined]
        s0._tw_leaf = tw0_leaf  # type: ignore[attr-defined]

        s1 = _TboTrainSaved(
            x_in=mb1_in,
            packed_x=pack1.packed_x,
            residual=pack1.residual,
            topk_weights=pack1.topk_weights,
            recv_x_leaf=recv_x1_leaf,
            exp_out=exp_out1,
            comb_x_leaf=comb1_leaf,
            y_out=y1,
            send_splits=send_splits1,
            recv_splits=recv_splits1,
        )
        s1._res_leaf = res1_leaf  # type: ignore[attr-defined]
        s1._tw_leaf = tw1_leaf  # type: ignore[attr-defined]
        return y0.detach(), y1.detach(), s0, s1

    @staticmethod
    def _combine_from_leaves(
        comb_leaf: torch.Tensor,
        res_leaf: torch.Tensor,
        tw_leaf: torch.Tensor,
        pack: _LocalPackContext,
    ) -> torch.Tensor:
        inv_order = torch.empty_like(pack.order)
        inv_order[pack.order] = torch.arange(
            pack.order.numel(), device=pack.order.device, dtype=pack.order.dtype
        )
        unpermuted = comb_leaf.index_select(0, inv_order).view(
            pack.num_tokens, pack.top_k, pack.hidden_size
        )
        weighted = (unpermuted * tw_leaf.unsqueeze(-1)).sum(dim=1)
        return res_leaf + weighted.view(pack.orig_shape)

    def backward_tbo_train(
        self,
        dy0: torch.Tensor,
        dy1: torch.Tensor,
        s0: _TboTrainSaved,
        s1: _TboTrainSaved,
        runtime: DeviceRuntime,
        comm_stream: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Overlapped TBO backward: hides Combine-Grad & Dispatch-Grad A2As behind GEMMs."""
        compute_stream = runtime.current_stream(dy0.device)
        use_dist = dist.is_initialized() and self.world_size > 1

        # 1. mb0 post-combine backward
        d_comb0, d_res0, d_tw0 = torch.autograd.grad(
            s0.y_out,
            (s0.comb_x_leaf, s0._res_leaf, s0._tw_leaf),  # type: ignore[attr-defined]
            grad_outputs=dy0,
        )
        ev0_post = runtime.new_event()
        if ev0_post is not None:
            ev0_post.record(compute_stream)

        # 2. Launch mb0 Combine-Grad A2A on comm_stream
        ev0_cg = runtime.new_event()
        if use_dist:
            d_exp0 = torch.empty_like(s0.exp_out)
            send_dc0 = d_comb0.contiguous()
            with runtime.stream_context(comm_stream):
                if ev0_post is not None and comm_stream is not None:
                    comm_stream.wait_event(ev0_post)
                w0_cg = dist.all_to_all_single(
                    d_exp0,
                    send_dc0,
                    output_split_sizes=s0.recv_splits,
                    input_split_sizes=s0.send_splits,
                    async_op=True,
                )
                w0_cg.wait()
                runtime.record_stream(send_dc0, comm_stream)
                runtime.record_stream(d_exp0, comm_stream)
                if ev0_cg is not None:
                    ev0_cg.record(comm_stream)
        else:
            d_exp0 = d_comb0
            w0_cg = None

        # 3 (OVERLAPPED): mb1 post-combine backward
        d_comb1, d_res1, d_tw1 = torch.autograd.grad(
            s1.y_out,
            (s1.comb_x_leaf, s1._res_leaf, s1._tw_leaf),  # type: ignore[attr-defined]
            grad_outputs=dy1,
        )
        ev1_post = runtime.new_event()
        if ev1_post is not None:
            ev1_post.record(compute_stream)

        # 4. Launch mb1 Combine-Grad A2A on comm_stream
        ev1_cg = runtime.new_event()
        if use_dist:
            d_exp1 = torch.empty_like(s1.exp_out)
            send_dc1 = d_comb1.contiguous()
            with runtime.stream_context(comm_stream):
                if ev1_post is not None and comm_stream is not None:
                    comm_stream.wait_event(ev1_post)
                w1_cg = dist.all_to_all_single(
                    d_exp1,
                    send_dc1,
                    output_split_sizes=s1.recv_splits,
                    input_split_sizes=s1.send_splits,
                    async_op=True,
                )
                w1_cg.wait()
                runtime.record_stream(send_dc1, comm_stream)
                runtime.record_stream(d_exp1, comm_stream)
                if ev1_cg is not None:
                    ev1_cg.record(comm_stream)
        else:
            d_exp1 = d_comb1
            w1_cg = None

        # 5 (OVERLAPPED with mb1 Combine-Grad): mb0 local expert backward (accumulates w1/w2 grad)
        if use_dist:
            if ev0_cg is not None and compute_stream is not None:
                compute_stream.wait_event(ev0_cg)
            else:
                w0_cg.wait()
        s0.exp_out.backward(d_exp0)
        assert s0.recv_x_leaf.grad is not None
        d_recv0 = s0.recv_x_leaf.grad
        ev0_eb = runtime.new_event()
        if ev0_eb is not None:
            ev0_eb.record(compute_stream)

        # 6. Launch mb0 Dispatch-Grad A2A on comm_stream
        ev0_dg = runtime.new_event()
        if use_dist:
            d_pack0 = torch.empty_like(s0.packed_x)
            send_dr0 = d_recv0.contiguous()
            with runtime.stream_context(comm_stream):
                if ev0_eb is not None and comm_stream is not None:
                    comm_stream.wait_event(ev0_eb)
                w0_dg = dist.all_to_all_single(
                    d_pack0,
                    send_dr0,
                    output_split_sizes=s0.send_splits,
                    input_split_sizes=s0.recv_splits,
                    async_op=True,
                )
                w0_dg.wait()
                runtime.record_stream(send_dr0, comm_stream)
                runtime.record_stream(d_pack0, comm_stream)
                if ev0_dg is not None:
                    ev0_dg.record(comm_stream)
        else:
            d_pack0 = d_recv0
            w0_dg = None

        # 7 (OVERLAPPED with mb0 Dispatch-Grad): mb1 local expert backward
        if use_dist:
            if ev1_cg is not None and compute_stream is not None:
                compute_stream.wait_event(ev1_cg)
            else:
                w1_cg.wait()
        s1.exp_out.backward(d_exp1)
        assert s1.recv_x_leaf.grad is not None
        d_recv1 = s1.recv_x_leaf.grad
        ev1_eb = runtime.new_event()
        if ev1_eb is not None:
            ev1_eb.record(compute_stream)

        # 8. Launch mb1 Dispatch-Grad A2A on comm_stream
        ev1_dg = runtime.new_event()
        if use_dist:
            d_pack1 = torch.empty_like(s1.packed_x)
            send_dr1 = d_recv1.contiguous()
            with runtime.stream_context(comm_stream):
                if ev1_eb is not None and comm_stream is not None:
                    comm_stream.wait_event(ev1_eb)
                w1_dg = dist.all_to_all_single(
                    d_pack1,
                    send_dr1,
                    output_split_sizes=s1.send_splits,
                    input_split_sizes=s1.recv_splits,
                    async_op=True,
                )
                w1_dg.wait()
                runtime.record_stream(send_dr1, comm_stream)
                runtime.record_stream(d_pack1, comm_stream)
                if ev1_dg is not None:
                    ev1_dg.record(comm_stream)
        else:
            d_pack1 = d_recv1
            w1_dg = None

        # 9 (OVERLAPPED with mb1 Dispatch-Grad): mb0 Attn+Router backward
        if use_dist:
            if ev0_dg is not None and compute_stream is not None:
                compute_stream.wait_event(ev0_dg)
            else:
                w0_dg.wait()
        torch.autograd.backward(
            [s0.packed_x, s0.residual, s0.topk_weights],
            [d_pack0, d_res0, d_tw0],
        )
        assert s0.x_in.grad is not None
        dx0 = s0.x_in.grad

        # 10. mb1 Attn+Router backward
        if use_dist:
            if ev1_dg is not None and compute_stream is not None:
                compute_stream.wait_event(ev1_dg)
            else:
                w1_dg.wait()
        torch.autograd.backward(
            [s1.packed_x, s1.residual, s1.topk_weights],
            [d_pack1, d_res1, d_tw1],
        )
        assert s1.x_in.grad is not None
        dx1 = s1.x_in.grad
        return dx0, dx1


# ---------------------------------------------------------------------------
# Full 48-Layer / 12-Layer Qwen3-30B-A3B EP=8 Engine
# ---------------------------------------------------------------------------


class MoEEP8Engine:
    """Multi-layer Qwen3-30B-A3B EP=8 engine with controlled ablation modes."""

    def __init__(
        self,
        cfg: Qwen3MoEConfig,
        rank: int,
        world_size: int,
        device: torch.device,
        runtime: DeviceRuntime,
        model_dir: str | None = None,
        synthetic_weights: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        include_attention: bool = True,
        expert_backend: str = "auto",
        num_domains: int = 2,
        domain_sizes: Sequence[int] | None = None,
    ) -> None:
        self.cfg = cfg
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.runtime = runtime
        self.model_dir = model_dir
        self.synthetic_weights = synthetic_weights or (model_dir is None)
        self.dtype = dtype
        self.include_attention = include_attention
        self.expert_backend = expert_backend
        self.domain_sizes = resolve_domain_sizes(
            world_size, num_domains=num_domains, domain_sizes=domain_sizes
        )
        self.rank_to_domain = build_rank_to_domain(self.domain_sizes)
        self.comm_stream = runtime.new_stream(device)

        self.loader: LazyQwen3MoESafetensorsLoader | None = None
        if not self.synthetic_weights:
            assert model_dir is not None
            self.loader = LazyQwen3MoESafetensorsLoader(model_dir)

        self.embed_tokens: nn.Embedding | None = None
        self.final_norm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(
            device=device, dtype=dtype
        )
        self.layers = nn.ModuleList(
            [
                Qwen3MoEEP8Layer(
                    layer_idx=l_idx,
                    cfg=cfg,
                    rank=rank,
                    world_size=world_size,
                    dtype=dtype,
                    include_attention=include_attention,
                ).to(device)
                for l_idx in range(cfg.num_hidden_layers)
            ]
        )
        self._load_shared_weights()
        # Default placement: contiguous 1-to-1 baseline
        self.apply_baseline_placement()

    def _load_shared_weights(self) -> None:
        if self.loader is not None:
            if self.loader.has_key("model.embed_tokens.weight"):
                emb_w = self.loader.get_tensor("model.embed_tokens.weight", dtype=self.dtype)
                self.embed_tokens = nn.Embedding.from_pretrained(emb_w, freeze=False).to(self.device)
            if self.loader.has_key("model.norm.weight"):
                self.final_norm.weight.data.copy_(
                    self.loader.get_tensor("model.norm.weight", dtype=self.dtype).to(self.device)
                )
            for l_idx, layer in enumerate(self.layers):
                p = f"model.layers.{l_idx}"
                layer.input_layernorm.weight.data.copy_(
                    self.loader.get_tensor(f"{p}.input_layernorm.weight", dtype=self.dtype).to(self.device)
                )
                layer.post_attention_layernorm.weight.data.copy_(
                    self.loader.get_tensor(
                        f"{p}.post_attention_layernorm.weight", dtype=self.dtype
                    ).to(self.device)
                )
                layer.gate.weight.data.copy_(
                    self.loader.get_tensor(f"{p}.mlp.gate.weight", dtype=self.dtype).to(self.device)
                )
                if layer.self_attn is not None:
                    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                        w = self.loader.get_tensor(
                            f"{p}.self_attn.{name}.weight", dtype=self.dtype
                        ).to(self.device)
                        getattr(layer.self_attn, name).weight.data.copy_(w)
                    for name in ("q_norm", "k_norm"):
                        key = f"{p}.self_attn.{name}.weight"
                        if self.loader.has_key(key):
                            w = self.loader.get_tensor(key, dtype=self.dtype).to(self.device)
                            getattr(layer.self_attn, name).weight.data.copy_(w)
        else:
            # Deterministic shared weights identical across all ranks
            gen = torch.Generator(device="cpu")
            gen.manual_seed(202604)
            scale = 1.0 / math.sqrt(self.cfg.hidden_size)
            emb = (torch.randn(self.cfg.vocab_size, self.cfg.hidden_size, generator=gen) * 0.02).to(
                self.dtype
            )
            self.embed_tokens = nn.Embedding.from_pretrained(emb, freeze=False).to(self.device)
            for l_idx, layer in enumerate(self.layers):
                lgen = torch.Generator(device="cpu")
                lgen.manual_seed(50000 + l_idx)
                layer.gate.weight.data.copy_(
                    (
                        torch.randn(
                            self.cfg.num_experts, self.cfg.hidden_size, generator=lgen
                        )
                        * scale
                    ).to(device=self.device, dtype=self.dtype)
                )
                if layer.self_attn is not None:
                    for param in layer.self_attn.parameters():
                        if param.ndim == 2:
                            param.data.copy_(
                                (torch.randn(param.shape, generator=lgen) * scale).to(
                                    device=self.device, dtype=self.dtype
                                )
                            )

    def apply_baseline_placement(self) -> None:
        """Install contiguous baseline placement (no redundant experts, no EPLB)."""
        base_map = torch.arange(self.cfg.num_experts, dtype=torch.int64).unsqueeze(0).repeat(
            self.cfg.num_hidden_layers, 1
        )
        self.apply_placement(
            physical_to_logical_maps=base_map,
            routing_mode="none",
        )

    def apply_placement(
        self,
        physical_to_logical_maps: torch.Tensor | Sequence[torch.Tensor],
        routing_mode: str = "locality_cap",
        rank_demand: torch.Tensor | None = None,
        use_vllm_lut: bool = False,
        prefer_self_gpu: bool = True,
    ) -> SourceAwareReplicaMapper | None:
        """Load per-rank expert weights & install routing tables for any placement map.

        Args:
            physical_to_logical_maps: ``[L, R]`` tensor or list of ``L`` 1D tensors
                (supporting variable per-layer CRAFT adaptive budgets!).
            routing_mode: ``"none"`` (contiguous baseline), ``"uniform"`` (vLLM
                global hash), ``"locality_cap"`` (Source-Aware Load-Balanced Cap),
                or ``"naive_local"`` (ablation).
        """
        if isinstance(physical_to_logical_maps, torch.Tensor):
            layer_maps = [
                physical_to_logical_maps[l_idx].detach().cpu().tolist()
                for l_idx in range(self.cfg.num_hidden_layers)
            ]
        else:
            layer_maps = [
                m.detach().cpu().tolist() if isinstance(m, torch.Tensor) else list(m)
                for m in physical_to_logical_maps
            ]

        mapper: SourceAwareReplicaMapper | None = None
        if routing_mode != "none":
            mapper = SourceAwareReplicaMapper(
                physical_to_logical_maps=physical_to_logical_maps,
                num_logical_experts=self.cfg.num_experts,
                num_ranks=self.world_size,
                domain_sizes=self.domain_sizes,
                rank_demand=rank_demand,
                prefer_self_gpu=prefer_self_gpu,
                mode=routing_mode,
            )

        for l_idx, layer in enumerate(self.layers):
            phy_map = layer_maps[l_idx]
            num_phy = len(phy_map)
            assert num_phy % self.world_size == 0
            slots_per_gpu = num_phy // self.world_size
            start = self.rank * slots_per_gpu
            local_logical_ids = phy_map[start : start + slots_per_gpu]

            if self.loader is not None:
                w1, w2 = self.loader.load_layer_experts(
                    layer_idx=l_idx,
                    logical_expert_ids=local_logical_ids,
                    dtype=self.dtype,
                )
            else:
                w1, w2 = _synthetic_expert_weights(
                    layer_idx=l_idx,
                    logical_expert_ids=local_logical_ids,
                    hidden_size=self.cfg.hidden_size,
                    intermediate_size=self.cfg.moe_intermediate_size,
                    dtype=self.dtype,
                )

            table = (
                mapper.build_rank_table(l_idx, self.rank, device=self.device)
                if mapper is not None
                else None
            )
            layer.set_local_experts(
                w1=w1.to(self.device),
                w2=w2.to(self.device),
                routing_table=table,
                use_vllm_lut=use_vllm_lut,
            )
        if self.runtime.device_type == "musa" and hasattr(torch, "musa"):
            torch.musa.empty_cache()
        elif self.runtime.device_type == "cuda":
            torch.cuda.empty_cache()
        return mapper

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.embed_tokens is not None
        return self.embed_tokens(input_ids.to(self.device))

    @torch.no_grad()
    def forward_inference(
        self,
        hidden_states: torch.Tensor,
        use_tbo: bool = False,
        telemetry: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Run full multi-layer inference in either Sync or TBO mode."""
        bsz, seqlen, _ = hidden_states.shape
        cos, sin = (
            build_rope_cache(
                seqlen, self.cfg.head_dim, self.cfg.rope_theta, self.device, self.dtype
            )
            if self.include_attention
            else (None, None)
        )

        if not use_tbo:
            x = hidden_states
            for layer in self.layers:
                x = layer.forward_sync(
                    hidden_states=x,
                    cos=cos,
                    sin=sin,
                    expert_backend=self.expert_backend,
                    require_grad=False,
                    telemetry=telemetry,
                    rank_to_domain=self.rank_to_domain,
                )
            return self.final_norm(x)

        # Two-Batch Overlap (split along batch dimension if bsz >= 2, else seq dim when no attn)
        if bsz >= 2 and bsz % 2 == 0:
            mb0, mb1 = hidden_states.chunk(2, dim=0)
            cat_dim = 0
        elif not self.include_attention and seqlen >= 2 and seqlen % 2 == 0:
            mb0, mb1 = hidden_states.chunk(2, dim=1)
            cat_dim = 1
        else:
            # Fallback cleanly if batch cannot be split into 2 equal microbatches
            return self.forward_inference(hidden_states, use_tbo=False, telemetry=telemetry)

        for layer in self.layers:
            mb0, mb1 = layer.forward_tbo(
                mb0=mb0,
                mb1=mb1,
                cos=cos,
                sin=sin,
                runtime=self.runtime,
                comm_stream=self.comm_stream,
                expert_backend=self.expert_backend,
                telemetry=telemetry,
                rank_to_domain=self.rank_to_domain,
            )
        return self.final_norm(torch.cat([mb0, mb1], dim=cat_dim))

    def train_step(
        self,
        hidden_states: torch.Tensor,
        target: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        use_tbo: bool = False,
        step_optimizer: bool = True,
    ) -> float:
        """Run one differentiable forward + backward + AdamW step (Sync or TBO).

        In TBO training mode, the batch is split into 2 microbatches whose
        forward and backward passes are scheduled with asynchronous gradient
        accumulation across microbatches on ``compute_stream`` and ``comm_stream``,
        preserving exact mathematical equivalence with the full-batch Sync loss
        and gradients.
        """
        optimizer.zero_grad(set_to_none=True)
        bsz, seqlen, _ = hidden_states.shape
        cos, sin = (
            build_rope_cache(
                seqlen, self.cfg.head_dim, self.cfg.rope_theta, self.device, self.dtype
            )
            if self.include_attention
            else (None, None)
        )
        train_backend = "grouped_mm" if self.expert_backend == "grouped_mm" else "torch_sorted"

        if (not use_tbo) or bsz < 2 or (bsz % 2 != 0):
            x = hidden_states
            for layer in self.layers:
                x = layer.forward_sync(
                    hidden_states=x,
                    cos=cos,
                    sin=sin,
                    expert_backend=train_backend,
                    require_grad=True,
                )
            out = self.final_norm(x)
            loss = F.mse_loss(out.float(), target.float())
            loss.backward()
            if step_optimizer:
                optimizer.step()
            return float(loss.detach().item())

        # True Two-Batch Overlap forward + backward across all layers on comm_stream vs compute_stream
        mb0_in, mb1_in = hidden_states.chunk(2, dim=0)
        mb0_tgt, mb1_tgt = target.chunk(2, dim=0)

        saved_per_layer: list[tuple[Qwen3MoEEP8Layer, _TboTrainSaved, _TboTrainSaved]] = []
        x0, x1 = mb0_in, mb1_in
        for layer in self.layers:
            x0, x1, s0, s1 = layer.forward_tbo_train(
                mb0=x0,
                mb1=x1,
                cos=cos,
                sin=sin,
                runtime=self.runtime,
                comm_stream=self.comm_stream,
                expert_backend=train_backend,
            )
            saved_per_layer.append((layer, s0, s1))

        x0_leaf = x0.detach().requires_grad_(True)
        x1_leaf = x1.detach().requires_grad_(True)
        out0 = self.final_norm(x0_leaf)
        out1 = self.final_norm(x1_leaf)
        loss0 = 0.5 * F.mse_loss(out0.float(), mb0_tgt.float())
        loss1 = 0.5 * F.mse_loss(out1.float(), mb1_tgt.float())
        total_loss = loss0 + loss1
        total_loss.backward()
        assert x0_leaf.grad is not None and x1_leaf.grad is not None
        dy0, dy1 = x0_leaf.grad, x1_leaf.grad

        for layer, s0, s1 in reversed(saved_per_layer):
            dy0, dy1 = layer.backward_tbo_train(
                dy0=dy0,
                dy1=dy1,
                s0=s0,
                s1=s1,
                runtime=self.runtime,
                comm_stream=self.comm_stream,
            )

        if step_optimizer:
            optimizer.step()
        return float(total_loss.detach().item())


# ---------------------------------------------------------------------------
# Precision Verification & Safe Perfetto Trace Export
# ---------------------------------------------------------------------------


def verify_numerical_equivalence(
    ref_out: torch.Tensor,
    cand_out: torch.Tensor,
) -> dict[str, float]:
    """Compare two hidden-state outputs across all ranks."""
    ref_f = ref_out.detach().float()
    cand_f = cand_out.detach().float()
    diff = (ref_f - cand_f).abs()
    max_abs = diff.max()
    mean_abs = diff.mean()

    dot = (ref_f * cand_f).sum()
    norm_r = (ref_f * ref_f).sum()
    norm_c = (cand_f * cand_f).sum()

    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(max_abs, op=dist.ReduceOp.MAX)
        dist.all_reduce(mean_abs, op=dist.ReduceOp.AVG)
        vec = torch.stack([dot, norm_r, norm_c])
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        dot, norm_r, norm_c = vec[0], vec[1], vec[2]

    denom = torch.sqrt(norm_r.clamp_min(1e-12) * norm_c.clamp_min(1e-12))
    cos_sim = float((dot / denom).item())
    return {
        "max_abs_diff": float(max_abs.item()),
        "mean_abs_diff": float(mean_abs.item()),
        "cosine_similarity": cos_sim,
    }


def export_kineto_trace_and_maybe_exit(
    step_fn: Any,
    runtime: DeviceRuntime,
    trace_dir: str,
    tag: str,
    rank: int,
    active_steps: int = 2,
    safe_exit: bool = True,
    exact_gz_path: str | None = None,
) -> str | None:
    """Capture 2-3 steady-state steps into gzipped Perfetto trace and safely exit.

    Uses ``os._exit(0)`` after flush + barrier when ``safe_exit=True`` to bypass
    the known ``torch_musa`` Kineto profiler teardown hang bug.
    """
    if exact_gz_path is not None:
        out_parent = os.path.dirname(exact_gz_path)
        if out_parent:
            os.makedirs(out_parent, exist_ok=True)
        gz_path = exact_gz_path
        raw_path = gz_path[:-3] if gz_path.endswith(".gz") else gz_path + ".raw.json"
    else:
        os.makedirs(trace_dir, exist_ok=True)
        raw_path = os.path.join(trace_dir, f"{tag}_rank{rank}.trace.json")
        gz_path = raw_path + ".gz"

    runtime.synchronize()
    if dist.is_initialized():
        dist.barrier()

    with torch.profiler.profile(
        activities=runtime.profiler_activities(),
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
    ) as prof:
        for _ in range(active_steps):
            step_fn()
            runtime.synchronize()
            prof.step()

    out_path: str | None = None
    if rank == 0:
        prof.export_chrome_trace(raw_path)
        with open(raw_path, "rb") as f_in, gzip.open(gz_path, "wb", compresslevel=6) as f_out:
            shutil.copyfileobj(f_in, f_out)
        os.remove(raw_path)
        out_path = gz_path
        print(f"[Trace] Exported compressed Perfetto trace: {gz_path}", flush=True)

    runtime.synchronize()
    if dist.is_initialized():
        dist.barrier()
    sys.stdout.flush()
    sys.stderr.flush()

    if safe_exit:
        os._exit(0)
    return out_path
