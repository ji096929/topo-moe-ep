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

import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .moe_ep8_engine import DeviceRuntime, Qwen3RMSNorm, build_rope_cache

try:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
except ImportError:  # pragma: no cover
    init_device_mesh = None  # type: ignore[assignment]
    MixedPrecisionPolicy = None  # type: ignore[assignment]
    fully_shard = None  # type: ignore[assignment]

try:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.staging import DefaultStager, StagingOptions
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_state_dict,
        set_state_dict,
    )
    from torch.distributed.checkpoint.stateful import Stateful
except ImportError:  # pragma: no cover
    dcp = None  # type: ignore[assignment]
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
        return self.lm_head(self.norm(x))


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
    model = Qwen3DenseForCausalLM(
        cfg, use_activation_checkpointing=activation_checkpointing
    )
    model.init_deterministic_weights(seed=seed)
    model = model.to(device)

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
        for layer in model.layers:
            fully_shard(layer, mesh=mesh, mp_policy=mp_policy)
        fully_shard(model, mesh=mesh, mp_policy=mp_policy)
    else:
        model = model.to(dtype=param_dtype)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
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
    batch_size_per_rank: int
    seq_len: int
    mean_step_ms: float
    tokens_per_sec: float
    sync_dcp_stall_ms: float
    async_dcp_foreground_stall_ms: float
    async_dcp_total_flush_ms: float
    stall_reduction_ratio: float
    continuous_losses: list[float]
    resumed_losses: list[float]
    resume_per_step_abs_diff: list[float]
    resume_max_abs_diff: float
    resume_aligned: bool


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
    loss_tol: float = 1e-3,
) -> FsdpDcpAuditReport:
    """Run full FSDP2 / 2x4 HSDP throughput + Sync vs Async DefaultStager DCP + 10-step resume audit."""
    if dcp is None:
        raise RuntimeError("torch.distributed.checkpoint is unavailable")

    sync_dir = os.path.join(ckpt_root, f"{parallel_mode}_sync")
    async_dir = os.path.join(ckpt_root, f"{parallel_mode}_async")
    if rank == 0:
        for path in (sync_dir, async_dir):
            if os.path.exists(path):
                shutil.rmtree(path)
            os.makedirs(path, exist_ok=True)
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

    # 1. Measure baseline Sync DCP stall once before the 20-step deterministic run
    def _one_step(m: nn.Module, opt: torch.optim.Optimizer, step_i: int) -> float:
        x_ids, y_ids = deterministic_batch(
            step_i, rank, batch_size, seq_len, cfg.vocab_size, device
        )
        opt.zero_grad(set_to_none=True)
        logits = m(x_ids)
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size).float(), y_ids.reshape(-1))
        loss.backward()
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

    t_sync0 = time.perf_counter()
    dcp.save(state_dict={"app": app_state}, checkpoint_id=sync_dir)
    runtime.synchronize()
    if dist.is_initialized():
        dist.barrier()
    sync_dcp_stall_ms = (time.perf_counter() - t_sync0) * 1e3

    # Re-init fresh deterministic model & optimizer for the 20-step continuous vs resume audit
    del model, optimizer, app_state
    if runtime.device_type == "musa":
        torch.musa.empty_cache()
    elif runtime.device_type == "cuda":
        torch.cuda.empty_cache()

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

    stager = DefaultStager(
        StagingOptions(
            use_pinned_memory=True,
            use_shared_memory=True,
            use_async_staging=True,
            use_non_blocking_copy=True,
        )
    )
    async_future: Any = None
    async_start_t = 0.0
    async_fg_stall_ms = 0.0
    async_total_flush_ms = 0.0

    continuous_losses: list[float] = []
    step_times_ms: list[float] = []

    for step_idx in range(total_steps):
        runtime.synchronize()
        t0 = time.perf_counter()
        loss_val = _one_step(model, optimizer, step_idx)
        runtime.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1e3
        continuous_losses.append(loss_val)
        if step_idx >= warmup_steps and step_idx != ckpt_step - 1:
            step_times_ms.append(dt_ms)

        if step_idx == ckpt_step - 1:
            runtime.synchronize()
            if dist.is_initialized():
                dist.barrier()
            async_start_t = time.perf_counter()
            async_future = dcp.async_save(
                state_dict={"app": app_state},
                checkpoint_id=async_dir,
                async_stager=stager,
            )
            runtime.synchronize()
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

    # 2. Resume from async checkpoint and run steps [ckpt_step .. total_steps-1]
    del model, optimizer, app_state
    if runtime.device_type == "musa":
        torch.musa.empty_cache()
    elif runtime.device_type == "cuda":
        torch.cuda.empty_cache()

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

    cont_tail = continuous_losses[ckpt_step:total_steps]
    diffs = [abs(a - b) for a, b in zip(cont_tail, resumed_losses)]
    max_diff = max(diffs) if diffs else 0.0
    mean_step_ms = sum(step_times_ms) / max(len(step_times_ms), 1)
    tokens_per_step = world_size * batch_size * seq_len
    tokens_per_sec = tokens_per_step / (mean_step_ms / 1e3) if mean_step_ms > 0 else 0.0
    stall_reduction = sync_dcp_stall_ms / max(async_fg_stall_ms, 1e-6)

    return FsdpDcpAuditReport(
        parallel_mode=parallel_mode,
        world_size=world_size,
        num_layers=cfg.num_hidden_layers,
        batch_size_per_rank=batch_size,
        seq_len=seq_len,
        mean_step_ms=round(mean_step_ms, 3),
        tokens_per_sec=round(tokens_per_sec, 1),
        sync_dcp_stall_ms=round(sync_dcp_stall_ms, 3),
        async_dcp_foreground_stall_ms=round(async_fg_stall_ms, 3),
        async_dcp_total_flush_ms=round(async_total_flush_ms, 3),
        stall_reduction_ratio=round(stall_reduction, 3),
        continuous_losses=[round(x, 6) for x in continuous_losses],
        resumed_losses=[round(x, 6) for x in resumed_losses],
        resume_per_step_abs_diff=[round(x, 7) for x in diffs],
        resume_max_abs_diff=round(max_diff, 7),
        resume_aligned=(max_diff <= loss_tol),
    )


def save_audit_reports(reports: list[FsdpDcpAuditReport], out_json: str) -> None:
    out_dir = os.path.dirname(out_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in reports], f, indent=2)
