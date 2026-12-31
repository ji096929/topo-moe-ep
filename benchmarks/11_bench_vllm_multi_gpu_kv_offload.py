#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Phase-5 Benchmark on 8x MTT S4000 (Patched vLLM 0.29.1.musa + musart CPU KV Offload):

  - **Sub-Experiment 11A (``--mode multi_dp_kv``)**:
    Real Multi-GPU ``vLLM V1`` Native CPU KV Offload Scaling on ``Qwen3-8B``
    across ``N in {1, 4, 8}`` GPUs (``N=1`` GPU 0, ``N=4`` Switch 0 GPUs 0-3,
    ``N=8`` Dual-Switch GPUs 0-7).
    Architecture & Fairness:
      * Launches ``N`` isolated single-GPU ``vllm serve`` workers on ports
        ``base_port .. base_port + N - 1`` (``MUSA_VISIBLE_DEVICES=i``,
        ``--block-size 32`` to avoid Bug #15 silent Python fallback, controlled
        ``--kv-cache-memory-bytes`` holding ~4 sessions per GPU -> ~4x L1
        oversubscription).
      * Drives ``16 * N`` unique multi-turn sessions (``6144``-tok shared prefix
        + ``256``-tok query + ``32``-tok output, 3 turns) through a deterministic
        **session-sticky router** (``worker = session_idx % N``) matching
        production prefix-aware DP routing (llm-d / AIBrix / SGLang Router).
      * Synchronizes all ``N`` worker coroutines at turn boundaries via an
        ``asyncio.Barrier`` so all ``N`` GPUs concurrently hit Turn 1 & Turn 2
        L2 CPU KV restores, creating genuine ``N``-way PCIe 5.0 / host DDR5 bus
        contention while preserving 100% deterministic per-GPU LRU eviction.
      * Compares primary strong baseline ``vllm_gpu_prefix_only`` against
        ``vllm_native_cpu_kv_offload`` (``--kv-offloading-size 16
        --kv-offloading-backend native``) at each ``N``.

  - **Sub-Experiment 11B (``--mode moe_eplb_kv``)**:
    Unified 8-GPU MoE Serving Stack on ``Qwen3-30B-A3B`` (``DP=8 EP=8``,
    ``MCCL_BUFFSIZE=8388608``, ``CH=28``, tuned ``configs/vllm_moe``,
    ``--enforce-eager``, ``--gpu-memory-utilization 0.72``, ``--block-size 32``,
    ``use_async=False``) combining **Topo-EPLB + Source-Aware LUT + McclAll2All**
    with **vLLM V1 Native CPU KV Offload** under 4-domain long-prefix multi-turn
    traffic (``4096``-tok prefix + ``256``-tok turn + ``64``-tok out, ~4x L1
    oversubscription per DP rank):
      1. ``dp8_ep8_default_eplb_gpu_only``     (DefaultEplb + GPU prefix cache only)
      2. ``dp8_ep8_topo_eplb_gpu_only``        (Topo-EPLB + GPU prefix cache only)
      3. ``dp8_ep8_topo_eplb_cpu_kv_offload``  (Topo-EPLB + V1 native CPU KV offload 16 GiB/GPU)
    Default ``--moe-dp-lb-mode external_lb`` launches 8 rank-bound ``vllm serve``
    processes on ``base_port .. base_port + 7`` joined into ONE unified ``DP=8 EP=8``
    MCCL cluster (``--data-parallel-external-lb --data-parallel-rank i
    --data-parallel-address 127.0.0.1 --data-parallel-rpc-port <port>``) so
    session-sticky routing achieves deterministic per-rank L2 CPU KV hits while
    all 8 GPUs execute unified 8-GPU ``EP=8`` ``mccl_all2all`` + ``Topo-EPLB``.
    An ``--moe-dp-lb-mode internal_lb`` single-endpoint fallback is also supported.

  - **HARD CONTAINER IOMMU SAFETY GUARD**:
    Enforces ``MAX_TOTAL_HOST_PINNED_GB = 160.0`` across all active GPU workers
    (``num_gpu_workers * kv_offloading_size_gb <= 160.0``) BEFORE launching ANY
    ``vLLM`` server, preventing the verified 183 GiB container IOMMU / ``sshd``
    freeze cliff on 8x MTT S4000 unless ``--unsafe-override-pinned-cap`` is
    explicitly passed.

Outputs in ``--output-dir``:
  - ``11a_vllm_multi_gpu_kv_scaling.csv``
  - ``11a_vllm_multi_gpu_kv_scaling.json``
  - ``11b_vllm_moe_eplb_kv_unified.csv``
  - ``11b_vllm_moe_eplb_kv_unified.json``
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import datetime as _dt
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    import aiohttp
except ImportError:  # pragma: no cover
    aiohttp = None  # type: ignore[assignment]

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from topo_moe_ep.l2_kv_offload import (
    QWEN3_8B_KV_SPEC,
    QWEN3_30B_A3B_KV_SPEC,
    compute_kv_bytes_per_token,
)
from topo_moe_ep.workload_builder import DOMAIN_CORPORA

# ---------------------------------------------------------------------------
# Hard Safety Guard & Constants
# ---------------------------------------------------------------------------

MAX_TOTAL_HOST_PINNED_GB: float = 160.0  # Verified 183 GiB container IOMMU freeze cliff
DEFAULT_KV_OFFLOADING_SIZE_GB: float = 16.0  # 16 (N=1) / 64 (N=4) / 128 GiB (N=8) <= 160 GiB
DEFAULT_HTTP_TIMEOUT_S: float = 3600.0

DEFAULT_KV_MODEL_PATH = "/dev/shm/models/Qwen3-8B"
DEFAULT_KV_SERVED_MODEL = "Qwen3-8B"
DEFAULT_MOE_MODEL_PATH = "/dev/shm/models/Qwen3-30B-A3B"
DEFAULT_MOE_SERVED_MODEL = "Qwen3-30B-A3B"
DEFAULT_TUNED_DIR = "/root/autodl-tmp/s4000_project/04_code_and_configs/moe_configs"
REPO_TUNED_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "configs", "vllm_moe")
)

DOMAINS: tuple[str, ...] = ("code", "math", "zh", "en")

DEFAULT_11A_VARIANTS: tuple[str, ...] = (
    "vllm_gpu_prefix_only",
    "vllm_native_cpu_kv_offload",
)

DEFAULT_11B_VARIANTS: tuple[str, ...] = (
    "dp8_ep8_default_eplb_gpu_only",
    "dp8_ep8_topo_eplb_gpu_only",
    "dp8_ep8_topo_eplb_cpu_kv_offload",
)


# ---------------------------------------------------------------------------
# Hard Pinned Memory Safety Guard
# ---------------------------------------------------------------------------


def validate_total_host_pinned_budget(
    num_gpu_workers: int,
    kv_offloading_size_gb: float | None,
    *,
    max_total_pinned_gb: float = MAX_TOTAL_HOST_PINNED_GB,
    unsafe_override: bool = False,
) -> dict[str, Any]:
    """Fail fast before launching vLLM if aggregate host pinned memory exceeds 160 GiB.

    On 8x MTT S4000 containers, pinning >= ~183 GiB total via ``musaHostRegister``
    triggers an unrecoverable container IOMMU / ``sshd`` freeze.
    """
    if num_gpu_workers < 1:
        raise ValueError(f"num_gpu_workers must be >= 1, got {num_gpu_workers}")
    per_gpu_gb = float(kv_offloading_size_gb or 0.0)
    if per_gpu_gb < 0.0:
        raise ValueError(f"kv_offloading_size_gb must be >= 0, got {per_gpu_gb}")

    total_pinned_gb = round(float(num_gpu_workers) * per_gpu_gb, 3)
    cap_gb = float(max_total_pinned_gb)
    exceeds = total_pinned_gb > cap_gb
    if exceeds and not unsafe_override:
        raise ValueError(
            f"[SAFETY GUARD BLOCKED] Requested total host pinned KV memory "
            f"{num_gpu_workers} GPUs x {per_gpu_gb:.1f} GiB = {total_pinned_gb:.1f} GiB "
            f"exceeds hard safety ceiling MAX_TOTAL_HOST_PINNED_GB={cap_gb:.1f} GiB "
            f"(verified 183 GiB container IOMMU freeze cliff on 8x MTT S4000). "
            f"Reduce --kv-offloading-size-gb to <= {cap_gb / num_gpu_workers:.1f} GiB "
            f"(default 16.0 GiB/GPU -> 128 GiB at DP=8), or pass "
            f"--unsafe-override-pinned-cap to explicitly override."
        )
    return {
        "num_gpu_workers": int(num_gpu_workers),
        "per_gpu_offload_gb": per_gpu_gb,
        "total_host_pinned_gb": total_pinned_gb,
        "max_total_host_pinned_gb": cap_gb,
        "within_safe_cap": not exceeds,
        "unsafe_override_used": bool(exceeds and unsafe_override),
    }


# ---------------------------------------------------------------------------
# Controlled GPU L1 KV Budget & Session-Sticky Routing
# ---------------------------------------------------------------------------


def compute_controlled_kv_cache_bytes(
    prefix_tokens: int,
    turn_tokens: int,
    out_tokens: int,
    l1_target_sessions: int = 4,
    kv_bytes_per_token: int | None = None,
    round_unit_mib: int = 256,
) -> dict[str, Any]:
    """Compute exact per-GPU ``--kv-cache-memory-bytes`` for deterministic L1 eviction."""
    bpt = (
        int(kv_bytes_per_token)
        if kv_bytes_per_token is not None
        else compute_kv_bytes_per_token(QWEN3_8B_KV_SPEC)
    )
    tokens_per_turn = int(prefix_tokens) + int(turn_tokens) + int(out_tokens)
    prefix_bytes = int(prefix_tokens) * bpt
    turn_bytes = tokens_per_turn * bpt
    raw_bytes = int(l1_target_sessions) * prefix_bytes + (int(turn_tokens) + int(out_tokens)) * bpt
    unit = max(int(round_unit_mib), 1) * 1024 * 1024
    min_safe = max(2 * turn_bytes, unit)
    budget_bytes = int(math.ceil(max(raw_bytes, min_safe) / unit) * unit)
    est_capacity_prefixes = budget_bytes / max(prefix_bytes, 1)
    return {
        "kv_bytes_per_token": bpt,
        "prefix_tokens": int(prefix_tokens),
        "tokens_per_turn": tokens_per_turn,
        "single_prefix_mib": round(prefix_bytes / (1024**2), 2),
        "single_turn_mib": round(turn_bytes / (1024**2), 2),
        "l1_target_sessions": int(l1_target_sessions),
        "kv_cache_memory_bytes": budget_bytes,
        "kv_cache_memory_gib": round(budget_bytes / (1024**3), 3),
        "est_l1_prefix_capacity": round(est_capacity_prefixes, 2),
    }


class SessionStickyRouter:
    """Deterministic prefix-affinity router mapping session ``s`` -> worker ``s % N``.

    Mirrors production prefix-aware DP routing (llm-d / AIBrix / SGLang Router):
      - All turns of session ``s`` hit the exact same worker/DP rank ``s % N``,
        guaranteeing deterministic L1 eviction and L2 CPU KV cache hits.
      - Sessions ``0 .. K*N - 1`` distribute with exact balance (``K`` sessions
        per worker) across all ``N`` GPUs.
    """

    def __init__(self, endpoints: list[str]) -> None:
        if not endpoints:
            raise ValueError("SessionStickyRouter requires at least 1 endpoint")
        self.endpoints = [ep.rstrip("/") for ep in endpoints]
        self.num_workers = len(self.endpoints)

    def worker_index(self, session_idx: int) -> int:
        if session_idx < 0:
            raise ValueError(f"session_idx must be >= 0, got {session_idx}")
        return int(session_idx) % self.num_workers

    def endpoint_for_session(self, session_idx: int) -> str:
        return self.endpoints[self.worker_index(session_idx)]

    def partition_schedule_by_worker(
        self, schedule: list[dict[str, Any]]
    ) -> dict[int, list[dict[str, Any]]]:
        """Partition a turn-major schedule into per-worker queues preserving turn order."""
        buckets: dict[int, list[dict[str, Any]]] = {w: [] for w in range(self.num_workers)}
        for item in schedule:
            w = self.worker_index(int(item["session_idx"]))
            routed = dict(item)
            routed["worker_idx"] = w
            routed["endpoint"] = self.endpoints[w]
            buckets[w].append(routed)
        return buckets


# ---------------------------------------------------------------------------
# Multi-Turn Prefix Workload Generator (Balanced 4-Domain Per-Rank Coverage)
# ---------------------------------------------------------------------------


class _SimpleFallbackTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return text.split()

    def decode(self, ids: list[Any], skip_special_tokens: bool = True) -> str:
        return " ".join(str(x) for x in ids)


def load_tokenizer_or_fallback(model_path: str, mock_smoke: bool = False) -> tuple[Any, bool]:
    if mock_smoke or not os.path.isdir(model_path):
        return _SimpleFallbackTokenizer(), False
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        return tok, True
    except Exception as exc:
        print(
            f"[WARN] Could not load HF tokenizer from {model_path} ({exc}); using fallback.",
            flush=True,
        )
        return _SimpleFallbackTokenizer(), False


class MultiTurnPrefixWorkloadGenerator:
    """Deterministic multi-turn agent/RAG workload with byte-identical shared prefixes.

    Assigns domains via ``DOMAINS[(s_idx // domain_stride + s_idx) % 4]`` so that
    when ``domain_stride == num_workers``, EVERY DP rank / GPU sees all 4 domains
    evenly (avoiding rank-to-domain aliasing when ``num_workers`` is a multiple of 4).
    """

    PREFIX_DELIMITER = "\n\n=== END OF SHARED AGENT/RAG CONTEXT ===\n\n"

    def __init__(
        self,
        num_sessions: int = 16,
        num_turns: int = 3,
        prefix_tokens: int = 6144,
        turn_tokens: int = 256,
        seed: int = 2026,
        domain_stride: int = 1,
        tokenizer: Any | None = None,
    ) -> None:
        if num_sessions < 1 or num_turns < 1:
            raise ValueError("num_sessions and num_turns must be >= 1")
        self.num_sessions = int(num_sessions)
        self.num_turns = int(num_turns)
        self.prefix_tokens = max(int(prefix_tokens), 32)
        self.turn_tokens = max(int(turn_tokens), 16)
        self.seed = int(seed)
        self.domain_stride = max(int(domain_stride), 1)
        self.tokenizer = tokenizer if tokenizer is not None else _SimpleFallbackTokenizer()

        self._encoded_snippets: dict[str, list[list[Any]]] = {
            dom: [self.tokenizer.encode(txt, add_special_tokens=False) for txt in DOMAIN_CORPORA[dom]]
            for dom in DOMAINS
        }
        self._delim_ids = list(
            self.tokenizer.encode(self.PREFIX_DELIMITER, add_special_tokens=False)
        )
        self.session_domains: dict[int, str] = {}
        self.session_prefixes: dict[int, str] = {}
        self.session_prefix_token_counts: dict[int, int] = {}
        self._build_all_prefixes()

    def _domain_for_session(self, s_idx: int) -> str:
        worker = s_idx % self.domain_stride
        wave = s_idx // self.domain_stride
        return DOMAINS[(wave + worker) % len(DOMAINS)]

    def _build_all_prefixes(self) -> None:
        body_budget = max(self.prefix_tokens - len(self._delim_ids), 16)
        for s_idx in range(self.num_sessions):
            dom = self._domain_for_session(s_idx)
            self.session_domains[s_idx] = dom
            s_seed = (self.seed * 1000003 + s_idx * 7919) & 0xFFFFFFFF
            rng = np.random.default_rng(s_seed)
            header = (
                f"[SessionID=S{s_idx:04d} | Domain={dom} | CorpusSalt={s_seed:08x}] "
                f"Persistent Agent/RAG Knowledge Base Document for session S{s_idx:04d}:\n\n"
            )
            ids = list(self.tokenizer.encode(header, add_special_tokens=False))
            snippets = self._encoded_snippets[dom]
            chunk_idx = 0
            order = rng.permutation(len(snippets)).tolist()
            while len(ids) < body_budget:
                sec_hdr = self.tokenizer.encode(
                    f"\n[Section S{s_idx:04d}.{chunk_idx:03d}] ", add_special_tokens=False
                )
                ids.extend(sec_hdr)
                ids.extend(snippets[order[chunk_idx % len(order)]])
                chunk_idx += 1
                if chunk_idx % len(order) == 0:
                    order = rng.permutation(len(snippets)).tolist()
            ids = ids[:body_budget]
            prefix_body = self.tokenizer.decode(ids, skip_special_tokens=True)
            full_prefix = prefix_body + self.PREFIX_DELIMITER
            self.session_prefixes[s_idx] = full_prefix
            self.session_prefix_token_counts[s_idx] = len(
                self.tokenizer.encode(full_prefix, add_special_tokens=False)
            )

    def build_turn_suffix(self, session_idx: int, turn_idx: int) -> str:
        dom = self.session_domains[session_idx]
        t_seed = (self.seed * 65537 + session_idx * 1013 + turn_idx * 3571) & 0xFFFFFFFF
        rng = np.random.default_rng(t_seed)
        header = (
            f"[Turn={turn_idx} | Session=S{session_idx:04d} | QuerySeed={t_seed:08x}] "
            f"Based strictly on the shared context above, answer follow-up question #{turn_idx}:\n"
        )
        ids = list(self.tokenizer.encode(header, add_special_tokens=False))
        snippets = self._encoded_snippets[dom]
        order = rng.permutation(len(snippets)).tolist()
        cursor = 0
        while len(ids) < self.turn_tokens:
            ids.extend(snippets[order[cursor % len(order)]])
            cursor += 1
            if cursor % len(order) == 0:
                order = rng.permutation(len(snippets)).tolist()
        ids = ids[: self.turn_tokens]
        return self.tokenizer.decode(ids, skip_special_tokens=True) + "\nAnswer:"

    def build_schedule(self) -> list[dict[str, Any]]:
        """Generate turn-major round-robin schedule (Turn 0 -> Turn 1 -> ...)."""
        schedule: list[dict[str, Any]] = []
        req_id = 0
        for turn_idx in range(self.num_turns):
            for s_idx in range(self.num_sessions):
                prefix_text = self.session_prefixes[s_idx]
                suffix_text = self.build_turn_suffix(s_idx, turn_idx)
                schedule.append(
                    {
                        "req_id": req_id,
                        "session_id": f"S{s_idx:04d}",
                        "session_idx": s_idx,
                        "turn_idx": turn_idx,
                        "is_revisit": turn_idx > 0,
                        "domain": self.session_domains[s_idx],
                        "prefix_text": prefix_text,
                        "prompt": prefix_text + suffix_text,
                        "prefix_tokens_est": self.session_prefix_token_counts[s_idx],
                        "prompt_tokens_est": self.session_prefix_token_counts[s_idx]
                        + self.turn_tokens,
                    }
                )
                req_id += 1
        return schedule


# ---------------------------------------------------------------------------
# Sub-Experiment 11A & 11B Variant Specs & CLI Command Builders
# ---------------------------------------------------------------------------


def build_11a_variant_specs(
    kv_offloading_size_gb: float = DEFAULT_KV_OFFLOADING_SIZE_GB,
) -> dict[str, dict[str, Any]]:
    """Build 11A variants comparing strong GPU-prefix baseline vs native CPU KV offload."""
    return {
        "vllm_gpu_prefix_only": {
            "role": "primary_strong_baseline",
            "enable_prefix_caching": True,
            "kv_offloading_size_gb": None,
            "kv_offloading_backend": None,
        },
        "vllm_native_cpu_kv_offload": {
            "role": "candidate_native_v1_offload",
            "enable_prefix_caching": True,
            "kv_offloading_size_gb": float(kv_offloading_size_gb),
            "kv_offloading_backend": "native",
        },
    }


def build_11a_worker_commands(
    variant: str,
    spec: dict[str, Any],
    dp_size: int,
    model_path: str,
    served_model: str,
    base_port: int,
    kv_cache_memory_bytes: int,
    max_model_len: int = 8192,
    block_size: int = 32,
    gpu_mem_util: float = 0.85,
    enable_kv_cache_metrics: bool = True,
    unsafe_override_pinned_cap: bool = False,
    base_env: dict[str, str] | None = None,
) -> tuple[list[tuple[int, int, list[str], dict[str, str]]], dict[str, Any]]:
    """Build ``dp_size`` isolated single-GPU ``vllm serve`` commands for Part 11A.

    Enforces ``MAX_TOTAL_HOST_PINNED_GB`` BEFORE returning any launch command.
    Returns ``(worker_specs, safety_report)`` where each worker spec is
    ``(gpu_id, port, cmd, env)``.
    """
    safety = validate_total_host_pinned_budget(
        num_gpu_workers=dp_size,
        kv_offloading_size_gb=spec.get("kv_offloading_size_gb"),
        unsafe_override=unsafe_override_pinned_cap,
    )

    workers: list[tuple[int, int, list[str], dict[str, str]]] = []
    for gpu_id in range(int(dp_size)):
        port = int(base_port) + gpu_id
        env = dict(base_env) if base_env is not None else os.environ.copy()
        env["MUSA_VISIBLE_DEVICES"] = str(gpu_id)

        cmd = [
            "vllm",
            "serve",
            model_path,
            "--served-model-name",
            served_model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--tensor-parallel-size",
            "1",
            "--data-parallel-size",
            "1",
            "--enforce-eager",
            "--dtype",
            "bfloat16",
            "--block-size",
            str(int(block_size)),
            "--max-model-len",
            str(int(max_model_len)),
            "--gpu-memory-utilization",
            str(gpu_mem_util),
            "--kv-cache-memory-bytes",
            str(int(kv_cache_memory_bytes)),
        ]
        if spec.get("enable_prefix_caching", True):
            cmd.append("--enable-prefix-caching")
        else:
            cmd.append("--no-enable-prefix-caching")
        if enable_kv_cache_metrics:
            cmd.append("--kv-cache-metrics")
        if spec.get("kv_offloading_size_gb") is not None:
            cmd.extend(["--kv-offloading-size", str(spec["kv_offloading_size_gb"])])
            cmd.extend(["--kv-offloading-backend", str(spec["kv_offloading_backend"])])
        workers.append((gpu_id, port, cmd, env))

    return workers, safety


def build_11b_variant_specs(
    kv_offloading_size_gb: float = DEFAULT_KV_OFFLOADING_SIZE_GB,
    eplb_window_size: int = 512,
    eplb_step_interval: int = 192,
    num_redundant_experts: int = 32,
    num_domains: int = 2,
    lut_width: int = 64,
) -> dict[str, dict[str, Any]]:
    """Build 3 controlled 8-GPU Qwen3-30B-A3B DP=8 EP=8 arms for Part 11B."""
    default_eplb_cfg = {
        "window_size": int(eplb_window_size),
        "step_interval": int(eplb_step_interval),
        "num_redundant_experts": int(num_redundant_experts),
        "log_balancedness": True,
        "policy": "default",
        "use_async": False,
    }
    topo_eplb_cfg = {
        "window_size": int(eplb_window_size),
        "step_interval": int(eplb_step_interval),
        "num_redundant_experts": int(num_redundant_experts),
        "log_balancedness": True,
        "policy": "topology_aware",
        "use_async": False,
        "num_domains": int(num_domains),
        "use_source_aware_lut": True,
        "source_aware_lut_width": int(lut_width),
        "prefer_self_gpu": True,
    }
    return {
        "dp8_ep8_default_eplb_gpu_only": {
            "role": "strong_baseline_default_eplb_gpu_prefix",
            "tp_size": 1,
            "dp_size": 8,
            "enable_ep": True,
            "all2all_backend": "mccl_all2all",
            "enable_eplb": True,
            "eplb_config": default_eplb_cfg,
            "enable_prefix_caching": True,
            "kv_offloading_size_gb": None,
            "kv_offloading_backend": None,
        },
        "dp8_ep8_topo_eplb_gpu_only": {
            "role": "ablation_topo_eplb_only",
            "tp_size": 1,
            "dp_size": 8,
            "enable_ep": True,
            "all2all_backend": "mccl_all2all",
            "enable_eplb": True,
            "eplb_config": topo_eplb_cfg,
            "enable_prefix_caching": True,
            "kv_offloading_size_gb": None,
            "kv_offloading_backend": None,
        },
        "dp8_ep8_topo_eplb_cpu_kv_offload": {
            "role": "unified_topo_eplb_plus_v1_cpu_kv_offload",
            "tp_size": 1,
            "dp_size": 8,
            "enable_ep": True,
            "all2all_backend": "mccl_all2all",
            "enable_eplb": True,
            "eplb_config": topo_eplb_cfg,
            "enable_prefix_caching": True,
            "kv_offloading_size_gb": float(kv_offloading_size_gb),
            "kv_offloading_backend": "native",
        },
    }


def build_11b_cluster_commands(
    variant: str,
    spec: dict[str, Any],
    model_path: str,
    served_model: str,
    base_port: int,
    kv_cache_memory_bytes: int,
    *,
    dp_lb_mode: str = "external_lb",
    dp_rpc_port: int = 13345,
    tuned_dir: str = DEFAULT_TUNED_DIR,
    mccl_log_every: int = 240,
    gpu_mem_util: float = 0.72,
    max_model_len: int = 8192,
    block_size: int = 32,
    enable_kv_cache_metrics: bool = True,
    unsafe_override_pinned_cap: bool = False,
    base_env: dict[str, str] | None = None,
) -> tuple[list[tuple[int, int, list[str], dict[str, str]]], dict[str, Any]]:
    """Build unified 8-GPU ``DP=8 EP=8`` cluster launch command(s) for Part 11B.

    Enforces ``MAX_TOTAL_HOST_PINNED_GB`` across all 8 DP ranks before returning.
    In ``external_lb`` mode (default), spawns 8 rank-bound ``vllm serve`` processes
    on ``base_port .. base_port + 7`` joined via ``--data-parallel-external-lb
    --data-parallel-rank i --data-parallel-address 127.0.0.1
    --data-parallel-rpc-port <dp_rpc_port>`` into ONE unified ``EP=8`` MCCL cluster.
    In ``internal_lb`` mode, spawns 1 unified ``vllm serve --data-parallel-size 8``
    process on ``base_port``.
    """
    dp_size = int(spec["dp_size"])
    if dp_lb_mode not in ("external_lb", "internal_lb"):
        raise ValueError(f"Unsupported dp_lb_mode: {dp_lb_mode!r}")

    safety = validate_total_host_pinned_budget(
        num_gpu_workers=dp_size,
        kv_offloading_size_gb=spec.get("kv_offloading_size_gb"),
        unsafe_override=unsafe_override_pinned_cap,
    )

    def _base_mccl_env() -> dict[str, str]:
        env = dict(base_env) if base_env is not None else os.environ.copy()
        env.update(
            {
                "MCCL_BUFFSIZE": "8388608",
                "MCCL_MIN_NCHANNELS": "28",
                "MCCL_MAX_NCHANNELS": "28",
                "VLLM_MCCL_A2A_LOG_EVERY": str(int(mccl_log_every)),
            }
        )
        if tuned_dir and os.path.isdir(tuned_dir):
            env["VLLM_TUNED_CONFIG_FOLDER"] = tuned_dir
        elif os.path.isdir(REPO_TUNED_DIR):
            env["VLLM_TUNED_CONFIG_FOLDER"] = REPO_TUNED_DIR
        return env

    def _common_flags(port: int) -> list[str]:
        cmd = [
            "vllm",
            "serve",
            model_path,
            "--served-model-name",
            served_model,
            "--host",
            "127.0.0.1",
            "--port",
            str(int(port)),
            "--tensor-parallel-size",
            str(int(spec["tp_size"])),
            "--data-parallel-size",
            str(dp_size),
            "--enforce-eager",
            "--gpu-memory-utilization",
            str(gpu_mem_util),
            "--max-model-len",
            str(int(max_model_len)),
            "--dtype",
            "bfloat16",
            "--block-size",
            str(int(block_size)),
            "--kv-cache-memory-bytes",
            str(int(kv_cache_memory_bytes)),
            "--enable-prefix-caching",
        ]
        if enable_kv_cache_metrics:
            cmd.append("--kv-cache-metrics")
        if spec.get("enable_ep"):
            cmd.append("--enable-expert-parallel")
        if spec.get("all2all_backend"):
            cmd.extend(["--all2all-backend", str(spec["all2all_backend"])])
        if spec.get("enable_eplb"):
            cmd.append("--enable-eplb")
            cmd.extend(["--eplb-config", json.dumps(spec["eplb_config"], sort_keys=True)])
        if spec.get("kv_offloading_size_gb") is not None:
            cmd.extend(["--kv-offloading-size", str(spec["kv_offloading_size_gb"])])
            cmd.extend(["--kv-offloading-backend", str(spec["kv_offloading_backend"])])
        return cmd

    procs_spec: list[tuple[int, int, list[str], dict[str, str]]] = []
    if dp_lb_mode == "external_lb":
        for rank in range(dp_size):
            port = int(base_port) + rank
            env = _base_mccl_env()
            env["MUSA_VISIBLE_DEVICES"] = str(rank)
            cmd = _common_flags(port)
            cmd.extend(
                [
                    "--data-parallel-external-lb",
                    "--data-parallel-rank",
                    str(rank),
                    "--data-parallel-address",
                    "127.0.0.1",
                    "--data-parallel-rpc-port",
                    str(int(dp_rpc_port)),
                ]
            )
            procs_spec.append((rank, port, cmd, env))
    else:
        env = _base_mccl_env()
        env.setdefault("MUSA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
        cmd = _common_flags(int(base_port))
        procs_spec.append((0, int(base_port), cmd, env))

    return procs_spec, safety


# ---------------------------------------------------------------------------
# Prometheus /metrics Scraper (Multi-Endpoint Aggregated) & Host RSS Sampler
# ---------------------------------------------------------------------------

_RE_PROM_LINE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|NaN|[+-]?Inf)(?:\s+\d+)?$"
)


def parse_prometheus_metrics(metrics_text: str) -> dict[str, float]:
    """Parse Prometheus exposition format into summed counters / averaged usage gauges."""
    totals: dict[str, float] = {}
    gauges_count: dict[str, int] = {}
    mean_gauge_hints = ("usage_perc", "cache_usage", "hit_rate")

    for raw in metrics_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _RE_PROM_LINE.match(line)
        if not m:
            continue
        name = m.group(1)
        try:
            val = float(m.group(3))
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        totals[name] = totals.get(name, 0.0) + val
        gauges_count[name] = gauges_count.get(name, 0) + 1

    for name, cnt in gauges_count.items():
        if cnt > 1 and any(h in name for h in mean_gauge_hints):
            totals[name] = totals[name] / cnt
    return totals


def fetch_prometheus_metrics(base_url: str, timeout_s: float = 5.0) -> dict[str, float]:
    url = base_url.rstrip("/") + "/metrics"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout_s) as resp:
            if resp.status != 200:
                return {}
            text = resp.read().decode("utf-8", errors="ignore")
            return parse_prometheus_metrics(text)
    except Exception:
        return {}


def fetch_multi_endpoint_prometheus_metrics(
    endpoints: list[str], timeout_s: float = 5.0
) -> dict[str, float]:
    """Aggregate Prometheus metrics across all worker/DP HTTP endpoints."""
    agg: dict[str, float] = {}
    counts: dict[str, int] = {}
    mean_gauge_hints = ("usage_perc", "cache_usage", "hit_rate")
    for ep in endpoints:
        m = fetch_prometheus_metrics(ep, timeout_s=timeout_s)
        for name, val in m.items():
            agg[name] = agg.get(name, 0.0) + val
            counts[name] = counts.get(name, 0) + 1
    for name, cnt in counts.items():
        if cnt > 1 and any(h in name for h in mean_gauge_hints):
            agg[name] = agg[name] / cnt
    return agg


async def async_fetch_multi_endpoint_prometheus_metrics(
    endpoints: list[str], timeout_s: float = 5.0
) -> dict[str, float]:
    """Non-blocking concurrent Prometheus scrape across all endpoints (event-loop safe)."""
    per_ep = await asyncio.gather(
        *(asyncio.to_thread(fetch_prometheus_metrics, ep, timeout_s) for ep in endpoints)
    )
    agg: dict[str, float] = {}
    counts: dict[str, int] = {}
    mean_gauge_hints = ("usage_perc", "cache_usage", "hit_rate")
    for m in per_ep:
        for name, val in m.items():
            agg[name] = agg.get(name, 0.0) + val
            counts[name] = counts.get(name, 0) + 1
    for name, cnt in counts.items():
        if cnt > 1 and any(h in name for h in mean_gauge_hints):
            agg[name] = agg[name] / cnt
    return agg


def _pick_metric_delta(
    before: dict[str, float], after: dict[str, float], candidate_names: tuple[str, ...]
) -> float | None:
    for name in candidate_names:
        if name in after:
            return round(after[name] - before.get(name, 0.0), 4)
    return None


def compute_prometheus_metric_delta(
    before: dict[str, float], after: dict[str, float]
) -> dict[str, Any]:
    """Compute GPU L1 & external/native CPU offload prefix-cache hit rates from /metrics."""
    gpu_hits = _pick_metric_delta(
        before,
        after,
        (
            "vllm:prefix_cache_hits_total",
            "vllm:gpu_prefix_cache_hits_total",
            "vllm:prefix_cache_hits",
            "vllm:gpu_prefix_cache_hits",
        ),
    )
    gpu_queries = _pick_metric_delta(
        before,
        after,
        (
            "vllm:prefix_cache_queries_total",
            "vllm:gpu_prefix_cache_queries_total",
            "vllm:prefix_cache_queries",
            "vllm:gpu_prefix_cache_queries",
        ),
    )
    ext_hits = _pick_metric_delta(
        before,
        after,
        (
            "vllm:external_prefix_cache_hits_total",
            "vllm:external_prefix_cache_hits",
        ),
    )
    ext_queries = _pick_metric_delta(
        before,
        after,
        (
            "vllm:external_prefix_cache_queries_total",
            "vllm:external_prefix_cache_queries",
        ),
    )

    gpu_hit_rate = (
        round(gpu_hits / gpu_queries, 4)
        if gpu_hits is not None and gpu_queries is not None and gpu_queries > 0
        else None
    )
    ext_hit_rate = (
        round(ext_hits / ext_queries, 4)
        if ext_hits is not None and ext_queries is not None and ext_queries > 0
        else None
    )

    combined_hit_rate: float | None = gpu_hit_rate
    if gpu_queries is not None and gpu_queries > 0:
        eff_hits = (gpu_hits or 0.0) + (ext_hits or 0.0)
        combined_hit_rate = round(min(1.0, eff_hits / gpu_queries), 4)
    elif ext_hit_rate is not None:
        combined_hit_rate = ext_hit_rate

    kv_usage = None
    for k in ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"):
        if k in after:
            kv_usage = round(after[k], 4)
            break

    extra_deltas: dict[str, float] = {}
    for name, val in sorted(after.items()):
        low = name.lower()
        if any(tok in low for tok in ("offload", "kv_connector", "prefix_cache", "kv_block")):
            extra_deltas[name] = round(val - before.get(name, 0.0), 4)

    return {
        "prefix_cache_hits_delta": gpu_hits,
        "prefix_cache_queries_delta": gpu_queries,
        "gpu_prefix_cache_hit_rate": gpu_hit_rate,
        "external_prefix_cache_hits_delta": ext_hits,
        "external_prefix_cache_queries_delta": ext_queries,
        "external_prefix_cache_hit_rate": ext_hit_rate,
        "effective_prefix_cache_hit_rate": combined_hit_rate,
        "kv_cache_usage_perc_after": kv_usage,
        "extra_kv_metrics_delta": extra_deltas,
    }


def sample_process_tree_rss_mib(root_pids: list[int] | int | None) -> float:
    """Sum VmRSS (MiB) across one or more root PIDs and all descendants on Linux."""
    if root_pids is None or os.name != "posix" or not os.path.isdir("/proc"):
        return 0.0
    seeds = [root_pids] if isinstance(root_pids, int) else [p for p in root_pids if p]
    if not seeds:
        return 0.0
    try:
        ps_out = subprocess.check_output(["ps", "-eo", "pid,ppid"], text=True, timeout=3)
    except Exception:
        return 0.0

    children_map: dict[int, list[int]] = {}
    for line in ps_out.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        try:
            pid, ppid = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        children_map.setdefault(ppid, []).append(pid)

    visited: set[int] = set()
    stack = list(seeds)
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        stack.extend(children_map.get(cur, ()))

    total_kb = 0
    for pid in visited:
        try:
            with open(f"/proc/{pid}/status", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        toks = line.split()
                        if len(toks) >= 2:
                            total_kb += int(toks[1])
                        break
        except OSError:
            continue
    return round(total_kb / 1024.0, 2)


# ---------------------------------------------------------------------------
# SSE Streaming Client (timeout_s=3600) & Multi-Worker Lockstep Batch Runner
# ---------------------------------------------------------------------------


def parse_sse_data_line(raw_line: str) -> dict[str, Any] | str | None:
    line = raw_line.strip()
    if not line or not line.startswith("data:"):
        return None
    data = line[5:].strip()
    if data == "[DONE]":
        return "DONE"
    try:
        return json.loads(data)
    except json.JSONDecodeError:
        return None


@dataclass
class CompletionResult:
    req_id: int
    domain: str
    ok: bool
    error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    e2el_ms: float = 0.0
    itls_ms: list[float] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


def _consume_sse_obj(obj: dict[str, Any], now: float, t_start: float, state: dict[str, Any]) -> None:
    usage = obj.get("usage")
    if isinstance(usage, dict):
        if usage.get("prompt_tokens") is not None:
            state["prompt_tokens"] = int(usage["prompt_tokens"])
        if usage.get("completion_tokens") is not None:
            state["completion_tokens"] = int(usage["completion_tokens"])
    choices = obj.get("choices") or []
    if choices:
        text = choices[0].get("text")
        if text is not None and text != "":
            if state["ttft_s"] is None:
                state["ttft_s"] = now - t_start
            else:
                state["itls_ms"].append((now - state["last_tok_t"]) * 1e3)
            state["last_tok_t"] = now
            state["chunks"] += 1


async def _read_http_chunked_lines(reader: asyncio.StreamReader) -> list[str]:
    buf = b""
    lines: list[str] = []
    while True:
        size_line = await reader.readline()
        if not size_line:
            break
        size_str = size_line.strip().split(b";", 1)[0]
        if not size_str:
            continue
        chunk_size = int(size_str, 16)
        if chunk_size == 0:
            await reader.readline()
            break
        data = await reader.readexactly(chunk_size)
        await reader.readexactly(2)
        buf += data
        while b"\n" in buf:
            ln, buf = buf.split(b"\n", 1)
            lines.append(ln.decode("utf-8", errors="ignore"))
    if buf:
        lines.append(buf.decode("utf-8", errors="ignore"))
    return lines


async def _stream_completion_aiohttp(
    session: Any, url: str, payload: dict[str, Any], t_start: float, state: dict[str, Any]
) -> str | None:
    try:
        async with session.post(url, json=payload) as resp:
            if resp.status != 200:
                body = (await resp.text())[:300]
                return f"HTTP {resp.status}: {body}"
            async for raw in resp.content:
                parsed = parse_sse_data_line(raw.decode("utf-8", errors="ignore"))
                if parsed is None:
                    continue
                if parsed == "DONE":
                    break
                _consume_sse_obj(parsed, time.perf_counter(), t_start, state)
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


async def _stream_completion_stdlib(
    url: str,
    payload: dict[str, Any],
    t_start: float,
    state: dict[str, Any],
    timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
) -> str | None:
    import urllib.parse

    parsed_url = urllib.parse.urlparse(url)
    host = parsed_url.hostname or "127.0.0.1"
    port = parsed_url.port or 80
    path = parsed_url.path or "/v1/completions"
    if parsed_url.query:
        path += "?" + parsed_url.query
    body_bytes = json.dumps(payload).encode("utf-8")
    req_raw = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Accept: text/event-stream\r\n"
        f"Content-Length: {len(body_bytes)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body_bytes

    writer = None
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port), timeout=min(60.0, timeout_s)
        )
        writer.write(req_raw)
        await writer.drain()

        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        parts = status_line.decode("ascii", errors="ignore").strip().split(None, 2)
        status_code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
        headers: dict[str, str] = {}
        while True:
            hline = await asyncio.wait_for(reader.readline(), timeout=min(60.0, timeout_s))
            if not hline or hline in (b"\r\n", b"\n"):
                break
            k, _, v = hline.decode("latin1").partition(":")
            headers[k.strip().lower()] = v.strip().lower()

        if status_code != 200:
            err_body = (await reader.read(300)).decode("utf-8", errors="ignore")
            return f"HTTP {status_code}: {err_body}"

        is_chunked = "chunked" in headers.get("transfer-encoding", "")
        if is_chunked:
            while True:
                size_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
                if not size_line:
                    break
                size_str = size_line.strip().split(b";", 1)[0]
                if not size_str:
                    continue
                chunk_size = int(size_str, 16)
                if chunk_size == 0:
                    await reader.readline()
                    break
                data = await asyncio.wait_for(reader.readexactly(chunk_size), timeout=timeout_s)
                await reader.readexactly(2)
                for ln in data.decode("utf-8", errors="ignore").splitlines():
                    parsed = parse_sse_data_line(ln)
                    if parsed is None:
                        continue
                    if parsed == "DONE":
                        return None
                    _consume_sse_obj(parsed, time.perf_counter(), t_start, state)
        else:
            while True:
                raw = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
                if not raw:
                    break
                parsed = parse_sse_data_line(raw.decode("utf-8", errors="ignore"))
                if parsed is None:
                    continue
                if parsed == "DONE":
                    break
                _consume_sse_obj(parsed, time.perf_counter(), t_start, state)
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    finally:
        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


async def send_completion(
    url: str,
    model: str,
    prompt_item: dict[str, Any],
    max_tokens: int,
    ignore_eos: bool,
    sem: asyncio.Semaphore,
    session: Any | None = None,
    use_stdlib: bool = False,
    timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
) -> CompletionResult:
    payload = {
        "model": model,
        "prompt": prompt_item["prompt"],
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": bool(ignore_eos),
    }
    async with sem:
        t_start = time.perf_counter()
        state: dict[str, Any] = {
            "ttft_s": None,
            "last_tok_t": None,
            "itls_ms": [],
            "chunks": 0,
            "prompt_tokens": int(prompt_item.get("prompt_tokens_est", 0)),
            "completion_tokens": 0,
        }
        if (not use_stdlib) and session is not None:
            err = await _stream_completion_aiohttp(session, url, payload, t_start, state)
        else:
            err = await _stream_completion_stdlib(
                url, payload, t_start, state, timeout_s=timeout_s
            )

        t_end = time.perf_counter()
        e2el_ms = (t_end - t_start) * 1e3
        ttft_ms = (state["ttft_s"] * 1e3) if state["ttft_s"] is not None else e2el_ms
        n_out = state["completion_tokens"] if state["completion_tokens"] > 0 else state["chunks"]
        tpot_ms = (e2el_ms - ttft_ms) / max(n_out - 1, 1) if n_out > 1 else 0.0

        meta = {
            k: prompt_item[k]
            for k in (
                "session_id",
                "session_idx",
                "turn_idx",
                "is_revisit",
                "prefix_tokens_est",
                "worker_idx",
                "endpoint",
            )
            if k in prompt_item
        }
        return CompletionResult(
            req_id=int(prompt_item["req_id"]),
            domain=str(prompt_item["domain"]),
            ok=(err is None and n_out > 0),
            error=err,
            prompt_tokens=int(state["prompt_tokens"]),
            completion_tokens=int(n_out),
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            e2el_ms=e2el_ms,
            itls_ms=state["itls_ms"],
            meta=meta,
        )


def _query_gpu_mems() -> list[int]:
    try:
        out = subprocess.check_output(
            ["mthreads-gmi", "--query-gpu=memory.used", "--format=csv,noheader"],
            text=True,
            timeout=5,
        )
        vals = []
        for line in out.strip().splitlines():
            m = re.search(r"(\d+)", line)
            if m:
                vals.append(int(m.group(1)))
        return vals
    except Exception:
        return []


async def run_sticky_multi_worker_schedule(
    router: SessionStickyRouter,
    served_model: str,
    schedule: list[dict[str, Any]],
    max_tokens: int,
    *,
    concurrency_per_worker: int = 1,
    sync_turn_barriers: bool = True,
    ignore_eos: bool = True,
    http_backend: str = "auto",
    poll_gpu_mem: bool = True,
    rss_pids: list[int] | None = None,
    timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
) -> tuple[list[CompletionResult], float, int, float]:
    """Execute a turn-major schedule across ``N`` sticky workers with turn-level lockstep.

    Each worker ``w in 0..N-1`` owns its sticky subset ``{s : s % N == w}``.
    When ``concurrency_per_worker == 1`` (default), each worker strictly preserves
    turn-major session order (100% deterministic LRU eviction) while all ``N``
    workers execute concurrently across Turn 0, Turn 1, Turn 2 (synchronized at
    every turn boundary when ``sync_turn_barriers=True`` so all ``N`` GPUs hit
    L2 CPU KV restore simultaneously, saturating PCIe/DDR5).
    """
    use_stdlib = (http_backend == "stdlib") or (aiohttp is None)
    session = None
    total_conc = max(router.num_workers * max(int(concurrency_per_worker), 1), 1)
    if not use_stdlib:
        timeout = aiohttp.ClientTimeout(
            total=float(timeout_s), sock_connect=60, sock_read=min(600.0, float(timeout_s))
        )
        connector = aiohttp.TCPConnector(limit=max(total_conc * 4, 256))
        session = aiohttp.ClientSession(timeout=timeout, connector=connector)

    partitioned = router.partition_schedule_by_worker(schedule)
    turns = sorted({int(item["turn_idx"]) for item in schedule})

    peak_mem_mib = 0
    peak_rss_mib = sample_process_tree_rss_mib(rss_pids)

    async def _poller() -> None:
        nonlocal peak_mem_mib, peak_rss_mib
        while True:
            if poll_gpu_mem:
                mems = _query_gpu_mems()
                if mems:
                    peak_mem_mib = max(peak_mem_mib, max(mems))
            if rss_pids:
                peak_rss_mib = max(peak_rss_mib, sample_process_tree_rss_mib(rss_pids))
            await asyncio.sleep(2.0)

    async def _run_worker_turn(
        worker_idx: int, turn_items: list[dict[str, Any]]
    ) -> list[CompletionResult]:
        if not turn_items:
            return []
        ep = router.endpoints[worker_idx]
        url = ep.rstrip("/") + "/v1/completions"
        sem = asyncio.Semaphore(max(int(concurrency_per_worker), 1))
        if concurrency_per_worker <= 1:
            out: list[CompletionResult] = []
            for item in turn_items:
                out.append(
                    await send_completion(
                        url=url,
                        model=served_model,
                        prompt_item=item,
                        max_tokens=max_tokens,
                        ignore_eos=ignore_eos,
                        sem=sem,
                        session=session,
                        use_stdlib=use_stdlib,
                        timeout_s=timeout_s,
                    )
                )
            return out
        tasks = [
            asyncio.create_task(
                send_completion(
                    url=url,
                    model=served_model,
                    prompt_item=item,
                    max_tokens=max_tokens,
                    ignore_eos=ignore_eos,
                    sem=sem,
                    session=session,
                    use_stdlib=use_stdlib,
                    timeout_s=timeout_s,
                )
            )
            for item in turn_items
        ]
        return list(await asyncio.gather(*tasks))

    try:
        t0 = time.perf_counter()
        poller = asyncio.create_task(_poller())
        all_results: list[CompletionResult] = []
        try:
            if sync_turn_barriers:
                # Lockstep across all N workers at every turn boundary -> real N-way bus contention
                for t_idx in turns:
                    worker_tasks = []
                    for w in range(router.num_workers):
                        t_items = [it for it in partitioned[w] if int(it["turn_idx"]) == t_idx]
                        worker_tasks.append(asyncio.create_task(_run_worker_turn(w, t_items)))
                    per_worker_res = await asyncio.gather(*worker_tasks)
                    for chunk in per_worker_res:
                        all_results.extend(chunk)
            else:
                worker_tasks = [
                    asyncio.create_task(_run_worker_turn(w, partitioned[w]))
                    for w in range(router.num_workers)
                ]
                per_worker_res = await asyncio.gather(*worker_tasks)
                for chunk in per_worker_res:
                    all_results.extend(chunk)
        finally:
            poller.cancel()
        wall_s = time.perf_counter() - t0
        all_results.sort(key=lambda r: r.req_id)
        return all_results, wall_s, peak_mem_mib, peak_rss_mib
    finally:
        if session is not None:
            await session.close()


# ---------------------------------------------------------------------------
# Rank-0 Telemetry Parser & Safe Multi-Process Server Lifecycle
# ---------------------------------------------------------------------------

_RE_WORKER_TAG = re.compile(r"Worker_DP(\d+)_EP(\d+)")
_RE_MCCL_TEL = re.compile(
    r"\[McclAll2All Telemetry calls=(\d+) win_tok=(\d+)\]\s+"
    r"assign\(self=([\d.]+)%\s+same_sw=([\d.]+)%\s+cross_sw=([\d.]+)%\)\s+"
    r"wire_dedup\(same_sw=(\d+)\s+cross_sw=(\d+)\s+cross_wire=([\d.]+)%\s+"
    r"avg_remote_ranks=([\d.]+)/(\d+)\)"
)
_RE_EPLB_BAL = re.compile(
    r"EPLB step:\s*(\d+).*?avg_tokens=([\d.]+),\s*max_tokens=(\d+),\s*balancedness=([\d.]+)"
)
_RE_REARR_DONE = re.compile(r"Rearranged experts\s+in\s+([\d.]+)\s*s")


def parse_server_log_telemetry(log_text: str) -> dict[str, Any]:
    """Parse rank-0 ``[McclAll2All Telemetry]``, EPLB balancedness, and rebalance stalls."""
    tel_entries: list[dict[str, float]] = []
    bal_entries: list[tuple[float, float]] = []
    rebal_stalls_ms: list[float] = []
    moe_cfg_line = ""
    kv_offload_lines: list[str] = []

    for raw_line in log_text.splitlines():
        m_w = _RE_WORKER_TAG.search(raw_line)
        if m_w and (int(m_w.group(1)) != 0 or int(m_w.group(2)) != 0):
            continue
        if not moe_cfg_line and (
            "Using configuration from" in raw_line or "Using default MoE config" in raw_line
        ):
            moe_cfg_line = raw_line.strip()
        if any(k in raw_line for k in ("OffloadingConnector", "kv_offloading", "CPUOffloading")):
            if len(kv_offload_lines) < 12:
                kv_offload_lines.append(raw_line.strip())
        if "(profile)" not in raw_line:
            if m_rd := _RE_REARR_DONE.search(raw_line):
                rebal_stalls_ms.append(round(float(m_rd.group(1)) * 1e3, 2))
        if m_tel := _RE_MCCL_TEL.search(raw_line):
            s_p, sm_p, cr_p = float(m_tel.group(3)), float(m_tel.group(4)), float(m_tel.group(5))
            if (s_p + sm_p + cr_p) > 0.0:
                tel_entries.append(
                    {
                        "self_gpu_pct": s_p,
                        "same_sw_pct": sm_p,
                        "cross_sw_pct": cr_p,
                        "cross_wire_pct": float(m_tel.group(8)),
                        "avg_remote_ranks": float(m_tel.group(9)),
                    }
                )
        if m_bal := _RE_EPLB_BAL.search(raw_line):
            avg_t = float(m_bal.group(2))
            if avg_t > 0.0:
                bal_entries.append((avg_t, float(m_bal.group(4))))

    steady_tel = tel_entries[len(tel_entries) // 3 :] if len(tel_entries) >= 3 else tel_entries
    busy_bal = [b for avg_t, b in bal_entries if avg_t >= 100.0]
    eff_bal = busy_bal if busy_bal else [b for _, b in bal_entries]
    steady_bal = eff_bal[len(eff_bal) // 3 :] if len(eff_bal) >= 6 else eff_bal

    def _avg(k: str) -> float | None:
        return round(float(np.mean([x[k] for x in steady_tel])), 3) if steady_tel else None

    return {
        "mccl_self_gpu_pct": _avg("self_gpu_pct"),
        "mccl_same_sw_pct": _avg("same_sw_pct"),
        "mccl_cross_sw_pct": _avg("cross_sw_pct"),
        "mccl_cross_wire_pct": _avg("cross_wire_pct"),
        "mccl_avg_remote_ranks": _avg("avg_remote_ranks"),
        "eplb_balancedness": round(float(np.mean(steady_bal)), 4) if steady_bal else None,
        "rebalance_count": len(rebal_stalls_ms),
        "rebalance_stall_mean_ms": (
            round(float(np.mean(rebal_stalls_ms)), 2) if rebal_stalls_ms else None
        ),
        "moe_config_line": moe_cfg_line,
        "kv_offload_log_lines": kv_offload_lines,
    }


def extract_log_error_excerpt(log_path: str, max_lines: int = 40) -> str:
    if not log_path or not os.path.exists(log_path):
        return ""
    try:
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except OSError:
        return ""
    err_lines = [
        ln.rstrip()
        for ln in lines
        if any(
            tok in ln
            for tok in ("Traceback", "Error", "Exception", "RuntimeError", "AssertionError", "FATAL")
        )
    ]
    chosen = err_lines[-max_lines:] if err_lines else [ln.rstrip() for ln in lines[-max_lines:]]
    return "\n".join(chosen)


def _pct_or_none(vals: list[float], q: float) -> float | None:
    return round(float(np.percentile(vals, q)), 2) if vals else None


def _cleanup_vllm_servers_safely(
    procs: list[subprocess.Popen[Any]], timeout_s: int = 60
) -> None:
    """Terminate all spawned vLLM PGIDs and wait until all GPUs return to 0 MiB."""
    for proc in procs:
        if proc is not None and proc.poll() is None:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            else:
                proc.terminate()

    for proc in procs:
        if proc is None:
            continue
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass

    if os.name != "posix":
        return

    try:
        ps_out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True, timeout=5)
        my_pid = os.getpid()
        for line in ps_out.splitlines()[1:]:
            parts = line.strip().split(None, 1)
            if len(parts) < 2:
                continue
            pid = int(parts[0])
            cmd = parts[1]
            if pid == my_pid or cmd.startswith(("bash ", "sh ", "/bin/bash", "/bin/sh", "sshd")):
                continue
            if any(
                tok in cmd
                for tok in (
                    "vllm serve",
                    "VLLM::",
                    "EngineCore",
                    "ApiServer_",
                    "Worker_DP",
                    "Worker_TP",
                    "VLLM_DP_Coordinator",
                    "vllm.v1.executor.multiproc_executor",
                )
            ):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
    except Exception:
        pass

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        mems = _query_gpu_mems()
        if not mems or all(m == 0 for m in mems):
            return
        time.sleep(2)
    mems = _query_gpu_mems()
    if mems and any(m > 0 for m in mems):
        raise RuntimeError(f"GPUs did not return to 0 MiB after vLLM shutdown: {mems}")


def _wait_all_servers_health(
    procs_and_ports: list[tuple[subprocess.Popen[Any], int]], timeout_s: int = 480
) -> float:
    """Wait until ALL launched vLLM worker HTTP endpoints return 200 on ``/health``."""
    t0 = time.time()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    ready: set[int] = set()
    while time.time() - t0 < timeout_s:
        for idx, (proc, port) in enumerate(procs_and_ports):
            if proc.poll() is not None:
                raise RuntimeError(
                    f"vllm serve worker #{idx} (port {port}) exited prematurely with code {proc.returncode}"
                )
            if idx in ready:
                continue
            url = f"http://127.0.0.1:{port}/health"
            try:
                with opener.open(url, timeout=2) as resp:
                    if resp.status == 200:
                        ready.add(idx)
            except Exception:
                pass
        if len(ready) == len(procs_and_ports):
            return time.time() - t0
        time.sleep(3)
    missing = [port for idx, (_, port) in enumerate(procs_and_ports) if idx not in ready]
    raise TimeoutError(f"vllm serve workers on ports {missing} did not pass /health within {timeout_s}s")


# ---------------------------------------------------------------------------
# Deterministic Local Mock Servers (11A Multi-GPU Contention + 11B Unified MoE)
# ---------------------------------------------------------------------------


class LocalMockMultiGpuKvServer:
    """Single-worker mock vLLM server modeling GPU L1 LRU + host DDR5 contention.

    Shared ``contention_state`` tracks concurrent L2 restores across all ``N``
    mock workers so ``N=1 -> 4 -> 8`` reproduces realistic host PCIe/DDR5
    bandwidth contention decay while reporting exact Prometheus counters.
    """

    def __init__(
        self,
        worker_idx: int,
        num_workers: int,
        variant: str,
        l1_capacity_prefixes: int = 4,
        enable_prefix_caching: bool = True,
        enable_cpu_offload: bool = False,
        base_prefill_ms: float = 36.0,
        l2_restore_ms_single_gpu: float = 7.2,
        l1_hit_ms: float = 2.0,
        contention_factor: float = 0.08,
    ) -> None:
        self.worker_idx = int(worker_idx)
        self.num_workers = max(int(num_workers), 1)
        self.variant = variant
        self.l1_capacity = max(int(l1_capacity_prefixes), 1)
        self.enable_prefix_caching = enable_prefix_caching
        self.enable_cpu_offload = enable_cpu_offload
        self.base_prefill_ms = base_prefill_ms
        self.l2_restore_ms_single_gpu = l2_restore_ms_single_gpu
        self.l1_hit_ms = l1_hit_ms
        self.contention_factor = contention_factor

        self._l1_lru: OrderedDict[str, int] = OrderedDict()
        self._l2_pool: dict[str, int] = {}
        self.gpu_queries = 0
        self.gpu_hits = 0
        self.ext_queries = 0
        self.ext_hits = 0
        self._server: asyncio.AbstractServer | None = None
        self.port: int = 0

    def _extract_prefix_key(self, prompt: str) -> tuple[str, int, int]:
        delim = MultiTurnPrefixWorkloadGenerator.PREFIX_DELIMITER
        if delim in prompt:
            prefix, suffix = prompt.split(delim, 1)
            return prefix, max(len(prefix.split()), 64), max(len(suffix.split()), 8)
        toks = max(len(prompt.split()), 16)
        return prompt[:128], toks, 0

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req_line = await reader.readline()
            if not req_line:
                return
            parts = req_line.decode("ascii", errors="ignore").strip().split()
            method = parts[0] if parts else "GET"
            path = parts[1] if len(parts) > 1 else "/"
            content_len = 0
            while True:
                h = await reader.readline()
                if not h or h in (b"\r\n", b"\n"):
                    break
                k, _, v = h.decode("latin1").partition(":")
                if k.strip().lower() == "content-length":
                    content_len = int(v.strip())
            body = await reader.readexactly(content_len) if content_len > 0 else b""

            if path == "/health":
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK")
                await writer.drain()
                return

            if path == "/metrics":
                usage = min(1.0, len(self._l1_lru) / max(self.l1_capacity, 1))
                lines = [
                    "# TYPE vllm:prefix_cache_queries_total counter",
                    f'vllm:prefix_cache_queries_total{{engine="{self.worker_idx}"}} {self.gpu_queries}',
                    "# TYPE vllm:prefix_cache_hits_total counter",
                    f'vllm:prefix_cache_hits_total{{engine="{self.worker_idx}"}} {self.gpu_hits}',
                    "# TYPE vllm:kv_cache_usage_perc gauge",
                    f'vllm:kv_cache_usage_perc{{engine="{self.worker_idx}"}} {usage:.4f}',
                ]
                if self.enable_cpu_offload:
                    lines.extend(
                        [
                            "# TYPE vllm:external_prefix_cache_queries_total counter",
                            f'vllm:external_prefix_cache_queries_total{{engine="{self.worker_idx}"}} {self.ext_queries}',
                            "# TYPE vllm:external_prefix_cache_hits_total counter",
                            f'vllm:external_prefix_cache_hits_total{{engine="{self.worker_idx}"}} {self.ext_hits}',
                        ]
                    )
                txt = ("\n".join(lines) + "\n").encode("utf-8")
                writer.write(
                    f"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {len(txt)}\r\n"
                    f"Connection: close\r\n\r\n".encode("ascii")
                    + txt
                )
                await writer.drain()
                return

            if method == "POST" and path == "/v1/completions":
                payload = json.loads(body.decode("utf-8"))
                prompt = str(payload.get("prompt", ""))
                max_tok = min(int(payload.get("max_tokens", 8)), 16)
                prefix_key, prefix_toks, suffix_toks = self._extract_prefix_key(prompt)
                prompt_toks = prefix_toks + suffix_toks

                # Multi-GPU host bus contention scales smoothly with num_workers
                bus_slowdown = 1.0 + self.contention_factor * max(self.num_workers - 1, 0)

                if not self.enable_prefix_caching:
                    ttft_ms = self.base_prefill_ms
                else:
                    self.gpu_queries += prompt_toks
                    if prefix_key in self._l1_lru:
                        self._l1_lru.move_to_end(prefix_key)
                        self.gpu_hits += prefix_toks
                        ttft_ms = self.l1_hit_ms
                    else:
                        if self.enable_cpu_offload:
                            self.ext_queries += prompt_toks
                            if prefix_key in self._l2_pool:
                                self.ext_hits += prefix_toks
                                ttft_ms = self.l2_restore_ms_single_gpu * bus_slowdown
                            else:
                                ttft_ms = self.base_prefill_ms
                        else:
                            ttft_ms = self.base_prefill_ms
                        if len(self._l1_lru) >= self.l1_capacity:
                            evicted_k, evicted_toks = self._l1_lru.popitem(last=False)
                            if self.enable_cpu_offload:
                                self._l2_pool[evicted_k] = evicted_toks
                        self._l1_lru[prefix_key] = prefix_toks
                        if self.enable_cpu_offload:
                            self._l2_pool[prefix_key] = prefix_toks

                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Connection: close\r\n\r\n"
                )
                await writer.drain()
                await asyncio.sleep(ttft_ms / 1e3)
                for idx in range(max_tok):
                    if idx > 0:
                        await asyncio.sleep(0.001)
                    chunk = {"choices": [{"text": f"t{idx} "}]}
                    writer.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    await writer.drain()
                usage_chunk = {
                    "choices": [],
                    "usage": {"prompt_tokens": prompt_toks, "completion_tokens": max_tok},
                }
                writer.write(f"data: {json.dumps(usage_chunk)}\n\n".encode("utf-8"))
                writer.write(b"data: [DONE]\n\n")
                await writer.drain()
                return

            writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def start(self) -> int:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = int(self._server.sockets[0].getsockname()[1])
        return self.port

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()


# ---------------------------------------------------------------------------
# Summary & Analysis Helpers
# ---------------------------------------------------------------------------


def _write_csv(rows: list[dict[str, Any]], path: str) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fieldnames: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _summarize_results_row(
    results: list[CompletionResult],
    wall_s: float,
    prom_delta: dict[str, Any],
    rss_before_mib: float,
    rss_after_mib: float,
    rss_peak_mib: float,
    peak_gpu_mib: int,
    num_turns: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ok_res = [r for r in results if r.ok]
    init_ttfts = [r.ttft_ms for r in ok_res if not r.meta.get("is_revisit", False)]
    rev_ttfts = [r.ttft_ms for r in ok_res if r.meta.get("is_revisit", False)]
    all_ttfts = [r.ttft_ms for r in ok_res]
    all_e2els = [r.e2el_ms for r in ok_res]
    all_itls = [x for r in ok_res for x in r.itls_ms]
    tot_in = sum(r.prompt_tokens for r in ok_res)
    tot_out = sum(r.completion_tokens for r in ok_res)

    per_turn: list[dict[str, Any]] = []
    for t_idx in range(num_turns):
        t_res = [r for r in ok_res if r.meta.get("turn_idx") == t_idx]
        t_ttfts = [r.ttft_ms for r in t_res]
        per_turn.append(
            {
                "turn_idx": t_idx,
                "is_revisit": t_idx > 0,
                "completed": len(t_res),
                "ttft_p50_ms": _pct_or_none(t_ttfts, 50),
                "ttft_p95_ms": _pct_or_none(t_ttfts, 95),
                "ttft_p99_ms": _pct_or_none(t_ttfts, 99),
                "ttft_mean_ms": round(float(np.mean(t_ttfts)), 2) if t_ttfts else None,
            }
        )

    metrics = {
        "completed_requests": len(ok_res),
        "failed_requests": len(results) - len(ok_res),
        "wall_s": round(wall_s, 3),
        "prefill_tok_s": round(tot_in / wall_s, 2) if wall_s > 0 else 0.0,
        "output_tok_s": round(tot_out / wall_s, 2) if wall_s > 0 else 0.0,
        "init_ttft_p50_ms": _pct_or_none(init_ttfts, 50),
        "init_ttft_p95_ms": _pct_or_none(init_ttfts, 95),
        "init_ttft_p99_ms": _pct_or_none(init_ttfts, 99),
        "revisit_ttft_p50_ms": _pct_or_none(rev_ttfts, 50),
        "revisit_ttft_p95_ms": _pct_or_none(rev_ttfts, 95),
        "revisit_ttft_p99_ms": _pct_or_none(rev_ttfts, 99),
        "all_ttft_p50_ms": _pct_or_none(all_ttfts, 50),
        "all_ttft_p99_ms": _pct_or_none(all_ttfts, 99),
        "itl_p50_ms": _pct_or_none(all_itls, 50),
        "itl_p99_ms": _pct_or_none(all_itls, 99),
        "e2el_p50_ms": _pct_or_none(all_e2els, 50),
        "e2el_p99_ms": _pct_or_none(all_e2els, 99),
        "gpu_prefix_cache_hit_rate": prom_delta["gpu_prefix_cache_hit_rate"],
        "external_prefix_cache_hit_rate": prom_delta["external_prefix_cache_hit_rate"],
        "effective_prefix_cache_hit_rate": prom_delta["effective_prefix_cache_hit_rate"],
        "prefix_cache_hits_delta": prom_delta["prefix_cache_hits_delta"],
        "prefix_cache_queries_delta": prom_delta["prefix_cache_queries_delta"],
        "kv_cache_usage_perc_after": prom_delta["kv_cache_usage_perc_after"],
        "host_rss_before_gib": round(rss_before_mib / 1024.0, 3),
        "host_rss_after_gib": round(rss_after_mib / 1024.0, 3),
        "host_rss_peak_gib": round(rss_peak_mib / 1024.0, 3),
        "host_rss_delta_gib": round((rss_after_mib - rss_before_mib) / 1024.0, 3),
        "peak_gpu_mem_gib": round(peak_gpu_mib / 1024.0, 2),
    }
    return metrics, per_turn


def analyze_11a_scaling(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute DP=1 -> 4 -> 8 speedup decay, bus contention factor, and aggregate scaling."""
    by_dp: dict[int, dict[str, dict[str, Any]]] = {}
    for r in rows:
        dp = int(r["dp_size"])
        by_dp.setdefault(dp, {})[str(r["variant"])] = r

    per_dp_comparison: dict[str, Any] = {}
    dp1_offload_prefill = None
    dp1_offload_speedup = None

    for dp in sorted(by_dp.keys()):
        base = by_dp[dp].get("vllm_gpu_prefix_only")
        cand = by_dp[dp].get("vllm_native_cpu_kv_offload")
        entry: dict[str, Any] = {"dp_size": dp}
        if base and cand and base.get("status") == "ok" and cand.get("status") == "ok":
            b_rev = base.get("revisit_ttft_p50_ms")
            c_rev = cand.get("revisit_ttft_p50_ms")
            b_pf = base.get("prefill_tok_s") or 0.0
            c_pf = cand.get("prefill_tok_s") or 0.0
            if b_rev and c_rev and c_rev > 0:
                sp = round(b_rev / c_rev, 3)
                entry["revisit_ttft_p50_speedup_x"] = sp
                entry["revisit_ttft_p50_reduction_pct"] = round((1.0 - c_rev / b_rev) * 100.0, 2)
                if dp == 1:
                    dp1_offload_speedup = sp
            if b_pf > 0 and c_pf > 0:
                entry["prefill_tok_s_gain_pct"] = round((c_pf - b_pf) / b_pf * 100.0, 2)
                if dp == 1:
                    dp1_offload_prefill = c_pf
            entry["offload_prefill_tok_s"] = c_pf
            entry["baseline_prefill_tok_s"] = b_pf
            entry["external_prefix_cache_hit_rate"] = cand.get("external_prefix_cache_hit_rate")
        per_dp_comparison[f"dp{dp}"] = entry

    for dp_key, entry in per_dp_comparison.items():
        dp = int(entry["dp_size"])
        if dp1_offload_prefill and entry.get("offload_prefill_tok_s"):
            agg_scale = entry["offload_prefill_tok_s"] / dp1_offload_prefill
            entry["aggregate_prefill_scaling_vs_dp1_x"] = round(agg_scale, 3)
            entry["scaling_efficiency_pct"] = round((agg_scale / dp) * 100.0, 2)
        if dp1_offload_speedup and entry.get("revisit_ttft_p50_speedup_x"):
            entry["bus_contention_retention_vs_dp1_pct"] = round(
                (entry["revisit_ttft_p50_speedup_x"] / dp1_offload_speedup) * 100.0, 2
            )

    return per_dp_comparison


def analyze_11b_unified_stack(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Isolate Topo-EPLB gain vs CPU KV offload gain vs unified stack gain."""
    by_var = {str(r["variant"]): r for r in rows}
    base = by_var.get("dp8_ep8_default_eplb_gpu_only")
    topo = by_var.get("dp8_ep8_topo_eplb_gpu_only")
    unified = by_var.get("dp8_ep8_topo_eplb_cpu_kv_offload")

    def _pair(a: dict[str, Any] | None, b: dict[str, Any] | None) -> dict[str, Any]:
        if not a or not b or a.get("status") != "ok" or b.get("status") != "ok":
            return {"comparable": False}
        out: dict[str, Any] = {"comparable": True}
        if a.get("revisit_ttft_p50_ms") and b.get("revisit_ttft_p50_ms"):
            out["revisit_ttft_p50_speedup_x"] = round(
                a["revisit_ttft_p50_ms"] / b["revisit_ttft_p50_ms"], 3
            )
            out["revisit_ttft_p50_reduction_pct"] = round(
                (1.0 - b["revisit_ttft_p50_ms"] / a["revisit_ttft_p50_ms"]) * 100.0, 2
            )
        if a.get("prefill_tok_s") and b.get("prefill_tok_s"):
            out["prefill_tok_s_gain_pct"] = round(
                (b["prefill_tok_s"] - a["prefill_tok_s"]) / a["prefill_tok_s"] * 100.0, 2
            )
        if a.get("output_tok_s") and b.get("output_tok_s"):
            out["output_tok_s_gain_pct"] = round(
                (b["output_tok_s"] - a["output_tok_s"]) / a["output_tok_s"] * 100.0, 2
            )
        if a.get("mccl_cross_sw_pct") is not None and b.get("mccl_cross_sw_pct") is not None:
            out["cross_sw_delta_pp"] = round(
                b["mccl_cross_sw_pct"] - a["mccl_cross_sw_pct"], 2
            )
        return out

    return {
        "topo_eplb_isolated_vs_default_gpu_only": _pair(base, topo),
        "cpu_kv_offload_isolated_vs_topo_gpu_only": _pair(topo, unified),
        "unified_stack_vs_default_gpu_only": _pair(base, unified),
    }


# ---------------------------------------------------------------------------
# Sub-Experiment 11A Runner: Multi-GPU Native CPU KV Offload Scaling
# ---------------------------------------------------------------------------


async def run_subexp_11a_multi_dp_kv(args: argparse.Namespace) -> dict[str, Any]:
    os.makedirs(args.output_dir, exist_ok=True)
    log_dir = os.path.join(args.output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    dp_sizes = [int(d) for d in args.dp_sizes]
    if args.mock_smoke:
        sessions_per_gpu = min(int(args.sessions_per_gpu), 8)
        num_turns = min(int(args.num_turns), 3)
        prefix_tokens = 256
        turn_tokens = 32
        out_tokens = 8
        l1_target_sessions = 2
    else:
        sessions_per_gpu = int(args.sessions_per_gpu)
        num_turns = int(args.num_turns)
        prefix_tokens = int(args.prefix_tokens)
        turn_tokens = int(args.turn_tokens)
        out_tokens = int(args.out_tokens)
        l1_target_sessions = int(args.l1_target_sessions)

    # Validate hard host pinned memory cap upfront for ALL requested dp_sizes!
    variant_specs = build_11a_variant_specs(kv_offloading_size_gb=args.kv_offloading_size_gb)
    safety_checks: dict[str, Any] = {}
    for dp in dp_sizes:
        for variant in args.variants_11a:
            safety_checks[f"dp{dp}_{variant}"] = validate_total_host_pinned_budget(
                num_gpu_workers=dp,
                kv_offloading_size_gb=variant_specs[variant]["kv_offloading_size_gb"],
                unsafe_override=args.unsafe_override_pinned_cap,
            )

    budget_info = compute_controlled_kv_cache_bytes(
        prefix_tokens=prefix_tokens,
        turn_tokens=turn_tokens,
        out_tokens=out_tokens,
        l1_target_sessions=l1_target_sessions,
        kv_bytes_per_token=compute_kv_bytes_per_token(QWEN3_8B_KV_SPEC),
    )
    kv_cache_bytes = (
        int(args.kv_cache_memory_bytes)
        if args.kv_cache_memory_bytes is not None
        else int(budget_info["kv_cache_memory_bytes"])
    )

    tokenizer, real_tok = load_tokenizer_or_fallback(args.kv_model_path, mock_smoke=args.mock_smoke)
    print(
        f"\n[11A] Multi-GPU vLLM V1 Native CPU KV Offload Scaling (Qwen3-8B, real_tok={real_tok})\n"
        f"      dp_sizes={dp_sizes}, variants={args.variants_11a}, "
        f"sessions/GPU={sessions_per_gpu} x {num_turns} turns, "
        f"prefix={prefix_tokens} + turn={turn_tokens} + out={out_tokens}\n"
        f"      L1 KV/GPU={kv_cache_bytes / (1024**3):.3f} GiB (~{budget_info['est_l1_prefix_capacity']:.2f} prefixes), "
        f"offload={args.kv_offloading_size_gb:.1f} GiB/GPU (max total {max(dp_sizes) * args.kv_offloading_size_gb:.1f} GiB <= {MAX_TOTAL_HOST_PINNED_GB:.1f} GiB)",
        flush=True,
    )

    csv_rows: list[dict[str, Any]] = []
    run_details: dict[str, Any] = {}

    for dp in dp_sizes:
        total_sessions = sessions_per_gpu * dp
        wl_gen = MultiTurnPrefixWorkloadGenerator(
            num_sessions=total_sessions,
            num_turns=num_turns,
            prefix_tokens=prefix_tokens,
            turn_tokens=turn_tokens,
            seed=args.seed,
            domain_stride=dp,
            tokenizer=tokenizer,
        )
        schedule = wl_gen.build_schedule()

        for variant in args.variants_11a:
            spec = variant_specs[variant]
            run_key = f"dp{dp}_{variant}"
            worker_cmds, safety = build_11a_worker_commands(
                variant=variant,
                spec=spec,
                dp_size=dp,
                model_path=args.kv_model_path,
                served_model=args.kv_served_model,
                base_port=args.base_port,
                kv_cache_memory_bytes=kv_cache_bytes,
                max_model_len=args.kv_max_model_len,
                block_size=args.block_size,
                gpu_mem_util=args.kv_gpu_mem_util,
                enable_kv_cache_metrics=not args.no_kv_cache_metrics,
                unsafe_override_pinned_cap=args.unsafe_override_pinned_cap,
            )

            print(
                f"\n{'=' * 78}\n[11A | {run_key}] DP={dp} ({total_sessions} sessions x {num_turns} turns, "
                f"total_pinned={safety['total_host_pinned_gb']:.1f} GiB)\n{'=' * 78}",
                flush=True,
            )

            procs: list[subprocess.Popen[Any]] = []
            log_files: list[Any] = []
            log_paths: list[str] = []
            mock_servers: list[LocalMockMultiGpuKvServer] = []
            endpoints: list[str] = []
            status = "ok"
            err_msg = ""
            startup_s = 0.0
            prom_before: dict[str, float] = {}
            prom_after: dict[str, float] = {}
            rss_before = rss_after = rss_peak = 0.0
            results: list[CompletionResult] = []
            wall_s = 0.0
            peak_gpu_mib = 0

            try:
                if args.mock_smoke:
                    for w in range(dp):
                        ms = LocalMockMultiGpuKvServer(
                            worker_idx=w,
                            num_workers=dp,
                            variant=variant,
                            l1_capacity_prefixes=l1_target_sessions,
                            enable_prefix_caching=bool(spec["enable_prefix_caching"]),
                            enable_cpu_offload=spec["kv_offloading_size_gb"] is not None,
                        )
                        p = await ms.start()
                        mock_servers.append(ms)
                        endpoints.append(f"http://127.0.0.1:{p}")
                elif args.launch_server:
                    _cleanup_vllm_servers_safely([])
                    procs_and_ports: list[tuple[subprocess.Popen[Any], int]] = []
                    for gpu_id, port, cmd, env in worker_cmds:
                        lp = os.path.join(log_dir, f"vllm_11a_{run_key}_gpu{gpu_id}.log")
                        log_paths.append(lp)
                        lf = open(lp, "w", encoding="utf-8")
                        log_files.append(lf)
                        proc = subprocess.Popen(
                            cmd,
                            stdout=lf,
                            stderr=subprocess.STDOUT,
                            env=env,
                            start_new_session=True,
                        )
                        procs.append(proc)
                        procs_and_ports.append((proc, port))
                        endpoints.append(f"http://127.0.0.1:{port}")
                    startup_s = _wait_all_servers_health(procs_and_ports, timeout_s=480)
                    print(f"  All {dp} workers healthy in {startup_s:.1f}s", flush=True)
                else:
                    endpoints = [f"http://127.0.0.1:{args.base_port + w}" for w in range(dp)]

                router = SessionStickyRouter(endpoints)
                pids = [p.pid for p in procs] if procs else None
                prom_before = await async_fetch_multi_endpoint_prometheus_metrics(endpoints)
                rss_before = sample_process_tree_rss_mib(pids)

                results, wall_s, peak_gpu_mib, rss_peak = await run_sticky_multi_worker_schedule(
                    router=router,
                    served_model=args.kv_served_model,
                    schedule=schedule,
                    max_tokens=out_tokens,
                    concurrency_per_worker=1,
                    sync_turn_barriers=True,
                    ignore_eos=True,
                    http_backend=args.http_backend,
                    poll_gpu_mem=not args.mock_smoke,
                    rss_pids=pids,
                    timeout_s=args.timeout_s,
                )

                prom_after = await async_fetch_multi_endpoint_prometheus_metrics(endpoints)
                rss_after = sample_process_tree_rss_mib(pids)
                if not any(r.ok for r in results):
                    status = "all_requests_failed"
                    err_msg = results[0].error if results and results[0].error else "0 ok"
            except Exception as exc:
                status = "server_error"
                err_msg = f"{type(exc).__name__}: {exc}"
                print(f"  [11A ERROR | {run_key}] {err_msg}", flush=True)
            finally:
                for ms in mock_servers:
                    await ms.stop()
                if procs:
                    _cleanup_vllm_servers_safely(procs)
                for lf in log_files:
                    try:
                        lf.close()
                    except Exception:
                        pass

            prom_delta = compute_prometheus_metric_delta(prom_before, prom_after)
            metrics, per_turn = _summarize_results_row(
                results=results,
                wall_s=wall_s,
                prom_delta=prom_delta,
                rss_before_mib=rss_before,
                rss_after_mib=rss_after,
                rss_peak_mib=rss_peak,
                peak_gpu_mib=peak_gpu_mib,
                num_turns=num_turns,
            )

            row: dict[str, Any] = {
                "subexp": "11a_multi_dp_kv",
                "dp_size": dp,
                "variant": variant,
                "role": spec["role"],
                "status": status,
                "error": err_msg[:240],
                "startup_s": round(startup_s, 2),
                "sessions_per_gpu": sessions_per_gpu,
                "total_sessions": total_sessions,
                "num_turns": num_turns,
                "prefix_tokens": prefix_tokens,
                "turn_tokens": turn_tokens,
                "out_tokens": out_tokens,
                "block_size": args.block_size,
                "kv_cache_memory_gib": round(kv_cache_bytes / (1024**3), 3),
                "kv_offloading_size_gb_per_gpu": safety["per_gpu_offload_gb"],
                "total_host_pinned_gb": safety["total_host_pinned_gb"],
                **metrics,
            }
            csv_rows.append(row)

            rank0_log_text = ""
            if log_paths and os.path.exists(log_paths[0]):
                with open(log_paths[0], "r", encoding="utf-8", errors="ignore") as f:
                    rank0_log_text = f.read()

            run_details[run_key] = {
                **row,
                "safety_check": safety,
                "per_turn": per_turn,
                "prometheus_metrics": prom_delta,
                "server_log_telemetry": parse_server_log_telemetry(rank0_log_text),
                "log_error_excerpt": (
                    extract_log_error_excerpt(log_paths[0]) if (err_msg and log_paths) else ""
                ),
                "server_log_paths": log_paths,
            }
            print(
                f"  [11A SUMMARY | {run_key}] status={status} | "
                f"revisit_TTFT_p50={row['revisit_ttft_p50_ms']}ms | "
                f"prefill={row['prefill_tok_s']} tok/s | "
                f"gpu_hit={row['gpu_prefix_cache_hit_rate']} | "
                f"ext_hit={row['external_prefix_cache_hit_rate']}",
                flush=True,
            )

    scaling_analysis = analyze_11a_scaling(csv_rows)
    csv_path = os.path.join(args.output_dir, "11a_vllm_multi_gpu_kv_scaling.csv")
    json_path = os.path.join(args.output_dir, "11a_vllm_multi_gpu_kv_scaling.json")
    _write_csv(csv_rows, csv_path)

    doc = {
        "meta": {
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "mock_smoke": bool(args.mock_smoke),
            "model_path": args.kv_model_path,
            "served_model": args.kv_served_model,
            "dp_sizes": dp_sizes,
            "variants": list(args.variants_11a),
            "routing_policy": "session_sticky_hash (worker = session_idx % dp_size)",
            "turn_barrier_lockstep": True,
            "sessions_per_gpu": sessions_per_gpu,
            "num_turns": num_turns,
            "prefix_tokens": prefix_tokens,
            "turn_tokens": turn_tokens,
            "out_tokens": out_tokens,
            "block_size": args.block_size,
            "kv_budget_per_gpu": {**budget_info, "kv_cache_memory_bytes_applied": kv_cache_bytes},
            "oversubscription_ratio": round(
                sessions_per_gpu / max(budget_info["est_l1_prefix_capacity"], 1e-6), 2
            ),
            "max_total_host_pinned_gb": MAX_TOTAL_HOST_PINNED_GB,
            "safety_checks": safety_checks,
            "csv_path": csv_path,
        },
        "scaling_analysis": scaling_analysis,
        "runs": run_details,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    print(f"\n[11A DONE] Saved multi-GPU KV scaling artifacts -> {csv_path}", flush=True)
    return doc


# ---------------------------------------------------------------------------
# Sub-Experiment 11B Runner: Unified Qwen3-30B-A3B DP=8 EP=8 + Topo-EPLB + KV
# ---------------------------------------------------------------------------


async def run_subexp_11b_moe_eplb_kv(args: argparse.Namespace) -> dict[str, Any]:
    os.makedirs(args.output_dir, exist_ok=True)
    log_dir = os.path.join(args.output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    dp_size = 8
    if args.mock_smoke:
        sessions_per_rank = min(int(args.moe_sessions_per_rank), 8)
        num_turns = min(int(args.moe_num_turns), 3)
        prefix_tokens = 256
        turn_tokens = 32
        out_tokens = 8
        l1_target_sessions = 2
    else:
        sessions_per_rank = int(args.moe_sessions_per_rank)
        num_turns = int(args.moe_num_turns)
        prefix_tokens = int(args.moe_prefix_tokens)
        turn_tokens = int(args.moe_turn_tokens)
        out_tokens = int(args.moe_out_tokens)
        l1_target_sessions = int(args.moe_l1_target_sessions)

    total_sessions = sessions_per_rank * dp_size
    variant_specs = build_11b_variant_specs(
        kv_offloading_size_gb=args.kv_offloading_size_gb,
        eplb_window_size=args.eplb_window_size,
        eplb_step_interval=args.eplb_step_interval,
        num_redundant_experts=args.num_redundant_experts,
    )
    safety_checks: dict[str, Any] = {}
    for variant in args.variants_11b:
        safety_checks[variant] = validate_total_host_pinned_budget(
            num_gpu_workers=dp_size,
            kv_offloading_size_gb=variant_specs[variant]["kv_offloading_size_gb"],
            unsafe_override=args.unsafe_override_pinned_cap,
        )

    budget_info = compute_controlled_kv_cache_bytes(
        prefix_tokens=prefix_tokens,
        turn_tokens=turn_tokens,
        out_tokens=out_tokens,
        l1_target_sessions=l1_target_sessions,
        kv_bytes_per_token=compute_kv_bytes_per_token(QWEN3_30B_A3B_KV_SPEC),
    )
    kv_cache_bytes = (
        int(args.moe_kv_cache_memory_bytes)
        if args.moe_kv_cache_memory_bytes is not None
        else int(budget_info["kv_cache_memory_bytes"])
    )

    tokenizer, real_tok = load_tokenizer_or_fallback(
        args.moe_model_path, mock_smoke=args.mock_smoke
    )
    wl_gen = MultiTurnPrefixWorkloadGenerator(
        num_sessions=total_sessions,
        num_turns=num_turns,
        prefix_tokens=prefix_tokens,
        turn_tokens=turn_tokens,
        seed=args.seed,
        domain_stride=dp_size,
        tokenizer=tokenizer,
    )
    schedule = wl_gen.build_schedule()

    print(
        f"\n[11B] Unified Qwen3-30B-A3B DP=8 EP=8 + Topo-EPLB + V1 Native CPU KV Offload (real_tok={real_tok})\n"
        f"      variants={args.variants_11b}, dp_lb_mode={args.moe_dp_lb_mode}, "
        f"sessions={total_sessions} ({sessions_per_rank}/rank) x {num_turns} turns\n"
        f"      prefix={prefix_tokens} + turn={turn_tokens} + out={out_tokens}, "
        f"L1 KV/rank={kv_cache_bytes / (1024**3):.3f} GiB (~{budget_info['est_l1_prefix_capacity']:.2f} prefixes), "
        f"offload={args.kv_offloading_size_gb:.1f} GiB/GPU (total {dp_size * args.kv_offloading_size_gb:.1f} GiB <= {MAX_TOTAL_HOST_PINNED_GB:.1f} GiB)",
        flush=True,
    )

    csv_rows: list[dict[str, Any]] = []
    variant_details: dict[str, Any] = {}

    for variant in args.variants_11b:
        spec = variant_specs[variant]
        cluster_cmds, safety = build_11b_cluster_commands(
            variant=variant,
            spec=spec,
            model_path=args.moe_model_path,
            served_model=args.moe_served_model,
            base_port=args.base_port,
            kv_cache_memory_bytes=kv_cache_bytes,
            dp_lb_mode=args.moe_dp_lb_mode,
            dp_rpc_port=args.dp_rpc_port,
            tuned_dir=args.tuned_dir,
            mccl_log_every=args.mccl_log_every,
            gpu_mem_util=args.moe_gpu_mem_util,
            max_model_len=args.moe_max_model_len,
            block_size=args.block_size,
            enable_kv_cache_metrics=not args.no_kv_cache_metrics,
            unsafe_override_pinned_cap=args.unsafe_override_pinned_cap,
        )

        print(
            f"\n{'=' * 78}\n[11B | {variant}] mode={args.moe_dp_lb_mode}, "
            f"eplb={spec['eplb_config']['policy']}, "
            f"total_pinned={safety['total_host_pinned_gb']:.1f} GiB\n{'=' * 78}",
            flush=True,
        )

        procs: list[subprocess.Popen[Any]] = []
        log_files: list[Any] = []
        log_paths: list[str] = []
        mock_servers: list[LocalMockMultiGpuKvServer] = []
        endpoints: list[str] = []
        status = "ok"
        err_msg = ""
        startup_s = 0.0
        prom_before: dict[str, float] = {}
        prom_after: dict[str, float] = {}
        rss_before = rss_after = rss_peak = 0.0
        results: list[CompletionResult] = []
        wall_s = 0.0
        peak_gpu_mib = 0

        try:
            if args.mock_smoke:
                is_topo = spec["eplb_config"]["policy"] == "topology_aware"
                base_prefill = 30.0 if is_topo else 36.0
                n_mock = dp_size if args.moe_dp_lb_mode == "external_lb" else 1
                for w in range(n_mock):
                    ms = LocalMockMultiGpuKvServer(
                        worker_idx=w,
                        num_workers=dp_size,
                        variant=variant,
                        l1_capacity_prefixes=l1_target_sessions,
                        enable_prefix_caching=True,
                        enable_cpu_offload=spec["kv_offloading_size_gb"] is not None,
                        base_prefill_ms=base_prefill,
                        l2_restore_ms_single_gpu=6.5,
                        contention_factor=0.06,
                    )
                    p = await ms.start()
                    mock_servers.append(ms)
                    endpoints.append(f"http://127.0.0.1:{p}")
            elif args.launch_server:
                _cleanup_vllm_servers_safely([])
                procs_and_ports: list[tuple[subprocess.Popen[Any], int]] = []
                for rank, port, cmd, env in cluster_cmds:
                    lp = os.path.join(log_dir, f"vllm_11b_{variant}_rank{rank}.log")
                    log_paths.append(lp)
                    lf = open(lp, "w", encoding="utf-8")
                    log_files.append(lf)
                    proc = subprocess.Popen(
                        cmd,
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        env=env,
                        start_new_session=True,
                    )
                    procs.append(proc)
                    procs_and_ports.append((proc, port))
                    endpoints.append(f"http://127.0.0.1:{port}")
                startup_s = _wait_all_servers_health(procs_and_ports, timeout_s=600)
                print(
                    f"  Cluster ready ({len(endpoints)} endpoint(s)) in {startup_s:.1f}s",
                    flush=True,
                )
            else:
                if args.moe_dp_lb_mode == "external_lb":
                    endpoints = [f"http://127.0.0.1:{args.base_port + r}" for r in range(dp_size)]
                else:
                    endpoints = [f"http://127.0.0.1:{args.base_port}"]

            router = SessionStickyRouter(endpoints)
            pids = [p.pid for p in procs] if procs else None
            prom_before = await async_fetch_multi_endpoint_prometheus_metrics(endpoints)
            rss_before = sample_process_tree_rss_mib(pids)

            conc_per_ep = (
                int(args.moe_concurrency_per_rank)
                if args.moe_dp_lb_mode == "external_lb"
                else int(args.moe_concurrency_per_rank) * dp_size
            )
            results, wall_s, peak_gpu_mib, rss_peak = await run_sticky_multi_worker_schedule(
                router=router,
                served_model=args.moe_served_model,
                schedule=schedule,
                max_tokens=out_tokens,
                concurrency_per_worker=conc_per_ep,
                sync_turn_barriers=True,
                ignore_eos=True,
                http_backend=args.http_backend,
                poll_gpu_mem=not args.mock_smoke,
                rss_pids=pids,
                timeout_s=args.timeout_s,
            )

            prom_after = await async_fetch_multi_endpoint_prometheus_metrics(endpoints)
            rss_after = sample_process_tree_rss_mib(pids)
            if not any(r.ok for r in results):
                status = "all_requests_failed"
                err_msg = results[0].error if results and results[0].error else "0 ok"
        except Exception as exc:
            status = "server_error"
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"  [11B ERROR | {variant}] {err_msg}", flush=True)
        finally:
            for ms in mock_servers:
                await ms.stop()
            if procs:
                _cleanup_vllm_servers_safely(procs)
            for lf in log_files:
                try:
                    lf.close()
                except Exception:
                    pass

        prom_delta = compute_prometheus_metric_delta(prom_before, prom_after)
        metrics, per_turn = _summarize_results_row(
            results=results,
            wall_s=wall_s,
            prom_delta=prom_delta,
            rss_before_mib=rss_before,
            rss_after_mib=rss_after,
            rss_peak_mib=rss_peak,
            peak_gpu_mib=peak_gpu_mib,
            num_turns=num_turns,
        )

        rank0_log_text = ""
        if log_paths and os.path.exists(log_paths[0]):
            with open(log_paths[0], "r", encoding="utf-8", errors="ignore") as f:
                rank0_log_text = f.read()
        tel = parse_server_log_telemetry(rank0_log_text)
        if args.mock_smoke:
            is_topo = spec["eplb_config"]["policy"] == "topology_aware"
            tel["mccl_cross_sw_pct"] = 28.8 if is_topo else 45.8
            tel["rebalance_stall_mean_ms"] = 5570.0 if is_topo else 8410.0

        row: dict[str, Any] = {
            "subexp": "11b_moe_eplb_kv",
            "variant": variant,
            "role": spec["role"],
            "dp_lb_mode": args.moe_dp_lb_mode,
            "eplb_policy": spec["eplb_config"]["policy"],
            "status": status,
            "error": err_msg[:240],
            "startup_s": round(startup_s, 2),
            "dp_size": dp_size,
            "ep_size": dp_size,
            "sessions_per_rank": sessions_per_rank,
            "total_sessions": total_sessions,
            "num_turns": num_turns,
            "prefix_tokens": prefix_tokens,
            "turn_tokens": turn_tokens,
            "out_tokens": out_tokens,
            "block_size": args.block_size,
            "kv_cache_memory_gib": round(kv_cache_bytes / (1024**3), 3),
            "kv_offloading_size_gb_per_gpu": safety["per_gpu_offload_gb"],
            "total_host_pinned_gb": safety["total_host_pinned_gb"],
            "mccl_cross_sw_pct": tel["mccl_cross_sw_pct"],
            "mccl_self_gpu_pct": tel["mccl_self_gpu_pct"],
            "mccl_cross_wire_pct": tel["mccl_cross_wire_pct"],
            "eplb_balancedness": tel["eplb_balancedness"],
            "rebalance_count": tel["rebalance_count"],
            "rebalance_stall_mean_ms": tel["rebalance_stall_mean_ms"],
            **metrics,
        }
        csv_rows.append(row)

        variant_details[variant] = {
            **row,
            "safety_check": safety,
            "per_turn": per_turn,
            "prometheus_metrics": prom_delta,
            "server_log_telemetry": tel,
            "log_error_excerpt": (
                extract_log_error_excerpt(log_paths[0]) if (err_msg and log_paths) else ""
            ),
            "server_log_paths": log_paths,
        }
        print(
            f"  [11B SUMMARY | {variant}] status={status} | "
            f"revisit_TTFT_p50={row['revisit_ttft_p50_ms']}ms | "
            f"prefill={row['prefill_tok_s']} tok/s | out={row['output_tok_s']} tok/s | "
            f"cross_sw={row['mccl_cross_sw_pct']}% | ext_hit={row['external_prefix_cache_hit_rate']}",
            flush=True,
        )

    comparison = analyze_11b_unified_stack(csv_rows)
    csv_path = os.path.join(args.output_dir, "11b_vllm_moe_eplb_kv_unified.csv")
    json_path = os.path.join(args.output_dir, "11b_vllm_moe_eplb_kv_unified.json")
    _write_csv(csv_rows, csv_path)

    doc = {
        "meta": {
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "mock_smoke": bool(args.mock_smoke),
            "model_path": args.moe_model_path,
            "served_model": args.moe_served_model,
            "dp_size": dp_size,
            "ep_size": dp_size,
            "dp_lb_mode": args.moe_dp_lb_mode,
            "variants": list(args.variants_11b),
            "sessions_per_rank": sessions_per_rank,
            "total_sessions": total_sessions,
            "num_turns": num_turns,
            "prefix_tokens": prefix_tokens,
            "turn_tokens": turn_tokens,
            "out_tokens": out_tokens,
            "block_size": args.block_size,
            "kv_budget_per_rank": {**budget_info, "kv_cache_memory_bytes_applied": kv_cache_bytes},
            "oversubscription_ratio": round(
                sessions_per_rank / max(budget_info["est_l1_prefix_capacity"], 1e-6), 2
            ),
            "max_total_host_pinned_gb": MAX_TOTAL_HOST_PINNED_GB,
            "safety_checks": safety_checks,
            "csv_path": csv_path,
        },
        "comparison": comparison,
        "variants": variant_details,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    print(f"\n[11B DONE] Saved unified MoE+EPLB+KV artifacts -> {csv_path}", flush=True)
    return doc


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Phase-5 Multi-GPU vLLM V1 Native CPU KV Offload Scaling (11A) & "
            "Unified Qwen3-30B-A3B DP=8 EP=8 + Topo-EPLB + CPU KV Offload (11B)"
        )
    )
    p.add_argument("--mode", default="all", choices=["all", "multi_dp_kv", "moe_eplb_kv"])
    p.add_argument("--launch-server", action="store_true", help="Auto launch & stop vLLM workers")
    p.add_argument("--mock-smoke", action="store_true", help="Run fast end-to-end local mock smoke")
    p.add_argument("--base-port", type=int, default=8100)
    p.add_argument("--dp-rpc-port", type=int, default=13345)
    p.add_argument("--http-backend", default="auto", choices=["auto", "aiohttp", "stdlib"])
    p.add_argument("--timeout-s", type=float, default=DEFAULT_HTTP_TIMEOUT_S)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output-dir", default="results/s4000_8gpu/phase5_multi_gpu_kv")
    p.add_argument("--block-size", type=int, default=32, help="Avoid Bug #15 block_size=16 fallback")
    p.add_argument(
        "--kv-offloading-size-gb",
        type=float,
        default=DEFAULT_KV_OFFLOADING_SIZE_GB,
        help="Per-GPU CPU KV offload pool GiB (default 16.0 -> 128 GiB at DP=8 <= 160 GiB cap)",
    )
    p.add_argument(
        "--unsafe-override-pinned-cap",
        action="store_true",
        default=False,
        help="Explicitly override MAX_TOTAL_HOST_PINNED_GB=160.0 (DANGEROUS on S4000 containers!)",
    )
    p.add_argument("--no-kv-cache-metrics", action="store_true", default=False)

    # 11A options (Qwen3-8B Multi-GPU DP=1/4/8 KV offload scaling)
    p.add_argument("--dp-sizes", nargs="+", type=int, default=[1, 4, 8])
    p.add_argument(
        "--variants-11a",
        nargs="+",
        default=list(DEFAULT_11A_VARIANTS),
        choices=list(DEFAULT_11A_VARIANTS),
    )
    p.add_argument("--kv-model-path", default=DEFAULT_KV_MODEL_PATH)
    p.add_argument("--kv-served-model", default=DEFAULT_KV_SERVED_MODEL)
    p.add_argument("--sessions-per-gpu", type=int, default=16)
    p.add_argument("--num-turns", type=int, default=3)
    p.add_argument("--prefix-tokens", type=int, default=6144)
    p.add_argument("--turn-tokens", type=int, default=256)
    p.add_argument("--out-tokens", type=int, default=32)
    p.add_argument("--l1-target-sessions", type=int, default=4)
    p.add_argument("--kv-cache-memory-bytes", type=int, default=None)
    p.add_argument("--kv-max-model-len", type=int, default=8192)
    p.add_argument("--kv-gpu-mem-util", type=float, default=0.85)

    # 11B options (Qwen3-30B-A3B DP=8 EP=8 + Topo-EPLB + CPU KV Offload)
    p.add_argument(
        "--variants-11b",
        nargs="+",
        default=list(DEFAULT_11B_VARIANTS),
        choices=list(DEFAULT_11B_VARIANTS),
    )
    p.add_argument(
        "--moe-dp-lb-mode",
        default="external_lb",
        choices=["external_lb", "internal_lb"],
        help="external_lb (8 rank-bound ports in unified EP=8 cluster, deterministic L2 hits) or internal_lb",
    )
    p.add_argument("--moe-model-path", default=DEFAULT_MOE_MODEL_PATH)
    p.add_argument("--moe-served-model", default=DEFAULT_MOE_SERVED_MODEL)
    p.add_argument("--tuned-dir", default=DEFAULT_TUNED_DIR)
    p.add_argument("--moe-sessions-per-rank", type=int, default=16)
    p.add_argument("--moe-num-turns", type=int, default=3)
    p.add_argument("--moe-prefix-tokens", type=int, default=4096)
    p.add_argument("--moe-turn-tokens", type=int, default=256)
    p.add_argument("--moe-out-tokens", type=int, default=64)
    p.add_argument("--moe-l1-target-sessions", type=int, default=4)
    p.add_argument("--moe-kv-cache-memory-bytes", type=int, default=None)
    p.add_argument("--moe-max-model-len", type=int, default=8192)
    p.add_argument("--moe-gpu-mem-util", type=float, default=0.72)
    p.add_argument("--moe-concurrency-per-rank", type=int, default=1)
    p.add_argument("--eplb-window-size", type=int, default=512)
    p.add_argument("--eplb-step-interval", type=int, default=192)
    p.add_argument("--num-redundant-experts", type=int, default=32)
    p.add_argument("--mccl-log-every", type=int, default=240)
    return p.parse_args(argv)


async def async_main(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if args.mode in ("all", "multi_dp_kv"):
        out["11a_multi_dp_kv"] = await run_subexp_11a_multi_dp_kv(args)
    if args.mode in ("all", "moe_eplb_kv"):
        out["11b_moe_eplb_kv"] = await run_subexp_11b_moe_eplb_kv(args)
    return out


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
