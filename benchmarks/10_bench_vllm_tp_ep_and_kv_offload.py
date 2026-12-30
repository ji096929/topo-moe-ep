#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Upgrade 2B Benchmark on 8x MTT S4000 (Patched vLLM 0.29.1.musa, Pure V1 Engine):

  - **Sub-Experiment 10A (``--mode tp_ep``)**:
    Real 8-GPU vLLM Parallelism Selection Boundary on ``Qwen3-30B-A3B`` (tuned S4000
    MoE configs, ``BUFF8M+CH28``, ``--enforce-eager``, ``--gpu-memory-utilization 0.72``,
    ``1024x128`` seeded 4-domain workload, ``C in {1, 8, 32, 128}``):
      1. ``tp8_dp1``                (TP=8, crosses PCIe 5.0 Switch on every TP AllReduce)
      2. ``tp4_dp2_intra_switch``   (TP=4 x DP=2, GPUs 0-3 on Switch 0 & 4-7 on Switch 1,
                                     ZERO cross-switch TP AllReduce, zero KV head replication)
      3. ``dp8_ep8_default_eplb``   (DP=8 + EP=8, ``mccl_all2all``, ``DefaultEplbPolicy``)
      4. ``dp8_ep8_topo_eplb``      (DP=8 + EP=8, ``mccl_all2all``,
                                     ``TopologyAwareEplbPolicy`` + ``SourceAwareLUT``)

  - **Sub-Experiment 10B (``--mode kv_offload``)**:
    Real vLLM 0.29.1.musa V1 Multi-Turn Long-Context Prefix-Cache Eviction Cliff vs
    Upstream Native V1 CPU KV Offload on ``Qwen3-8B`` (default single-GPU GPU 0 ``TP=1``
    for 100% deterministic controlled L1 KV LRU eviction, plus optional ``--kv-dp-size 4``
    on Switch 0).
    Strong-baseline evaluation design:
      * **Primary strong baseline**: ``vllm_gpu_prefix_only``
        (``--enable-prefix-caching --kv-cache-memory-bytes <B> --kv-cache-metrics``)
      * **Candidate (upstream V1 native offload)**: ``vllm_native_cpu_kv_offload``
        (``--enable-prefix-caching --kv-cache-memory-bytes <B> --kv-cache-metrics
        --kv-offloading-size 48 --kv-offloading-backend native``)
      * **Reference lower bound**: ``vllm_no_prefix_cache``
        (``--no-enable-prefix-caching --kv-cache-memory-bytes <B> --kv-cache-metrics``)
    Scrapes live ``/metrics`` Prometheus counters (GPU prefix cache + external/offload
    prefix cache + KV usage) before & after each run, records host RSS delta, and
    gracefully captures any MUSA-specific V1 native offloading error or real throughput
    regression without crashing or hiding results.

Outputs in ``--output-dir``:
  - ``10a_vllm_tp_vs_ep.csv``
  - ``10a_vllm_tp_vs_ep_summary.json``
  - ``10b_vllm_kv_offload.csv``
  - ``10b_vllm_kv_offload_summary.json``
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
import urllib.parse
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
from topo_moe_ep.l2_kv_offload import QWEN3_8B_KV_SPEC, compute_kv_bytes_per_token
from topo_moe_ep.workload_builder import DOMAIN_CORPORA

DEFAULT_TP_EP_MODEL_PATH = "/dev/shm/models/Qwen3-30B-A3B"
DEFAULT_TP_EP_SERVED_MODEL = "Qwen3-30B-A3B"
DEFAULT_KV_MODEL_PATH = "/dev/shm/models/Qwen3-8B"
DEFAULT_KV_SERVED_MODEL = "Qwen3-8B"
DEFAULT_TUNED_DIR = "/root/autodl-tmp/s4000_project/04_code_and_configs/moe_configs"
REPO_TUNED_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "configs", "vllm_moe")
)

DOMAINS: tuple[str, ...] = ("code", "math", "zh", "en")

DEFAULT_TP_EP_VARIANTS: tuple[str, ...] = (
    "tp8_dp1",
    "tp4_dp2_intra_switch",
    "dp8_ep8_default_eplb",
    "dp8_ep8_topo_eplb",
)

# Primary strong baseline first, then upstream V1 native CPU offload, then reference lower bound
DEFAULT_KV_VARIANTS: tuple[str, ...] = (
    "vllm_gpu_prefix_only",
    "vllm_native_cpu_kv_offload",
    "vllm_no_prefix_cache",
)


# ---------------------------------------------------------------------------
# Sub-Experiment 10A: Parallelism Selection Specs & Command Builder
# ---------------------------------------------------------------------------


def build_tp_ep_variant_specs(
    eplb_window_size: int = 512,
    eplb_step_interval: int = 192,
    num_redundant_experts: int = 32,
    num_domains: int = 2,
    lut_width: int = 64,
) -> dict[str, dict[str, Any]]:
    """Build exact 4 deployment topologies on 8x MTT S4000 (dual 4+4 PCIe 5.0 switches)."""
    return {
        "tp8_dp1": {
            "tp_size": 8,
            "dp_size": 1,
            "enable_ep": False,
            "all2all_backend": None,
            "enable_eplb": False,
            "eplb_config": None,
            "topology_role": "cross_switch_tp8",
            "crosses_switch_on_tp_allreduce": True,
            "kv_head_replicas_on_qwen3_30b": 2,  # 4 KV heads < TP=8 -> 2x KV replication
        },
        "tp4_dp2_intra_switch": {
            "tp_size": 4,
            "dp_size": 2,
            "enable_ep": False,
            "all2all_backend": None,
            "enable_eplb": False,
            "eplb_config": None,
            "topology_role": "intra_switch_tp4_dp2",
            "crosses_switch_on_tp_allreduce": False,
            "kv_head_replicas_on_qwen3_30b": 1,  # 4 KV heads == TP=4 -> zero replication
        },
        "dp8_ep8_default_eplb": {
            "tp_size": 1,
            "dp_size": 8,
            "enable_ep": True,
            "all2all_backend": "mccl_all2all",
            "enable_eplb": True,
            "eplb_config": {
                "window_size": int(eplb_window_size),
                "step_interval": int(eplb_step_interval),
                "num_redundant_experts": int(num_redundant_experts),
                "log_balancedness": True,
                "policy": "default",
                "use_async": False,
            },
            "topology_role": "ep8_default_eplb",
            "crosses_switch_on_tp_allreduce": False,
            "kv_head_replicas_on_qwen3_30b": 1,
        },
        "dp8_ep8_topo_eplb": {
            "tp_size": 1,
            "dp_size": 8,
            "enable_ep": True,
            "all2all_backend": "mccl_all2all",
            "enable_eplb": True,
            "eplb_config": {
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
            },
            "topology_role": "ep8_topo_eplb",
            "crosses_switch_on_tp_allreduce": False,
            "kv_head_replicas_on_qwen3_30b": 1,
        },
    }


def build_tp_ep_serve_command(
    variant: str,
    spec: dict[str, Any],
    model_path: str,
    served_model: str,
    port: int,
    tuned_dir: str = DEFAULT_TUNED_DIR,
    mccl_log_every: int = 240,
    gpu_mem_util: float = 0.72,
    max_model_len: int = 4096,
    base_env: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build exact ``vllm serve`` CLI & env for Sub-Experiment 10A."""
    env = dict(base_env) if base_env is not None else os.environ.copy()
    env.update(
        {
            "MCCL_BUFFSIZE": "8388608",
            "MCCL_MIN_NCHANNELS": "28",
            "MCCL_MAX_NCHANNELS": "28",
            "VLLM_MCCL_A2A_LOG_EVERY": str(int(mccl_log_every)),
        }
    )
    # Enforce deterministic Switch-0 [0..3] | Switch-1 [4..7] GPU mapping
    env.setdefault("MUSA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")

    if tuned_dir and os.path.isdir(tuned_dir):
        env["VLLM_TUNED_CONFIG_FOLDER"] = tuned_dir
    elif os.path.isdir(REPO_TUNED_DIR):
        env["VLLM_TUNED_CONFIG_FOLDER"] = REPO_TUNED_DIR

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
        str(int(spec["dp_size"])),
        "--enforce-eager",
        "--gpu-memory-utilization",
        str(gpu_mem_util),
        "--max-model-len",
        str(int(max_model_len)),
        "--dtype",
        "bfloat16",
        "--no-enable-prefix-caching",
    ]
    if spec.get("enable_ep"):
        cmd.append("--enable-expert-parallel")
    if spec.get("all2all_backend"):
        cmd.extend(["--all2all-backend", str(spec["all2all_backend"])])
    if spec.get("enable_eplb"):
        cmd.append("--enable-eplb")
        cmd.extend(["--eplb-config", json.dumps(spec["eplb_config"], sort_keys=True)])

    return cmd, env


# ---------------------------------------------------------------------------
# Sub-Experiment 10B: Controlled KV Budget, Variant Specs & Command Builder
# ---------------------------------------------------------------------------


def compute_controlled_kv_cache_bytes(
    prefix_tokens: int,
    turn_tokens: int,
    out_tokens: int,
    l1_target_sessions: int = 6,
    kv_bytes_per_token: int | None = None,
    round_unit_mib: int = 256,
) -> dict[str, Any]:
    """Compute exact ``--kv-cache-memory-bytes`` forcing deterministic GPU L1 eviction.

    For ``Qwen3-8B`` BF16 (36L, 8 KV heads, head_dim=128):
      * ``kv_bytes_per_token = 147,456`` bytes (144 KiB/token)
      * 1 session of 6144 prefix + 256 turn + 32 out = 6432 tokens -> 904.5 MiB
      * ``l1_target_sessions = 6`` -> ~5.5 GiB GPU L1 budget; cycling 24 sessions
        creates 4x oversubscription and 100% deterministic GPU L1 LRU eviction!
    """
    bpt = (
        int(kv_bytes_per_token)
        if kv_bytes_per_token is not None
        else compute_kv_bytes_per_token(QWEN3_8B_KV_SPEC)
    )
    tokens_per_turn = int(prefix_tokens) + int(turn_tokens) + int(out_tokens)
    prefix_bytes = int(prefix_tokens) * bpt
    turn_bytes = tokens_per_turn * bpt
    # Target holds l1_target_sessions prefixes + 1 active turn suffix headroom
    raw_bytes = int(l1_target_sessions) * prefix_bytes + (int(turn_tokens) + int(out_tokens)) * bpt
    unit = max(int(round_unit_mib), 1) * 1024 * 1024
    # Round up to unit, ensuring at least 2 full turns fit so active requests never stall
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


def build_kv_offload_variant_specs(
    kv_offloading_size_gb: float = 48.0,
) -> dict[str, dict[str, Any]]:
    """Build the 3 authentic upstream vLLM V1 KV caching / offloading engine configs.

    Strong-baseline policy:
      - ``vllm_gpu_prefix_only`` is the PRIMARY strong baseline.
      - ``vllm_native_cpu_kv_offload`` is the upstream V1 native CPU offload candidate.
      - ``vllm_no_prefix_cache`` is strictly a reference lower bound.
    """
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
        "vllm_no_prefix_cache": {
            "role": "reference_lower_bound",
            "enable_prefix_caching": False,
            "kv_offloading_size_gb": None,
            "kv_offloading_backend": None,
        },
    }


def build_kv_offload_serve_command(
    variant: str,
    spec: dict[str, Any],
    model_path: str,
    served_model: str,
    port: int,
    kv_cache_memory_bytes: int,
    max_model_len: int = 8192,
    dp_size: int = 1,
    gpu_ids: str | None = None,
    enable_kv_cache_metrics: bool = True,
    gpu_mem_util: float = 0.85,
    base_env: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build exact upstream vLLM 0.29.1.musa V1 CLI & env for Sub-Experiment 10B."""
    env = dict(base_env) if base_env is not None else os.environ.copy()
    if gpu_ids:
        env["MUSA_VISIBLE_DEVICES"] = gpu_ids
    elif dp_size == 1:
        env["MUSA_VISIBLE_DEVICES"] = "0"
    elif dp_size == 4:
        env["MUSA_VISIBLE_DEVICES"] = "0,1,2,3"  # Switch 0 intra-switch DP=4
    else:
        env["MUSA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(int(dp_size)))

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
        "1",
        "--data-parallel-size",
        str(int(dp_size)),
        "--enforce-eager",
        "--gpu-memory-utilization",
        str(gpu_mem_util),
        "--kv-cache-memory-bytes",
        str(int(kv_cache_memory_bytes)),
        "--max-model-len",
        str(int(max_model_len)),
        "--dtype",
        "bfloat16",
    ]
    if spec["enable_prefix_caching"]:
        cmd.append("--enable-prefix-caching")
    else:
        cmd.append("--no-enable-prefix-caching")
    if enable_kv_cache_metrics:
        cmd.append("--kv-cache-metrics")
    if spec.get("kv_offloading_size_gb") is not None:
        size_val = spec["kv_offloading_size_gb"]
        size_str = str(int(size_val)) if float(size_val).is_integer() else str(size_val)
        cmd.extend(["--kv-offloading-size", size_str])
    if spec.get("kv_offloading_backend"):
        cmd.extend(["--kv-offloading-backend", str(spec["kv_offloading_backend"])])

    return cmd, env


# ---------------------------------------------------------------------------
# Deterministic Workloads: 4-Domain (10A) & Multi-Turn Shared-Prefix (10B)
# ---------------------------------------------------------------------------


class _SimpleFallbackTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return re.findall(r"\S+|\n", text)

    def decode(self, tokens: list[Any], skip_special_tokens: bool = True) -> str:
        return " ".join(str(t) for t in tokens)


def load_tokenizer_or_fallback(model_path: str | None) -> Any:
    if model_path and os.path.isdir(model_path):
        try:
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        except Exception:
            try:
                from transformers import AutoTokenizer

                return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            except Exception:
                pass
    return _SimpleFallbackTokenizer()


def build_four_domain_prompts(
    tokenizer: Any,
    num_prompts: int,
    target_in_tokens: int,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(int(seed))
    dom_snippet_ids: dict[str, list[list[Any]]] = {
        dom: [tokenizer.encode(txt, add_special_tokens=False) for txt in DOMAIN_CORPORA[dom]]
        for dom in DOMAINS
    }
    prompts: list[dict[str, Any]] = []
    for i in range(int(num_prompts)):
        dom = DOMAINS[i % len(DOMAINS)]
        header = (
            f"[TpEpReq #{i:04d} | Domain={dom} | Seed={seed + i * 17}] "
            f"Analyze the following {dom} technical passage carefully:\n\n"
        )
        ids = list(tokenizer.encode(header, add_special_tokens=False))
        snippets = dom_snippet_ids[dom]
        order = rng.permutation(len(snippets)).tolist()
        cursor = 0
        while len(ids) < target_in_tokens:
            ids.extend(snippets[order[cursor % len(order)]])
            cursor += 1
            if cursor % len(order) == 0:
                order = rng.permutation(len(snippets)).tolist()
        ids = ids[:target_in_tokens]
        text = tokenizer.decode(ids, skip_special_tokens=True)
        prompts.append(
            {
                "req_id": i,
                "domain": dom,
                "prompt": text,
                "prompt_tokens_est": len(tokenizer.encode(text, add_special_tokens=False)),
            }
        )
    return prompts


class MultiTurnPrefixWorkloadGenerator:
    """Deterministic multi-turn agent/RAG workload with exact byte-identical shared prefixes.

    Invariants:
      1. Every turn ``t`` of session ``s`` starts with the EXACT same string prefix
         ``self.session_prefixes[s]`` ending in a clean delimiter boundary.
      2. Distinct sessions ``s1 != s2`` diverge from byte 0 (unique session header +
         independent seeded snippet permutation), guaranteeing zero accidental cross-session
         prefix block reuse.
      3. Arrival order is turn-major round-robin (Turn 0: S0..S_{N-1}, Turn 1: S0..S_{N-1}, ...)
         so reuse distance equals ``num_sessions``, deterministically forcing GPU L1 LRU
         eviction whenever ``num_sessions > l1_capacity``.
    """

    PREFIX_DELIMITER = "\n\n=== END OF SHARED AGENT/RAG CONTEXT ===\n\n"

    def __init__(
        self,
        num_sessions: int = 24,
        num_turns: int = 3,
        prefix_tokens: int = 6144,
        turn_tokens: int = 256,
        seed: int = 2026,
        tokenizer: Any | None = None,
    ) -> None:
        if num_sessions < 1 or num_turns < 1:
            raise ValueError("num_sessions and num_turns must be >= 1")
        self.num_sessions = int(num_sessions)
        self.num_turns = int(num_turns)
        self.prefix_tokens = max(int(prefix_tokens), 32)
        self.turn_tokens = max(int(turn_tokens), 16)
        self.seed = int(seed)
        self.tokenizer = tokenizer if tokenizer is not None else _SimpleFallbackTokenizer()

        self._encoded_snippets: dict[str, list[list[Any]]] = {
            dom: [self.tokenizer.encode(txt, add_special_tokens=False) for txt in DOMAIN_CORPORA[dom]]
            for dom in DOMAINS
        }
        self._delim_ids = list(
            self.tokenizer.encode(self.PREFIX_DELIMITER, add_special_tokens=False)
        )
        self.session_prefixes: dict[int, str] = {}
        self.session_prefix_token_counts: dict[int, int] = {}
        self._build_all_prefixes()

    def _build_all_prefixes(self) -> None:
        body_budget = max(self.prefix_tokens - len(self._delim_ids), 16)
        for s_idx in range(self.num_sessions):
            dom = DOMAINS[s_idx % len(DOMAINS)]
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
                # Inject deterministic unique section marker so long contexts stay non-repetitive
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
        dom = DOMAINS[session_idx % len(DOMAINS)]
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
        """Generate turn-major round-robin request list (Turn 0 -> Turn 1 -> ...)."""
        schedule: list[dict[str, Any]] = []
        req_id = 0
        for turn_idx in range(self.num_turns):
            for s_idx in range(self.num_sessions):
                prefix_text = self.session_prefixes[s_idx]
                suffix_text = self.build_turn_suffix(s_idx, turn_idx)
                full_prompt = prefix_text + suffix_text
                schedule.append(
                    {
                        "req_id": req_id,
                        "session_id": f"S{s_idx:04d}",
                        "session_idx": s_idx,
                        "turn_idx": turn_idx,
                        "is_revisit": turn_idx > 0,
                        "domain": DOMAINS[s_idx % len(DOMAINS)],
                        "prefix_text": prefix_text,
                        "prompt": full_prompt,
                        "prefix_tokens_est": self.session_prefix_token_counts[s_idx],
                        "prompt_tokens_est": self.session_prefix_token_counts[s_idx]
                        + self.turn_tokens,
                    }
                )
                req_id += 1
        return schedule


# ---------------------------------------------------------------------------
# Prometheus /metrics Scraper & Host RSS Process-Tree Sampler
# ---------------------------------------------------------------------------

_RE_PROM_LINE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|NaN|[+-]?Inf)(?:\s+\d+)?$"
)


def parse_prometheus_metrics(metrics_text: str) -> dict[str, float]:
    """Parse Prometheus exposition format into summed values per metric name.

    Summing across labels (e.g. ``engine="0"``, ``engine="1"``) aggregates DP instances
    cleanly while skipping ``# HELP`` / ``# TYPE`` comments and NaN/Inf values.
    """
    totals: dict[str, float] = {}
    gauges_count: dict[str, int] = {}
    # For usage percentage gauges we want the mean across engines rather than sum
    mean_gauge_hints = ("usage_perc", "cache_usage", "hit_rate")

    for raw in metrics_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _RE_PROM_LINE.match(line)
        if not m:
            continue
        name = m.group(1)
        val_str = m.group(3)
        try:
            val = float(val_str)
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
    """Compute real prefix-cache hit rates (GPU L1 & external/native CPU offload) from /metrics."""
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

    # Combined effective cache hit rate when both GPU L1 and external connector counters exist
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

    # Preserve any connector / offload / kv_cache_metrics counters for full transparency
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


def sample_process_tree_rss_mib(root_pid: int | None) -> float:
    """Sum VmRSS (MiB) across ``root_pid`` and all descendant processes on Linux."""
    if root_pid is None or os.name != "posix" or not os.path.isdir("/proc"):
        return 0.0
    try:
        ps_out = subprocess.check_output(["ps", "-eo", "pid,ppid,pgid"], text=True, timeout=3)
        children: dict[int, list[int]] = {}
        pgid_map: dict[int, int] = {}
        for line in ps_out.splitlines()[1:]:
            parts = line.split()
            if len(parts) < 3:
                continue
            pid, ppid, pgid = int(parts[0]), int(parts[1]), int(parts[2])
            children.setdefault(ppid, []).append(pid)
            pgid_map[pid] = pgid
        target_pgid = pgid_map.get(root_pid, root_pid)
        pids = {root_pid}
        stack = [root_pid]
        while stack:
            cur = stack.pop()
            for ch in children.get(cur, []):
                if ch not in pids:
                    pids.add(ch)
                    stack.append(ch)
        for pid, pg in pgid_map.items():
            if pg == target_pgid:
                pids.add(pid)

        total_kib = 0
        for pid in pids:
            try:
                with open(f"/proc/{pid}/status", "r", encoding="utf-8", errors="ignore") as f:
                    for ln in f:
                        if ln.startswith("VmRSS:"):
                            m = re.search(r"(\d+)", ln)
                            if m:
                                total_kib += int(m.group(1))
                            break
            except OSError:
                continue
        return round(total_kib / 1024.0, 2)
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Async Streaming SSE Client (aiohttp Primary + Pure-Stdlib Fallback)
# ---------------------------------------------------------------------------


def parse_sse_data_line(raw_line: str) -> tuple[bool, dict[str, Any] | None]:
    line = raw_line.strip()
    if not line or not line.startswith("data:"):
        return False, None
    data_str = line[5:].strip()
    if data_str == "[DONE]":
        return True, None
    try:
        return False, json.loads(data_str)
    except json.JSONDecodeError:
        return False, None


@dataclass
class CompletionResult:
    req_id: int
    domain: str
    ok: bool
    error: str | None
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    tpot_ms: float
    e2el_ms: float
    itls_ms: list[float] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


def _consume_sse_obj(
    obj: dict[str, Any], now: float, t_start: float, state: dict[str, Any]
) -> None:
    if obj.get("usage"):
        state["prompt_tokens"] = int(obj["usage"].get("prompt_tokens", state["prompt_tokens"]))
        state["completion_tokens"] = int(
            obj["usage"].get("completion_tokens", state["completion_tokens"])
        )
    choices = obj.get("choices") or []
    if choices:
        txt = choices[0].get("text", "")
        if txt:
            if state["ttft_s"] is None:
                state["ttft_s"] = now - t_start
            else:
                state["itls_ms"].append((now - state["last_tok_t"]) * 1e3)
            state["last_tok_t"] = now
            state["chunks"] += 1


async def _read_http_chunked_lines(reader: asyncio.StreamReader) -> Any:
    buf = b""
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
        await reader.readline()
        buf += data
        while b"\n" in buf:
            line_b, buf = buf.split(b"\n", 1)
            yield line_b.decode("utf-8", errors="ignore")
    if buf:
        yield buf.decode("utf-8", errors="ignore")


async def _stream_completion_aiohttp(
    session: Any, url: str, payload: dict[str, Any], t_start: float, state: dict[str, Any]
) -> str | None:
    try:
        async with session.post(url, json=payload) as resp:
            if resp.status != 200:
                body = await resp.text()
                return f"HTTP {resp.status}: {body[:200]}"
            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="ignore")
                is_done, obj = parse_sse_data_line(line)
                if is_done:
                    break
                if obj is not None:
                    _consume_sse_obj(obj, time.perf_counter(), t_start, state)
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


async def _stream_completion_stdlib(
    url: str,
    payload: dict[str, Any],
    t_start: float,
    state: dict[str, Any],
    timeout_s: float = 3600.0,
) -> str | None:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/v1/completions"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    body_bytes = json.dumps(payload).encode("utf-8")

    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port), timeout=min(timeout_s, 30.0)
        )
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"

    try:
        req_head = (
            f"POST {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Accept: text/event-stream\r\n"
            f"Content-Length: {len(body_bytes)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(req_head + body_bytes)
        await writer.drain()

        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        if not status_line:
            return "Empty HTTP response"
        parts = status_line.decode("latin1").strip().split(" ", 2)
        status_code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0

        is_chunked = False
        while True:
            hdr = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
            if not hdr or hdr in (b"\r\n", b"\n"):
                break
            hdr_low = hdr.decode("latin1").lower()
            if hdr_low.startswith("transfer-encoding:") and "chunked" in hdr_low:
                is_chunked = True

        if status_code != 200:
            err_body = await asyncio.wait_for(reader.read(512), timeout=10.0)
            return f"HTTP {status_code}: {err_body.decode('utf-8', errors='ignore')[:200]}"

        if is_chunked:
            async for line in _read_http_chunked_lines(reader):
                is_done, obj = parse_sse_data_line(line)
                if is_done:
                    break
                if obj is not None:
                    _consume_sse_obj(obj, time.perf_counter(), t_start, state)
        else:
            while True:
                raw = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
                if not raw:
                    break
                line = raw.decode("utf-8", errors="ignore")
                is_done, obj = parse_sse_data_line(line)
                if is_done:
                    break
                if obj is not None:
                    _consume_sse_obj(obj, time.perf_counter(), t_start, state)
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    finally:
        try:
            writer.close()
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
            err = await _stream_completion_stdlib(url, payload, t_start, state)

        t_end = time.perf_counter()
        e2el_ms = (t_end - t_start) * 1e3
        ttft_ms = (state["ttft_s"] * 1e3) if state["ttft_s"] is not None else e2el_ms
        n_out = state["completion_tokens"] if state["completion_tokens"] > 0 else state["chunks"]
        tpot_ms = (e2el_ms - ttft_ms) / max(n_out - 1, 1) if n_out > 1 else 0.0

        meta = {
            k: prompt_item[k]
            for k in ("session_id", "session_idx", "turn_idx", "is_revisit", "prefix_tokens_est")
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


async def run_batch(
    base_url: str,
    served_model: str,
    prompts: list[dict[str, Any]],
    max_tokens: int,
    concurrency: int,
    ignore_eos: bool = True,
    http_backend: str = "auto",
    poll_gpu_mem: bool = True,
    rss_pid: int | None = None,
) -> tuple[list[CompletionResult], float, int, float]:
    url = base_url.rstrip("/") + "/v1/completions"
    use_stdlib = (http_backend == "stdlib") or (aiohttp is None)
    sem = asyncio.Semaphore(max(int(concurrency), 1))
    session = None
    if not use_stdlib:
        timeout = aiohttp.ClientTimeout(total=3600, sock_connect=60, sock_read=600)
        connector = aiohttp.TCPConnector(limit=max(concurrency * 2, 256))
        session = aiohttp.ClientSession(timeout=timeout, connector=connector)

    peak_mem_mib = 0
    peak_rss_mib = sample_process_tree_rss_mib(rss_pid)

    async def _poller() -> None:
        nonlocal peak_mem_mib, peak_rss_mib
        while True:
            if poll_gpu_mem:
                mems = _query_gpu_mems()
                if mems:
                    peak_mem_mib = max(peak_mem_mib, max(mems))
            if rss_pid is not None:
                peak_rss_mib = max(peak_rss_mib, sample_process_tree_rss_mib(rss_pid))
            await asyncio.sleep(2.0)

    try:
        t0 = time.perf_counter()
        poller = asyncio.create_task(_poller())
        try:
            if concurrency <= 1:
                # Strict sequential ordering guarantees deterministic LRU eviction sequence
                results: list[CompletionResult] = []
                for p in prompts:
                    r = await send_completion(
                        url=url,
                        model=served_model,
                        prompt_item=p,
                        max_tokens=max_tokens,
                        ignore_eos=ignore_eos,
                        sem=sem,
                        session=session,
                        use_stdlib=use_stdlib,
                    )
                    results.append(r)
            else:
                tasks = [
                    asyncio.create_task(
                        send_completion(
                            url=url,
                            model=served_model,
                            prompt_item=p,
                            max_tokens=max_tokens,
                            ignore_eos=ignore_eos,
                            sem=sem,
                            session=session,
                            use_stdlib=use_stdlib,
                        )
                    )
                    for p in prompts
                ]
                results = await asyncio.gather(*tasks)
        finally:
            poller.cancel()
        wall_s = time.perf_counter() - t0
        return results, wall_s, peak_mem_mib, peak_rss_mib
    finally:
        if session is not None:
            await session.close()


# ---------------------------------------------------------------------------
# Telemetry Parser, Decision Boundary Analyzer, and Safe Server Lifecycle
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
            if len(kv_offload_lines) < 10:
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


def analyze_parallelism_boundary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute empirical decision boundary & concurrency crossover C* across TP8 / TP4xDP2 / EP8."""
    by_vc: dict[tuple[str, int], dict[str, Any]] = {}
    concs: set[int] = set()
    for r in rows:
        if r.get("status") != "ok":
            continue
        c = int(r["concurrency"])
        concs.add(c)
        by_vc[(str(r["variant"]), c)] = r

    sorted_concs = sorted(concs)
    per_c: dict[str, Any] = {}
    tp4_points: list[tuple[int, float]] = []
    ep_topo_points: list[tuple[int, float]] = []

    def _pct_diff(new: float | None, old: float | None) -> float | None:
        if new is None or old is None or old == 0:
            return None
        return round(100.0 * (new - old) / old, 2)

    for c in sorted_concs:
        c_rows = [by_vc[(v, c)] for v in DEFAULT_TP_EP_VARIANTS if (v, c) in by_vc]
        if not c_rows:
            continue
        best_tps = max(c_rows, key=lambda x: float(x.get("output_tok_s") or 0.0))
        best_ttft = min(c_rows, key=lambda x: float(x.get("ttft_p50_ms") or float("inf")))
        best_itl = min(c_rows, key=lambda x: float(x.get("itl_p50_ms") or float("inf")))

        r_tp8 = by_vc.get(("tp8_dp1", c))
        r_tp4 = by_vc.get(("tp4_dp2_intra_switch", c))
        r_ep_def = by_vc.get(("dp8_ep8_default_eplb", c))
        r_ep_topo = by_vc.get(("dp8_ep8_topo_eplb", c))

        if r_tp4 and r_tp4.get("output_tok_s") is not None:
            tp4_points.append((c, float(r_tp4["output_tok_s"])))
        if r_ep_topo and r_ep_topo.get("output_tok_s") is not None:
            ep_topo_points.append((c, float(r_ep_topo["output_tok_s"])))

        per_c[f"C={c}"] = {
            "best_throughput_variant": best_tps["variant"],
            "best_throughput_output_tok_s": best_tps["output_tok_s"],
            "best_ttft_p50_variant": best_ttft["variant"],
            "best_itl_p50_variant": best_itl["variant"],
            "tp4_dp2_vs_tp8_output_tok_s_pct": _pct_diff(
                r_tp4["output_tok_s"] if r_tp4 else None,
                r_tp8["output_tok_s"] if r_tp8 else None,
            ),
            "tp4_dp2_vs_tp8_itl_p50_pct": _pct_diff(
                r_tp4["itl_p50_ms"] if r_tp4 else None,
                r_tp8["itl_p50_ms"] if r_tp8 else None,
            ),
            "topo_ep8_vs_tp4_dp2_output_tok_s_pct": _pct_diff(
                r_ep_topo["output_tok_s"] if r_ep_topo else None,
                r_tp4["output_tok_s"] if r_tp4 else None,
            ),
            "topo_ep8_vs_default_ep8_output_tok_s_pct": _pct_diff(
                r_ep_topo["output_tok_s"] if r_ep_topo else None,
                r_ep_def["output_tok_s"] if r_ep_def else None,
            ),
        }

    # Exact concurrency crossover C* where dp8_ep8_topo_eplb overtakes tp4_dp2_intra_switch
    common_concs = sorted(
        {c for c, _ in tp4_points}.intersection({c for c, _ in ep_topo_points})
    )
    tp4_map = dict(tp4_points)
    ep_map = dict(ep_topo_points)
    first_ep_wins_c: int | None = None
    interp_c_star: float | None = None

    for idx, c in enumerate(common_concs):
        if ep_map[c] > tp4_map[c]:
            first_ep_wins_c = c
            if idx > 0:
                c0 = common_concs[idx - 1]
                d0 = ep_map[c0] - tp4_map[c0]
                d1 = ep_map[c] - tp4_map[c]
                if d0 <= 0 < d1:
                    frac = (-d0) / (d1 - d0)
                    # Log-linear interpolation in concurrency space
                    interp_c_star = round(math.exp(math.log(c0) + frac * (math.log(c) - math.log(c0))), 2)
            else:
                interp_c_star = float(c)
            break

    return {
        "per_concurrency": per_c,
        "first_concurrency_ep_topo_beats_tp4_dp2": first_ep_wins_c,
        "interpolated_crossover_c_star": interp_c_star,
        "tp4_dp2_beats_tp8_at_all_common_concs": bool(
            common_concs
            and all(
                by_vc[("tp4_dp2_intra_switch", c)]["output_tok_s"]
                > by_vc[("tp8_dp1", c)]["output_tok_s"]
                for c in sorted_concs
                if ("tp4_dp2_intra_switch", c) in by_vc and ("tp8_dp1", c) in by_vc
            )
        ),
    }


def _cleanup_vllm_server_safely(proc: subprocess.Popen[Any] | None, timeout_s: int = 45) -> None:
    if proc is not None and proc.poll() is None:
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        else:
            proc.terminate()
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
            proc.wait(timeout=10)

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


def _wait_server_health(proc: subprocess.Popen[Any], port: int, timeout_s: int = 420) -> float:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited prematurely with code {proc.returncode}")
        try:
            with opener.open(url, timeout=2) as resp:
                if resp.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError(f"vllm serve did not pass /health within {timeout_s}s")


# ---------------------------------------------------------------------------
# Local Mock Servers for --mock-smoke (Both 10A TP/EP & 10B KV Offload)
# ---------------------------------------------------------------------------


class LocalMockTpEpServer:
    """In-process mock server simulating realistic TP8 vs TP4xDP2 vs DP8+EP8 scaling."""

    def __init__(self, variant: str, log_path: str) -> None:
        self.variant = variant
        self.log_path = log_path
        self._server: asyncio.AbstractServer | None = None
        self._active = 0
        self.port = 0

    async def start(self) -> int:
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        self._write_mock_log()
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        self.port = int(self._server.sockets[0].getsockname()[1])
        return self.port

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    def _write_mock_log(self) -> None:
        ts = _dt.datetime.now().strftime("%m-%d %H:%M:%S")
        lines = [
            f"(Worker_DP0_EP0 pid=2001) INFO {ts} [fused_moe.py:412] "
            "Using configuration from E=20,N=768,device_name=MTT_S4000.json",
        ]
        if "ep8" in self.variant:
            is_topo = "topo" in self.variant
            s_p, sm_p, cr_p, w_p = (22.4, 53.1, 24.5, 39.4) if is_topo else (12.5, 37.9, 49.6, 56.2)
            for idx in range(1, 5):
                lines.append(
                    f"(Worker_DP0_EP0 pid=2001) INFO {ts} [mccl_all2all.py:209] "
                    f"[McclAll2All Telemetry calls={idx*240} win_tok=4096] "
                    f"assign(self={s_p:.2f}% same_sw={sm_p:.2f}% cross_sw={cr_p:.2f}%) "
                    f"wire_dedup(same_sw=4200 cross_sw=3200 cross_wire={w_p:.2f}% avg_remote_ranks=3.95/7)"
                )
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def _latencies_for_active(self, active: int) -> tuple[float, float]:
        # TP4xDP2 wins at C=1 (fast TP decode, no cross-switch AR);
        # DP8+EP8 topo scales best as concurrency increases (crossover C* ~ 4 in mock)
        a = max(active, 1)
        if self.variant == "tp8_dp1":
            return 0.016 + 0.004 * a, 0.0075 + 0.0028 * a
        if self.variant == "tp4_dp2_intra_switch":
            return 0.011 + 0.003 * a, 0.0045 + 0.0020 * a
        if self.variant == "dp8_ep8_default_eplb":
            return 0.018 + 0.0012 * a, 0.0085 + 0.0005 * a
        # dp8_ep8_topo_eplb
        return 0.015 + 0.0009 * a, 0.0070 + 0.0003 * a

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self._active += 1
        try:
            req_line = await reader.readline()
            if not req_line:
                return
            parts = req_line.decode("latin1").strip().split(" ")
            path = parts[1] if len(parts) >= 2 else "/"
            content_len = 0
            while True:
                hdr = await reader.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
                h_low = hdr.decode("latin1").lower()
                if h_low.startswith("content-length:"):
                    content_len = int(h_low.split(":", 1)[1].strip())
            body = await reader.readexactly(content_len) if content_len > 0 else b"{}"
            if path == "/health":
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK")
                await writer.drain()
                return

            payload = json.loads(body.decode("utf-8", errors="ignore") or "{}")
            max_tokens = min(int(payload.get("max_tokens", 8)), 16)
            prompt_toks = len(str(payload.get("prompt", "")).split())
            prefill_s, decode_s = self._latencies_for_active(self._active)

            writer.write(
                (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Transfer-Encoding: chunked\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("ascii")
            )
            await writer.drain()

            def _chunk(s: str) -> bytes:
                b = s.encode("utf-8")
                return f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n"

            for tok_i in range(max_tokens):
                await asyncio.sleep(prefill_s if tok_i == 0 else decode_s)
                ev: dict[str, Any] = {"choices": [{"index": 0, "text": f" t{tok_i}"}]}
                if tok_i == max_tokens - 1:
                    ev["usage"] = {"prompt_tokens": prompt_toks, "completion_tokens": max_tokens}
                writer.write(_chunk(f"data: {json.dumps(ev)}\n\n"))
                await writer.drain()
            writer.write(_chunk("data: [DONE]\n\n"))
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        except Exception:
            pass
        finally:
            self._active = max(0, self._active - 1)
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


class LocalMockKvOffloadServer:
    """In-process mock vLLM V1 server implementing /v1/completions AND /metrics with LRU eviction."""

    def __init__(self, variant: str, l1_capacity: int = 2, log_path: str = "") -> None:
        self.variant = variant
        self.l1_capacity = max(int(l1_capacity), 1)
        self.log_path = log_path
        self._server: asyncio.AbstractServer | None = None
        self.port = 0

        self._gpu_l1: OrderedDict[str, int] = OrderedDict()
        self._cpu_l2: set[str] = set()
        self._gpu_hits = 0.0
        self._gpu_queries = 0.0
        self._ext_hits = 0.0
        self._ext_queries = 0.0

    async def start(self) -> int:
        if self.log_path:
            os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
            with open(self.log_path, "w", encoding="utf-8") as f:
                f.write(f"INFO mock vLLM V1 KV offload server variant={self.variant}\n")
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        self.port = int(self._server.sockets[0].getsockname()[1])
        return self.port

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    def _render_metrics(self) -> str:
        usage = min(1.0, len(self._gpu_l1) / max(self.l1_capacity, 1))
        lines = [
            "# HELP vllm:prefix_cache_hits_total Prefix cache hits in tokens.",
            "# TYPE vllm:prefix_cache_hits_total counter",
            f'vllm:prefix_cache_hits_total{{engine="0",model_name="Qwen3-8B"}} {self._gpu_hits:.1f}',
            "# HELP vllm:prefix_cache_queries_total Prefix cache queries in tokens.",
            "# TYPE vllm:prefix_cache_queries_total counter",
            f'vllm:prefix_cache_queries_total{{engine="0",model_name="Qwen3-8B"}} {self._gpu_queries:.1f}',
            "# HELP vllm:kv_cache_usage_perc KV cache usage fraction.",
            "# TYPE vllm:kv_cache_usage_perc gauge",
            f'vllm:kv_cache_usage_perc{{engine="0",model_name="Qwen3-8B"}} {usage:.4f}',
        ]
        if self.variant == "vllm_native_cpu_kv_offload":
            lines.extend(
                [
                    "# HELP vllm:external_prefix_cache_hits_total External KV connector hits.",
                    "# TYPE vllm:external_prefix_cache_hits_total counter",
                    f'vllm:external_prefix_cache_hits_total{{engine="0",model_name="Qwen3-8B"}} {self._ext_hits:.1f}',
                    "# HELP vllm:external_prefix_cache_queries_total External KV connector queries.",
                    "# TYPE vllm:external_prefix_cache_queries_total counter",
                    f'vllm:external_prefix_cache_queries_total{{engine="0",model_name="Qwen3-8B"}} {self._ext_queries:.1f}',
                ]
            )
        return "\n".join(lines) + "\n"

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            req_line = await reader.readline()
            if not req_line:
                return
            parts = req_line.decode("latin1").strip().split(" ")
            path = parts[1] if len(parts) >= 2 else "/"
            content_len = 0
            while True:
                hdr = await reader.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
                h_low = hdr.decode("latin1").lower()
                if h_low.startswith("content-length:"):
                    content_len = int(h_low.split(":", 1)[1].strip())
            body = await reader.readexactly(content_len) if content_len > 0 else b"{}"

            if path == "/health":
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK")
                await writer.drain()
                return
            if path == "/metrics":
                mb = self._render_metrics().encode("utf-8")
                writer.write(
                    (
                        f"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n"
                        f"Content-Length: {len(mb)}\r\nConnection: close\r\n\r\n"
                    ).encode("ascii")
                    + mb
                )
                await writer.drain()
                return

            payload = json.loads(body.decode("utf-8", errors="ignore") or "{}")
            prompt_str = str(payload.get("prompt", ""))
            max_tokens = min(int(payload.get("max_tokens", 8)), 16)
            delim = MultiTurnPrefixWorkloadGenerator.PREFIX_DELIMITER
            prefix_key = prompt_str.split(delim, 1)[0] if delim in prompt_str else prompt_str[:128]
            prefix_toks = len(prefix_key.split())
            prompt_toks = len(prompt_str.split())

            # Simulate real GPU L1 LRU eviction vs native CPU L2 offload
            prefill_s = 0.045  # full cold prefill
            if self.variant != "vllm_no_prefix_cache":
                self._gpu_queries += prompt_toks
                if prefix_key in self._gpu_l1:
                    self._gpu_l1.move_to_end(prefix_key)
                    self._gpu_hits += prefix_toks
                    prefill_s = 0.008
                else:
                    if self.variant == "vllm_native_cpu_kv_offload":
                        self._ext_queries += prompt_toks
                        if prefix_key in self._cpu_l2:
                            self._ext_hits += prefix_toks
                            prefill_s = 0.015  # PCIe H2D restore much faster than recompute
                    # Insert into GPU L1 & evict LRU victim to CPU L2 if enabled
                    while len(self._gpu_l1) >= self.l1_capacity:
                        evicted_key, _ = self._gpu_l1.popitem(last=False)
                        if self.variant == "vllm_native_cpu_kv_offload":
                            self._cpu_l2.add(evicted_key)
                    self._gpu_l1[prefix_key] = prefix_toks
                    if self.variant == "vllm_native_cpu_kv_offload":
                        self._cpu_l2.add(prefix_key)

            writer.write(
                (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Transfer-Encoding: chunked\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("ascii")
            )
            await writer.drain()

            def _chunk(s: str) -> bytes:
                b = s.encode("utf-8")
                return f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n"

            for tok_i in range(max_tokens):
                await asyncio.sleep(prefill_s if tok_i == 0 else 0.004)
                ev: dict[str, Any] = {"choices": [{"index": 0, "text": f" a{tok_i}"}]}
                if tok_i == max_tokens - 1:
                    ev["usage"] = {"prompt_tokens": prompt_toks, "completion_tokens": max_tokens}
                writer.write(_chunk(f"data: {json.dumps(ev)}\n\n"))
                await writer.drain()
            writer.write(_chunk("data: [DONE]\n\n"))
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        except Exception:
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Sub-Experiment Runners (10A & 10B)
# ---------------------------------------------------------------------------


def _write_csv(rows: list[dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            f.write("")
        return
    all_keys: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in all_keys:
                all_keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        w.writerows(rows)


def parse_conc_plan(concurrencies: list[int], conc_prompts: list[str] | None) -> list[tuple[int, int]]:
    if conc_prompts:
        out: list[tuple[int, int]] = []
        for item in conc_prompts:
            c_s, n_s = item.split(":")
            out.append((int(c_s), int(n_s)))
        return out
    default_counts = {1: 8, 8: 24, 32: 64, 128: 128}
    return [(int(c), default_counts.get(int(c), max(int(c), 16))) for c in concurrencies]


async def run_subexp_10a_tp_ep(args: argparse.Namespace) -> dict[str, Any]:
    os.makedirs(args.output_dir, exist_ok=True)
    logs_dir = os.path.join(args.output_dir, "server_logs")
    os.makedirs(logs_dir, exist_ok=True)

    concurrencies = [1, 4, 8] if args.mock_smoke else args.tp_ep_concurrencies
    conc_prompts = ["1:3", "4:6", "8:10"] if args.mock_smoke else args.tp_ep_conc_prompts
    in_tokens = min(args.tp_ep_in_tokens, 64) if args.mock_smoke else args.tp_ep_in_tokens
    out_tokens = min(args.tp_ep_out_tokens, 8) if args.mock_smoke else args.tp_ep_out_tokens
    plan = parse_conc_plan(concurrencies, conc_prompts)

    tokenizer = (
        _SimpleFallbackTokenizer()
        if args.mock_smoke
        else load_tokenizer_or_fallback(args.tp_ep_model_path)
    )
    max_n = max(n for _, n in plan)
    all_prompts = build_four_domain_prompts(tokenizer, max_n, in_tokens, seed=args.seed)
    warmup_n = 2 if args.mock_smoke else args.tp_ep_warmup_requests
    warmup_prompts = (
        build_four_domain_prompts(tokenizer, warmup_n, min(in_tokens, 512), seed=args.seed + 555)
        if warmup_n > 0
        else []
    )
    specs = build_tp_ep_variant_specs(
        eplb_window_size=args.eplb_window_size,
        eplb_step_interval=args.eplb_step_interval,
        num_redundant_experts=args.num_redundant_experts,
    )

    all_rows: list[dict[str, Any]] = []
    variant_meta: dict[str, Any] = {}

    for variant in args.tp_ep_variants:
        spec = specs[variant]
        print(
            f"\n{'='*78}\n[10A TP vs EP] Variant={variant} (TP={spec['tp_size']}, DP={spec['dp_size']}, "
            f"EP={spec['enable_ep']}) | plan={plan}\n{'='*78}",
            flush=True,
        )
        proc: subprocess.Popen[Any] | None = None
        mock_srv: LocalMockTpEpServer | None = None
        log_path = os.path.join(logs_dir, f"vllm_10a_{variant}.log")
        target_url = args.base_url
        err_msg: str | None = None
        var_rows: list[dict[str, Any]] = []

        try:
            if args.mock_smoke:
                mock_srv = LocalMockTpEpServer(variant, log_path)
                port = await mock_srv.start()
                target_url = f"http://127.0.0.1:{port}"
            elif args.launch_server:
                _cleanup_vllm_server_safely(None)
                cmd, env = build_tp_ep_serve_command(
                    variant=variant,
                    spec=spec,
                    model_path=args.tp_ep_model_path,
                    served_model=args.tp_ep_served_model,
                    port=args.port,
                    tuned_dir=args.tuned_dir,
                    mccl_log_every=args.mccl_log_every,
                    gpu_mem_util=args.gpu_memory_utilization,
                    max_model_len=args.tp_ep_max_model_len,
                )
                with open(log_path, "w", encoding="utf-8") as lf:
                    proc = subprocess.Popen(
                        cmd,
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        env=env,
                        start_new_session=(os.name == "posix"),
                    )
                boot_s = _wait_server_health(proc, port=args.port, timeout_s=420)
                print(f"[10A TP vs EP] {variant} READY in {boot_s:.1f}s", flush=True)
                target_url = f"http://127.0.0.1:{args.port}"

            # Warmup (longer for EPLB variants so initial stats & online rebalance commit)
            if warmup_prompts:
                w_use = warmup_prompts if spec["enable_eplb"] else warmup_prompts[: min(8, len(warmup_prompts))]
                w_out = 6 if args.mock_smoke else (200 if spec["enable_eplb"] else 32)
                w_conc = min(len(w_use), 32 if spec["enable_eplb"] else 8)
                await run_batch(
                    base_url=target_url,
                    served_model=args.tp_ep_served_model,
                    prompts=w_use,
                    max_tokens=w_out,
                    concurrency=w_conc,
                    ignore_eos=True,
                    http_backend=args.http_backend,
                    poll_gpu_mem=False,
                )
                await asyncio.sleep(0.15 if args.mock_smoke else 2.5)

            for conc, n_req in plan:
                res, wall_s, peak_mib, _ = await run_batch(
                    base_url=target_url,
                    served_model=args.tp_ep_served_model,
                    prompts=all_prompts[:n_req],
                    max_tokens=out_tokens,
                    concurrency=conc,
                    ignore_eos=True,
                    http_backend=args.http_backend,
                    poll_gpu_mem=not args.mock_smoke,
                )
                ok_res = [r for r in res if r.ok]
                ttfts = [r.ttft_ms for r in ok_res]
                itls = [x for r in ok_res for x in r.itls_ms]
                e2els = [r.e2el_ms for r in ok_res]
                tot_in = sum(r.prompt_tokens for r in ok_res)
                tot_out = sum(r.completion_tokens for r in ok_res)
                row = {
                    "variant": variant,
                    "status": "ok" if ok_res else "error",
                    "error": None if ok_res else (res[0].error if res else "no_results"),
                    "tp_size": spec["tp_size"],
                    "dp_size": spec["dp_size"],
                    "enable_ep": spec["enable_ep"],
                    "topology_role": spec["topology_role"],
                    "concurrency": conc,
                    "num_requests": len(res),
                    "completed_requests": len(ok_res),
                    "failed_requests": len(res) - len(ok_res),
                    "wall_s": round(wall_s, 3),
                    "req_throughput_rps": round(len(ok_res) / wall_s, 3) if wall_s > 0 else 0.0,
                    "output_tok_s": round(tot_out / wall_s, 2) if wall_s > 0 else 0.0,
                    "total_tok_s": round((tot_in + tot_out) / wall_s, 2) if wall_s > 0 else 0.0,
                    "ttft_p50_ms": _pct_or_none(ttfts, 50),
                    "ttft_p95_ms": _pct_or_none(ttfts, 95),
                    "ttft_p99_ms": _pct_or_none(ttfts, 99),
                    "itl_p50_ms": _pct_or_none(itls, 50),
                    "itl_p95_ms": _pct_or_none(itls, 95),
                    "itl_p99_ms": _pct_or_none(itls, 99),
                    "e2el_p99_ms": _pct_or_none(e2els, 99),
                    "peak_gpu_mem_gib": round(peak_mib / 1024.0, 2),
                }
                var_rows.append(row)
                print(
                    f"  [{variant} | C={conc:>3}] ok={row['completed_requests']}/{row['num_requests']} "
                    f"OutTok/s={row['output_tok_s']:7.1f} | TTFT(p50/p99)={row['ttft_p50_ms']}/{row['ttft_p99_ms']}ms "
                    f"| ITL(p50/p99)={row['itl_p50_ms']}/{row['itl_p99_ms']}ms",
                    flush=True,
                )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"[10A ERROR] {variant}: {err_msg}", flush=True)
            if not var_rows:
                var_rows.append(
                    {
                        "variant": variant,
                        "status": "error",
                        "error": err_msg,
                        "tp_size": spec["tp_size"],
                        "dp_size": spec["dp_size"],
                        "enable_ep": spec["enable_ep"],
                        "topology_role": spec["topology_role"],
                        "concurrency": 0,
                    }
                )
        finally:
            if mock_srv is not None:
                await mock_srv.stop()
            if proc is not None:
                print(f"[10A] Stopping {variant} & waiting for 8 GPUs -> 0 MiB...", flush=True)
                _cleanup_vllm_server_safely(proc)

        log_text = ""
        if os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                log_text = f.read()
        tel = parse_server_log_telemetry(log_text)
        for row in var_rows:
            row["mccl_cross_sw_pct"] = tel["mccl_cross_sw_pct"]
            row["mccl_cross_wire_pct"] = tel["mccl_cross_wire_pct"]
            row["eplb_balancedness"] = tel["eplb_balancedness"]
        all_rows.extend(var_rows)
        variant_meta[variant] = {
            "status": "ok" if err_msg is None else "error",
            "error": err_msg,
            "log_error_excerpt": extract_log_error_excerpt(log_path) if err_msg else "",
            "spec": spec,
            "telemetry": tel,
            "server_log_path": log_path,
        }

    boundary = analyze_parallelism_boundary(all_rows)
    csv_path = os.path.join(args.output_dir, "10a_vllm_tp_vs_ep.csv")
    json_path = os.path.join(args.output_dir, "10a_vllm_tp_vs_ep_summary.json")
    _write_csv(all_rows, csv_path)

    doc = {
        "meta": {
            "mock_smoke": bool(args.mock_smoke),
            "model_path": args.tp_ep_model_path,
            "served_model": args.tp_ep_served_model,
            "variants": args.tp_ep_variants,
            "concurrency_plan": [{"concurrency": c, "num_prompts": n} for c, n in plan],
            "in_tokens": in_tokens,
            "out_tokens": out_tokens,
            "seed": args.seed,
            "csv_path": csv_path,
        },
        "boundary_analysis": boundary,
        "variants": variant_meta,
        "rows": all_rows,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    print(f"\n[10A DONE] Saved TP vs EP boundary artifacts -> {csv_path}", flush=True)
    return doc


def _summarize_kv_variant_comparison(
    variant_summaries: dict[str, Any],
) -> dict[str, Any]:
    """Compare upstream V1 native CPU KV offload against PRIMARY strong baseline (gpu_prefix_only)."""
    base = variant_summaries.get("vllm_gpu_prefix_only")
    cand = variant_summaries.get("vllm_native_cpu_kv_offload")
    ref = variant_summaries.get("vllm_no_prefix_cache")

    def _pct(new: float | None, old: float | None) -> float | None:
        if new is None or old is None or old == 0:
            return None
        return round(100.0 * (new - old) / old, 2)

    def _speedup(old: float | None, new: float | None) -> float | None:
        if old is None or new is None or new <= 0:
            return None
        return round(old / new, 3)

    if cand is None or base is None:
        return {"primary_baseline": "vllm_gpu_prefix_only", "verdict": "incomplete"}

    if cand.get("status") != "ok":
        return {
            "primary_baseline": "vllm_gpu_prefix_only",
            "candidate": "vllm_native_cpu_kv_offload",
            "verdict": "musa_unsupported_or_runtime_error",
            "failure_stage": cand.get("failure_stage"),
            "error": cand.get("error"),
            "log_error_excerpt": cand.get("log_error_excerpt", ""),
        }

    base_rev = base.get("revisit_ttft_p50_ms")
    cand_rev = cand.get("revisit_ttft_p50_ms")
    base_e2e = base.get("e2el_p50_ms")
    cand_e2e = cand.get("e2el_p50_ms")
    rev_speedup = _speedup(base_rev, cand_rev)

    if rev_speedup is None:
        verdict = "inconclusive"
    elif rev_speedup >= 1.05:
        verdict = "improved"
    elif rev_speedup <= 0.95:
        verdict = "degraded"
    else:
        verdict = "neutral"

    out: dict[str, Any] = {
        "primary_baseline": "vllm_gpu_prefix_only",
        "candidate": "vllm_native_cpu_kv_offload",
        "verdict": verdict,
        "revisit_ttft_p50_speedup_vs_gpu_prefix_only": rev_speedup,
        "revisit_ttft_p50_pct_change_vs_gpu_prefix_only": _pct(cand_rev, base_rev),
        "revisit_ttft_p99_pct_change_vs_gpu_prefix_only": _pct(
            cand.get("revisit_ttft_p99_ms"), base.get("revisit_ttft_p99_ms")
        ),
        "e2el_p50_pct_change_vs_gpu_prefix_only": _pct(cand_e2e, base_e2e),
        "effective_prefix_hit_rate_gpu_prefix_only": (base.get("prometheus_metrics") or {}).get(
            "effective_prefix_cache_hit_rate"
        ),
        "effective_prefix_hit_rate_native_cpu_offload": (cand.get("prometheus_metrics") or {}).get(
            "effective_prefix_cache_hit_rate"
        ),
        "external_prefix_hit_rate_native_cpu_offload": (cand.get("prometheus_metrics") or {}).get(
            "external_prefix_cache_hit_rate"
        ),
        "host_rss_delta_gib_native_cpu_offload": cand.get("host_rss_delta_gib"),
    }
    if ref and ref.get("status") == "ok":
        out["reference_lower_bound_no_prefix_cache"] = {
            "revisit_ttft_p50_ms": ref.get("revisit_ttft_p50_ms"),
            "gpu_prefix_only_vs_no_cache_revisit_ttft_p50_speedup": _speedup(
                ref.get("revisit_ttft_p50_ms"), base_rev
            ),
            "native_offload_vs_no_cache_revisit_ttft_p50_speedup": _speedup(
                ref.get("revisit_ttft_p50_ms"), cand_rev
            ),
        }
    return out


async def run_subexp_10b_kv_offload(args: argparse.Namespace) -> dict[str, Any]:
    os.makedirs(args.output_dir, exist_ok=True)
    logs_dir = os.path.join(args.output_dir, "server_logs")
    os.makedirs(logs_dir, exist_ok=True)

    num_sessions = 6 if args.mock_smoke else args.kv_num_sessions
    num_turns = 3 if args.mock_smoke else args.kv_num_turns
    prefix_tokens = 128 if args.mock_smoke else args.kv_prefix_tokens
    turn_tokens = 24 if args.mock_smoke else args.kv_turn_tokens
    out_tokens = 6 if args.mock_smoke else args.kv_out_tokens
    l1_target = 2 if args.mock_smoke else args.kv_l1_target_sessions

    budget_info = compute_controlled_kv_cache_bytes(
        prefix_tokens=prefix_tokens,
        turn_tokens=turn_tokens,
        out_tokens=out_tokens,
        l1_target_sessions=l1_target,
    )
    kv_cache_bytes = (
        int(args.kv_cache_memory_bytes)
        if args.kv_cache_memory_bytes is not None
        else int(budget_info["kv_cache_memory_bytes"])
    )
    max_model_len = max(int(args.kv_max_model_len), prefix_tokens + turn_tokens + out_tokens + 256)

    tokenizer = (
        _SimpleFallbackTokenizer()
        if args.mock_smoke
        else load_tokenizer_or_fallback(args.kv_model_path)
    )
    gen = MultiTurnPrefixWorkloadGenerator(
        num_sessions=num_sessions,
        num_turns=num_turns,
        prefix_tokens=prefix_tokens,
        turn_tokens=turn_tokens,
        seed=args.seed,
        tokenizer=tokenizer,
    )
    schedule = gen.build_schedule()
    specs = build_kv_offload_variant_specs(kv_offloading_size_gb=args.kv_offloading_size_gb)

    csv_rows: list[dict[str, Any]] = []
    variant_summaries: dict[str, Any] = {}

    for variant in args.kv_variants:
        spec = specs[variant]
        print(
            f"\n{'='*78}\n[10B KV OFFLOAD] Variant={variant} (role={spec['role']}) "
            f"| sessions={num_sessions}x{num_turns}turns | prefix={prefix_tokens} tok "
            f"| L1_budget={kv_cache_bytes / (1024**3):.2f} GiB\n{'='*78}",
            flush=True,
        )
        proc: subprocess.Popen[Any] | None = None
        mock_srv: LocalMockKvOffloadServer | None = None
        log_path = os.path.join(logs_dir, f"vllm_10b_{variant}.log")
        target_url = args.base_url
        err_msg: str | None = None
        failure_stage: str | None = None
        results: list[CompletionResult] = []
        wall_s = 0.0
        peak_gpu_mib = 0
        rss_before_mib = 0.0
        rss_after_mib = 0.0
        rss_peak_mib = 0.0
        prom_before: dict[str, float] = {}
        prom_after: dict[str, float] = {}

        try:
            if args.mock_smoke:
                mock_srv = LocalMockKvOffloadServer(
                    variant=variant, l1_capacity=l1_target, log_path=log_path
                )
                port = await mock_srv.start()
                target_url = f"http://127.0.0.1:{port}"
            elif args.launch_server:
                _cleanup_vllm_server_safely(None)
                failure_stage = "server_startup"
                cmd, env = build_kv_offload_serve_command(
                    variant=variant,
                    spec=spec,
                    model_path=args.kv_model_path,
                    served_model=args.kv_served_model,
                    port=args.port,
                    kv_cache_memory_bytes=kv_cache_bytes,
                    max_model_len=max_model_len,
                    dp_size=args.kv_dp_size,
                    gpu_ids=args.kv_gpu_ids,
                    enable_kv_cache_metrics=not args.no_kv_cache_metrics,
                )
                with open(log_path, "w", encoding="utf-8") as lf:
                    proc = subprocess.Popen(
                        cmd,
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        env=env,
                        start_new_session=(os.name == "posix"),
                    )
                failure_stage = "health_check"
                boot_s = _wait_server_health(proc, port=args.port, timeout_s=360)
                print(f"[10B KV OFFLOAD] {variant} READY in {boot_s:.1f}s", flush=True)
                target_url = f"http://127.0.0.1:{args.port}"

            failure_stage = "inference_workload"
            rss_pid = proc.pid if proc is not None else None
            rss_before_mib = sample_process_tree_rss_mib(rss_pid)
            prom_before = await asyncio.to_thread(fetch_prometheus_metrics, target_url)

            results, wall_s, peak_gpu_mib, rss_peak_mib = await run_batch(
                base_url=target_url,
                served_model=args.kv_served_model,
                prompts=schedule,
                max_tokens=out_tokens,
                concurrency=args.kv_concurrency,
                ignore_eos=True,
                http_backend=args.http_backend,
                poll_gpu_mem=not args.mock_smoke,
                rss_pid=rss_pid,
            )
            prom_after = await asyncio.to_thread(fetch_prometheus_metrics, target_url)
            rss_after_mib = sample_process_tree_rss_mib(rss_pid)
            rss_peak_mib = max(rss_peak_mib, rss_before_mib, rss_after_mib)

            ok_cnt = sum(1 for r in results if r.ok)
            if ok_cnt == 0:
                first_err = next((r.error for r in results if r.error), "all_requests_failed")
                raise RuntimeError(f"All {len(results)} requests failed: {first_err}")
            failure_stage = None
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            print(
                f"[10B CAPTURED ERROR | {variant} | stage={failure_stage}] {err_msg}",
                flush=True,
            )
        finally:
            if mock_srv is not None:
                await mock_srv.stop()
            if proc is not None:
                print(f"[10B] Stopping {variant} & waiting for GPUs -> 0 MiB...", flush=True)
                _cleanup_vllm_server_safely(proc)

        prom_delta = compute_prometheus_metric_delta(prom_before, prom_after)
        ok_res = [r for r in results if r.ok]
        init_res = [r for r in ok_res if int(r.meta.get("turn_idx", 0)) == 0]
        rev_res = [r for r in ok_res if int(r.meta.get("turn_idx", 0)) > 0]

        init_ttfts = [r.ttft_ms for r in init_res]
        rev_ttfts = [r.ttft_ms for r in rev_res]
        all_ttfts = [r.ttft_ms for r in ok_res]
        all_itls = [x for r in ok_res for x in r.itls_ms]
        all_e2els = [r.e2el_ms for r in ok_res]
        tot_in = sum(r.prompt_tokens for r in ok_res)
        tot_out = sum(r.completion_tokens for r in ok_res)

        per_turn: dict[str, Any] = {}
        for t_idx in range(num_turns):
            t_res = [r for r in ok_res if int(r.meta.get("turn_idx", -1)) == t_idx]
            t_ttfts = [r.ttft_ms for r in t_res]
            per_turn[f"turn_{t_idx}"] = {
                "completed_requests": len(t_res),
                "ttft_mean_ms": round(float(np.mean(t_ttfts)), 2) if t_ttfts else None,
                "ttft_p50_ms": _pct_or_none(t_ttfts, 50),
                "ttft_p95_ms": _pct_or_none(t_ttfts, 95),
                "ttft_p99_ms": _pct_or_none(t_ttfts, 99),
            }

        rss_delta_gib = round((rss_after_mib - rss_before_mib) / 1024.0, 3)
        row = {
            "variant": variant,
            "role": spec["role"],
            "status": "ok" if err_msg is None else "error",
            "failure_stage": failure_stage or "",
            "error": err_msg or "",
            "num_sessions": num_sessions,
            "num_turns": num_turns,
            "prefix_tokens": prefix_tokens,
            "turn_tokens": turn_tokens,
            "out_tokens": out_tokens,
            "kv_cache_memory_gib": round(kv_cache_bytes / (1024**3), 3),
            "kv_offloading_size_gb": spec["kv_offloading_size_gb"] or 0.0,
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
            "host_rss_delta_gib": rss_delta_gib,
            "peak_gpu_mem_gib": round(peak_gpu_mib / 1024.0, 2),
        }
        csv_rows.append(row)

        log_text = ""
        if os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                log_text = f.read()
        variant_summaries[variant] = {
            **row,
            "per_turn": per_turn,
            "prometheus_metrics": prom_delta,
            "server_log_telemetry": parse_server_log_telemetry(log_text),
            "log_error_excerpt": extract_log_error_excerpt(log_path) if err_msg else "",
            "server_log_path": log_path,
        }
        print(
            f"  [10B SUMMARY | {variant}] status={row['status']} | init_TTFT_p50={row['init_ttft_p50_ms']}ms "
            f"| revisit_TTFT_p50={row['revisit_ttft_p50_ms']}ms | gpu_hit={row['gpu_prefix_cache_hit_rate']} "
            f"| ext_hit={row['external_prefix_cache_hit_rate']} | RSS_delta={row['host_rss_delta_gib']}GiB",
            flush=True,
        )

    comparison = _summarize_kv_variant_comparison(variant_summaries)
    csv_path = os.path.join(args.output_dir, "10b_vllm_kv_offload.csv")
    json_path = os.path.join(args.output_dir, "10b_vllm_kv_offload_summary.json")
    _write_csv(csv_rows, csv_path)

    doc = {
        "meta": {
            "mock_smoke": bool(args.mock_smoke),
            "model_path": args.kv_model_path,
            "served_model": args.kv_served_model,
            "primary_strong_baseline": "vllm_gpu_prefix_only",
            "reference_lower_bound": "vllm_no_prefix_cache",
            "variants": args.kv_variants,
            "dp_size": args.kv_dp_size,
            "num_sessions": num_sessions,
            "num_turns": num_turns,
            "total_requests": len(schedule),
            "prefix_tokens": prefix_tokens,
            "turn_tokens": turn_tokens,
            "out_tokens": out_tokens,
            "kv_budget": {**budget_info, "kv_cache_memory_bytes_applied": kv_cache_bytes},
            "oversubscription_ratio": round(
                num_sessions / max(budget_info["est_l1_prefix_capacity"], 1e-6), 2
            ),
            "kv_offloading_size_gb": args.kv_offloading_size_gb,
            "concurrency": args.kv_concurrency,
            "seed": args.seed,
            "csv_path": csv_path,
        },
        "comparison_native_offload_vs_gpu_prefix_only": comparison,
        "variants": variant_summaries,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    print(f"\n[10B DONE] Saved KV offload artifacts -> {csv_path}", flush=True)
    return doc


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Upgrade 2B: 8-GPU vLLM TP vs EP Selection Boundary (10A) & V1 Native CPU KV Offload (10B)"
    )
    p.add_argument("--mode", default="all", choices=["all", "tp_ep", "kv_offload"])
    p.add_argument("--launch-server", action="store_true", help="Auto launch & stop vLLM per variant")
    p.add_argument("--mock-smoke", action="store_true", help="Run fast end-to-end local mock smoke test")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--http-backend", default="auto", choices=["auto", "aiohttp", "stdlib"])
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output-dir", default="results/s4000_8gpu/phase4_boundary_kv")

    # 10A: TP vs EP boundary options
    p.add_argument(
        "--tp-ep-variants",
        nargs="+",
        default=list(DEFAULT_TP_EP_VARIANTS),
        choices=list(DEFAULT_TP_EP_VARIANTS),
    )
    p.add_argument("--tp-ep-model-path", default=DEFAULT_TP_EP_MODEL_PATH)
    p.add_argument("--tp-ep-served-model", default=DEFAULT_TP_EP_SERVED_MODEL)
    p.add_argument("--tuned-dir", default=DEFAULT_TUNED_DIR)
    p.add_argument("--tp-ep-concurrencies", nargs="+", type=int, default=[1, 8, 32, 128])
    p.add_argument("--tp-ep-conc-prompts", nargs="+", default=None, help="Optional C:N pairs")
    p.add_argument("--tp-ep-in-tokens", type=int, default=1024)
    p.add_argument("--tp-ep-out-tokens", type=int, default=128)
    p.add_argument("--tp-ep-warmup-requests", type=int, default=32)
    p.add_argument("--tp-ep-max-model-len", type=int, default=4096)
    p.add_argument("--eplb-window-size", type=int, default=512)
    p.add_argument("--eplb-step-interval", type=int, default=192)
    p.add_argument("--num-redundant-experts", type=int, default=32)
    p.add_argument("--mccl-log-every", type=int, default=240)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.72)

    # 10B: V1 KV prefix eviction vs native CPU KV offload options
    p.add_argument(
        "--kv-variants",
        nargs="+",
        default=list(DEFAULT_KV_VARIANTS),
        choices=list(DEFAULT_KV_VARIANTS),
    )
    p.add_argument("--kv-model-path", default=DEFAULT_KV_MODEL_PATH)
    p.add_argument("--kv-served-model", default=DEFAULT_KV_SERVED_MODEL)
    p.add_argument("--kv-dp-size", type=int, default=1, help="1 (GPU 0 deterministic) or 4 (Switch 0)")
    p.add_argument("--kv-gpu-ids", default=None, help="Optional explicit MUSA_VISIBLE_DEVICES")
    p.add_argument("--kv-num-sessions", type=int, default=24)
    p.add_argument("--kv-num-turns", type=int, default=3)
    p.add_argument("--kv-prefix-tokens", type=int, default=6144)
    p.add_argument("--kv-turn-tokens", type=int, default=256)
    p.add_argument("--kv-out-tokens", type=int, default=32)
    p.add_argument("--kv-l1-target-sessions", type=int, default=6)
    p.add_argument("--kv-cache-memory-bytes", type=int, default=None, help="Override auto L1 KV bytes")
    p.add_argument("--kv-offloading-size-gb", type=float, default=48.0)
    p.add_argument("--kv-max-model-len", type=int, default=8192)
    p.add_argument("--kv-concurrency", type=int, default=1)
    p.add_argument("--no-kv-cache-metrics", action="store_true", default=False)
    return p.parse_args(argv)


async def async_main(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if args.mode in ("all", "tp_ep"):
        out["10a_tp_ep"] = await run_subexp_10a_tp_ep(args)
    if args.mode in ("all", "kv_offload"):
        out["10b_kv_offload"] = await run_subexp_10b_kv_offload(args)
    return out


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
