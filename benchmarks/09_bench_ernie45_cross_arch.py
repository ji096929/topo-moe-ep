#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Upgrade 2A Benchmark: Cross-Architecture MoE Generalization on ERNIE-4.5-21B-A3B-PT
(8x MTT S4000, Patched vLLM 0.29.1.musa).

Evaluates ``TopologyAwareEplbPolicy + SourceAwareLUT + MoEPrepareAndFinalizeMcclAll2All``
on an architecturally distinct MoE model (``ERNIE-4.5-21B-A3B-PT``: 28 layers / 27 MoE
layers, 64 routed experts + 2 always-on shared experts, Top-6 with
``e_score_correction_bias``, GQA 20Q/4KV, ``trust_remote_code=False``) compared with
``Qwen3-30B-A3B`` (48 MoE layers, 128 routed / 0 shared experts, Top-8, GQA 32Q/4KV).

Four fair baselines under identical seeded 4-domain mixed workload (``1024x128``,
``ignore_eos=True``, ``MCCL_BUFFSIZE=8388608``, ``MCCL_MIN_NCHANNELS=28``,
``MCCL_MAX_NCHANNELS=28``, ``--enforce-eager``, ``--gpu-memory-utilization 0.72``):
  1. ``vllm_stock_agrs``         — stock ``allgather_reducescatter``, EPLB off
  2. ``vllm_mccl_no_eplb``       — ``mccl_all2all``, EPLB off
  3. ``vllm_mccl_default_eplb``  — ``mccl_all2all`` + ``DefaultEplbPolicy``,
                                   ``num_redundant_experts=16`` (25% redundancy parity)
  4. ``vllm_mccl_topo_eplb``     — ``mccl_all2all`` + ``TopologyAwareEplbPolicy`` +
                                   ``SourceAwareLUT``, ``num_redundant_experts=16``

Outputs in ``--output-dir``:
  - ``09_ernie45_cross_arch.csv``
  - ``09_ernie45_cross_arch_summary.json``
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import datetime as _dt
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    import aiohttp
except ImportError:  # pragma: no cover
    aiohttp = None  # type: ignore[assignment]

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from topo_moe_ep.workload_builder import DOMAIN_CORPORA

DEFAULT_MODEL_PATH = "/dev/shm/models/ERNIE-4.5-21B-A3B-PT"
DEFAULT_SERVED_MODEL = "ERNIE-4.5-21B-A3B-PT"
REPO_TUNED_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "configs", "vllm_moe")
)

DOMAINS: tuple[str, ...] = ("code", "math", "zh", "en")

DEFAULT_VARIANTS: tuple[str, ...] = (
    "vllm_stock_agrs",
    "vllm_mccl_no_eplb",
    "vllm_mccl_default_eplb",
    "vllm_mccl_topo_eplb",
)

QUALITY_PROMPTS: list[tuple[str, str]] = [
    (
        "zh_systems",
        "请用简洁专业的技术语言解释：在双 PCIe 5.0 Switch 拓扑的 8 卡 GPU 节点上部署 MoE 专家并行（EP=8）时，"
        "为什么跨 Switch 的 All-to-All 通信会成为主要性能瓶颈？列出两条最有效的优化手段。\n答：",
    ),
    (
        "en_math",
        "Explain concisely why shared always-on experts in a Mixture-of-Experts layer dilute the "
        "Amdahl speedup ceiling of optimizing routed-expert All-to-All communication.\nExplanation:\n",
    ),
    (
        "python_code",
        "Complete the following Python function that computes the P50, P95, and P99 percentiles "
        "of a list of latencies in milliseconds:\n\n"
        "```python\n"
        "import numpy as np\n\n"
        "def summarize_latencies(latencies_ms: list[float]) -> dict[str, float]:\n",
    ),
]

# Verified architectural specifications for cross-architecture comparison
ERNIE45_21B_A3B_ARCH: dict[str, Any] = {
    "model_name": "ERNIE-4.5-21B-A3B-PT",
    "total_layers": 28,
    "moe_layers": 27,
    "dense_layers": 1,
    "hidden_size": 2560,
    "routed_experts": 64,
    "shared_experts": 2,
    "top_k_routed": 6,
    "gqa_q_heads": 20,
    "gqa_kv_heads": 4,
    "head_dim": 128,
    "moe_intermediate_size": 1536,
    "router_mechanism": "aux_loss_free_e_score_correction_bias",
    "trust_remote_code": False,
    "ep_size": 8,
    "num_redundant_experts": 16,
}


def resolve_ernie45_arch_from_model_dir(
    model_path: str | None,
    num_redundant_experts: int = 16,
    ep_size: int = 8,
) -> dict[str, Any]:
    """Read ground-truth ERNIE-4.5 dimensions from ``config.json`` when available."""
    arch = dict(ERNIE45_21B_A3B_ARCH)
    arch["ep_size"] = int(ep_size)
    arch["num_redundant_experts"] = int(num_redundant_experts)
    if not model_path:
        return arch
    cfg_path = os.path.join(model_path, "config.json")
    if not os.path.isfile(cfg_path):
        return arch
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception:
        return arch

    if "num_hidden_layers" in cfg:
        arch["total_layers"] = int(cfg["num_hidden_layers"])
    if "hidden_size" in cfg:
        arch["hidden_size"] = int(cfg["hidden_size"])
    for key in ("moe_intermediate_size", "moe_expert_intermediate_size", "intermediate_size"):
        if key in cfg and cfg[key] is not None:
            val = cfg[key]
            arch["moe_intermediate_size"] = int(val[0] if isinstance(val, list) else val)
            if key != "intermediate_size":
                break
    for key in ("moe_num_experts", "num_experts"):
        if key in cfg and cfg[key] is not None:
            val = cfg[key]
            arch["routed_experts"] = int(val[0] if isinstance(val, list) else val)
            break
    for key in ("moe_num_shared_experts", "num_shared_experts"):
        if key in cfg and cfg[key] is not None:
            arch["shared_experts"] = int(cfg[key])
            break
    for key in ("moe_k", "num_experts_per_tok", "top_k"):
        if key in cfg and cfg[key] is not None:
            arch["top_k_routed"] = int(cfg[key])
            break
    if "num_attention_heads" in cfg:
        arch["gqa_q_heads"] = int(cfg["num_attention_heads"])
    if "num_key_value_heads" in cfg:
        arch["gqa_kv_heads"] = int(cfg["num_key_value_heads"])
    if "head_dim" in cfg and cfg["head_dim"]:
        arch["head_dim"] = int(cfg["head_dim"])
    if "moe_layer_start_index" in cfg:
        dense_l = int(cfg["moe_layer_start_index"])
        arch["dense_layers"] = dense_l
        arch["moe_layers"] = max(arch["total_layers"] - dense_l, 0)
    return arch

QWEN3_30B_A3B_ARCH: dict[str, Any] = {
    "model_name": "Qwen3-30B-A3B",
    "total_layers": 48,
    "moe_layers": 48,
    "dense_layers": 0,
    "routed_experts": 128,
    "shared_experts": 0,
    "top_k_routed": 8,
    "gqa_q_heads": 32,
    "gqa_kv_heads": 4,
    "head_dim": 128,
    "moe_intermediate_size": 768,
    "router_mechanism": "softmax_top8",
    "trust_remote_code": False,
    "ep_size": 8,
    "num_redundant_experts": 32,
}


# ---------------------------------------------------------------------------
# Variant Specs, Kernel Config Parity Check, and Cross-Architecture Ratios
# ---------------------------------------------------------------------------


def build_ernie45_variant_specs(
    eplb_window_size: int = 512,
    eplb_step_interval: int = 192,
    num_redundant_experts: int = 16,
    num_domains: int = 2,
    lut_width: int = 64,
) -> dict[str, dict[str, Any]]:
    """Build the 4 fair vLLM 0.29.1.musa variant configurations for ERNIE-4.5-21B-A3B-PT.

    Note: ``num_redundant_experts=16`` on 64 routed experts (EP=8 -> 10 experts/GPU)
    matches ``Qwen3-30B-A3B``'s ``32/128 = 25%`` redundancy parity exactly, and
    ``use_async=False`` is enforced for safe synchronous EPLB commits on MUSA.
    """
    return {
        "vllm_stock_agrs": {
            "all2all_backend": "allgather_reducescatter",
            "enable_eplb": False,
            "eplb_config": None,
        },
        "vllm_mccl_no_eplb": {
            "all2all_backend": "mccl_all2all",
            "enable_eplb": False,
            "eplb_config": None,
        },
        "vllm_mccl_default_eplb": {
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
        },
        "vllm_mccl_topo_eplb": {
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
        },
    }


def inspect_ernie45_moe_kernel_configs(
    tuned_dir: str | None,
    ep_size: int = 8,
    routed_experts: int = 64,
    num_redundant_experts: int = 16,
    moe_intermediate_size: int = 1536,
    hidden_size: int = 2560,
    top_k_routed: int = 6,
    device_name: str = "MTT_S4000",
) -> dict[str, Any]:
    """Audit whether ``tuned_dir`` contains matching ``MTT_S4000.json`` MoE configs.

    Prevents untuned weak-kernel contamination on S4000 (where untuned default Triton
    heuristics can be ~10x slower and drown out All-to-All communication):
      - Checks BOTH ``E=routed/EP`` (no EPLB: ``E=8``) and ``E=(routed+red)/EP``
        (with EPLB: ``E=10``) for ``N=moe_intermediate_size`` and ``device_name``.
      - Only activates ``VLLM_TUNED_CONFIG_FOLDER`` when BOTH shapes exist so all 4
        variants stay on 100% symmetric MoE kernel configs.
      - Generates exact parallel 2-GPU tuning commands via ``benchmarks/02_tune_s4000_moe.py``
        whenever any required ``MTT_S4000.json`` file is missing.
    """
    e_no_eplb = routed_experts // ep_size
    e_with_eplb = (routed_experts + num_redundant_experts) // ep_size
    n_val = int(moe_intermediate_size)
    k_val = int(hidden_size)
    expected_no_eplb = f"E={e_no_eplb},N={n_val},device_name={device_name}.json"
    expected_with_eplb = f"E={e_with_eplb},N={n_val},device_name={device_name}.json"

    matching_files: list[str] = []
    has_no_eplb = False
    has_with_eplb = False

    if tuned_dir and os.path.isdir(tuned_dir):
        existing = set(os.listdir(tuned_dir))
        if expected_no_eplb in existing:
            has_no_eplb = True
            matching_files.append(expected_no_eplb)
        if expected_with_eplb in existing:
            has_with_eplb = True
            matching_files.append(expected_with_eplb)

    missing_files = [
        fn
        for fn, present in (
            (expected_no_eplb, has_no_eplb),
            (expected_with_eplb, has_with_eplb),
        )
        if not present
    ]
    use_tuned_folder = bool(has_no_eplb and has_with_eplb)
    if use_tuned_folder:
        mode = "matched_tuned_triton_configs"
    elif matching_files:
        mode = "default_triton_heuristic_enforced_for_parity"
    else:
        mode = "default_triton_heuristic"

    target_dir = tuned_dir or "configs/vllm_moe_ernie45"
    recommended_tune_commands = [
        (
            f"python3 benchmarks/02_tune_s4000_moe.py --E {e_val} --N {n_val} --K {k_val} "
            f"--topk {int(top_k_routed)} --gpu {gpu_idx} "
            f"--out_json {target_dir}/E={e_val},N={n_val},device_name={device_name}.json "
            f"--out_csv {target_dir}/tune_ernie45_E{e_val}_N{n_val}.csv"
        )
        for gpu_idx, e_val in enumerate((e_no_eplb, e_with_eplb))
    ]

    return {
        "tuned_dir_checked": tuned_dir or "",
        "expected_local_experts_no_eplb": e_no_eplb,
        "expected_local_experts_with_eplb": e_with_eplb,
        "expected_moe_intermediate_size": n_val,
        "expected_hidden_size": k_val,
        "expected_files": [expected_no_eplb, expected_with_eplb],
        "matching_files": matching_files,
        "missing_files": missing_files,
        "use_tuned_folder": use_tuned_folder,
        "untuned_kernel_warning": not use_tuned_folder,
        "moe_kernel_config_mode": mode,
        "recommended_tune_commands": recommended_tune_commands,
    }


def build_vllm_serve_command(
    variant: str,
    spec: dict[str, Any],
    model_path: str,
    served_model: str,
    port: int,
    tuned_dir: str | None = None,
    mccl_log_every: int = 270,
    gpu_mem_util: float = 0.72,
    max_model_len: int = 4096,
    trust_remote_code: bool = False,
    ep_size: int = 8,
    arch: dict[str, Any] | None = None,
    base_env: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, str], dict[str, Any]]:
    """Construct exact ``vllm serve`` CLI args and environment for one ERNIE-4.5 variant."""
    num_red = (
        int(spec["eplb_config"]["num_redundant_experts"])
        if spec.get("enable_eplb") and spec.get("eplb_config")
        else 16
    )
    eff_arch = (
        arch
        if arch is not None
        else resolve_ernie45_arch_from_model_dir(
            model_path, num_redundant_experts=num_red, ep_size=ep_size
        )
    )
    kernel_info = inspect_ernie45_moe_kernel_configs(
        tuned_dir=tuned_dir,
        ep_size=ep_size,
        routed_experts=int(eff_arch["routed_experts"]),
        num_redundant_experts=num_red,
        moe_intermediate_size=int(eff_arch["moe_intermediate_size"]),
        hidden_size=int(eff_arch.get("hidden_size", 2560)),
        top_k_routed=int(eff_arch["top_k_routed"]),
    )

    env = dict(base_env) if base_env is not None else os.environ.copy()
    env.update(
        {
            "MCCL_BUFFSIZE": "8388608",
            "MCCL_MIN_NCHANNELS": "28",
            "MCCL_MAX_NCHANNELS": "28",
            "VLLM_MCCL_A2A_LOG_EVERY": str(int(mccl_log_every)),
        }
    )
    if kernel_info["use_tuned_folder"] and tuned_dir:
        env["VLLM_TUNED_CONFIG_FOLDER"] = tuned_dir
    else:
        env.pop("VLLM_TUNED_CONFIG_FOLDER", None)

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
        "--data-parallel-size",
        str(int(ep_size)),
        "--enable-expert-parallel",
        "--all2all-backend",
        str(spec["all2all_backend"]),
        "--enforce-eager",
        "--gpu-memory-utilization",
        str(gpu_mem_util),
        "--max-model-len",
        str(int(max_model_len)),
        "--dtype",
        "bfloat16",
        "--no-enable-prefix-caching",
    ]
    if trust_remote_code:
        cmd.append("--trust-remote-code")
    if spec["enable_eplb"]:
        cmd.append("--enable-eplb")
        cmd.extend(["--eplb-config", json.dumps(spec["eplb_config"], sort_keys=True)])

    return cmd, env, kernel_info


def build_cross_arch_comparison(
    ernie_arch: dict[str, Any] = ERNIE45_21B_A3B_ARCH,
    qwen_arch: dict[str, Any] = QWEN3_30B_A3B_ARCH,
    empirical_by_variant: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute side-by-side architectural ratios and empirical cross-arch comparison."""
    def _enrich(arch: dict[str, Any]) -> dict[str, Any]:
        routed = int(arch["routed_experts"])
        shared = int(arch["shared_experts"])
        top_k = int(arch["top_k_routed"])
        ep = int(arch["ep_size"])
        red = int(arch["num_redundant_experts"])
        total_active = top_k + shared
        routed_share = top_k / total_active if total_active > 0 else 1.0
        shared_dilution = shared / total_active if total_active > 0 else 0.0
        return {
            **arch,
            "total_active_experts_per_token": total_active,
            "routed_expert_compute_share": round(routed_share, 4),
            "shared_expert_compute_dilution_pct": round(shared_dilution * 100.0, 2),
            "moe_layer_fraction": round(int(arch["moe_layers"]) / max(int(arch["total_layers"]), 1), 4),
            "redundancy_ratio_pct": round(100.0 * red / max(routed, 1), 2),
            "physical_experts_per_gpu_no_eplb": round(routed / ep, 2),
            "physical_experts_per_gpu_with_eplb": round((routed + red) / ep, 2),
            "max_unique_remote_ranks_per_token": min(top_k, ep - 1),
            "gqa_q_to_kv_ratio": round(int(arch["gqa_q_heads"]) / max(int(arch["gqa_kv_heads"]), 1), 2),
        }

    e_info = _enrich(ernie_arch)
    q_info = _enrich(qwen_arch)

    ratios = {
        "routed_experts_ratio_ernie_over_qwen": round(
            e_info["routed_experts"] / q_info["routed_experts"], 4
        ),
        "topk_routed_ratio_ernie_over_qwen": round(
            e_info["top_k_routed"] / q_info["top_k_routed"], 4
        ),
        "moe_layers_ratio_ernie_over_qwen": round(
            e_info["moe_layers"] / q_info["moe_layers"], 4
        ),
        "routed_compute_share_ratio_ernie_over_qwen": round(
            e_info["routed_expert_compute_share"] / q_info["routed_expert_compute_share"], 4
        ),
        "shared_expert_compute_dilution_delta_pp": round(
            e_info["shared_expert_compute_dilution_pct"]
            - q_info["shared_expert_compute_dilution_pct"],
            2,
        ),
        "redundancy_ratio_parity_exact": bool(
            abs(e_info["redundancy_ratio_pct"] - q_info["redundancy_ratio_pct"]) < 1e-6
        ),
        "max_remote_fanout_ratio_ernie_over_qwen": round(
            e_info["max_unique_remote_ranks_per_token"]
            / q_info["max_unique_remote_ranks_per_token"],
            4,
        ),
    }

    empirical_deltas: dict[str, Any] = {}
    if empirical_by_variant and "vllm_mccl_topo_eplb" in empirical_by_variant:
        topo_v = empirical_by_variant["vllm_mccl_topo_eplb"]
        topo_by_c = {int(r["concurrency"]): r for r in topo_v.get("per_concurrency", [])}
        for base_name in ("vllm_stock_agrs", "vllm_mccl_no_eplb", "vllm_mccl_default_eplb"):
            if base_name not in empirical_by_variant:
                continue
            base_v = empirical_by_variant[base_name]
            base_by_c = {int(r["concurrency"]): r for r in base_v.get("per_concurrency", [])}
            per_c_cmp: dict[str, Any] = {}
            for c, tr in sorted(topo_by_c.items()):
                br = base_by_c.get(c)
                if br is None:
                    continue

                def _pct(new: float | None, old: float | None) -> float | None:
                    if new is None or old is None or old == 0:
                        return None
                    return round(100.0 * (new - old) / old, 2)

                per_c_cmp[f"C={c}"] = {
                    "output_tok_s_pct_change": _pct(tr.get("output_tok_s"), br.get("output_tok_s")),
                    "total_tok_s_pct_change": _pct(tr.get("total_tok_s"), br.get("total_tok_s")),
                    "ttft_p99_pct_change": _pct(tr.get("ttft_p99_ms"), br.get("ttft_p99_ms")),
                    "itl_p99_pct_change": _pct(tr.get("itl_p99_ms"), br.get("itl_p99_ms")),
                    "e2el_p99_pct_change": _pct(tr.get("e2el_p99_ms"), br.get("e2el_p99_ms")),
                }

            tel_t = topo_v.get("telemetry") or {}
            tel_b = base_v.get("telemetry") or {}
            cross_sw_delta = (
                round(tel_t["mccl_cross_sw_pct"] - tel_b["mccl_cross_sw_pct"], 3)
                if tel_t.get("mccl_cross_sw_pct") is not None
                and tel_b.get("mccl_cross_sw_pct") is not None
                else None
            )
            cross_wire_delta = (
                round(tel_t["mccl_cross_wire_pct"] - tel_b["mccl_cross_wire_pct"], 3)
                if tel_t.get("mccl_cross_wire_pct") is not None
                and tel_b.get("mccl_cross_wire_pct") is not None
                else None
            )
            empirical_deltas[f"topo_vs_{base_name}"] = {
                "per_concurrency": per_c_cmp,
                "mccl_cross_sw_delta_pp": cross_sw_delta,
                "mccl_cross_wire_delta_pp": cross_wire_delta,
            }

    return {
        "ernie45_21b_a3b": e_info,
        "qwen3_30b_a3b_reference": q_info,
        "architectural_ratios": ratios,
        "empirical_ernie45_deltas": empirical_deltas,
    }


# ---------------------------------------------------------------------------
# Deterministic Seeded 4-Domain Mixed Workload Generator
# ---------------------------------------------------------------------------


class _SimpleFallbackTokenizer:
    """Zero-dependency deterministic tokenizer for --mock-smoke / offline tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return re.findall(r"\S+|\n", text)

    def decode(self, tokens: list[Any], skip_special_tokens: bool = True) -> str:
        return " ".join(str(t) for t in tokens)


def load_tokenizer_or_fallback(model_path: str | None, trust_remote_code: bool = False) -> Any:
    if model_path and os.path.isdir(model_path):
        try:
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        except Exception:
            pass
    return _SimpleFallbackTokenizer()


def build_four_domain_prompts(
    tokenizer: Any,
    num_prompts: int,
    target_in_tokens: int,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Build deterministic unique 4-domain prompts hitting exact ``target_in_tokens``."""
    rng = np.random.default_rng(int(seed))
    dom_snippet_ids: dict[str, list[list[Any]]] = {
        dom: [tokenizer.encode(txt, add_special_tokens=False) for txt in DOMAIN_CORPORA[dom]]
        for dom in DOMAINS
    }
    prompts: list[dict[str, Any]] = []
    for i in range(int(num_prompts)):
        dom = DOMAINS[i % len(DOMAINS)]
        header = (
            f"[ErnieBenchReq #{i:04d} | Domain={dom} | Seed={seed + i * 17}] "
            f"Analyze the following {dom} technical context carefully and continue with rigorous prose:\n\n"
        )
        ids = list(tokenizer.encode(header, add_special_tokens=False))
        snippets = dom_snippet_ids[dom]
        order = rng.permutation(len(snippets)).tolist()
        cursor = 0
        while len(ids) < target_in_tokens:
            sn = snippets[order[cursor % len(order)]]
            ids.extend(sn)
            cursor += 1
            if cursor % len(order) == 0:
                order = rng.permutation(len(snippets)).tolist()
        ids = ids[:target_in_tokens]
        text = tokenizer.decode(ids, skip_special_tokens=True)
        actual_len = len(tokenizer.encode(text, add_special_tokens=False))
        prompts.append(
            {
                "req_id": i,
                "domain": dom,
                "prompt": text,
                "prompt_tokens_est": actual_len,
            }
        )
    return prompts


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
    text: str = ""


def _consume_sse_obj(
    obj: dict[str, Any],
    now: float,
    t_start: float,
    state: dict[str, Any],
    keep_text: bool,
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
            if keep_text or len(state["sample_buf"]) < 240:
                state["sample_buf"] += txt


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
    session: Any,
    url: str,
    payload: dict[str, Any],
    t_start: float,
    state: dict[str, Any],
    keep_text: bool,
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
                    _consume_sse_obj(obj, time.perf_counter(), t_start, state, keep_text)
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


async def _stream_completion_stdlib(
    url: str,
    payload: dict[str, Any],
    t_start: float,
    state: dict[str, Any],
    keep_text: bool,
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
                    _consume_sse_obj(obj, time.perf_counter(), t_start, state, keep_text)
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
                    _consume_sse_obj(obj, time.perf_counter(), t_start, state, keep_text)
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
    keep_text: bool = False,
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
            "sample_buf": "",
        }
        if (not use_stdlib) and session is not None:
            err = await _stream_completion_aiohttp(session, url, payload, t_start, state, keep_text)
        else:
            err = await _stream_completion_stdlib(url, payload, t_start, state, keep_text)

        t_end = time.perf_counter()
        e2el_ms = (t_end - t_start) * 1e3
        ttft_ms = (state["ttft_s"] * 1e3) if state["ttft_s"] is not None else e2el_ms
        n_out = state["completion_tokens"] if state["completion_tokens"] > 0 else state["chunks"]
        tpot_ms = (e2el_ms - ttft_ms) / max(n_out - 1, 1) if n_out > 1 else 0.0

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
            text=str(state["sample_buf"]).strip(),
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
    keep_text: bool = False,
    poll_gpu_mem: bool = True,
) -> tuple[list[CompletionResult], float, int]:
    url = base_url.rstrip("/") + "/v1/completions"
    use_stdlib = (http_backend == "stdlib") or (aiohttp is None)
    sem = asyncio.Semaphore(max(int(concurrency), 1))
    session = None
    if not use_stdlib:
        timeout = aiohttp.ClientTimeout(total=3600, sock_connect=60, sock_read=600)
        connector = aiohttp.TCPConnector(limit=max(concurrency * 2, 256))
        session = aiohttp.ClientSession(timeout=timeout, connector=connector)

    peak_mem_mib = 0

    async def _mem_poller() -> None:
        nonlocal peak_mem_mib
        if not poll_gpu_mem:
            return
        while True:
            mems = _query_gpu_mems()
            if mems:
                peak_mem_mib = max(peak_mem_mib, max(mems))
            await asyncio.sleep(2.0)

    try:
        t0 = time.perf_counter()
        poller = asyncio.create_task(_mem_poller())
        try:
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
                        keep_text=keep_text,
                    )
                )
                for p in prompts
            ]
            results = await asyncio.gather(*tasks)
        finally:
            poller.cancel()
        wall_s = time.perf_counter() - t0
        return results, wall_s, peak_mem_mib
    finally:
        if session is not None:
            await session.close()


def check_quality_sanity(text: str) -> dict[str, Any]:
    """Basic non-gibberish verification on sampled output text."""
    stripped = text.strip()
    if not stripped:
        return {"non_empty": False, "printable_ratio": 0.0, "pass_sanity": False}
    printable = sum(1 for ch in stripped if ch.isprintable() or ch in "\n\r\t")
    ratio = printable / max(len(stripped), 1)
    # Detect pathological single-char repetition (e.g. "!!!!!!!!!!!!")
    unique_chars = len(set(stripped))
    non_degenerate = len(stripped) < 16 or unique_chars >= 4
    return {
        "non_empty": True,
        "char_len": len(stripped),
        "printable_ratio": round(ratio, 4),
        "unique_chars": unique_chars,
        "pass_sanity": bool(ratio >= 0.90 and non_degenerate),
    }


def _pct_or_none(vals: list[float], q: float) -> float | None:
    return round(float(np.percentile(vals, q)), 2) if vals else None


def summarize_concurrency_run(
    variant: str,
    all2all_backend: str,
    concurrency: int,
    target_in: int,
    target_out: int,
    results: list[CompletionResult],
    wall_s: float,
    peak_mem_mib: int,
) -> dict[str, Any]:
    ok_res = [r for r in results if r.ok]
    ttfts = [r.ttft_ms for r in ok_res]
    tpots = [r.tpot_ms for r in ok_res]
    e2els = [r.e2el_ms for r in ok_res]
    itls = [x for r in ok_res for x in r.itls_ms]

    total_in = sum(r.prompt_tokens for r in ok_res)
    total_out = sum(r.completion_tokens for r in ok_res)
    req_rps = len(ok_res) / wall_s if wall_s > 0 else 0.0
    out_tps = total_out / wall_s if wall_s > 0 else 0.0
    tot_tps = (total_in + total_out) / wall_s if wall_s > 0 else 0.0

    return {
        "variant": variant,
        "all2all_backend": all2all_backend,
        "concurrency": int(concurrency),
        "target_in_tokens": int(target_in),
        "target_out_tokens": int(target_out),
        "num_requests": len(results),
        "completed_requests": len(ok_res),
        "failed_requests": len(results) - len(ok_res),
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": total_in,
        "total_output_tokens": total_out,
        "req_throughput_rps": round(req_rps, 3),
        "output_tok_s": round(out_tps, 2),
        "total_tok_s": round(tot_tps, 2),
        "ttft_mean_ms": round(float(np.mean(ttfts)), 2) if ttfts else None,
        "ttft_p50_ms": _pct_or_none(ttfts, 50),
        "ttft_p95_ms": _pct_or_none(ttfts, 95),
        "ttft_p99_ms": _pct_or_none(ttfts, 99),
        "tpot_mean_ms": round(float(np.mean(tpots)), 2) if tpots else None,
        "tpot_p50_ms": _pct_or_none(tpots, 50),
        "tpot_p95_ms": _pct_or_none(tpots, 95),
        "tpot_p99_ms": _pct_or_none(tpots, 99),
        "itl_mean_ms": round(float(np.mean(itls)), 2) if itls else None,
        "itl_p50_ms": _pct_or_none(itls, 50),
        "itl_p95_ms": _pct_or_none(itls, 95),
        "itl_p99_ms": _pct_or_none(itls, 99),
        "e2el_mean_ms": round(float(np.mean(e2els)), 2) if e2els else None,
        "e2el_p99_ms": _pct_or_none(e2els, 99),
        "peak_gpu_mem_gib": round(peak_mem_mib / 1024.0, 2),
    }


# ---------------------------------------------------------------------------
# Rank-0 Patched vLLM 0.29.1.musa Telemetry Log Parser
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
_RE_EPLB_COMMIT = re.compile(
    r"\[EPLB Commit\]\s+use_source_aware_lut=(True|False).*?"
    r"self_gpu=([\d.]+)%\s+same_switch_peer=([\d.]+)%\s+cross_switch=([\d.]+)%"
)


def parse_vllm_serving_log(log_text: str) -> dict[str, Any]:
    """Parse rank-0 MCCL All2All telemetry, EPLB balancedness, rebalance pauses & MoE config."""
    tel_entries: list[dict[str, Any]] = []
    bal_entries: list[tuple[float, float]] = []  # (avg_tokens, balancedness)
    rebal_stalls_ms: list[float] = []
    eplb_commits: list[dict[str, Any]] = []
    moe_config_line = ""
    prepare_finalize_line = ""

    for raw_line in log_text.splitlines():
        m_w = _RE_WORKER_TAG.search(raw_line)
        if m_w and (int(m_w.group(1)) != 0 or int(m_w.group(2)) != 0):
            continue

        if not moe_config_line and (
            "Using configuration from" in raw_line or "Using default MoE config" in raw_line
        ):
            moe_config_line = raw_line.strip()
        if not prepare_finalize_line and "Using MoEPrepareAndFinalize" in raw_line:
            prepare_finalize_line = raw_line.strip()

        is_profile = "(profile)" in raw_line
        if (not is_profile) and (m_rd := _RE_REARR_DONE.search(raw_line)):
            rebal_stalls_ms.append(round(float(m_rd.group(1)) * 1e3, 2))
            continue

        if m_com := _RE_EPLB_COMMIT.search(raw_line):
            eplb_commits.append(
                {
                    "use_source_aware_lut": m_com.group(1) == "True",
                    "expected_self_gpu_pct": float(m_com.group(2)),
                    "expected_same_sw_pct": float(m_com.group(3)),
                    "expected_cross_sw_pct": float(m_com.group(4)),
                }
            )
            continue

        if m_tel := _RE_MCCL_TEL.search(raw_line):
            s_pct = float(m_tel.group(3))
            sm_pct = float(m_tel.group(4))
            cr_pct = float(m_tel.group(5))
            if (s_pct + sm_pct + cr_pct) > 0.0:
                tel_entries.append(
                    {
                        "calls": int(m_tel.group(1)),
                        "win_tok": int(m_tel.group(2)),
                        "self_gpu_pct": s_pct,
                        "same_sw_pct": sm_pct,
                        "cross_sw_pct": cr_pct,
                        "cross_wire_pct": float(m_tel.group(8)),
                        "avg_remote_ranks": float(m_tel.group(9)),
                    }
                )
            continue

        if m_bal := _RE_EPLB_BAL.search(raw_line):
            avg_t = float(m_bal.group(2))
            if avg_t > 0.0:
                bal_entries.append((avg_t, float(m_bal.group(4))))

    # Steady-state slice: drop initial 1/3 warmup telemetry when enough windows exist
    steady_tel = tel_entries[len(tel_entries) // 3 :] if len(tel_entries) >= 3 else tel_entries
    busy_bal = [b for avg_t, b in bal_entries if avg_t >= 100.0]
    eff_bal = busy_bal if busy_bal else [b for _, b in bal_entries]
    steady_bal = eff_bal[len(eff_bal) // 3 :] if len(eff_bal) >= 6 else eff_bal

    def _avg(items: list[dict[str, Any]], key: str) -> float | None:
        return round(float(np.mean([x[key] for x in items])), 3) if items else None

    return {
        "telemetry_windows_total": len(tel_entries),
        "mccl_self_gpu_pct": _avg(steady_tel, "self_gpu_pct"),
        "mccl_same_sw_pct": _avg(steady_tel, "same_sw_pct"),
        "mccl_cross_sw_pct": _avg(steady_tel, "cross_sw_pct"),
        "mccl_cross_wire_pct": _avg(steady_tel, "cross_wire_pct"),
        "mccl_avg_remote_ranks": _avg(steady_tel, "avg_remote_ranks"),
        "eplb_balancedness": round(float(np.mean(steady_bal)), 4) if steady_bal else None,
        "eplb_balancedness_samples": len(steady_bal),
        "rebalance_count": len(rebal_stalls_ms),
        "rebalance_stall_mean_ms": (
            round(float(np.mean(rebal_stalls_ms)), 2) if rebal_stalls_ms else None
        ),
        "rebalance_stall_max_ms": round(max(rebal_stalls_ms), 2) if rebal_stalls_ms else None,
        "eplb_commits": eplb_commits[-5:],
        "moe_config_line": moe_config_line,
        "runtime_tuned_json_verified": bool(
            "Using configuration from" in moe_config_line
            and "Using default MoE config" not in moe_config_line
        ),
        "prepare_finalize_line": prepare_finalize_line,
    }


# ---------------------------------------------------------------------------
# Safe PID/PGID-Tracked Server Lifecycle (Never calls pkill -f)
# ---------------------------------------------------------------------------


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


def launch_ernie45_server(
    variant: str,
    spec: dict[str, Any],
    model_path: str,
    served_model: str,
    port: int,
    log_path: str,
    tuned_dir: str | None = None,
    mccl_log_every: int = 270,
    gpu_mem_util: float = 0.72,
    max_model_len: int = 4096,
    trust_remote_code: bool = False,
    arch: dict[str, Any] | None = None,
) -> tuple[subprocess.Popen[Any], dict[str, Any]]:
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    cmd, env, kernel_info = build_vllm_serve_command(
        variant=variant,
        spec=spec,
        model_path=model_path,
        served_model=served_model,
        port=port,
        tuned_dir=tuned_dir,
        mccl_log_every=mccl_log_every,
        gpu_mem_util=gpu_mem_util,
        max_model_len=max_model_len,
        trust_remote_code=trust_remote_code,
        arch=arch,
    )
    with open(log_path, "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=(os.name == "posix"),
        )
    print(
        f"[LAUNCH] {variant} pid={proc.pid} port={port} "
        f"kernel_mode={kernel_info['moe_kernel_config_mode']} log={log_path}",
        flush=True,
    )
    return proc, kernel_info


# ---------------------------------------------------------------------------
# Local In-Process Mock SSE Server (--mock-smoke)
# ---------------------------------------------------------------------------


class LocalMockErnieServer:
    """In-process mock vLLM SSE server simulating ERNIE-4.5-21B-A3B 4-way behavior."""

    _LATENCY_PROFILE = {
        "vllm_stock_agrs": (0.018, 0.0085),
        "vllm_mccl_no_eplb": (0.014, 0.0068),
        "vllm_mccl_default_eplb": (0.013, 0.0062),
        "vllm_mccl_topo_eplb": (0.011, 0.0052),
    }

    def __init__(self, variant: str, log_path: str) -> None:
        self.variant = variant
        self.log_path = log_path
        self._server: asyncio.AbstractServer | None = None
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
            f"(Worker_DP0_EP0 pid=1001) INFO {ts} [fused_moe.py:412] "
            "Using default MoE config. Performance might be sub-optimal! "
            "Config file not found at E=10,N=1536,device_name=MTT_S4000.json",
        ]
        if self.variant == "vllm_stock_agrs":
            lines.append(
                f"(Worker_DP0_EP0 pid=1001) INFO {ts} [fused_moe.py:180] "
                "Using MoEPrepareAndFinalizeAllGatherReduceScatter"
            )
        else:
            lines.append(
                f"(Worker_DP0_EP0 pid=1001) INFO {ts} [fused_moe.py:180] "
                "Using MoEPrepareAndFinalizeMcclAll2All"
            )
            if self.variant == "vllm_mccl_topo_eplb":
                self_p, same_p, cross_p, wire_p, rem, bal, stall = (
                    21.50,
                    50.80,
                    27.70,
                    41.20,
                    3.48,
                    0.7850,
                    0.42,
                )
            elif self.variant == "vllm_mccl_default_eplb":
                self_p, same_p, cross_p, wire_p, rem, bal, stall = (
                    12.60,
                    37.90,
                    49.50,
                    56.10,
                    4.12,
                    0.7420,
                    0.68,
                )
            else:
                self_p, same_p, cross_p, wire_p, rem, bal, stall = (
                    12.50,
                    37.50,
                    50.00,
                    56.80,
                    4.18,
                    0.0,
                    0.0,
                )
            for idx in range(1, 5):
                lines.append(
                    f"(Worker_DP0_EP0 pid=1001) INFO {ts} [mccl_all2all.py:209] "
                    f"[McclAll2All Telemetry calls={idx*270} win_tok=4096] "
                    f"assign(self={self_p:.2f}% same_sw={same_p:.2f}% cross_sw={cross_p:.2f}%) "
                    f"wire_dedup(same_sw=4200 cross_sw=3200 cross_wire={wire_p:.2f}% "
                    f"avg_remote_ranks={rem:.2f}/7)"
                )
            if "eplb" in self.variant and "no_eplb" not in self.variant:
                is_topo = "topo" in self.variant
                lines.append(
                    f"(Worker_DP0_EP0 pid=1001) INFO {ts} [eplb_state.py:801] "
                    "Rearranging experts sync mode (profile)..."
                )
                lines.append(
                    f"(Worker_DP0_EP0 pid=1001) INFO {ts} [eplb_state.py:964] "
                    "Rearranged experts (profile) in 1.10 s."
                )
                lines.append(
                    f"(Worker_DP0_EP0 pid=1001) INFO {ts} [eplb_state.py:1438] "
                    f"[EPLB Commit] use_source_aware_lut={is_topo} expected routing (rank 0): "
                    f"self_gpu={self_p:.2f}% same_switch_peer={same_p:.2f}% cross_switch={cross_p:.2f}%"
                )
                lines.append(
                    f"(Worker_DP0_EP0 pid=1001) INFO {ts} [eplb_state.py:964] "
                    f"Rearranged experts   in {stall:.2f} s."
                )
                for step in (192, 384, 576, 768):
                    lines.append(
                        f"(Worker_DP0_EP0 pid=1001) INFO {ts} [eplb_state.py:650] "
                        f"EPLB step: {step} for model ERNIE-4.5-21B-A3B-PT: "
                        f"avg_tokens=1800.00, max_tokens=2350, balancedness={bal:.4f}, "
                        "steps until the next rearrangement: 0"
                    )
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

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

            payload = json.loads(body.decode("utf-8", errors="ignore") or "{}")
            max_tokens = min(int(payload.get("max_tokens", 8)), 16)
            prompt_toks = len(str(payload.get("prompt", "")).split())
            prefill_s, decode_s = self._LATENCY_PROFILE.get(self.variant, (0.015, 0.007))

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

            words = [
                "Topology-aware",
                "expert",
                "placement",
                "reduces",
                "cross-switch",
                "PCIe",
                "traffic",
                "cleanly.",
            ]
            for tok_i in range(max_tokens):
                await asyncio.sleep(prefill_s if tok_i == 0 else decode_s)
                ev: dict[str, Any] = {
                    "choices": [{"index": 0, "text": f" {words[tok_i % len(words)]}"}]
                }
                if tok_i == max_tokens - 1:
                    ev["usage"] = {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": max_tokens,
                    }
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
# Helpers & Main Driver
# ---------------------------------------------------------------------------


def _write_csv(rows: list[dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            f.write("")
        return
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def parse_conc_plan(
    concurrencies: list[int],
    conc_prompts: list[str] | None,
    min_prompts: int = 32,
) -> list[tuple[int, int]]:
    if conc_prompts:
        out: list[tuple[int, int]] = []
        for item in conc_prompts:
            c_s, n_s = item.split(":")
            out.append((int(c_s), int(n_s)))
        return out
    return [(int(c), max(int(c), int(min_prompts))) for c in concurrencies]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Upgrade 2A: ERNIE-4.5-21B-A3B-PT 4-Way Cross-Architecture MoE Benchmark"
    )
    p.add_argument(
        "--variants",
        nargs="+",
        default=list(DEFAULT_VARIANTS),
        choices=list(DEFAULT_VARIANTS),
    )
    p.add_argument("--launch-server", action="store_true", help="Launch & stop 8-GPU vLLM per variant")
    p.add_argument("--mock-smoke", action="store_true", help="Run against local in-process mock SSE server")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--server-log", default=None)
    p.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    p.add_argument("--served-model", default=DEFAULT_SERVED_MODEL)
    p.add_argument(
        "--tuned-dir",
        default="",
        help="Folder containing tuned ERNIE-4.5 MTT_S4000.json files (E=8 and E=10)",
    )
    p.add_argument(
        "--quick-tune-check",
        action="store_true",
        help="Audit ERNIE-4.5 MoE kernel config parity and print report",
    )
    p.add_argument(
        "--require-tuned-moe",
        action="store_true",
        default=False,
        help="Abort real GPU runs if matching MTT_S4000.json files for E=8 & E=10 are missing",
    )
    p.add_argument("--trust-remote-code", action="store_true", default=False)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--concurrencies", nargs="+", type=int, default=[16, 64, 128])
    p.add_argument("--conc-prompts", nargs="+", default=None, help="Optional C:N pairs, e.g. 16:32 64:64 128:128")
    p.add_argument("--in-tokens", type=int, default=1024)
    p.add_argument("--out-tokens", type=int, default=128)
    p.add_argument("--warmup-requests", type=int, default=32)
    p.add_argument("--warmup-out-tokens", type=int, default=220)
    p.add_argument("--warmup-conc", type=int, default=32)
    p.add_argument("--eplb-window-size", type=int, default=512)
    p.add_argument("--eplb-step-interval", type=int, default=192)
    p.add_argument("--num-redundant-experts", type=int, default=16)
    p.add_argument("--mccl-log-every", type=int, default=270)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.72)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--http-backend", default="auto", choices=["auto", "aiohttp", "stdlib"])
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output-dir", default="results/s4000_8gpu/phase4_ernie45")
    return p.parse_args(argv)


async def async_main(args: argparse.Namespace) -> dict[str, Any]:
    if args.mock_smoke:
        args.concurrencies = [2, 4]
        args.conc_prompts = ["2:4", "4:6"]
        args.in_tokens = min(args.in_tokens, 64)
        args.out_tokens = min(args.out_tokens, 8)
        args.warmup_requests = 2
        args.warmup_out_tokens = 6
        args.warmup_conc = 2

    ernie_arch = resolve_ernie45_arch_from_model_dir(
        None if args.mock_smoke else args.model_path,
        num_redundant_experts=args.num_redundant_experts,
        ep_size=8,
    )
    kernel_audit = inspect_ernie45_moe_kernel_configs(
        tuned_dir=args.tuned_dir,
        ep_size=8,
        routed_experts=int(ernie_arch["routed_experts"]),
        num_redundant_experts=args.num_redundant_experts,
        moe_intermediate_size=int(ernie_arch["moe_intermediate_size"]),
        hidden_size=int(ernie_arch.get("hidden_size", 2560)),
        top_k_routed=int(ernie_arch["top_k_routed"]),
    )
    if args.quick_tune_check:
        print(f"[09 TUNE CHECK] {json.dumps(kernel_audit, indent=2)}", flush=True)
    if kernel_audit["untuned_kernel_warning"] and not args.mock_smoke:
        warn_msg = (
            "[09 WARNING: UNTUNED MOE KERNEL] Missing S4000 tuned Triton JSONs: "
            f"{kernel_audit['missing_files']} in tuned_dir={kernel_audit['tuned_dir_checked']!r}. "
            "Untuned S4000 FusedMoE kernels can be ~10x slower and mask All-to-All gains! "
            "Run 2-GPU parallel tuning first:\n  "
            + "\n  ".join(kernel_audit["recommended_tune_commands"])
        )
        print(warn_msg, flush=True)
        if args.require_tuned_moe:
            raise RuntimeError(warn_msg)

    os.makedirs(args.output_dir, exist_ok=True)
    logs_dir = os.path.join(args.output_dir, "server_logs")
    os.makedirs(logs_dir, exist_ok=True)

    tokenizer = (
        _SimpleFallbackTokenizer()
        if args.mock_smoke
        else load_tokenizer_or_fallback(args.model_path, trust_remote_code=args.trust_remote_code)
    )
    plan = parse_conc_plan(args.concurrencies, args.conc_prompts, min_prompts=32)
    max_n = max(n for _, n in plan)
    all_prompts = build_four_domain_prompts(
        tokenizer=tokenizer,
        num_prompts=max_n,
        target_in_tokens=args.in_tokens,
        seed=args.seed,
    )
    warmup_prompts = (
        build_four_domain_prompts(
            tokenizer=tokenizer,
            num_prompts=args.warmup_requests,
            target_in_tokens=min(args.in_tokens, 512),
            seed=args.seed + 777,
        )
        if args.warmup_requests > 0
        else []
    )
    quality_prompts = [
        {"req_id": idx, "domain": tag, "prompt": txt, "prompt_tokens_est": len(txt.split())}
        for idx, (tag, txt) in enumerate(QUALITY_PROMPTS)
    ]

    specs = build_ernie45_variant_specs(
        eplb_window_size=args.eplb_window_size,
        eplb_step_interval=args.eplb_step_interval,
        num_redundant_experts=args.num_redundant_experts,
    )

    all_csv_rows: list[dict[str, Any]] = []
    variant_summaries: dict[str, Any] = {}

    for variant in args.variants:
        spec = specs[variant]
        print(
            f"\n{'='*78}\n[09 ERNIE-4.5] Variant={variant} | backend={spec['all2all_backend']} "
            f"| eplb={spec['enable_eplb']} | plan={plan} | in={args.in_tokens} out={args.out_tokens}\n{'='*78}",
            flush=True,
        )
        proc: subprocess.Popen[Any] | None = None
        mock_srv: LocalMockErnieServer | None = None
        log_path = args.server_log or os.path.join(logs_dir, f"vllm_ernie45_{variant}.log")
        target_url = args.base_url
        v_kernel_info = dict(kernel_audit)
        variant_error: str | None = None
        quality_samples: list[dict[str, Any]] = []
        per_conc_rows: list[dict[str, Any]] = []

        try:
            if args.mock_smoke:
                log_path = os.path.join(logs_dir, f"mock_ernie45_{variant}.log")
                mock_srv = LocalMockErnieServer(variant, log_path)
                port = await mock_srv.start()
                target_url = f"http://127.0.0.1:{port}"
            elif args.launch_server:
                _cleanup_vllm_server_safely(None)
                log_path = os.path.join(logs_dir, f"vllm_ernie45_{variant}.log")
                proc, v_kernel_info = launch_ernie45_server(
                    variant=variant,
                    spec=spec,
                    model_path=args.model_path,
                    served_model=args.served_model,
                    port=args.port,
                    log_path=log_path,
                    tuned_dir=args.tuned_dir,
                    mccl_log_every=args.mccl_log_every,
                    gpu_mem_util=args.gpu_memory_utilization,
                    max_model_len=args.max_model_len,
                    trust_remote_code=args.trust_remote_code,
                    arch=ernie_arch,
                )
                boot_s = _wait_server_health(proc, port=args.port, timeout_s=420)
                print(f"[09 ERNIE-4.5] {variant} READY in {boot_s:.1f}s", flush=True)
                target_url = f"http://127.0.0.1:{args.port}"

            # 1. Output text quality check (proving zero gibberish)
            q_res, _, _ = await run_batch(
                base_url=target_url,
                served_model=args.served_model,
                prompts=quality_prompts,
                max_tokens=16 if args.mock_smoke else 96,
                concurrency=min(3, len(quality_prompts)),
                ignore_eos=False,
                http_backend=args.http_backend,
                keep_text=True,
                poll_gpu_mem=not args.mock_smoke,
            )
            for qr in q_res:
                sanity = check_quality_sanity(qr.text)
                quality_samples.append(
                    {
                        "domain": qr.domain,
                        "ok": qr.ok,
                        "completion_tokens": qr.completion_tokens,
                        "output_text": qr.text,
                        "sanity": sanity,
                    }
                )

            # 2. Warmup to stabilize allocator and trigger initial EPLB rebalance
            if warmup_prompts:
                w_res, w_wall, _ = await run_batch(
                    base_url=target_url,
                    served_model=args.served_model,
                    prompts=warmup_prompts,
                    max_tokens=args.warmup_out_tokens,
                    concurrency=args.warmup_conc,
                    ignore_eos=True,
                    http_backend=args.http_backend,
                    keep_text=False,
                    poll_gpu_mem=False,
                )
                w_ok = sum(1 for r in w_res if r.ok)
                print(f"  [warmup] {w_ok}/{len(w_res)} ok in {w_wall:.2f}s", flush=True)
                await asyncio.sleep(0.2 if args.mock_smoke else 2.5)

            # 3. Timed concurrency sweep
            for conc, n_req in plan:
                sub_prompts = all_prompts[:n_req]
                res, wall_s, peak_mib = await run_batch(
                    base_url=target_url,
                    served_model=args.served_model,
                    prompts=sub_prompts,
                    max_tokens=args.out_tokens,
                    concurrency=conc,
                    ignore_eos=True,
                    http_backend=args.http_backend,
                    keep_text=False,
                    poll_gpu_mem=not args.mock_smoke,
                )
                row = summarize_concurrency_run(
                    variant=variant,
                    all2all_backend=spec["all2all_backend"],
                    concurrency=conc,
                    target_in=args.in_tokens,
                    target_out=args.out_tokens,
                    results=res,
                    wall_s=wall_s,
                    peak_mem_mib=peak_mib,
                )
                per_conc_rows.append(row)
                print(
                    f"  [{variant} | C={conc:>3}] ok={row['completed_requests']}/{row['num_requests']} "
                    f"OutTok/s={row['output_tok_s']:7.1f} TotTok/s={row['total_tok_s']:8.1f} | "
                    f"TTFT(p50/p95/p99)={row['ttft_p50_ms']}/{row['ttft_p95_ms']}/{row['ttft_p99_ms']}ms "
                    f"ITL(p50/p95/p99)={row['itl_p50_ms']}/{row['itl_p95_ms']}/{row['itl_p99_ms']}ms "
                    f"E2EL(p99)={row['e2el_p99_ms']}ms",
                    flush=True,
                )
            await asyncio.sleep(0.2 if args.mock_smoke else 2.0)
        except Exception as exc:
            variant_error = f"{type(exc).__name__}: {exc}"
            print(f"[09 ERROR] {variant} failed: {variant_error}", flush=True)
        finally:
            if mock_srv is not None:
                await mock_srv.stop()
            if proc is not None:
                print(f"[09 ERNIE-4.5] Stopping {variant} & waiting for 8 GPUs -> 0 MiB...", flush=True)
                _cleanup_vllm_server_safely(proc)

        log_text = ""
        if log_path and os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                log_text = f.read()
        telemetry = parse_vllm_serving_log(log_text)

        for row in per_conc_rows:
            enriched = {
                **row,
                "moe_kernel_config_mode": v_kernel_info["moe_kernel_config_mode"],
                "mccl_self_gpu_pct": telemetry["mccl_self_gpu_pct"],
                "mccl_same_sw_pct": telemetry["mccl_same_sw_pct"],
                "mccl_cross_sw_pct": telemetry["mccl_cross_sw_pct"],
                "mccl_cross_wire_pct": telemetry["mccl_cross_wire_pct"],
                "mccl_avg_remote_ranks": telemetry["mccl_avg_remote_ranks"],
                "eplb_balancedness": telemetry["eplb_balancedness"],
                "rebalance_count": telemetry["rebalance_count"],
                "rebalance_stall_mean_ms": telemetry["rebalance_stall_mean_ms"],
                "rebalance_stall_max_ms": telemetry["rebalance_stall_max_ms"],
            }
            all_csv_rows.append(enriched)

        variant_summaries[variant] = {
            "status": "ok" if variant_error is None else "error",
            "error": variant_error,
            "all2all_backend": spec["all2all_backend"],
            "enable_eplb": spec["enable_eplb"],
            "eplb_config": spec["eplb_config"],
            "moe_kernel_config": v_kernel_info,
            "telemetry": telemetry,
            "quality_samples": quality_samples,
            "quality_all_pass": bool(
                quality_samples and all(s["sanity"]["pass_sanity"] for s in quality_samples)
            ),
            "per_concurrency": per_conc_rows,
            "server_log_path": log_path,
        }

    # Verify all variants ran with identical MoE kernel config mode
    modes_seen = {
        v["moe_kernel_config"]["moe_kernel_config_mode"] for v in variant_summaries.values()
    }
    cross_arch = build_cross_arch_comparison(
        ernie_arch=ernie_arch,
        qwen_arch=QWEN3_30B_A3B_ARCH,
        empirical_by_variant=variant_summaries,
    )

    csv_path = os.path.join(args.output_dir, "09_ernie45_cross_arch.csv")
    json_path = os.path.join(args.output_dir, "09_ernie45_cross_arch_summary.json")
    _write_csv(all_csv_rows, csv_path)

    summary_doc = {
        "meta": {
            "mock_smoke": bool(args.mock_smoke),
            "model_path": args.model_path,
            "served_model": args.served_model,
            "variants": args.variants,
            "concurrency_plan": [{"concurrency": c, "num_prompts": n} for c, n in plan],
            "in_tokens": args.in_tokens,
            "out_tokens": args.out_tokens,
            "eplb_window_size": args.eplb_window_size,
            "eplb_step_interval": args.eplb_step_interval,
            "num_redundant_experts": args.num_redundant_experts,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "mccl_env": {
                "MCCL_BUFFSIZE": "8388608",
                "MCCL_MIN_NCHANNELS": "28",
                "MCCL_MAX_NCHANNELS": "28",
            },
            "kernel_config_parity_verified": len(modes_seen) == 1,
            "kernel_config_modes_seen": sorted(modes_seen),
            "seed": args.seed,
            "csv_path": csv_path,
        },
        "cross_arch_comparison": cross_arch,
        "variants": variant_summaries,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_doc, f, indent=2, ensure_ascii=False)

    print(f"\n[09 DONE] Saved ERNIE-4.5 cross-arch artifacts -> {args.output_dir}", flush=True)
    return summary_doc


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
