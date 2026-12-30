# SPDX-License-Identifier: Apache-2.0
"""Unit & end-to-end mock-smoke tests for Upgrade 2 (Phase 4):
  - Deliverable 2A: Cross-Architecture MoE Generalization on ERNIE-4.5-21B-A3B-PT
    (benchmarks/09_bench_ernie45_cross_arch.py)
  - Deliverable 2B: Real 8-GPU vLLM Parallelism Selection Boundary (TP8 vs TP4xDP2
    vs DP8+EP8) and V1 Multi-Turn Prefix-Cache Eviction vs Native CPU KV Offload
    (benchmarks/10_bench_vllm_tp_ep_and_kv_offload.py)
"""

from __future__ import annotations

import asyncio
import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_09_PATH = REPO_ROOT / "benchmarks" / "09_bench_ernie45_cross_arch.py"
BENCH_10_PATH = REPO_ROOT / "benchmarks" / "10_bench_vllm_tp_ep_and_kv_offload.py"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ===========================================================================
# Deliverable 2A: ERNIE-4.5-21B-A3B-PT Cross-Architecture Benchmark Tests
# ===========================================================================


def test_09_ernie45_command_builder_and_tuned_moe_guard(tmp_path: Path) -> None:
    b09 = _load_module("bench_09_mod", BENCH_09_PATH)
    specs = b09.build_ernie45_variant_specs()
    assert list(specs.keys()) == [
        "vllm_stock_agrs",
        "vllm_mccl_no_eplb",
        "vllm_mccl_default_eplb",
        "vllm_mccl_topo_eplb",
    ]

    # Case 1: Untuned directory (e.g., only Qwen3 N=768 JSONs) -> warning + uniform default heuristic
    qwen_only_dir = tmp_path / "qwen_only_moe"
    qwen_only_dir.mkdir()
    (qwen_only_dir / "E=16,N=768,device_name=MTT_S4000.json").write_text("{}", encoding="utf-8")

    for variant, spec in specs.items():
        cmd, env, kinfo = b09.build_vllm_serve_command(
            variant=variant,
            spec=spec,
            model_path="/dev/shm/models/ERNIE-4.5-21B-A3B-PT",
            served_model="ERNIE-4.5-21B-A3B-PT",
            port=8000,
            tuned_dir=str(qwen_only_dir),
            base_env={},
        )
        assert env["MCCL_BUFFSIZE"] == "8388608"
        assert env["MCCL_MIN_NCHANNELS"] == "28"
        assert env["MCCL_MAX_NCHANNELS"] == "28"
        assert "VLLM_TUNED_CONFIG_FOLDER" not in env
        assert kinfo["untuned_kernel_warning"] is True
        assert kinfo["use_tuned_folder"] is False
        assert "--enforce-eager" in cmd
        assert "--gpu-memory-utilization" in cmd
        assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.72"
        assert "--trust-remote-code" not in cmd
        assert "--enable-expert-parallel" in cmd
        assert cmd[cmd.index("--data-parallel-size") + 1] == "8"
        assert cmd[cmd.index("--all2all-backend") + 1] == spec["all2all_backend"]

        if spec["enable_eplb"]:
            assert "--enable-eplb" in cmd
            eplb_cfg = json.loads(cmd[cmd.index("--eplb-config") + 1])
            assert eplb_cfg["num_redundant_experts"] == 16  # 16/64 = 25% parity with Qwen3 32/128
            assert eplb_cfg["use_async"] is False
            assert eplb_cfg["log_balancedness"] is True
            if variant == "vllm_mccl_default_eplb":
                assert eplb_cfg["policy"] == "default"
            else:
                assert eplb_cfg["policy"] == "topology_aware"
                assert eplb_cfg["use_source_aware_lut"] is True
                assert eplb_cfg["num_domains"] == 2
        else:
            assert "--enable-eplb" not in cmd

    # Case 2: Partial ERNIE tuned dir (only E=8 without E=10) -> must NOT create asymmetric parity!
    partial_dir = tmp_path / "ernie_partial"
    partial_dir.mkdir()
    (partial_dir / "E=8,N=1536,device_name=MTT_S4000.json").write_text("{}", encoding="utf-8")
    _, env_part, k_part = b09.build_vllm_serve_command(
        variant="vllm_mccl_topo_eplb",
        spec=specs["vllm_mccl_topo_eplb"],
        model_path="/nonexistent",
        served_model="ERNIE-4.5-21B-A3B-PT",
        port=8000,
        tuned_dir=str(partial_dir),
        base_env={},
    )
    assert k_part["use_tuned_folder"] is False
    assert k_part["untuned_kernel_warning"] is True
    assert k_part["moe_kernel_config_mode"] == "default_triton_heuristic_enforced_for_parity"
    assert "VLLM_TUNED_CONFIG_FOLDER" not in env_part

    # Case 3: Complete ERNIE tuned dir (both E=8 and E=10 MTT_S4000.json) -> activated uniformly!
    full_dir = tmp_path / "ernie_full"
    full_dir.mkdir()
    (full_dir / "E=8,N=1536,device_name=MTT_S4000.json").write_text("{}", encoding="utf-8")
    (full_dir / "E=10,N=1536,device_name=MTT_S4000.json").write_text("{}", encoding="utf-8")
    for variant, spec in specs.items():
        _, env_full, k_full = b09.build_vllm_serve_command(
            variant=variant,
            spec=spec,
            model_path="/nonexistent",
            served_model="ERNIE-4.5-21B-A3B-PT",
            port=8000,
            tuned_dir=str(full_dir),
            base_env={},
        )
        assert k_full["use_tuned_folder"] is True
        assert k_full["untuned_kernel_warning"] is False
        assert k_full["moe_kernel_config_mode"] == "matched_tuned_triton_configs"
        assert env_full["VLLM_TUNED_CONFIG_FOLDER"] == str(full_dir)

    # Case 4: Dynamic config.json resolution + --require-tuned-moe fail-fast guard
    fake_model_dir = tmp_path / "fake_ernie"
    fake_model_dir.mkdir()
    (fake_model_dir / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": 28,
                "hidden_size": 2560,
                "moe_intermediate_size": 1408,
                "moe_num_experts": 64,
                "moe_num_shared_experts": 2,
                "moe_k": 6,
                "moe_layer_start_index": 1,
            }
        ),
        encoding="utf-8",
    )
    resolved = b09.resolve_ernie45_arch_from_model_dir(str(fake_model_dir))
    assert resolved["moe_intermediate_size"] == 1408
    assert resolved["moe_layers"] == 27
    assert resolved["hidden_size"] == 2560

    args = b09.parse_args(
        [
            "--model-path",
            str(fake_model_dir),
            "--tuned-dir",
            str(qwen_only_dir),
            "--require-tuned-moe",
            "--output-dir",
            str(tmp_path / "out_fail"),
        ]
    )
    with pytest.raises(RuntimeError, match="UNTUNED MOE KERNEL"):
        asyncio.run(b09.async_main(args))


def test_09_cross_arch_ratios_and_rank0_log_parser() -> None:
    b09 = _load_module("bench_09_mod", BENCH_09_PATH)
    cmp = b09.build_cross_arch_comparison()
    ernie = cmp["ernie45_21b_a3b"]
    qwen = cmp["qwen3_30b_a3b_reference"]
    ratios = cmp["architectural_ratios"]

    assert ernie["total_active_experts_per_token"] == 8  # 6 routed + 2 shared
    assert ernie["routed_expert_compute_share"] == pytest.approx(0.75)
    assert ernie["shared_expert_compute_dilution_pct"] == pytest.approx(25.0)
    assert qwen["routed_expert_compute_share"] == pytest.approx(1.0)
    assert qwen["shared_expert_compute_dilution_pct"] == pytest.approx(0.0)
    assert ratios["redundancy_ratio_parity_exact"] is True
    assert ernie["physical_experts_per_gpu_with_eplb"] == pytest.approx(10.0)
    assert qwen["physical_experts_per_gpu_with_eplb"] == pytest.approx(20.0)
    assert ratios["routed_experts_ratio_ernie_over_qwen"] == pytest.approx(0.5)
    assert ratios["topk_routed_ratio_ernie_over_qwen"] == pytest.approx(0.75)

    sample_log = "\n".join(
        [
            "(Worker_DP0_EP0 pid=100) INFO 12-30 09:00:01 [fused_moe.py:412] Using configuration from /tmp/E=10,N=1536,device_name=MTT_S4000.json",
            "(Worker_DP0_EP0 pid=100) INFO 12-30 09:00:05 [eplb_state.py:964] Rearranged experts (profile) in 1.20 s.",
            "(Worker_DP0_EP0 pid=100) INFO 12-30 09:01:10 [mccl_all2all.py:209] [McclAll2All Telemetry calls=270 win_tok=4096] assign(self=20.00% same_sw=52.00% cross_sw=28.00%) wire_dedup(same_sw=4200 cross_sw=2800 cross_wire=40.00% avg_remote_ranks=3.40/7)",
            "(Worker_DP1_EP1 pid=101) INFO 12-30 09:01:10 [mccl_all2all.py:209] [McclAll2All Telemetry calls=270 win_tok=4096] assign(self=10.00% same_sw=30.00% cross_sw=60.00%) wire_dedup(same_sw=2000 cross_sw=5000 cross_wire=71.43% avg_remote_ranks=5.50/7)",
            "(Worker_DP0_EP0 pid=100) INFO 12-30 09:01:20 [eplb_state.py:964] Rearranged experts   in 0.45 s.",
            "(Worker_DP1_EP1 pid=101) INFO 12-30 09:01:20 [eplb_state.py:964] Rearranged experts   in 0.99 s.",
            "(Worker_DP0_EP0 pid=100) INFO 12-30 09:01:25 [eplb_state.py:650] EPLB step: 192 for model ernie: avg_tokens=2048.00, max_tokens=2600, balancedness=0.7877, steps until the next rearrangement: 0",
        ]
    )
    tel = b09.parse_vllm_serving_log(sample_log)
    assert tel["runtime_tuned_json_verified"] is True
    assert tel["rebalance_count"] == 1
    assert tel["rebalance_stall_mean_ms"] == pytest.approx(450.0)
    assert tel["mccl_cross_sw_pct"] == pytest.approx(28.0)
    assert tel["mccl_cross_wire_pct"] == pytest.approx(40.0)
    assert tel["eplb_balancedness"] == pytest.approx(0.7877)


def test_09_mock_smoke_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "out_09"
    cmd = [
        sys.executable,
        str(BENCH_09_PATH),
        "--mock-smoke",
        "--quick-tune-check",
        "--output-dir",
        str(out_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"09 mock-smoke failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    csv_path = out_dir / "09_ernie45_cross_arch.csv"
    json_path = out_dir / "09_ernie45_cross_arch_summary.json"
    assert csv_path.exists() and csv_path.stat().st_size > 0
    assert json_path.exists() and json_path.stat().st_size > 0

    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(json_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    assert len(rows) == 8  # 4 variants x 2 mock concurrencies
    assert summary["meta"]["kernel_config_parity_verified"] is True
    for v in (
        "vllm_stock_agrs",
        "vllm_mccl_no_eplb",
        "vllm_mccl_default_eplb",
        "vllm_mccl_topo_eplb",
    ):
        assert summary["variants"][v]["status"] == "ok"
        assert summary["variants"][v]["quality_all_pass"] is True

    # Stock AGRS has no MCCL telemetry; Topo EPLB beats Default EPLB on cross-switch %
    assert summary["variants"]["vllm_stock_agrs"]["telemetry"]["mccl_cross_sw_pct"] is None
    topo_cross = summary["variants"]["vllm_mccl_topo_eplb"]["telemetry"]["mccl_cross_sw_pct"]
    def_cross = summary["variants"]["vllm_mccl_default_eplb"]["telemetry"]["mccl_cross_sw_pct"]
    assert topo_cross < def_cross
    deltas = summary["cross_arch_comparison"]["empirical_ernie45_deltas"]
    assert deltas["topo_vs_vllm_mccl_default_eplb"]["mccl_cross_sw_delta_pp"] < 0


# ===========================================================================
# Deliverable 2B: TP vs EP Selection Boundary (10A) & V1 KV Offload (10B)
# ===========================================================================


def test_10a_tp_ep_command_builders_and_boundary_analyzer() -> None:
    b10 = _load_module("bench_10_mod", BENCH_10_PATH)
    specs = b10.build_tp_ep_variant_specs()
    assert list(specs.keys()) == [
        "tp8_dp1",
        "tp4_dp2_intra_switch",
        "dp8_ep8_default_eplb",
        "dp8_ep8_topo_eplb",
    ]

    # tp8_dp1
    cmd_tp8, env_tp8 = b10.build_tp_ep_serve_command(
        "tp8_dp1", specs["tp8_dp1"], "/dev/shm/models/Qwen3-30B-A3B", "Qwen3-30B-A3B", 8000, base_env={}
    )
    assert cmd_tp8[cmd_tp8.index("--tensor-parallel-size") + 1] == "8"
    assert cmd_tp8[cmd_tp8.index("--data-parallel-size") + 1] == "1"
    assert "--enable-expert-parallel" not in cmd_tp8
    assert "--enable-eplb" not in cmd_tp8
    assert env_tp8["MCCL_BUFFSIZE"] == "8388608"
    assert env_tp8["MUSA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"

    # tp4_dp2_intra_switch
    cmd_tp4, _ = b10.build_tp_ep_serve_command(
        "tp4_dp2_intra_switch",
        specs["tp4_dp2_intra_switch"],
        "/dev/shm/models/Qwen3-30B-A3B",
        "Qwen3-30B-A3B",
        8000,
        base_env={},
    )
    assert cmd_tp4[cmd_tp4.index("--tensor-parallel-size") + 1] == "4"
    assert cmd_tp4[cmd_tp4.index("--data-parallel-size") + 1] == "2"
    assert "--enable-expert-parallel" not in cmd_tp4

    # dp8_ep8_topo_eplb
    cmd_ep, _ = b10.build_tp_ep_serve_command(
        "dp8_ep8_topo_eplb",
        specs["dp8_ep8_topo_eplb"],
        "/dev/shm/models/Qwen3-30B-A3B",
        "Qwen3-30B-A3B",
        8000,
        base_env={},
    )
    assert cmd_ep[cmd_ep.index("--tensor-parallel-size") + 1] == "1"
    assert cmd_ep[cmd_ep.index("--data-parallel-size") + 1] == "8"
    assert "--enable-expert-parallel" in cmd_ep
    assert cmd_ep[cmd_ep.index("--all2all-backend") + 1] == "mccl_all2all"
    eplb_cfg = json.loads(cmd_ep[cmd_ep.index("--eplb-config") + 1])
    assert eplb_cfg["policy"] == "topology_aware"
    assert eplb_cfg["num_redundant_experts"] == 32
    assert eplb_cfg["use_async"] is False

    # Synthetic crossover test: TP4xDP2 wins at C=1,8; DP8+EP8 topo overtakes at C=32,128
    synth_rows = [
        {"variant": "tp8_dp1", "status": "ok", "concurrency": 1, "output_tok_s": 40.0, "ttft_p50_ms": 120.0, "itl_p50_ms": 25.0},
        {"variant": "tp4_dp2_intra_switch", "status": "ok", "concurrency": 1, "output_tok_s": 55.0, "ttft_p50_ms": 95.0, "itl_p50_ms": 18.0},
        {"variant": "dp8_ep8_default_eplb", "status": "ok", "concurrency": 1, "output_tok_s": 28.0, "ttft_p50_ms": 160.0, "itl_p50_ms": 35.0},
        {"variant": "dp8_ep8_topo_eplb", "status": "ok", "concurrency": 1, "output_tok_s": 30.0, "ttft_p50_ms": 150.0, "itl_p50_ms": 33.0},
        {"variant": "tp8_dp1", "status": "ok", "concurrency": 8, "output_tok_s": 220.0, "ttft_p50_ms": 260.0, "itl_p50_ms": 36.0},
        {"variant": "tp4_dp2_intra_switch", "status": "ok", "concurrency": 8, "output_tok_s": 340.0, "ttft_p50_ms": 190.0, "itl_p50_ms": 23.0},
        {"variant": "dp8_ep8_default_eplb", "status": "ok", "concurrency": 8, "output_tok_s": 240.0, "ttft_p50_ms": 230.0, "itl_p50_ms": 33.0},
        {"variant": "dp8_ep8_topo_eplb", "status": "ok", "concurrency": 8, "output_tok_s": 260.0, "ttft_p50_ms": 210.0, "itl_p50_ms": 30.0},
        {"variant": "tp8_dp1", "status": "ok", "concurrency": 32, "output_tok_s": 520.0, "ttft_p50_ms": 620.0, "itl_p50_ms": 58.0},
        {"variant": "tp4_dp2_intra_switch", "status": "ok", "concurrency": 32, "output_tok_s": 760.0, "ttft_p50_ms": 480.0, "itl_p50_ms": 41.0},
        {"variant": "dp8_ep8_default_eplb", "status": "ok", "concurrency": 32, "output_tok_s": 850.0, "ttft_p50_ms": 420.0, "itl_p50_ms": 37.0},
        {"variant": "dp8_ep8_topo_eplb", "status": "ok", "concurrency": 32, "output_tok_s": 960.0, "ttft_p50_ms": 390.0, "itl_p50_ms": 33.0},
        {"variant": "tp8_dp1", "status": "ok", "concurrency": 128, "output_tok_s": 850.0, "ttft_p50_ms": 1900.0, "itl_p50_ms": 130.0},
        {"variant": "tp4_dp2_intra_switch", "status": "ok", "concurrency": 128, "output_tok_s": 1250.0, "ttft_p50_ms": 1350.0, "itl_p50_ms": 95.0},
        {"variant": "dp8_ep8_default_eplb", "status": "ok", "concurrency": 128, "output_tok_s": 1820.0, "ttft_p50_ms": 1150.0, "itl_p50_ms": 66.0},
        {"variant": "dp8_ep8_topo_eplb", "status": "ok", "concurrency": 128, "output_tok_s": 2150.0, "ttft_p50_ms": 980.0, "itl_p50_ms": 54.0},
    ]
    bnd = b10.analyze_parallelism_boundary(synth_rows)
    assert bnd["tp4_dp2_beats_tp8_at_all_common_concs"] is True
    assert bnd["first_concurrency_ep_topo_beats_tp4_dp2"] == 32
    assert 8.0 < bnd["interpolated_crossover_c_star"] < 32.0
    assert bnd["per_concurrency"]["C=1"]["best_throughput_variant"] == "tp4_dp2_intra_switch"
    assert bnd["per_concurrency"]["C=128"]["best_throughput_variant"] == "dp8_ep8_topo_eplb"


def test_10b_kv_offload_command_builder_and_controlled_budget() -> None:
    b10 = _load_module("bench_10_mod", BENCH_10_PATH)

    budget_6k = b10.compute_controlled_kv_cache_bytes(
        prefix_tokens=6144, turn_tokens=256, out_tokens=32, l1_target_sessions=6
    )
    assert budget_6k["kv_bytes_per_token"] == 147456  # Qwen3-8B BF16 exact
    assert 5.0 <= budget_6k["kv_cache_memory_gib"] <= 6.5
    assert 5.5 <= budget_6k["est_l1_prefix_capacity"] <= 7.0

    budget_8k = b10.compute_controlled_kv_cache_bytes(
        prefix_tokens=8192, turn_tokens=256, out_tokens=32, l1_target_sessions=6
    )
    assert budget_8k["kv_cache_memory_bytes"] > budget_6k["kv_cache_memory_bytes"]

    specs = b10.build_kv_offload_variant_specs(kv_offloading_size_gb=48)
    assert specs["vllm_gpu_prefix_only"]["role"] == "primary_strong_baseline"
    assert specs["vllm_no_prefix_cache"]["role"] == "reference_lower_bound"

    # Primary strong baseline: GPU prefix caching only
    cmd_gpu, env_gpu = b10.build_kv_offload_serve_command(
        "vllm_gpu_prefix_only",
        specs["vllm_gpu_prefix_only"],
        "/dev/shm/models/Qwen3-8B",
        "Qwen3-8B",
        8000,
        kv_cache_memory_bytes=budget_6k["kv_cache_memory_bytes"],
        dp_size=1,
        base_env={},
    )
    assert "--enable-prefix-caching" in cmd_gpu
    assert "--kv-cache-memory-bytes" in cmd_gpu
    assert "--kv-cache-metrics" in cmd_gpu
    assert "--kv-offloading-size" not in cmd_gpu
    assert "--swap-space" not in cmd_gpu
    assert env_gpu["MUSA_VISIBLE_DEVICES"] == "0"

    # Upstream V1 native CPU KV offload + Switch-0 DP=4 check
    cmd_off, env_off = b10.build_kv_offload_serve_command(
        "vllm_native_cpu_kv_offload",
        specs["vllm_native_cpu_kv_offload"],
        "/dev/shm/models/Qwen3-8B",
        "Qwen3-8B",
        8000,
        kv_cache_memory_bytes=budget_6k["kv_cache_memory_bytes"],
        dp_size=4,
        base_env={},
    )
    assert "--enable-prefix-caching" in cmd_off
    assert cmd_off[cmd_off.index("--kv-offloading-size") + 1] == "48"
    assert cmd_off[cmd_off.index("--kv-offloading-backend") + 1] == "native"
    assert cmd_off[cmd_off.index("--data-parallel-size") + 1] == "4"
    assert env_off["MUSA_VISIBLE_DEVICES"] == "0,1,2,3"

    # Reference lower bound: prefix caching disabled
    cmd_no, _ = b10.build_kv_offload_serve_command(
        "vllm_no_prefix_cache",
        specs["vllm_no_prefix_cache"],
        "/dev/shm/models/Qwen3-8B",
        "Qwen3-8B",
        8000,
        kv_cache_memory_bytes=budget_6k["kv_cache_memory_bytes"],
        base_env={},
    )
    assert "--no-enable-prefix-caching" in cmd_no
    assert "--enable-prefix-caching" not in cmd_no


def test_10b_prometheus_metrics_parser_and_multiturn_prefix_invariants() -> None:
    b10 = _load_module("bench_10_mod", BENCH_10_PATH)

    before_txt = "\n".join(
        [
            "# HELP vllm:prefix_cache_hits_total Hits",
            'vllm:prefix_cache_hits_total{engine="0",model_name="Qwen3-8B"} 100.0',
            'vllm:prefix_cache_queries_total{engine="0",model_name="Qwen3-8B"} 1000.0',
            'vllm:external_prefix_cache_hits_total{engine="0",model_name="Qwen3-8B"} 0.0',
            'vllm:external_prefix_cache_queries_total{engine="0",model_name="Qwen3-8B"} 0.0',
            'vllm:kv_cache_usage_perc{engine="0",model_name="Qwen3-8B"} 0.10',
        ]
    )
    after_txt = "\n".join(
        [
            "# TYPE vllm:prefix_cache_hits_total counter",
            'vllm:prefix_cache_hits_total{engine="0",model_name="Qwen3-8B"} 1.1e+03',
            'vllm:prefix_cache_queries_total{engine="0",model_name="Qwen3-8B"} 1.1e+04',
            'vllm:external_prefix_cache_hits_total{engine="0",model_name="Qwen3-8B"} 6000.0',
            'vllm:external_prefix_cache_queries_total{engine="0",model_name="Qwen3-8B"} 9000.0',
            'vllm:kv_cache_usage_perc{engine="0",model_name="Qwen3-8B"} 0.94',
            'vllm:nan_metric{engine="0"} NaN',
        ]
    )
    before = b10.parse_prometheus_metrics(before_txt)
    after = b10.parse_prometheus_metrics(after_txt)
    assert "vllm:nan_metric" not in after
    delta = b10.compute_prometheus_metric_delta(before, after)
    assert delta["prefix_cache_hits_delta"] == pytest.approx(1000.0)
    assert delta["prefix_cache_queries_delta"] == pytest.approx(10000.0)
    assert delta["gpu_prefix_cache_hit_rate"] == pytest.approx(0.10)
    assert delta["external_prefix_cache_hit_rate"] == pytest.approx(6000.0 / 9000.0, abs=1e-4)
    assert delta["effective_prefix_cache_hit_rate"] == pytest.approx(0.70)
    assert delta["kv_cache_usage_perc_after"] == pytest.approx(0.94)

    # Deterministic 8192-token multi-turn shared-prefix generator invariants
    gen1 = b10.MultiTurnPrefixWorkloadGenerator(
        num_sessions=8, num_turns=3, prefix_tokens=8192, turn_tokens=256, seed=2026
    )
    gen2 = b10.MultiTurnPrefixWorkloadGenerator(
        num_sessions=8, num_turns=3, prefix_tokens=8192, turn_tokens=256, seed=2026
    )
    sched1 = gen1.build_schedule()
    sched2 = gen2.build_schedule()
    assert len(sched1) == 24
    assert [r["prompt"] for r in sched1] == [r["prompt"] for r in sched2]

    # Turn-major round-robin arrival order (maximizes reuse distance -> deterministic eviction)
    assert [r["turn_idx"] for r in sched1[:8]] == [0] * 8
    assert [r["turn_idx"] for r in sched1[8:16]] == [1] * 8
    assert [r["turn_idx"] for r in sched1[16:24]] == [2] * 8
    assert [r["session_idx"] for r in sched1[:8]] == list(range(8))

    # Exact byte-identical shared prefix across turns of same session, disjoint across sessions
    seen_prefixes: set[str] = set()
    for s_idx in range(8):
        s_reqs = [r for r in sched1 if r["session_idx"] == s_idx]
        p0 = s_reqs[0]["prefix_text"]
        assert p0.endswith(b10.MultiTurnPrefixWorkloadGenerator.PREFIX_DELIMITER)
        assert p0 not in seen_prefixes
        seen_prefixes.add(p0)
        for req in s_reqs:
            assert req["prompt"].startswith(p0)
        # Different turns must have distinct follow-up questions
        assert len({r["prompt"] for r in s_reqs}) == 3

    # Distinct sessions diverge immediately from byte 0
    assert len({p[:48] for p in seen_prefixes}) == 8

    # Honest error / degradation reporting against primary strong baseline
    err_cmp = b10._summarize_kv_variant_comparison(
        {
            "vllm_gpu_prefix_only": {"status": "ok", "revisit_ttft_p50_ms": 800.0},
            "vllm_native_cpu_kv_offload": {
                "status": "error",
                "failure_stage": "server_startup",
                "error": "RuntimeError: musaHostRegister unsupported",
                "log_error_excerpt": "Traceback ...",
            },
        }
    )
    assert err_cmp["verdict"] == "musa_unsupported_or_runtime_error"
    assert err_cmp["failure_stage"] == "server_startup"

    deg_cmp = b10._summarize_kv_variant_comparison(
        {
            "vllm_gpu_prefix_only": {"status": "ok", "revisit_ttft_p50_ms": 800.0, "e2el_p50_ms": 1200.0},
            "vllm_native_cpu_kv_offload": {"status": "ok", "revisit_ttft_p50_ms": 950.0, "e2el_p50_ms": 1400.0},
        }
    )
    assert deg_cmp["verdict"] == "degraded"
    assert deg_cmp["revisit_ttft_p50_pct_change_vs_gpu_prefix_only"] > 0


def test_10_mock_smoke_both_modes_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "out_10"
    cmd = [
        sys.executable,
        str(BENCH_10_PATH),
        "--mode",
        "all",
        "--mock-smoke",
        "--output-dir",
        str(out_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"10 mock-smoke failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    f10a_csv = out_dir / "10a_vllm_tp_vs_ep.csv"
    f10a_json = out_dir / "10a_vllm_tp_vs_ep_summary.json"
    f10b_csv = out_dir / "10b_vllm_kv_offload.csv"
    f10b_json = out_dir / "10b_vllm_kv_offload_summary.json"
    for p in (f10a_csv, f10a_json, f10b_csv, f10b_json):
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty output: {p}"

    # Verify 10A TP vs EP boundary results
    with open(f10a_csv, "r", encoding="utf-8") as f:
        rows_10a = list(csv.DictReader(f))
    with open(f10a_json, "r", encoding="utf-8") as f:
        sum_10a = json.load(f)
    assert len(rows_10a) == 12  # 4 variants x 3 mock concurrencies
    bnd = sum_10a["boundary_analysis"]
    assert bnd["tp4_dp2_beats_tp8_at_all_common_concs"] is True
    assert bnd["first_concurrency_ep_topo_beats_tp4_dp2"] is not None

    # Verify 10B strong-baseline KV offload results + live Prometheus /metrics scraping
    with open(f10b_csv, "r", encoding="utf-8") as f:
        rows_10b = list(csv.DictReader(f))
    with open(f10b_json, "r", encoding="utf-8") as f:
        sum_10b = json.load(f)
    assert len(rows_10b) == 3
    assert sum_10b["meta"]["primary_strong_baseline"] == "vllm_gpu_prefix_only"
    gpu_only = sum_10b["variants"]["vllm_gpu_prefix_only"]
    native_off = sum_10b["variants"]["vllm_native_cpu_kv_offload"]
    assert gpu_only["status"] == "ok" and native_off["status"] == "ok"
    # L1 evicted all 6 sessions (capacity=2) -> gpu_only hit rate == 0.0, native offload external hit > 0!
    assert gpu_only["gpu_prefix_cache_hit_rate"] == pytest.approx(0.0)
    assert native_off["external_prefix_cache_hit_rate"] > 0.5
    cmp_10b = sum_10b["comparison_native_offload_vs_gpu_prefix_only"]
    assert cmp_10b["primary_baseline"] == "vllm_gpu_prefix_only"
    assert cmp_10b["verdict"] == "improved"
    assert cmp_10b["revisit_ttft_p50_speedup_vs_gpu_prefix_only"] > 1.2
