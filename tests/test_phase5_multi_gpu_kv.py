# SPDX-License-Identifier: Apache-2.0
"""Unit & end-to-end mock-smoke tests for Phase 5:
  - Hard container IOMMU pinned memory safety cap (MAX_TOTAL_HOST_PINNED_GB = 160.0)
  - Deterministic session-sticky routing & balanced 4-domain per-rank coverage
  - 11A (multi_dp_kv) & 11B (moe_eplb_kv) CLI builders (external_lb + internal_lb)
  - End-to-end mock-smoke execution for both 11A and 11B producing valid CSV/JSON
"""

from __future__ import annotations

import asyncio
import csv
import importlib.util
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_11_PATH = REPO_ROOT / "benchmarks" / "11_bench_vllm_multi_gpu_kv_offload.py"


def _load_bench11() -> Any:
    spec = importlib.util.spec_from_file_location("bench_11_mod", str(BENCH_11_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_11_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


# ===========================================================================
# 1. Hard Host Pinned Memory Safety Cap (183 GiB Container IOMMU Freeze Guard)
# ===========================================================================


def test_11_pinned_memory_hard_safety_cap_blocks_unsafe_and_permits_safe() -> None:
    b11 = _load_bench11()
    assert b11.MAX_TOTAL_HOST_PINNED_GB == 160.0
    assert b11.DEFAULT_KV_OFFLOADING_SIZE_GB == 16.0

    # Safe combinations: 1x16=16, 4x16=64, 8x16=128, 8x20=160 (boundary)
    for n_gpus, per_gpu_gb, expected_tot in [
        (1, 16.0, 16.0),
        (4, 16.0, 64.0),
        (8, 16.0, 128.0),
        (8, 20.0, 160.0),
        (8, 0.0, 0.0),
        (8, None, 0.0),
    ]:
        rep = b11.validate_total_host_pinned_budget(n_gpus, per_gpu_gb)
        assert rep["total_host_pinned_gb"] == expected_tot
        assert rep["within_safe_cap"] is True
        assert rep["unsafe_override_used"] is False

    # Unsafe combinations: 8x48=384 GiB, 8x24=192 GiB, 4x48=192 GiB -> MUST raise ValueError!
    for n_gpus, per_gpu_gb in [(8, 48.0), (8, 24.0), (4, 48.0), (8, 20.1)]:
        with pytest.raises(ValueError, match="MAX_TOTAL_HOST_PINNED_GB"):
            b11.validate_total_host_pinned_budget(n_gpus, per_gpu_gb)

    # Explicit unsafe override is allowed ONLY when opted in
    rep_ov = b11.validate_total_host_pinned_budget(8, 48.0, unsafe_override=True)
    assert rep_ov["total_host_pinned_gb"] == 384.0
    assert rep_ov["within_safe_cap"] is False
    assert rep_ov["unsafe_override_used"] is True

    # Command builders MUST also enforce the guard before returning any CLI command!
    specs_11a = b11.build_11a_variant_specs(kv_offloading_size_gb=48.0)
    with pytest.raises(ValueError, match="SAFETY GUARD BLOCKED"):
        b11.build_11a_worker_commands(
            variant="vllm_native_cpu_kv_offload",
            spec=specs_11a["vllm_native_cpu_kv_offload"],
            dp_size=8,
            model_path="/dev/shm/models/Qwen3-8B",
            served_model="Qwen3-8B",
            base_port=8100,
            kv_cache_memory_bytes=3_758_096_384,
            base_env={},
        )

    specs_11b = b11.build_11b_variant_specs(kv_offloading_size_gb=48.0)
    with pytest.raises(ValueError, match="SAFETY GUARD BLOCKED"):
        b11.build_11b_cluster_commands(
            variant="dp8_ep8_topo_eplb_cpu_kv_offload",
            spec=specs_11b["dp8_ep8_topo_eplb_cpu_kv_offload"],
            model_path="/dev/shm/models/Qwen3-30B-A3B",
            served_model="Qwen3-30B-A3B",
            base_port=8100,
            kv_cache_memory_bytes=1_879_048_192,
            base_env={},
        )


# ===========================================================================
# 2. Session-Sticky Router & Balanced 4-Domain Coverage
# ===========================================================================


@pytest.mark.parametrize("dp_size", [1, 4, 8])
def test_11_session_sticky_routing_invariants(dp_size: int) -> None:
    b11 = _load_bench11()
    endpoints = [f"http://127.0.0.1:{8100 + i}" for i in range(dp_size)]
    router = b11.SessionStickyRouter(endpoints)

    sessions_per_gpu = 16
    total_sessions = sessions_per_gpu * dp_size
    wl = b11.MultiTurnPrefixWorkloadGenerator(
        num_sessions=total_sessions,
        num_turns=3,
        prefix_tokens=128,
        turn_tokens=24,
        seed=2026,
        domain_stride=dp_size,
    )
    schedule = wl.build_schedule()
    assert len(schedule) == total_sessions * 3

    partitioned = router.partition_schedule_by_worker(schedule)
    assert set(partitioned.keys()) == set(range(dp_size))

    # Every worker receives exact balanced share of sessions and requests
    seen_session_worker: dict[int, int] = {}
    for w, items in partitioned.items():
        assert len(items) == sessions_per_gpu * 3
        # Turn order preserved monotonically per worker
        turns = [int(it["turn_idx"]) for it in items]
        assert turns == sorted(turns)
        # All 4 domains represented evenly on EVERY worker!
        dom_counts = Counter(it["domain"] for it in items if it["turn_idx"] == 0)
        assert set(dom_counts.keys()) == set(b11.DOMAINS)
        assert len(set(dom_counts.values())) == 1  # Exact 4/4/4/4 balance per GPU

        for it in items:
            s_idx = int(it["session_idx"])
            assert it["worker_idx"] == s_idx % dp_size
            assert it["endpoint"] == endpoints[s_idx % dp_size]
            if s_idx in seen_session_worker:
                assert seen_session_worker[s_idx] == w
            else:
                seen_session_worker[s_idx] = w

    assert len(seen_session_worker) == total_sessions


# ===========================================================================
# 3. CLI Builders (11A Isolated Workers + 11B Unified DP=8 EP=8 Cluster)
# ===========================================================================


def test_11_command_builders_11a_and_11b() -> None:
    b11 = _load_bench11()

    # 11A: DP=4 isolated workers with MUSA_VISIBLE_DEVICES=0..3, block_size=32, 16 GiB offload
    specs_11a = b11.build_11a_variant_specs(kv_offloading_size_gb=16.0)
    workers, safety_11a = b11.build_11a_worker_commands(
        variant="vllm_native_cpu_kv_offload",
        spec=specs_11a["vllm_native_cpu_kv_offload"],
        dp_size=4,
        model_path="/dev/shm/models/Qwen3-8B",
        served_model="Qwen3-8B",
        base_port=8100,
        kv_cache_memory_bytes=3_758_096_384,
        block_size=32,
        base_env={},
    )
    assert safety_11a["total_host_pinned_gb"] == 64.0
    assert len(workers) == 4
    for idx, (gpu_id, port, cmd, env) in enumerate(workers):
        assert gpu_id == idx
        assert port == 8100 + idx
        assert env["MUSA_VISIBLE_DEVICES"] == str(idx)
        assert cmd[cmd.index("--block-size") + 1] == "32"
        assert cmd[cmd.index("--kv-offloading-size") + 1] == "16.0"
        assert cmd[cmd.index("--kv-offloading-backend") + 1] == "native"
        assert "--enable-prefix-caching" in cmd
        assert "--kv-cache-metrics" in cmd

    # 11B: external_lb spawns 8 rank-bound processes forming ONE unified DP=8 EP=8 cluster
    specs_11b = b11.build_11b_variant_specs(kv_offloading_size_gb=16.0)
    assert list(specs_11b.keys()) == [
        "dp8_ep8_default_eplb_gpu_only",
        "dp8_ep8_topo_eplb_gpu_only",
        "dp8_ep8_topo_eplb_cpu_kv_offload",
    ]
    procs_ext, safety_ext = b11.build_11b_cluster_commands(
        variant="dp8_ep8_topo_eplb_cpu_kv_offload",
        spec=specs_11b["dp8_ep8_topo_eplb_cpu_kv_offload"],
        model_path="/dev/shm/models/Qwen3-30B-A3B",
        served_model="Qwen3-30B-A3B",
        base_port=8200,
        kv_cache_memory_bytes=1_879_048_192,
        dp_lb_mode="external_lb",
        dp_rpc_port=13345,
        base_env={},
    )
    assert safety_ext["total_host_pinned_gb"] == 128.0
    assert len(procs_ext) == 8
    for r, (rank, port, cmd, env) in enumerate(procs_ext):
        assert rank == r
        assert port == 8200 + r
        assert env["MUSA_VISIBLE_DEVICES"] == str(r)
        assert env["MCCL_BUFFSIZE"] == "8388608"
        assert env["MCCL_MIN_NCHANNELS"] == "28"
        assert env["MCCL_MAX_NCHANNELS"] == "28"
        assert "--enforce-eager" in cmd
        assert "--enable-expert-parallel" in cmd
        assert cmd[cmd.index("--all2all-backend") + 1] == "mccl_all2all"
        assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.72"
        assert cmd[cmd.index("--block-size") + 1] == "32"
        assert "--data-parallel-external-lb" in cmd
        assert cmd[cmd.index("--data-parallel-rank") + 1] == str(r)
        assert cmd[cmd.index("--data-parallel-rpc-port") + 1] == "13345"
        eplb = json.loads(cmd[cmd.index("--eplb-config") + 1])
        assert eplb["policy"] == "topology_aware"
        assert eplb["use_async"] is False
        assert eplb["use_source_aware_lut"] is True
        assert cmd[cmd.index("--kv-offloading-size") + 1] == "16.0"

    # 11B: internal_lb fallback spawns 1 unified process seeing all 8 GPUs
    procs_int, _ = b11.build_11b_cluster_commands(
        variant="dp8_ep8_default_eplb_gpu_only",
        spec=specs_11b["dp8_ep8_default_eplb_gpu_only"],
        model_path="/dev/shm/models/Qwen3-30B-A3B",
        served_model="Qwen3-30B-A3B",
        base_port=8200,
        kv_cache_memory_bytes=1_879_048_192,
        dp_lb_mode="internal_lb",
        base_env={},
    )
    assert len(procs_int) == 1
    assert procs_int[0][3]["MUSA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
    assert "--data-parallel-external-lb" not in procs_int[0][2]
    assert "--kv-offloading-size" not in procs_int[0][2]


# ===========================================================================
# 4. End-to-End Mock-Smoke Tests (11A + 11B via async_main & CLI subprocess)
# ===========================================================================


def test_11_end_to_end_mock_smoke_all(tmp_path: Path) -> None:
    b11 = _load_bench11()
    out_dir = tmp_path / "phase5_smoke"
    args = b11.parse_args(
        [
            "--mode",
            "all",
            "--mock-smoke",
            "--http-backend",
            "stdlib",
            "--dp-sizes",
            "1",
            "4",
            "8",
            "--sessions-per-gpu",
            "6",
            "--moe-sessions-per-rank",
            "6",
            "--output-dir",
            str(out_dir),
        ]
    )
    res = asyncio.run(b11.async_main(args))
    assert "11a_multi_dp_kv" in res
    assert "11b_moe_eplb_kv" in res

    # Verify 11A CSV & JSON outputs
    csv_11a = out_dir / "11a_vllm_multi_gpu_kv_scaling.csv"
    json_11a = out_dir / "11a_vllm_multi_gpu_kv_scaling.json"
    assert csv_11a.exists() and json_11a.exists()
    with open(csv_11a, "r", encoding="utf-8") as f:
        rows_11a = list(csv.DictReader(f))
    assert len(rows_11a) == 6  # 3 dp_sizes x 2 variants
    for row in rows_11a:
        assert row["status"] == "ok"
        assert int(row["failed_requests"]) == 0
        assert float(row["total_host_pinned_gb"]) <= 160.0

    doc_11a = json.loads(json_11a.read_text(encoding="utf-8"))
    for dp_key in ("dp1", "dp4", "dp8"):
        comp = doc_11a["scaling_analysis"][dp_key]
        assert comp["revisit_ttft_p50_speedup_x"] > 1.5
        assert comp["external_prefix_cache_hit_rate"] > 0.5
    # Verify contention decay modeled smoothly from DP=1 -> DP=8
    assert (
        doc_11a["scaling_analysis"]["dp1"]["revisit_ttft_p50_speedup_x"]
        > doc_11a["scaling_analysis"]["dp8"]["revisit_ttft_p50_speedup_x"]
    )
    # Aggregate prefill throughput scales substantially from DP=1 -> DP=8
    assert doc_11a["scaling_analysis"]["dp8"]["aggregate_prefill_scaling_vs_dp1_x"] > 4.0

    # Verify 11B CSV & JSON outputs
    csv_11b = out_dir / "11b_vllm_moe_eplb_kv_unified.csv"
    json_11b = out_dir / "11b_vllm_moe_eplb_kv_unified.json"
    assert csv_11b.exists() and json_11b.exists()
    with open(csv_11b, "r", encoding="utf-8") as f:
        rows_11b = list(csv.DictReader(f))
    assert len(rows_11b) == 3
    for row in rows_11b:
        assert row["status"] == "ok"
        assert int(row["failed_requests"]) == 0
        assert float(row["total_host_pinned_gb"]) <= 128.0

    doc_11b = json.loads(json_11b.read_text(encoding="utf-8"))
    unified_cmp = doc_11b["comparison"]["unified_stack_vs_default_gpu_only"]
    assert unified_cmp["comparable"] is True
    assert unified_cmp["revisit_ttft_p50_speedup_x"] > 1.5
    assert unified_cmp["cross_sw_delta_pp"] < 0.0
    assert (
        doc_11b["variants"]["dp8_ep8_topo_eplb_cpu_kv_offload"]["external_prefix_cache_hit_rate"]
        > 0.5
    )


def test_11_cli_subprocess_blocks_unsafe_pinned_cap(tmp_path: Path) -> None:
    """Running CLI with dp=8 and --kv-offloading-size-gb 48 must fail fast before launch."""
    proc = subprocess.run(
        [
            sys.executable,
            str(BENCH_11_PATH),
            "--mode",
            "multi_dp_kv",
            "--mock-smoke",
            "--dp-sizes",
            "8",
            "--kv-offloading-size-gb",
            "48",
            "--output-dir",
            str(tmp_path / "blocked"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0
    assert "SAFETY GUARD BLOCKED" in (proc.stderr + proc.stdout)


def test_11_rank0_telemetry_parser() -> None:
    b11 = _load_bench11()
    sample_log = "\n".join(
        [
            "(Worker_DP0_EP0 pid=101) Using configuration from /configs/E=20,N=768,device_name=MTT_S4000.json",
            "(Worker_DP0_EP0 pid=101) [McclAll2All Telemetry calls=240 win_tok=16384] assign(self=24.5% same_sw=46.7% cross_sw=28.8%) wire_dedup(same_sw=4200 cross_sw=2100 cross_wire=33.3% avg_remote_ranks=2.45/7)",
            "(Worker_DP1_EP1 pid=102) [McclAll2All Telemetry calls=240 win_tok=16384] assign(self=10.0% same_sw=10.0% cross_sw=80.0%) wire_dedup(same_sw=100 cross_sw=900 cross_wire=90.0% avg_remote_ranks=6.00/7)",
            "(Worker_DP0_EP0 pid=101) EPLB step: 192, avg_tokens=512.0, max_tokens=600, balancedness=0.8533",
            "(Worker_DP0_EP0 pid=101) Rearranged experts in 5.57 s",
        ]
    )
    tel = b11.parse_server_log_telemetry(sample_log)
    assert tel["mccl_cross_sw_pct"] == 28.8
    assert tel["mccl_self_gpu_pct"] == 24.5
    assert tel["mccl_cross_wire_pct"] == 33.3
    assert tel["mccl_avg_remote_ranks"] == 2.45
    assert tel["eplb_balancedness"] == 0.8533
    assert tel["rebalance_count"] == 1
    assert tel["rebalance_stall_mean_ms"] == 5570.0
    assert "MTT_S4000.json" in tel["moe_config_line"]

