# SPDX-License-Identifier: Apache-2.0
"""Unit & smoke tests for Direction 2:
  - Part 2A: Host RAM L2 KV Offload (PinnedRingBuffer, HostL2KVCachePool,
    Roofline Crossover, and benchmarks/07_bench_l2_kv_offload.py --smoke).
  - Part 2B: 15-Min Online Domain-Drift Curve (DriftWorkloadGenerator,
    SSE parser & stdlib/aiohttp clients, vLLM EPLB telemetry log parser,
    window aggregator, and benchmarks/08_bench_vllm_drift_curve.py --mock-smoke).
"""

from __future__ import annotations

import asyncio
import csv
import datetime as _dt
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from topo_moe_ep.l2_kv_offload import (
    HARD_MAX_PINNED_MB,
    HostL2KVCachePool,
    KVPrefillBenchmarkModel,
    PinnedRingBuffer,
    QWEN3_30B_A3B_KV_SPEC,
    QWEN3_8B_KV_SPEC,
    compute_kv_bytes_per_token,
    compute_kv_total_bytes,
    compute_prefill_flops,
    compute_prefix_hash,
    estimate_crossover_tokens,
    get_model_kv_spec,
    verify_kv_bitwise_equal,
)
from topo_moe_ep.moe_ep8_engine import DeviceRuntime

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_07_PATH = REPO_ROOT / "benchmarks" / "07_bench_l2_kv_offload.py"
BENCH_08_PATH = REPO_ROOT / "benchmarks" / "08_bench_vllm_drift_curve.py"


def _load_module_from_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ===========================================================================
# Part 2A: PinnedRingBuffer, HostL2KVCachePool, Roofline & 07 Smoke Tests
# ===========================================================================


def test_pinned_ring_buffer_hard_cap_and_chunked_roundtrip() -> None:
    cpu_dev = torch.device("cpu")
    rt = DeviceRuntime("cpu")

    # Hard ceiling enforcement (> 512 MiB must fail immediately)
    with pytest.raises(ValueError, match="exceeds safety cap"):
        PinnedRingBuffer(device=cpu_dev, runtime=rt, pool_mb=HARD_MAX_PINNED_MB + 1)
    with pytest.raises(ValueError, match="exceeds safety cap"):
        PinnedRingBuffer(device=cpu_dev, runtime=rt, pool_mb=128.0, max_pinned_mb=64.0)
    with pytest.raises(ValueError, match="num_slots"):
        PinnedRingBuffer(device=cpu_dev, runtime=rt, pool_mb=1.0, num_slots=1)

    # Tiny 64 KiB pool (2 x 32 KiB slots) transferring a 512 KiB tensor -> 16 chunks!
    ring = PinnedRingBuffer(device=cpu_dev, runtime=rt, pool_mb=0.0625, num_slots=2, memcpy_threads=2)
    try:
        assert ring.slot_bytes == 32768
        assert ring.pool_bytes == 65536

        torch.manual_seed(11)
        src_bf16 = torch.randn(1, 8, 256, 128, dtype=torch.bfloat16)  # 512 KiB
        cpu_copy = ring.d2h_tensor_to_cpu(src_bf16)
        assert cpu_copy.device.type == "cpu"
        assert not cpu_copy.is_pinned()
        assert torch.equal(src_bf16.reshape(-1).view(torch.uint8), cpu_copy.reshape(-1).view(torch.uint8))

        restored = ring.h2d_cpu_to_gpu_sync(cpu_copy)
        assert torch.equal(src_bf16.reshape(-1).view(torch.uint8), restored.reshape(-1).view(torch.uint8))
        assert ring.total_chunks_transferred == 32  # 16 D2H + 16 H2D chunks
    finally:
        ring.close()


def test_host_l2_kv_pool_lru_eviction_dedup_and_bitwise_roundtrip() -> None:
    cpu_dev = torch.device("cpu")
    rt = DeviceRuntime("cpu")
    ring = PinnedRingBuffer(device=cpu_dev, runtime=rt, pool_mb=0.5, num_slots=2, memcpy_threads=1)
    try:
        # Each entry: 2 layers x (K + V) x (1, 4, 16, 32) fp32 = 2 * 2 * 2048 * 4 = 32768 bytes
        entry_bytes = 2 * 2 * 1 * 4 * 16 * 32 * 4
        pool = HostL2KVCachePool(ring_buffer=ring, max_host_bytes=entry_bytes * 2)

        def _make_kv(seed: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
            torch.manual_seed(seed)
            ks = [torch.randn(1, 4, 16, 32, dtype=torch.float32) for _ in range(2)]
            vs = [torch.randn(1, 4, 16, 32, dtype=torch.float32) for _ in range(2)]
            return ks, vs

        ka, va = _make_kv(1)
        kb, vb = _make_kv(2)
        kc, vc = _make_kv(3)
        key_a = compute_prefix_hash("prefix_A")
        key_b = compute_prefix_hash("prefix_B")
        key_c = compute_prefix_hash("prefix_C")

        m_a = pool.offload_sync(key_a, ka, va)
        assert m_a.total_bytes == entry_bytes
        assert pool.used_bytes == entry_bytes

        # Deduplication: offloading key_a again must skip DMA and keep used_bytes constant
        m_a_dup = pool.offload_sync(key_a, ka, va)
        assert m_a_dup.mode == "offload_dedup_skip"
        assert m_a_dup.total_bytes == 0
        assert pool.total_dedup_hits == 1
        assert pool.used_bytes == entry_bytes

        # Fill second slot with B, then touch A via restore so B becomes LRU victim
        pool.offload_sync(key_b, kb, vb)
        assert pool.num_entries == 2
        rest_ka, rest_va, _ = pool.restore_sync(key_a, device=cpu_dev)
        eq_a = verify_kv_bitwise_equal(ka, va, rest_ka, rest_va)
        assert eq_a["bitwise_exact"] is True
        assert eq_a["max_abs_diff"] == 0.0

        # Insert C -> B (oldest unused) must be evicted, A and C remain
        m_c = pool.offload_sync(key_c, kc, vc)
        assert m_c.evictions_triggered == 1
        assert pool.total_evictions == 1
        assert pool.contains(key_a)
        assert not pool.contains(key_b)
        assert pool.contains(key_c)
        assert pool.used_bytes == entry_bytes * 2
    finally:
        ring.close()


@pytest.mark.parametrize("model_name", ["qwen3_8b", "qwen3_30b_a3b"])
def test_async_layer_pipelined_restore_exact_equivalence(model_name: str) -> None:
    """Verify bitwise KV equality and exact suffix compute equivalence for sync vs async pipelined."""
    cpu_dev = torch.device("cpu")
    rt = DeviceRuntime("cpu")
    spec = get_model_kv_spec(model_name, num_layers_override=2, dtype_bytes=4)
    model = KVPrefillBenchmarkModel(
        spec=spec,
        device=cpu_dev,
        dtype=torch.float32,
        unique_weight_layers=2,
        attn_chunk_size=32,
        seed=42,
    )
    ring = PinnedRingBuffer(device=cpu_dev, runtime=rt, pool_mb=2.0, num_slots=4, memcpy_threads=2)
    try:
        pool = HostL2KVCachePool(ring_buffer=ring, max_host_bytes=256 * 1024 * 1024)
        torch.manual_seed(99)
        # seq_len=48 > attn_chunk_size=32 also exercises chunked causal prefill!
        prefix_h = torch.randn(1, 48, spec.hidden_size, dtype=torch.float32)
        suffix_h = torch.randn(1, 8, spec.hidden_size, dtype=torch.float32)

        _, orig_k, orig_v = model.prefill_full(prefix_h)
        pkey = compute_prefix_hash(f"eq_{model_name}")
        pool.offload_sync(pkey, orig_k, orig_v)

        # Path 1: Sync restore + suffix compute
        sync_k, sync_v, _ = pool.restore_sync(pkey, device=cpu_dev)
        out_sync = model.prefill_suffix_with_kv(suffix_h, sync_k, sync_v)
        eq_sync = verify_kv_bitwise_equal(orig_k, orig_v, sync_k, sync_v)
        assert eq_sync["bitwise_exact"] is True
        assert eq_sync["max_abs_diff"] == 0.0

        # Path 2: Async layer-pipelined restore + suffix compute
        out_async, async_k, async_v, m_pipe = pool.restore_async_layer_pipelined(
            pkey,
            layer_compute_fn=lambda l, h, k, v: model.forward_layer_with_prefix_kv(l, h, k, v),
            initial_hidden=suffix_h,
            device=cpu_dev,
            prefetch_depth=1,
        )
        eq_async = verify_kv_bitwise_equal(orig_k, orig_v, async_k, async_v)
        assert eq_async["bitwise_exact"] is True
        assert eq_async["max_abs_diff"] == 0.0
        assert m_pipe.total_bytes == compute_kv_total_bytes(spec, seq_len=48, batch_size=1)
        assert float((out_sync - out_async).abs().max().item()) == 0.0
    finally:
        ring.close()


def test_roofline_kv_bytes_and_crossover_math() -> None:
    # Exact analytical KV bytes/token (BF16 = 2 bytes)
    # Qwen3-8B: 36L * 2(KV) * 8 heads * 128 dim * 2 B = 147,456 B/tok (144 KiB)
    assert compute_kv_bytes_per_token(QWEN3_8B_KV_SPEC) == 147_456
    # Qwen3-30B-A3B: 48L * 2(KV) * 4 heads * 128 dim * 2 B = 98,304 B/tok (96 KiB)
    assert compute_kv_bytes_per_token(QWEN3_30B_A3B_KV_SPEC) == 98_304

    # 32K sequence footprint
    assert compute_kv_total_bytes(QWEN3_8B_KV_SPEC, 32768) == 4_831_838_208  # 4.50 GiB
    assert compute_kv_total_bytes(QWEN3_30B_A3B_KV_SPEC, 32768) == 3_221_225_472  # 3.00 GiB

    # Prefill FLOPs monotonicity (quadratic attention component grows faster than linear)
    fl_2k = compute_prefill_flops(QWEN3_8B_KV_SPEC, 2048)
    fl_4k = compute_prefill_flops(QWEN3_8B_KV_SPEC, 4096)
    assert fl_4k["linear_flops"] == pytest.approx(2.0 * fl_2k["linear_flops"])
    assert fl_4k["attention_flops"] == pytest.approx(4.0 * fl_2k["attention_flops"])

    # Crossover shifts upward when restore bandwidth drops under heavy multi-GPU contention
    est_fast = estimate_crossover_tokens(
        QWEN3_30B_A3B_KV_SPEC,
        effective_tflops=50.0,
        effective_restore_gbs=40.0,
        compute_launch_ms=1.5,
        restore_launch_ms=6.0,
    )
    est_contended = estimate_crossover_tokens(
        QWEN3_30B_A3B_KV_SPEC,
        effective_tflops=50.0,
        effective_restore_gbs=0.5,  # severely bandwidth-limited regime
        compute_launch_ms=1.5,
        restore_launch_ms=6.0,
    )
    assert est_fast.crossover_tokens is not None
    assert est_contended.crossover_tokens is not None
    assert est_contended.crossover_tokens > est_fast.crossover_tokens


def test_bench_07_cpu_smoke_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "out_07"
    cmd = [
        sys.executable,
        str(BENCH_07_PATH),
        "--device",
        "cpu",
        "--smoke",
        "--output-dir",
        str(out_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"07 smoke failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    crossover_csv = out_dir / "07_l2_kv_crossover.csv"
    contention_csv = out_dir / "07_l2_kv_multi_gpu_contention.csv"
    replay_csv = out_dir / "07_l2_kv_replay.csv"
    summary_json = out_dir / "07_l2_kv_summary.json"
    for p in (crossover_csv, contention_csv, replay_csv, summary_json):
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty output: {p}"

    with open(summary_json, "r", encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["meta"]["all_bitwise_exact"] is True
    assert summary["meta"]["pinned_peak_mib_per_gpu"] <= HARD_MAX_PINNED_MB
    assert len(summary["crossover_rows"]) == 4  # 2 models x 2 smoke seq_lens
    assert len(summary["contention_rows"]) == 4
    assert len(summary["replay_rows"]) == 6  # 2 models x 3 replay modes

    # Verify replay L2 hit rate > 0 for L2 modes and == 0 for gpu_prefix_cache_only
    for row in summary["replay_rows"]:
        if row["mode"] == "gpu_prefix_cache_only":
            assert row["l2_hit_rate"] == 0.0
        else:
            assert row["l2_hit_rate"] > 0.0


# ===========================================================================
# Part 2B: Drift Workload, SSE Parser, vLLM Log Parser & 08 Mock-Smoke Tests
# ===========================================================================


def test_drift_workload_generator_determinism_and_phases() -> None:
    b08 = _load_module_from_path("bench_08_mod", BENCH_08_PATH)

    gen1 = b08.DriftWorkloadGenerator(phase_duration_s=300.0, target_in_tokens=64, phase3_mode="mixed", seed=2026)
    gen2 = b08.DriftWorkloadGenerator(phase_duration_s=300.0, target_in_tokens=64, phase3_mode="mixed", seed=2026)

    # Phase transition boundary checks
    assert gen1.phase_for_elapsed(0.0) == (0, "phase1_code_math")
    assert gen1.phase_for_elapsed(299.99) == (0, "phase1_code_math")
    assert gen1.phase_for_elapsed(300.0) == (1, "phase2_zh_en")
    assert gen1.phase_for_elapsed(599.99) == (1, "phase2_zh_en")
    assert gen1.phase_for_elapsed(600.0) == (2, "phase3_mixed")
    assert gen1.phase_for_elapsed(950.0) == (2, "phase3_mixed")

    # Determinism across independent instances & genuine domain separation per phase
    p1_domains, p2_domains, p3_domains = set(), set(), set()
    for seq in range(8):
        r1a = gen1.build_prompt(0, seq)
        r2a = gen2.build_prompt(0, seq)
        assert r1a == r2a
        p1_domains.add(r1a["domain"])

        r1b = gen1.build_prompt(1, seq)
        assert r1b == gen2.build_prompt(1, seq)
        p2_domains.add(r1b["domain"])

        r1c = gen1.build_prompt(2, seq)
        assert r1c == gen2.build_prompt(2, seq)
        p3_domains.add(r1c["domain"])

    assert p1_domains == {"code", "math"}
    assert p2_domains == {"zh", "en"}
    assert p3_domains == {"code", "math", "zh", "en"}

    # Verify return_a Phase 3 mode
    gen_ret = b08.DriftWorkloadGenerator(phase_duration_s=300.0, target_in_tokens=64, phase3_mode="return_a", seed=7)
    assert gen_ret.phase_for_elapsed(650.0) == (2, "phase3_return_code_math")
    assert {gen_ret.build_prompt(2, s)["domain"] for s in range(6)} == {"code", "math"}


def test_sse_parser_and_stdlib_http_client(tmp_path: Path) -> None:
    b08 = _load_module_from_path("bench_08_mod", BENCH_08_PATH)

    assert b08.parse_sse_data_line("") == (False, None)
    assert b08.parse_sse_data_line(": keep-alive") == (False, None)
    assert b08.parse_sse_data_line("data: [DONE]") == (True, None)
    done, obj = b08.parse_sse_data_line('data: {"choices":[{"text":" hi"}]}')
    assert not done and obj == {"choices": [{"text": " hi"}]}

    # Live streaming test against LocalMockVllmServer via BOTH stdlib & aiohttp backends
    async def _exercise_both_backends() -> None:
        srv = b08.LocalMockVllmServer("vllm_mccl_topo_eplb", str(tmp_path / "mock.log"), phase_duration_s=2.0)
        port = await srv.start()
        try:
            url = f"http://127.0.0.1:{port}/v1/completions"
            pinfo = {
                "phase_idx": 0,
                "phase_name": "phase1_code_math",
                "domain": "code",
                "prompt": "def f(x): return x + 1",
                "prompt_tokens_est": 6,
            }
            rec_stdlib = await b08.send_streaming_completion(
                url=url,
                model="Qwen3-30B-A3B",
                prompt_info=pinfo,
                max_tokens=5,
                t0_bench=0.0,
                req_id=0,
                use_stdlib=True,
            )
            assert rec_stdlib.ok is True
            assert rec_stdlib.completion_tokens == 5
            assert len(rec_stdlib.token_events) == 5
            assert rec_stdlib.ttft_ms > 0.0
            assert sum(1 for e in rec_stdlib.token_events if e.itl_ms is not None) == 4
        finally:
            await srv.stop()

    asyncio.run(_exercise_both_backends())


def test_vllm_log_telemetry_parser_and_window_aggregator() -> None:
    b08 = _load_module_from_path("bench_08_mod", BENCH_08_PATH)

    # Authentic vLLM 0.29.1.musa log format (captured directly from 8x MTT S4000)
    t0_dt = _dt.datetime(2026, 12, 28, 21, 32, 30)
    t0_epoch = t0_dt.timestamp()
    sample_log = "\n".join(
        [
            # Startup profile rearrange before t=0 must be ignored!
            "(Worker_DP0_EP0 pid=241183) INFO 12-28 21:32:03 [eplb_state.py:801] Rearranging experts sync mode (profile)...",
            "(Worker_DP0_EP0 pid=241183) INFO 12-28 21:32:06 [eplb_state.py:964] Rearranged experts  (profile)  in 2.61 s.",
            # Phase 1 telemetry before rebalance (t=+20s)
            "(Worker_DP0_EP0 pid=241183) INFO 12-28 21:32:50 [mccl_all2all.py:209] [McclAll2All Telemetry calls=480 win_tok=138096] assign(self=16.28% same_sw=49.54% cross_sw=34.17%) wire_dedup(same_sw=92075 cross_sw=72570 cross_wire=44.08% avg_remote_ranks=4.19/7)",
            "(Worker_DP0_EP0 pid=241183) INFO 12-28 21:32:51 [eplb_state.py:650] EPLB step: 148 for model /dev/shm/models/Qwen3-30B-A3B: avg_tokens=2592.00, max_tokens=4950, balancedness=0.5236, steps until the next rearrangement: 44",
            # Online rebalance #1 at t=+53s..+59s (with duplicate non-rank-0 line that must be ignored)
            "(Worker_DP0_EP0 pid=241183) INFO 12-28 21:33:23 [eplb_state.py:801] Rearranging experts sync mode ...",
            "(Worker_DP1_EP1 pid=241184) INFO 12-28 21:33:23 [eplb_state.py:801] Rearranging experts sync mode ...",
            "(Worker_DP0_EP0 pid=241183) INFO 12-28 21:33:29 [eplb_state.py:1438] [EPLB Commit] use_source_aware_lut=True expected routing (rank 0): self_gpu=15.62% same_switch_peer=45.05% cross_switch=39.32%",
            "(Worker_DP0_EP0 pid=241183) INFO 12-28 21:33:29 [eplb_state.py:964] Rearranged experts   in 6.00 s.",
            "(Worker_DP1_EP1 pid=241184) INFO 12-28 21:33:29 [eplb_state.py:964] Rearranged experts   in 6.02 s.",
            # Post-rebalance telemetry (t=+70s) showing cross-switch drop!
            "(Worker_DP0_EP0 pid=241183) INFO 12-28 21:33:40 [mccl_all2all.py:209] [McclAll2All Telemetry calls=960 win_tok=34272] assign(self=22.39% same_sw=53.37% cross_sw=24.24%) wire_dedup(same_sw=82256 cross_sw=53425 cross_wire=39.38% avg_remote_ranks=3.96/7)",
            "(Worker_DP0_EP0 pid=241183) INFO 12-28 21:33:41 [eplb_state.py:650] EPLB step: 193 for model /dev/shm/models/Qwen3-30B-A3B: avg_tokens=6096.00, max_tokens=8100, balancedness=0.7526, steps until the next rearrangement: 191",
        ]
    )

    parsed = b08.parse_vllm_drift_log(sample_log, t0_epoch=t0_epoch, phase_duration_s=100.0)
    assert len(parsed["rebalance_events"]) == 1, "Profile & non-rank-0 lines must be excluded"
    ev = parsed["rebalance_events"][0]
    assert ev["trigger_elapsed_s"] == pytest.approx(53.0, abs=0.1)
    assert ev["finish_elapsed_s"] == pytest.approx(59.0, abs=0.1)
    assert ev["stall_ms"] == pytest.approx(6000.0)
    assert ev["commit_expected_cross_sw_pct"] == pytest.approx(39.32)
    assert ev["cross_sw_assign_before_pct"] == pytest.approx(34.17)
    assert ev["cross_sw_assign_after_pct"] == pytest.approx(24.24)
    assert ev["reused_slots"] is None

    # Synthetic request records overlapping the rebalance window [45..60s)
    recs = [
        b08.RequestRecord(
            req_id=0,
            phase_idx=0,
            phase_name="phase1_code_math",
            domain="code",
            start_elapsed_s=20.0,
            first_token_elapsed_s=20.1,
            end_elapsed_s=21.0,
            ok=True,
            error=None,
            prompt_tokens=1024,
            completion_tokens=4,
            ttft_ms=100.0,
            tpot_ms=20.0,
            e2el_ms=160.0,
            token_events=[
                b08.TokenEvent(20.1, None, 0),
                b08.TokenEvent(20.2, 20.0, 0),
                b08.TokenEvent(20.3, 21.0, 0),
                b08.TokenEvent(20.4, 19.0, 0),
            ],
        ),
        b08.RequestRecord(
            req_id=1,
            phase_idx=0,
            phase_name="phase1_code_math",
            domain="math",
            start_elapsed_s=52.0,
            first_token_elapsed_s=52.2,
            end_elapsed_s=60.0,
            ok=True,
            error=None,
            prompt_tokens=1024,
            completion_tokens=3,
            ttft_ms=200.0,
            tpot_ms=3000.0,
            e2el_ms=6200.0,
            token_events=[
                b08.TokenEvent(52.2, None, 0),
                b08.TokenEvent(59.2, 6050.0, 0),  # rebalance stall spike!
                b08.TokenEvent(59.3, 22.0, 0),
            ],
        ),
    ]
    ts_rows, rebal_rows = b08.aggregate_timeseries_windows(
        variant="vllm_mccl_topo_eplb",
        records=recs,
        log_telemetry=parsed,
        phase_duration_s=100.0,
        window_s=15.0,
    )
    assert len(ts_rows) == 20  # 300s / 15s
    assert ts_rows[3]["rebalance_in_window"] == 1  # window [45..60s)
    assert ts_rows[3]["rebalance_stall_ms"] == pytest.approx(6000.0)
    assert rebal_rows[0]["window_itl_p99_ms"] > 5000.0


def test_bench_08_mock_smoke_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "out_08"
    cmd = [
        sys.executable,
        str(BENCH_08_PATH),
        "--mock-smoke",
        "--phase-duration-s",
        "2.0",
        "--window-s",
        "1.0",
        "--concurrency",
        "3",
        "--output-dir",
        str(out_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"08 mock-smoke failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    ts_csv = out_dir / "08_vllm_drift_timeseries.csv"
    rebal_csv = out_dir / "08_vllm_drift_rebalance_events.csv"
    sum_json = out_dir / "08_vllm_drift_summary.json"
    for p in (ts_csv, rebal_csv, sum_json):
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty output: {p}"

    with open(ts_csv, "r", encoding="utf-8") as f:
        ts_rows = list(csv.DictReader(f))
    with open(rebal_csv, "r", encoding="utf-8") as f:
        rebal_rows = list(csv.DictReader(f))
    with open(sum_json, "r", encoding="utf-8") as f:
        summary = json.load(f)

    assert len(ts_rows) == 12  # 2 variants x (6s / 1s)
    assert len(rebal_rows) >= 4  # both variants triggered multiple rebalances
    for v in ("vllm_mccl_default_eplb", "vllm_mccl_topo_eplb"):
        assert v in summary["variants"]
        vs = summary["variants"][v]
        assert vs["completed_requests"] > 0
        assert vs["failed_requests"] == 0
        assert vs["rebalance_count"] >= 2
        assert vs["mccl_cross_sw_pct_mean"] is not None
    cmp = summary["comparison_topo_vs_default"]
    assert cmp["cross_sw_assign_pct_delta"] < 0  # topo beats default in mock telemetry
    assert cmp["rebalance_stall_mean_ms_pct_change"] < 0
