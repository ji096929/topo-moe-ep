#!/usr/bin/env python3
"""Controlled 8-GPU MTT S4000 vLLM 0.29.1.musa Online Serving Benchmark Matrix."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from typing import Any

LOG_DIR = "/root/autodl-tmp/s4000_project/phase2_results/logs"
BENCH_SCRIPT = "/root/autodl-tmp/s4000_project/phase2_results/scripts/vllm_serving_bench.py"
OUT_JSON = "/root/autodl-tmp/s4000_project/phase2_results/csv/vllm_serving_bench.json"
MODEL_PATH = "/dev/shm/models/Qwen3-30B-A3B"
TUNED_DIR = "/root/autodl-tmp/s4000_project/04_code_and_configs/moe_configs"
PORT = 8000

GROUPS: dict[str, dict[str, Any]] = {
    "vllm_agrs_no_eplb": {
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
            "window_size": 512,
            "step_interval": 192,
            "num_redundant_experts": 32,
            "log_balancedness": True,
            "policy": "default",
            "use_async": False,
        },
    },
    "vllm_mccl_topo_eplb": {
        "all2all_backend": "mccl_all2all",
        "enable_eplb": True,
        "eplb_config": {
            "window_size": 512,
            "step_interval": 192,
            "num_redundant_experts": 32,
            "log_balancedness": True,
            "policy": "topology_aware",
            "use_async": False,
            "num_domains": 2,
            "use_source_aware_lut": True,
            "source_aware_lut_width": 64,
            "prefer_self_gpu": True,
        },
    },
    "vllm_agrs_default_eplb": {
        "all2all_backend": "allgather_reducescatter",
        "enable_eplb": True,
        "eplb_config": {
            "window_size": 512,
            "step_interval": 192,
            "num_redundant_experts": 32,
            "log_balancedness": True,
            "policy": "default",
            "use_async": False,
        },
    },
    "vllm_agrs_topo_eplb": {
        "all2all_backend": "allgather_reducescatter",
        "enable_eplb": True,
        "eplb_config": {
            "window_size": 512,
            "step_interval": 192,
            "num_redundant_experts": 32,
            "log_balancedness": True,
            "policy": "topology_aware",
            "use_async": False,
            "num_domains": 2,
            "use_source_aware_lut": True,
            "source_aware_lut_width": 64,
            "prefer_self_gpu": True,
        },
    },
}


def query_gpu_mems() -> list[int]:
    out = subprocess.check_output(
        ["mthreads-gmi", "--query-gpu=memory.used", "--format=csv,noheader"],
        text=True,
    )
    vals = []
    for line in out.strip().splitlines():
        m = re.search(r"(\d+)", line)
        if m:
            vals.append(int(m.group(1)))
    return vals


def cleanup_vllm_and_wait_zero(timeout_s: int = 45) -> None:
    # Safe targeted cleanup (never kills self / ssh / jupyter / tensorboard)
    ps_out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True)
    my_pid = os.getpid()
    pids: list[int] = []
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
                "EngineCore_DP",
                "ApiServer_",
                "Worker_DP",
                "VLLM_DP_Coordinator",
                "vllm.v1.executor.multiproc_executor",
            )
        ):
            pids.append(pid)
    for pid in pids:
        try:
            os.kill(pid, 9)
        except OSError:
            pass
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        mems = query_gpu_mems()
        if mems and all(m == 0 for m in mems):
            return
        time.sleep(2)
    mems = query_gpu_mems()
    raise RuntimeError(f"GPUs did not return to 0 MiB after cleanup: {mems}")


def wait_server_ready(proc: subprocess.Popen, timeout_s: int = 360) -> float:
    t0 = time.time()
    url = f"http://127.0.0.1:{PORT}/health"
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError(f"vllm serve did not become ready within {timeout_s}s")


def parse_server_telemetry(log_path: str) -> dict[str, Any]:
    tel_re = re.compile(
        r"\[McclAll2All Telemetry calls=(\d+) win_tok=(\d+)\] "
        r"assign\(self=([\d.]+)% same_sw=([\d.]+)% cross_sw=([\d.]+)%\) "
        r"wire_dedup\(same_sw=(\d+) cross_sw=(\d+) cross_wire=([\d.]+)% avg_remote_ranks=([\d.]+)/(\d+)\)"
    )
    bal_re = re.compile(
        r"EPLB step:\s*(\d+).*?avg_tokens=([\d.]+),\s*max_tokens=(\d+),\s*balancedness=([\d.]+)"
    )
    rearr_count = 0
    rearr_durations_s = []
    rearr_dur_re = re.compile(r"Rearranged experts\s+in\s+([\d.]+)\s*s")
    tel_entries = []
    bal_entries = []
    eplb_commit_lines = []
    moe_cfg_line = ""
    a2a_cls_line = ""

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "Rearranging experts" in line and "(profile)" not in line:
                rearr_count += 1
            if "(profile)" not in line:
                m_rd = rearr_dur_re.search(line)
                if m_rd:
                    rearr_durations_s.append(float(m_rd.group(1)))
            if "[EPLB Commit]" in line:
                eplb_commit_lines.append(line.strip())
            if "Using configuration from" in line and not moe_cfg_line:
                moe_cfg_line = line.strip()
            if "Using MoEPrepareAndFinalize" in line and not a2a_cls_line:
                a2a_cls_line = line.strip()
            m_tel = tel_re.search(line)
            if m_tel:
                tel_entries.append(
                    {
                        "calls": int(m_tel.group(1)),
                        "win_tok": int(m_tel.group(2)),
                        "self_gpu_pct": float(m_tel.group(3)),
                        "same_sw_pct": float(m_tel.group(4)),
                        "cross_sw_pct": float(m_tel.group(5)),
                        "wire_same_sw": int(m_tel.group(6)),
                        "wire_cross_sw": int(m_tel.group(7)),
                        "cross_wire_pct": float(m_tel.group(8)),
                        "avg_remote_ranks": float(m_tel.group(9)),
                    }
                )
            m_bal = bal_re.search(line)
            if m_bal:
                avg_t = float(m_bal.group(2))
                if avg_t >= 500.0:  # exclude idle/tail steps
                    bal_entries.append(float(m_bal.group(4)))

    # Post-warmup steady-state telemetry: second half of entries (after warmup rebalance!)
    steady_tel = tel_entries[len(tel_entries) // 3 :] if len(tel_entries) >= 3 else tel_entries
    steady_bal = bal_entries[len(bal_entries) // 3 :] if len(bal_entries) >= 6 else bal_entries

    def avg_key(items: list[dict[str, Any]], k: str) -> float | None:
        if not items:
            return None
        return round(sum(x[k] for x in items) / len(items), 3)

    return {
        "rearrange_triggers_online": rearr_count,
        "rearrange_durations_s": rearr_durations_s,
        "rearrange_duration_mean_s": (round(sum(rearr_durations_s) / len(rearr_durations_s), 3) if rearr_durations_s else None),
        "moe_config_line": moe_cfg_line,
        "prepare_finalize_line": a2a_cls_line,
        "telemetry_windows_total": len(tel_entries),
        "steady_assign_self_gpu_pct": avg_key(steady_tel, "self_gpu_pct"),
        "steady_assign_same_sw_pct": avg_key(steady_tel, "same_sw_pct"),
        "steady_assign_cross_sw_pct": avg_key(steady_tel, "cross_sw_pct"),
        "steady_wire_cross_sw_pct": avg_key(steady_tel, "cross_wire_pct"),
        "steady_avg_remote_ranks": avg_key(steady_tel, "avg_remote_ranks"),
        "steady_balancedness_mean": (
            round(sum(steady_bal) / len(steady_bal), 4) if steady_bal else None
        ),
        "steady_balancedness_samples": len(steady_bal),
        "eplb_commit_lines": eplb_commit_lines[-5:],
        "last_3_telemetry_windows": tel_entries[-3:],
    }


def run_group(tag: str, spec: dict[str, Any]) -> None:
    print(f"\n{'='*76}\n[MATRIX] STARTING GROUP: {tag}\n{'='*76}", flush=True)
    cleanup_vllm_and_wait_zero()

    log_path = os.path.join(LOG_DIR, f"vllm_bench_{tag}.log")
    env = os.environ.copy()
    env.update(
        {
            "MCCL_BUFFSIZE": "8388608",
            "MCCL_MIN_NCHANNELS": "28",
            "MCCL_MAX_NCHANNELS": "28",
            "VLLM_TUNED_CONFIG_FOLDER": TUNED_DIR,
            "VLLM_MCCL_A2A_LOG_EVERY": "480",
        }
    )

    cmd = [
        "vllm",
        "serve",
        MODEL_PATH,
        "--served-model-name",
        "Qwen3-30B-A3B",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--data-parallel-size",
        "8",
        "--enable-expert-parallel",
        "--all2all-backend",
        spec["all2all_backend"],
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.72",
        "--max-model-len",
        "4096",
        "--dtype",
        "bfloat16",
        "--no-enable-prefix-caching",
    ]
    if spec["enable_eplb"]:
        cmd.append("--enable-eplb")
        cmd.extend(["--eplb-config", json.dumps(spec["eplb_config"])])

    with open(log_path, "w", encoding="utf-8") as log_f:
        srv_proc = subprocess.Popen(
            cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
    try:
        boot_s = wait_server_ready(srv_proc, timeout_s=360)
        print(f"[MATRIX] {tag} READY in {boot_s:.1f}s (pid={srv_proc.pid})", flush=True)

        bench_cmd = [
            sys.executable,
            BENCH_SCRIPT,
            "--base-url",
            f"http://127.0.0.1:{PORT}",
            "--config-tag",
            tag,
            "--all2all-backend",
            spec["all2all_backend"],
            "--warmup-requests",
            "32",
            "--warmup-out-tokens",
            "200",
            "--warmup-conc",
            "32",
            "--in-tokens",
            "1024",
            "--out-tokens",
            "128",
            "--conc-prompts",
            "16:32",
            "64:64",
            "128:128",
            "--include-prefill-heavy",
            "--prefill-conc-prompts",
            "16:32",
            "64:64",
            "128:128",
            "--sample-quality",
            "--out-json",
            OUT_JSON,
        ]
        subprocess.run(bench_cmd, check=True)
    finally:
        print(f"[MATRIX] Shutting down {tag} and verifying 8 GPUs -> 0 MiB...", flush=True)
        cleanup_vllm_and_wait_zero()

    # Parse server telemetry & merge into OUT_JSON
    tel = parse_server_telemetry(log_path)
    print(f"[MATRIX] {tag} SERVER TELEMETRY: {json.dumps(tel, ensure_ascii=False)}", flush=True)
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        data.setdefault("server_telemetry", {})[tag] = tel
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--groups",
        nargs="+",
        default=[
            "vllm_agrs_no_eplb",
            "vllm_mccl_no_eplb",
            "vllm_mccl_default_eplb",
            "vllm_mccl_topo_eplb",
        ],
    )
    p.add_argument("--fresh", action="store_true")
    args = p.parse_args()

    os.makedirs(LOG_DIR, exist_ok=True)
    if args.fresh and os.path.exists(OUT_JSON):
        os.remove(OUT_JSON)

    for g in args.groups:
        if g not in GROUPS:
            raise ValueError(f"Unknown group: {g}")
        run_group(g, GROUPS[g])

    print("\n[MATRIX] ALL REQUESTED GROUPS COMPLETED CLEANLY! 8 GPUs at 0 MiB.", flush=True)


if __name__ == "__main__":
    main()
