#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Part 2B Benchmark: 15-Minute Continuous Online Domain-Drift Self-Healing Curve
on Patched 8-GPU vLLM 0.29.1.musa (``default_eplb`` vs ``topo_eplb``).

Features:
  - Deterministic 3-phase continuous domain-drift workload grounded in measured
    Qwen3-30B-A3B router skew (``code_math`` vs ``zh_en``: TV=0.6221, Top-16
    Jaccard=0.0932 across 48 layers):
      * Phase 1 (``0..T``):   Domain A (``code`` + ``math``)
      * Phase 2 (``T..2T``):  Abrupt shift to Domain B (``zh`` + ``en``)
      * Phase 3 (``2T..3T``): Mixed 50/50 (or ``--phase3-mode return_a``) to
        verify rapid convergence and zero oscillation.
  - Async streaming SSE ``/v1/completions`` load generator (``aiohttp`` primary
    with pure-stdlib ``asyncio`` HTTP/1.1 chunked-SSE fallback) measuring exact
    per-request TTFT and per-token ITL bucketed into ``--window-s`` (default 15s)
    time-series windows.
  - Live correlation with existing ``patches/vllm_029_topo_eplb.patch`` server
    telemetry logs (zero extra vLLM patching needed):
      * ``Rearranging experts`` / ``Rearranged experts in X.XX s`` (stall ms)
      * ``[EPLB Commit]`` expected locality
      * ``[McclAll2All Telemetry]`` live assign & wire cross-switch %
      * ``EPLB step: ... balancedness=...``
  - Safe PID/PGID-tracked ``--launch-server`` lifecycle matching exact Phase 2
    MTT S4000 launch parameters (``DP=8 EP=8``, ``--enforce-eager``,
    ``--gpu-memory-utilization 0.72``, ``use_async=False``,
    ``MCCL_BUFFSIZE=8388608``, ``MCCL_MIN_NCHANNELS=28``, ``MCCL_MAX_NCHANNELS=28``),
    never calling ``pkill -f``, and verifying 8 GPUs return to 0 MiB between runs.
  - Built-in ``--mock-smoke`` local dummy SSE server mode for fast CPU CI/unit tests.

Outputs in ``--output-dir``:
  - ``08_vllm_drift_timeseries.csv``
  - ``08_vllm_drift_rebalance_events.csv``
  - ``08_vllm_drift_summary.json``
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
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import aiohttp
except ImportError:  # pragma: no cover
    aiohttp = None  # type: ignore[assignment]

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from topo_moe_ep.workload_builder import DOMAIN_CORPORA

DEFAULT_MODEL_PATH = "/dev/shm/models/Qwen3-30B-A3B"
DEFAULT_TUNED_DIR = "/root/autodl-tmp/s4000_project/04_code_and_configs/moe_configs"
REPO_TUNED_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "configs", "vllm_moe")
)


def build_variant_specs(
    eplb_window_size: int = 512,
    eplb_step_interval: int = 192,
    num_redundant_experts: int = 32,
    num_domains: int = 2,
    lut_width: int = 64,
) -> dict[str, dict[str, Any]]:
    """Exact Phase 2 vLLM 0.29.1.musa variant configurations."""
    return {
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


# ---------------------------------------------------------------------------
# Deterministic 3-Phase Domain-Drift Workload Generator
# ---------------------------------------------------------------------------


class _SimpleFallbackTokenizer:
    """Zero-dependency deterministic tokenizer for --mock-smoke / offline tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return re.findall(r"\S+|\n", text)

    def decode(self, tokens: list[Any], skip_special_tokens: bool = True) -> str:
        return " ".join(str(t) for t in tokens)


def load_tokenizer_or_fallback(model_path: str | None) -> Any:
    if model_path and os.path.isdir(model_path):
        try:
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        except Exception:
            pass
    return _SimpleFallbackTokenizer()


class DriftWorkloadGenerator:
    """Deterministic 3-phase domain-drift prompt stream generator.

    Guarantees identical prompts for the same ``(seed, phase_idx, seq_idx)``
    across ``vllm_mccl_default_eplb`` and ``vllm_mccl_topo_eplb``.
    """

    def __init__(
        self,
        phase_duration_s: float,
        target_in_tokens: int = 1024,
        phase3_mode: str = "mixed",
        seed: int = 2026,
        tokenizer: Any | None = None,
    ) -> None:
        if phase_duration_s <= 0:
            raise ValueError("phase_duration_s must be > 0")
        if phase3_mode not in ("mixed", "return_a"):
            raise ValueError("phase3_mode must be 'mixed' or 'return_a'")
        self.phase_duration_s = float(phase_duration_s)
        self.total_duration_s = 3.0 * self.phase_duration_s
        self.target_in_tokens = max(int(target_in_tokens), 16)
        self.phase3_mode = phase3_mode
        self.seed = int(seed)
        self.tokenizer = tokenizer if tokenizer is not None else _SimpleFallbackTokenizer()

        self.phase_defs: list[tuple[str, tuple[str, ...]]] = [
            ("phase1_code_math", ("code", "math")),
            ("phase2_zh_en", ("zh", "en")),
            (
                "phase3_mixed" if phase3_mode == "mixed" else "phase3_return_code_math",
                ("code", "math", "zh", "en") if phase3_mode == "mixed" else ("code", "math"),
            ),
        ]

        # Pre-encode domain snippets once for low-overhead real-time prompt assembly
        self._encoded_snippets: dict[str, list[list[Any]]] = {}
        for dom, passages in DOMAIN_CORPORA.items():
            self._encoded_snippets[dom] = [
                self.tokenizer.encode(p, add_special_tokens=False) for p in passages
            ]

    def phase_for_elapsed(self, elapsed_s: float) -> tuple[int, str]:
        """Return ``(phase_idx, phase_name)`` for ``elapsed_s`` since benchmark start."""
        if elapsed_s < self.phase_duration_s:
            idx = 0
        elif elapsed_s < 2.0 * self.phase_duration_s:
            idx = 1
        else:
            idx = 2
        return idx, self.phase_defs[idx][0]

    def build_prompt(self, phase_idx: int, seq_idx: int) -> dict[str, Any]:
        """Deterministically construct request ``seq_idx`` within ``phase_idx``."""
        p_idx = max(0, min(int(phase_idx), 2))
        phase_name, dom_pool = self.phase_defs[p_idx]
        # Independent per-(seed, phase, seq) RNG -> identical across variants!
        req_seed = (self.seed * 1000003 + p_idx * 9176 + int(seq_idx) * 1013) & 0xFFFFFFFF
        rng = np.random.default_rng(req_seed)

        dom = dom_pool[int(seq_idx) % len(dom_pool)]
        header = (
            f"[DriftReq phase={phase_name} seq={seq_idx:05d} dom={dom} seed={req_seed}] "
            f"Analyze the following {dom} material in detail and continue with rigorous technical prose:\n\n"
        )
        ids = list(self.tokenizer.encode(header, add_special_tokens=False))
        snippets = self._encoded_snippets[dom]
        order = rng.permutation(len(snippets)).tolist()
        cursor = 0
        while len(ids) < self.target_in_tokens:
            sn = snippets[order[cursor % len(order)]]
            ids.extend(sn)
            cursor += 1
            if cursor % len(order) == 0:
                order = rng.permutation(len(snippets)).tolist()
        ids = ids[: self.target_in_tokens]
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return {
            "phase_idx": p_idx,
            "phase_name": phase_name,
            "seq_idx": int(seq_idx),
            "domain": dom,
            "prompt": text,
            "prompt_tokens_est": len(ids),
        }


# ---------------------------------------------------------------------------
# SSE Streaming Client (aiohttp Primary + Pure-Stdlib asyncio Fallback)
# ---------------------------------------------------------------------------


def parse_sse_data_line(raw_line: str) -> tuple[bool, dict[str, Any] | None]:
    """Parse one SSE line. Returns ``(is_done, json_payload_or_none)``."""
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
class TokenEvent:
    elapsed_s: float
    itl_ms: float | None  # None for first token (TTFT), float for subsequent tokens
    phase_idx: int


@dataclass
class RequestRecord:
    req_id: int
    phase_idx: int
    phase_name: str
    domain: str
    start_elapsed_s: float
    first_token_elapsed_s: float
    end_elapsed_s: float
    ok: bool
    error: str | None
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    tpot_ms: float
    e2el_ms: float
    token_events: list[TokenEvent]
    sample_text: str = ""


def _consume_sse_obj(
    obj: dict[str, Any],
    now: float,
    t0_bench: float,
    t_start: float,
    phase_idx: int,
    state: dict[str, Any],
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
            elapsed_tok = now - t0_bench
            if state["ttft_s"] is None:
                state["ttft_s"] = now - t_start
                state["first_tok_elapsed_s"] = elapsed_tok
                state["token_events"].append(TokenEvent(elapsed_s=elapsed_tok, itl_ms=None, phase_idx=phase_idx))
            else:
                itl_ms = (now - state["last_tok_t"]) * 1e3
                state["token_events"].append(TokenEvent(elapsed_s=elapsed_tok, itl_ms=itl_ms, phase_idx=phase_idx))
            state["last_tok_t"] = now
            state["chunks"] += 1
            if len(state.get("sample_buf", "")) < 160:
                state["sample_buf"] = (state.get("sample_buf", "") + txt)[:160]


async def _stream_completion_aiohttp(
    session: Any,
    url: str,
    payload: dict[str, Any],
    t0_bench: float,
    t_start: float,
    phase_idx: int,
    state: dict[str, Any],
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
                    _consume_sse_obj(obj, time.perf_counter(), t0_bench, t_start, phase_idx, state)
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


async def _read_http_chunked_lines(reader: asyncio.StreamReader) -> Any:
    """Async generator decoding HTTP/1.1 Transfer-Encoding: chunked into text lines."""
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
        await reader.readline()  # trailing CRLF
        buf += data
        while b"\n" in buf:
            line_b, buf = buf.split(b"\n", 1)
            yield line_b.decode("utf-8", errors="ignore")
    if buf:
        yield buf.decode("utf-8", errors="ignore")


async def _stream_completion_stdlib(
    url: str,
    payload: dict[str, Any],
    t0_bench: float,
    t_start: float,
    phase_idx: int,
    state: dict[str, Any],
    timeout_s: float = 300.0,
) -> str | None:
    """Pure-stdlib asyncio HTTP/1.1 streaming SSE client (no aiohttp required)."""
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
                    _consume_sse_obj(obj, time.perf_counter(), t0_bench, t_start, phase_idx, state)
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
                    _consume_sse_obj(obj, time.perf_counter(), t0_bench, t_start, phase_idx, state)
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    finally:
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            pass


async def send_streaming_completion(
    url: str,
    model: str,
    prompt_info: dict[str, Any],
    max_tokens: int,
    t0_bench: float,
    req_id: int,
    session: Any | None = None,
    use_stdlib: bool = False,
    timeout_s: float = 300.0,
) -> RequestRecord:
    payload = {
        "model": model,
        "prompt": prompt_info["prompt"],
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
    }
    t_start = time.perf_counter()
    start_elapsed = t_start - t0_bench
    phase_idx = int(prompt_info["phase_idx"])

    state: dict[str, Any] = {
        "ttft_s": None,
        "first_tok_elapsed_s": start_elapsed,
        "last_tok_t": None,
        "chunks": 0,
        "prompt_tokens": int(prompt_info.get("prompt_tokens_est", 0)),
        "completion_tokens": 0,
        "token_events": [],
        "sample_buf": "",
    }

    if (not use_stdlib) and session is not None:
        err = await _stream_completion_aiohttp(
            session, url, payload, t0_bench, t_start, phase_idx, state
        )
    else:
        err = await _stream_completion_stdlib(
            url, payload, t0_bench, t_start, phase_idx, state, timeout_s=timeout_s
        )

    t_end = time.perf_counter()
    e2el_ms = (t_end - t_start) * 1e3
    ttft_ms = (state["ttft_s"] * 1e3) if state["ttft_s"] is not None else e2el_ms
    n_out = state["completion_tokens"] if state["completion_tokens"] > 0 else state["chunks"]
    tpot_ms = (e2el_ms - ttft_ms) / max(n_out - 1, 1) if n_out > 1 else 0.0

    return RequestRecord(
        req_id=req_id,
        phase_idx=phase_idx,
        phase_name=str(prompt_info["phase_name"]),
        domain=str(prompt_info["domain"]),
        start_elapsed_s=start_elapsed,
        first_token_elapsed_s=float(state["first_tok_elapsed_s"]),
        end_elapsed_s=t_end - t0_bench,
        ok=(err is None and n_out > 0),
        error=err,
        prompt_tokens=int(state["prompt_tokens"]),
        completion_tokens=int(n_out),
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        e2el_ms=e2el_ms,
        token_events=state["token_events"],
        sample_text=str(state.get("sample_buf", "")).strip(),
    )


async def run_continuous_drift_load(
    base_url: str,
    served_model: str,
    generator: DriftWorkloadGenerator,
    concurrency: int,
    max_tokens: int,
    http_backend: str = "auto",
    warmup_requests: int = 0,
    progress_interval_s: float = 30.0,
) -> tuple[list[RequestRecord], float, float]:
    """Drive continuous concurrent SSE load across all 3 drift phases.

    Returns ``(records, t0_epoch, wall_s)``.
    """
    url = base_url.rstrip("/") + "/v1/completions"
    use_stdlib = (http_backend == "stdlib") or (aiohttp is None)
    session = None
    if not use_stdlib:
        timeout = aiohttp.ClientTimeout(total=360)
        connector = aiohttp.TCPConnector(limit=max(concurrency * 2, 128))
        session = aiohttp.ClientSession(timeout=timeout, connector=connector)

    try:
        # Optional brief warmup before t=0 so allocator/JIT warm up without biasing Phase 1
        if warmup_requests > 0:
            w_sem = asyncio.Semaphore(min(concurrency, warmup_requests))
            t_w = time.perf_counter()

            async def _w_one(idx: int) -> None:
                async with w_sem:
                    pinfo = generator.build_prompt(phase_idx=0, seq_idx=900000 + idx)
                    await send_streaming_completion(
                        url=url,
                        model=served_model,
                        prompt_info=pinfo,
                        max_tokens=min(max_tokens, 32),
                        t0_bench=t_w,
                        req_id=-1 - idx,
                        session=session,
                        use_stdlib=use_stdlib,
                    )

            await asyncio.gather(*[_w_one(i) for i in range(warmup_requests)])

        t0_epoch = time.time()
        t0_perf = time.perf_counter()
        total_s = generator.total_duration_s
        records: list[RequestRecord] = []
        phase_seq_counters = [0, 0, 0]
        global_req_id = 0

        async def _worker(worker_id: int) -> None:
            nonlocal global_req_id
            # Slight deterministic stagger on launch to avoid artificial t=0 thundering herd
            if concurrency > 1:
                await asyncio.sleep(min(0.5, worker_id * (0.2 / concurrency)))
            while True:
                elapsed = time.perf_counter() - t0_perf
                if elapsed >= total_s:
                    break
                p_idx, _ = generator.phase_for_elapsed(elapsed)
                seq_idx = phase_seq_counters[p_idx]
                phase_seq_counters[p_idx] += 1
                req_id = global_req_id
                global_req_id += 1
                prompt_info = generator.build_prompt(p_idx, seq_idx)
                rec = await send_streaming_completion(
                    url=url,
                    model=served_model,
                    prompt_info=prompt_info,
                    max_tokens=max_tokens,
                    t0_bench=t0_perf,
                    req_id=req_id,
                    session=session,
                    use_stdlib=use_stdlib,
                )
                records.append(rec)

        async def _progress_reporter() -> None:
            if progress_interval_s <= 0:
                return
            while True:
                await asyncio.sleep(progress_interval_s)
                el = time.perf_counter() - t0_perf
                if el >= total_s:
                    break
                _, p_name = generator.phase_for_elapsed(el)
                n_ok = sum(1 for r in records if r.ok)
                n_err = len(records) - n_ok
                print(
                    f"  [t={el:6.1f}s / {total_s:6.1f}s | {p_name}] "
                    f"completed={n_ok} err={n_err}",
                    flush=True,
                )

        rep_task = asyncio.create_task(_progress_reporter())
        try:
            await asyncio.gather(*[_worker(w) for w in range(max(concurrency, 1))])
        finally:
            rep_task.cancel()
        wall_s = time.perf_counter() - t0_perf
        return records, t0_epoch, wall_s
    finally:
        if session is not None:
            await session.close()


# ---------------------------------------------------------------------------
# Patched vLLM 0.29.1.musa Server Log Telemetry Parser
# ---------------------------------------------------------------------------

_RE_VLLM_TS = re.compile(r"\b(?:INFO|WARNING|ERROR|DEBUG)\s+(\d{2})-(\d{2})\s+(\d{2}):(\d{2}):(\d{2})\b")
_RE_ISO_TS = re.compile(r"(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?")
_RE_REL_TS = re.compile(r"\[t=\+?([\d.]+)s\]")

_RE_REARR_START = re.compile(r"Rearranging experts")
_RE_REARR_DONE = re.compile(r"Rearranged experts\s+in\s+([\d.]+)\s*s")
_RE_REUSED_SLOTS = re.compile(r"(?:reused_slots|zero_copy_reused)\s*=\s*(\d+)(?:/(\d+))?")
_RE_EPLB_COMMIT = re.compile(
    r"\[EPLB Commit\]\s+use_source_aware_lut=(True|False).*?"
    r"self_gpu=([\d.]+)%\s+same_switch_peer=([\d.]+)%\s+cross_switch=([\d.]+)%"
)
_RE_MCCL_TEL = re.compile(
    r"\[McclAll2All Telemetry calls=(\d+) win_tok=(\d+)\]\s+"
    r"assign\(self=([\d.]+)%\s+same_sw=([\d.]+)%\s+cross_sw=([\d.]+)%\)\s+"
    r"wire_dedup\(same_sw=(\d+)\s+cross_sw=(\d+)\s+cross_wire=([\d.]+)%\s+"
    r"avg_remote_ranks=([\d.]+)/(\d+)\)"
)
_RE_EPLB_BAL = re.compile(
    r"EPLB step:\s*(\d+).*?avg_tokens=([\d.]+),\s*max_tokens=(\d+),\s*balancedness=([\d.]+)"
)


def _extract_elapsed_s(line: str, t0_epoch: float) -> float | None:
    """Extract elapsed seconds relative to ``t0_epoch`` from a vLLM or mock log line."""
    m_rel = _RE_REL_TS.search(line)
    if m_rel:
        return float(m_rel.group(1))

    m_iso = _RE_ISO_TS.search(line)
    if m_iso:
        year, mon, day, hh, mm, ss = (int(m_iso.group(i)) for i in range(1, 7))
        frac = float(f"0.{m_iso.group(7)}") if m_iso.group(7) else 0.0
        dt = _dt.datetime(year, mon, day, hh, mm, ss)
        return dt.timestamp() + frac - t0_epoch

    m_v = _RE_VLLM_TS.search(line)
    if m_v:
        mon, day, hh, mm, ss = (int(m_v.group(i)) for i in range(1, 6))
        t0_dt = _dt.datetime.fromtimestamp(t0_epoch)
        # Resolve year cleanly across Dec 31 -> Jan 1 rollover
        candidates = []
        for yr in (t0_dt.year - 1, t0_dt.year, t0_dt.year + 1):
            try:
                cand = _dt.datetime(yr, mon, day, hh, mm, ss).timestamp() - t0_epoch
                candidates.append(cand)
            except ValueError:
                continue
        if candidates:
            return min(candidates, key=lambda x: abs(x))
    return None


_RE_WORKER_TAG = re.compile(r"Worker_DP(\d+)_EP(\d+)")


def parse_vllm_drift_log(
    log_text: str,
    t0_epoch: float,
    phase_duration_s: float,
    phase3_mode: str = "mixed",
    min_elapsed_s: float = -30.0,
    max_elapsed_s: float | None = None,
) -> dict[str, Any]:
    """Parse real vLLM 0.29.1.musa telemetry & rebalance events correlated with benchmark time."""
    if max_elapsed_s is None:
        max_elapsed_s = 3.0 * phase_duration_s + 60.0

    phase_names = [
        "phase1_code_math",
        "phase2_zh_en",
        "phase3_mixed" if phase3_mode == "mixed" else "phase3_return_code_math",
    ]

    def _phase_of(el: float) -> str:
        if el < phase_duration_s:
            return phase_names[0]
        if el < 2.0 * phase_duration_s:
            return phase_names[1]
        return phase_names[2]

    mccl_samples: list[dict[str, Any]] = []
    bal_samples: list[dict[str, Any]] = []
    rebalance_events: list[dict[str, Any]] = []

    pending_rearr: dict[str, Any] | None = None
    last_elapsed: float = 0.0

    for raw_line in log_text.splitlines():
        # If multi-rank logging is enabled, keep rank-0 worker lines to avoid 8x duplicate counting
        m_w = _RE_WORKER_TAG.search(raw_line)
        if m_w and (int(m_w.group(1)) != 0 or int(m_w.group(2)) != 0):
            continue

        el = _extract_elapsed_s(raw_line, t0_epoch)
        if el is not None:
            last_elapsed = el
        else:
            el = last_elapsed

        if el < min_elapsed_s or el > max_elapsed_s:
            continue

        # Exclude startup profile-run rearrangements
        is_profile = "(profile)" in raw_line

        if (not is_profile) and _RE_REARR_START.search(raw_line):
            pending_rearr = {
                "trigger_elapsed_s": round(el, 3),
                "finish_elapsed_s": None,
                "stall_ms": None,
                "reused_slots": None,
                "total_slots": None,
                "commit_expected_self_pct": None,
                "commit_expected_same_sw_pct": None,
                "commit_expected_cross_sw_pct": None,
            }
            continue

        m_com = _RE_EPLB_COMMIT.search(raw_line)
        if m_com and pending_rearr is not None:
            pending_rearr["commit_expected_self_pct"] = float(m_com.group(2))
            pending_rearr["commit_expected_same_sw_pct"] = float(m_com.group(3))
            pending_rearr["commit_expected_cross_sw_pct"] = float(m_com.group(4))
            continue

        m_reused = _RE_REUSED_SLOTS.search(raw_line)
        if m_reused and pending_rearr is not None:
            pending_rearr["reused_slots"] = int(m_reused.group(1))
            if m_reused.group(2):
                pending_rearr["total_slots"] = int(m_reused.group(2))

        if (not is_profile) and (m_done := _RE_REARR_DONE.search(raw_line)):
            dur_s = float(m_done.group(1))
            if pending_rearr is None:
                pending_rearr = {
                    "trigger_elapsed_s": round(max(0.0, el - dur_s), 3),
                    "reused_slots": None,
                    "total_slots": None,
                    "commit_expected_self_pct": None,
                    "commit_expected_same_sw_pct": None,
                    "commit_expected_cross_sw_pct": None,
                }
            pending_rearr["finish_elapsed_s"] = round(el, 3)
            pending_rearr["stall_ms"] = round(dur_s * 1e3, 2)
            pending_rearr["phase"] = _phase_of(pending_rearr["trigger_elapsed_s"])
            if m_reused := _RE_REUSED_SLOTS.search(raw_line):
                pending_rearr["reused_slots"] = int(m_reused.group(1))
                if m_reused.group(2):
                    pending_rearr["total_slots"] = int(m_reused.group(2))
            # Only keep events occurring during or overlapping the timed benchmark [0, 3T]
            if (
                pending_rearr["finish_elapsed_s"] >= 0.0
                and pending_rearr["trigger_elapsed_s"] <= 3.0 * phase_duration_s
            ):
                rebalance_events.append(pending_rearr)
            pending_rearr = None
            continue

        m_tel = _RE_MCCL_TEL.search(raw_line)
        if m_tel and el >= 0.0:
            self_pct = float(m_tel.group(3))
            same_pct = float(m_tel.group(4))
            cross_pct = float(m_tel.group(5))
            # Skip idle/dummy DP-sync telemetry windows with zero routed tokens
            if (self_pct + same_pct + cross_pct) > 0.0:
                mccl_samples.append(
                    {
                        "elapsed_s": round(el, 3),
                        "calls": int(m_tel.group(1)),
                        "win_tok": int(m_tel.group(2)),
                        "self_gpu_pct": self_pct,
                        "same_sw_pct": same_pct,
                        "cross_sw_pct": cross_pct,
                        "wire_same_sw": int(m_tel.group(6)),
                        "wire_cross_sw": int(m_tel.group(7)),
                        "cross_wire_pct": float(m_tel.group(8)),
                        "avg_remote_ranks": float(m_tel.group(9)),
                    }
                )
            continue

        m_bal = _RE_EPLB_BAL.search(raw_line)
        if m_bal and el >= 0.0:
            avg_tok = float(m_bal.group(2))
            if avg_tok > 0.0:
                bal_samples.append(
                    {
                        "elapsed_s": round(el, 3),
                        "eplb_step": int(m_bal.group(1)),
                        "avg_tokens": avg_tok,
                        "max_tokens": int(m_bal.group(3)),
                        "balancedness": float(m_bal.group(4)),
                    }
                )

    # Correlate each rebalance event with nearest pre/post MCCL telemetry samples
    for idx, ev in enumerate(rebalance_events):
        ev["event_idx"] = idx
        t_trig = ev["trigger_elapsed_s"]
        t_fin = ev["finish_elapsed_s"]
        before = [s for s in mccl_samples if s["elapsed_s"] <= t_trig]
        after = [s for s in mccl_samples if s["elapsed_s"] >= t_fin]
        ev["cross_sw_assign_before_pct"] = before[-1]["cross_sw_pct"] if before else None
        ev["cross_sw_assign_after_pct"] = after[0]["cross_sw_pct"] if after else None
        ev["cross_wire_before_pct"] = before[-1]["cross_wire_pct"] if before else None
        ev["cross_wire_after_pct"] = after[0]["cross_wire_pct"] if after else None

    return {
        "rebalance_events": rebalance_events,
        "mccl_samples": mccl_samples,
        "balancedness_samples": bal_samples,
    }


# ---------------------------------------------------------------------------
# Time-Series Window Aggregator & Self-Healing Recovery Analyzer
# ---------------------------------------------------------------------------


def _pct_or_none(vals: list[float], q: float) -> float | None:
    return round(float(np.percentile(vals, q)), 3) if vals else None


def aggregate_timeseries_windows(
    variant: str,
    records: list[RequestRecord],
    log_telemetry: dict[str, Any],
    phase_duration_s: float,
    window_s: float,
    phase3_mode: str = "mixed",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Bucket requests, streamed tokens, and vLLM telemetry into ``window_s`` slices."""
    total_s = 3.0 * phase_duration_s
    num_windows = max(1, int(math.ceil(total_s / window_s)))
    phase_names = [
        "phase1_code_math",
        "phase2_zh_en",
        "phase3_mixed" if phase3_mode == "mixed" else "phase3_return_code_math",
    ]

    def _phase_of_center(center_s: float) -> str:
        if center_s < phase_duration_s:
            return phase_names[0]
        if center_s < 2.0 * phase_duration_s:
            return phase_names[1]
        return phase_names[2]

    win_completed = [0] * num_windows
    win_failed = [0] * num_windows
    win_out_tokens = [0] * num_windows
    win_ttfts: list[list[float]] = [[] for _ in range(num_windows)]
    win_itls: list[list[float]] = [[] for _ in range(num_windows)]

    for r in records:
        end_w = min(num_windows - 1, max(0, int(r.end_elapsed_s // window_s)))
        if r.ok:
            win_completed[end_w] += 1
            ft_w = min(num_windows - 1, max(0, int(r.first_token_elapsed_s // window_s)))
            win_ttfts[ft_w].append(r.ttft_ms)
            if r.token_events:
                for tev in r.token_events:
                    tw = min(num_windows - 1, max(0, int(tev.elapsed_s // window_s)))
                    win_out_tokens[tw] += 1
                    if tev.itl_ms is not None:
                        win_itls[tw].append(tev.itl_ms)
            else:
                win_out_tokens[end_w] += r.completion_tokens
        else:
            win_failed[end_w] += 1

    mccl_samples = log_telemetry.get("mccl_samples", [])
    bal_samples = log_telemetry.get("balancedness_samples", [])
    # Prefer busy EPLB steps (>= 100 avg tokens) if available, otherwise keep all
    busy_bal = [b for b in bal_samples if b["avg_tokens"] >= 100.0]
    eff_bal = busy_bal if busy_bal else bal_samples
    rebal_events = log_telemetry.get("rebalance_events", [])

    ts_rows: list[dict[str, Any]] = []
    last_mccl: dict[str, float] | None = None

    for w_idx in range(num_windows):
        w_start = w_idx * window_s
        w_end = min((w_idx + 1) * window_s, total_s)
        w_dur = max(w_end - w_start, 1e-6)
        w_center = 0.5 * (w_start + w_end)

        w_mccl = [s for s in mccl_samples if w_start <= s["elapsed_s"] < w_end]
        if w_mccl:
            cur_mccl = {
                "self_gpu_pct": round(float(np.mean([s["self_gpu_pct"] for s in w_mccl])), 3),
                "same_sw_pct": round(float(np.mean([s["same_sw_pct"] for s in w_mccl])), 3),
                "cross_sw_pct": round(float(np.mean([s["cross_sw_pct"] for s in w_mccl])), 3),
                "cross_wire_pct": round(float(np.mean([s["cross_wire_pct"] for s in w_mccl])), 3),
                "avg_remote_ranks": round(float(np.mean([s["avg_remote_ranks"] for s in w_mccl])), 3),
            }
            last_mccl = cur_mccl
        else:
            cur_mccl = last_mccl

        w_bal = [b["balancedness"] for b in eff_bal if w_start <= b["elapsed_s"] < w_end]
        w_rebal = [
            ev
            for ev in rebal_events
            if ev["trigger_elapsed_s"] < w_end and ev["finish_elapsed_s"] >= w_start
        ]
        rebal_stall = round(sum(float(ev["stall_ms"]) for ev in w_rebal), 2) if w_rebal else 0.0

        row = {
            "variant": variant,
            "window_idx": w_idx,
            "phase": _phase_of_center(w_center),
            "elapsed_s": round(w_center, 3),
            "window_start_s": round(w_start, 3),
            "window_end_s": round(w_end, 3),
            "completed_requests": win_completed[w_idx],
            "failed_requests": win_failed[w_idx],
            "output_tokens": win_out_tokens[w_idx],
            "output_tok_s": round(win_out_tokens[w_idx] / w_dur, 2),
            "ttft_p50_ms": _pct_or_none(win_ttfts[w_idx], 50),
            "ttft_p95_ms": _pct_or_none(win_ttfts[w_idx], 95),
            "ttft_p99_ms": _pct_or_none(win_ttfts[w_idx], 99),
            "itl_p50_ms": _pct_or_none(win_itls[w_idx], 50),
            "itl_p95_ms": _pct_or_none(win_itls[w_idx], 95),
            "itl_p99_ms": _pct_or_none(win_itls[w_idx], 99),
            "rebalance_in_window": int(len(w_rebal) > 0),
            "rebalance_stall_ms": rebal_stall,
            "mccl_self_gpu_pct": cur_mccl["self_gpu_pct"] if cur_mccl else None,
            "mccl_same_sw_pct": cur_mccl["same_sw_pct"] if cur_mccl else None,
            "mccl_cross_sw_pct": cur_mccl["cross_sw_pct"] if cur_mccl else None,
            "mccl_cross_wire_pct": cur_mccl["cross_wire_pct"] if cur_mccl else None,
            "mccl_avg_remote_ranks": cur_mccl["avg_remote_ranks"] if cur_mccl else None,
            "eplb_balancedness": round(float(np.mean(w_bal)), 4) if w_bal else None,
            "telemetry_samples": len(w_mccl),
        }
        ts_rows.append(row)

    # Enrich rebalance events with the overlapping window's TTFT/ITL P99 spikes
    enriched_events: list[dict[str, Any]] = []
    for ev in rebal_events:
        ov_wins = [
            r
            for r in ts_rows
            if r["window_start_s"] <= ev["finish_elapsed_s"] and r["window_end_s"] >= ev["trigger_elapsed_s"]
        ]
        ov_itl = [r["itl_p99_ms"] for r in ov_wins if r["itl_p99_ms"] is not None]
        ov_ttft = [r["ttft_p99_ms"] for r in ov_wins if r["ttft_p99_ms"] is not None]
        enriched_events.append(
            {
                "variant": variant,
                "event_idx": ev["event_idx"],
                "phase": ev["phase"],
                "trigger_elapsed_s": ev["trigger_elapsed_s"],
                "finish_elapsed_s": ev["finish_elapsed_s"],
                "stall_ms": ev["stall_ms"],
                "reused_slots": ev["reused_slots"],
                "commit_expected_self_pct": ev["commit_expected_self_pct"],
                "commit_expected_same_sw_pct": ev["commit_expected_same_sw_pct"],
                "commit_expected_cross_sw_pct": ev["commit_expected_cross_sw_pct"],
                "cross_sw_assign_before_pct": ev["cross_sw_assign_before_pct"],
                "cross_sw_assign_after_pct": ev["cross_sw_assign_after_pct"],
                "cross_wire_before_pct": ev["cross_wire_before_pct"],
                "cross_wire_after_pct": ev["cross_wire_after_pct"],
                "window_itl_p99_ms": max(ov_itl) if ov_itl else None,
                "window_ttft_p99_ms": max(ov_ttft) if ov_ttft else None,
            }
        )

    return ts_rows, enriched_events


def _compute_phase_recovery_time_s(
    phase_rows: list[dict[str, Any]],
    phase_start_s: float,
    cross_sw_tol_pct: float = 2.0,
) -> float | None:
    """Measure seconds from ``phase_start_s`` until cross-switch % reaches phase steady state."""
    tel_rows = [r for r in phase_rows if r["mccl_cross_sw_pct"] is not None]
    if len(tel_rows) < 2:
        return None
    tail = tel_rows[-max(1, min(3, len(tel_rows) // 2)) :]
    steady_cross = float(np.median([r["mccl_cross_sw_pct"] for r in tail]))

    # Find first window where cross_sw_pct <= steady_cross + tol and stays converged afterward
    for i, row in enumerate(tel_rows):
        if row["mccl_cross_sw_pct"] <= steady_cross + cross_sw_tol_pct:
            rest = tel_rows[i:]
            if all(r["mccl_cross_sw_pct"] <= steady_cross + cross_sw_tol_pct * 1.5 for r in rest):
                return round(max(0.0, float(row["window_end_s"]) - phase_start_s), 2)
    return None


def summarize_variant_drift(
    variant: str,
    records: list[RequestRecord],
    ts_rows: list[dict[str, Any]],
    rebal_events: list[dict[str, Any]],
    phase_duration_s: float,
    phase3_mode: str = "mixed",
) -> dict[str, Any]:
    """Compute per-phase and overall self-healing & latency summary for one variant."""
    ok_recs = [r for r in records if r.ok]
    all_ttfts = [r.ttft_ms for r in ok_recs]
    all_itls = [tev.itl_ms for r in ok_recs for tev in r.token_events if tev.itl_ms is not None]

    rebal_wins = [r for r in ts_rows if r["rebalance_in_window"] == 1]
    steady_wins = [r for r in ts_rows if r["rebalance_in_window"] == 0]

    def _mean_nonnull(rows: list[dict[str, Any]], key: str) -> float | None:
        vals = [float(r[key]) for r in rows if r[key] is not None]
        return round(float(np.mean(vals)), 3) if vals else None

    def _max_nonnull(rows: list[dict[str, Any]], key: str) -> float | None:
        vals = [float(r[key]) for r in rows if r[key] is not None]
        return round(float(max(vals)), 3) if vals else None

    phase_names = [
        "phase1_code_math",
        "phase2_zh_en",
        "phase3_mixed" if phase3_mode == "mixed" else "phase3_return_code_math",
    ]
    per_phase: dict[str, Any] = {}
    for p_idx, p_name in enumerate(phase_names):
        p_recs = [r for r in ok_recs if r.phase_idx == p_idx]
        p_rows = [r for r in ts_rows if r["phase"] == p_name]
        p_ttfts = [r.ttft_ms for r in p_recs]
        p_itls = [tev.itl_ms for r in p_recs for tev in r.token_events if tev.itl_ms is not None]
        p_rebals = [ev for ev in rebal_events if ev["phase"] == p_name]
        per_phase[p_name] = {
            "completed_requests": len(p_recs),
            "mean_output_tok_s": _mean_nonnull(p_rows, "output_tok_s"),
            "ttft_p50_ms": _pct_or_none(p_ttfts, 50),
            "ttft_p95_ms": _pct_or_none(p_ttfts, 95),
            "ttft_p99_ms": _pct_or_none(p_ttfts, 99),
            "itl_p50_ms": _pct_or_none(p_itls, 50),
            "itl_p95_ms": _pct_or_none(p_itls, 95),
            "itl_p99_ms": _pct_or_none(p_itls, 99),
            "mccl_cross_sw_pct_mean": _mean_nonnull(p_rows, "mccl_cross_sw_pct"),
            "mccl_cross_wire_pct_mean": _mean_nonnull(p_rows, "mccl_cross_wire_pct"),
            "eplb_balancedness_mean": _mean_nonnull(p_rows, "eplb_balancedness"),
            "rebalance_count": len(p_rebals),
            "rebalance_stall_mean_ms": (
                round(float(np.mean([e["stall_ms"] for e in p_rebals])), 2) if p_rebals else None
            ),
            "recovery_time_to_steady_s": _compute_phase_recovery_time_s(
                p_rows, phase_start_s=p_idx * phase_duration_s
            ),
        }

    stalls = [float(ev["stall_ms"]) for ev in rebal_events if ev["stall_ms"] is not None]
    reused_vals = [int(ev["reused_slots"]) for ev in rebal_events if ev["reused_slots"] is not None]

    return {
        "variant": variant,
        "total_requests": len(records),
        "completed_requests": len(ok_recs),
        "failed_requests": len(records) - len(ok_recs),
        "total_output_tokens": sum(r.completion_tokens for r in ok_recs),
        "mean_output_tok_s": _mean_nonnull(ts_rows, "output_tok_s"),
        "ttft_p50_ms": _pct_or_none(all_ttfts, 50),
        "ttft_p95_ms": _pct_or_none(all_ttfts, 95),
        "ttft_p99_ms": _pct_or_none(all_ttfts, 99),
        "itl_p50_ms": _pct_or_none(all_itls, 50),
        "itl_p95_ms": _pct_or_none(all_itls, 95),
        "itl_p99_ms": _pct_or_none(all_itls, 99),
        "mccl_self_gpu_pct_mean": _mean_nonnull(ts_rows, "mccl_self_gpu_pct"),
        "mccl_same_sw_pct_mean": _mean_nonnull(ts_rows, "mccl_same_sw_pct"),
        "mccl_cross_sw_pct_mean": _mean_nonnull(ts_rows, "mccl_cross_sw_pct"),
        "mccl_cross_wire_pct_mean": _mean_nonnull(ts_rows, "mccl_cross_wire_pct"),
        "eplb_balancedness_mean": _mean_nonnull(ts_rows, "eplb_balancedness"),
        "rebalance_count": len(rebal_events),
        "rebalance_stall_mean_ms": round(float(np.mean(stalls)), 2) if stalls else None,
        "rebalance_stall_max_ms": round(float(max(stalls)), 2) if stalls else None,
        "rebalance_stall_total_s": round(sum(stalls) * 1e-3, 3),
        "reused_slots_mean": round(float(np.mean(reused_vals)), 2) if reused_vals else None,
        "rebalance_window_itl_p99_max_ms": _max_nonnull(rebal_wins, "itl_p99_ms"),
        "steady_window_itl_p99_mean_ms": _mean_nonnull(steady_wins, "itl_p99_ms"),
        "rebalance_window_ttft_p99_max_ms": _max_nonnull(rebal_wins, "ttft_p99_ms"),
        "steady_window_ttft_p99_mean_ms": _mean_nonnull(steady_wins, "ttft_p99_ms"),
        "sample_outputs": {
            p_name: next(
                (r.sample_text for r in ok_recs if r.phase_idx == p_idx and r.sample_text),
                "",
            )
            for p_idx, p_name in enumerate(phase_names)
        },
        "per_phase": per_phase,
    }


# ---------------------------------------------------------------------------
# Safe PID-Tracked Patched vLLM 0.29.1.musa Server Lifecycle (--launch-server)
# ---------------------------------------------------------------------------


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


def _cleanup_vllm_server_safely(proc: subprocess.Popen[Any] | None, timeout_s: int = 45) -> None:
    """Shut down tracked vLLM server process group safely (never calls pkill -f)."""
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

    # Sweep only explicit orphaned vLLM worker tokens (never sshd / bash / self)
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
                    "EngineCore_DP",
                    "ApiServer_",
                    "Worker_DP",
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
    raise TimeoutError(f"vllm serve did not pass /health within {timeout_s}s")


def launch_vllm_server(
    variant: str,
    spec: dict[str, Any],
    model_path: str,
    served_model: str,
    port: int,
    log_path: str,
    tuned_dir: str,
    mccl_log_every: int = 240,
    gpu_mem_util: float = 0.72,
    max_model_len: int = 4096,
) -> subprocess.Popen[Any]:
    """Launch patched 8-GPU vLLM 0.29.1.musa server matching Phase 2 conventions."""
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    env = os.environ.copy()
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
        "8",
        "--enable-expert-parallel",
        "--all2all-backend",
        spec["all2all_backend"],
        "--enforce-eager",
        "--gpu-memory-utilization",
        str(gpu_mem_util),
        "--max-model-len",
        str(int(max_model_len)),
        "--dtype",
        "bfloat16",
        "--no-enable-prefix-caching",
    ]
    if spec["enable_eplb"]:
        cmd.append("--enable-eplb")
        cmd.extend(["--eplb-config", json.dumps(spec["eplb_config"])])

    log_f = open(log_path, "w", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=(os.name == "posix"),
        )
    finally:
        log_f.close()
    print(f"[LAUNCH] {variant} pid={proc.pid} port={port} log={log_path}", flush=True)
    return proc


# ---------------------------------------------------------------------------
# Built-in Local Mock SSE Server (--mock-smoke) for Zero-GPU CI & Unit Tests
# ---------------------------------------------------------------------------


class LocalMockVllmServer:
    """In-process asyncio HTTP/1.1 streaming SSE mock server emitting vLLM-format logs."""

    def __init__(self, variant: str, log_path: str, phase_duration_s: float) -> None:
        self.variant = variant
        self.log_path = log_path
        self.phase_duration_s = float(phase_duration_s)
        self._server: asyncio.AbstractServer | None = None
        self.port: int = 0
        self._log_task: asyncio.Task[Any] | None = None
        self._t0_perf: float = 0.0
        self._pause_until: float = 0.0
        self._calls: int = 0

    async def start(self) -> int:
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        sock = self._server.sockets[0]
        self.port = int(sock.getsockname()[1])
        self._t0_perf = time.perf_counter()
        self._log_task = asyncio.create_task(self._emit_vllm_logs())
        return self.port

    async def stop(self) -> None:
        if self._log_task is not None:
            self._log_task.cancel()
            try:
                await self._log_task
            except asyncio.CancelledError:
                pass
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _emit_vllm_logs(self) -> None:
        is_topo = "topo" in self.variant
        stall_s = 0.18 if is_topo else 0.30
        step = 100
        rebal_times = [
            0.55 * self.phase_duration_s,
            1.45 * self.phase_duration_s,
            2.45 * self.phase_duration_s,
        ]
        next_rebal = 0
        with open(self.log_path, "w", encoding="utf-8") as f:
            while True:
                await asyncio.sleep(0.35)
                el = time.perf_counter() - self._t0_perf
                self._calls += 240
                step += 24
                ts_str = _dt.datetime.now().strftime("%m-%d %H:%M:%S")
                # Emit realistic pre/post drift cross-switch behavior
                if next_rebal < len(rebal_times) and el >= rebal_times[next_rebal]:
                    self._pause_until = time.perf_counter() + stall_s
                    f.write(
                        f"(Worker_DP0_EP0 pid=9999) INFO {ts_str} [t=+{el:.3f}s] "
                        f"[eplb_state.py:801] Rearranging experts sync mode ...\n"
                    )
                    f.flush()
                    await asyncio.sleep(stall_s)
                    el_fin = time.perf_counter() - self._t0_perf
                    ts_fin = _dt.datetime.now().strftime("%m-%d %H:%M:%S")
                    exp_cross = 39.4 if is_topo else 50.1
                    f.write(
                        f"(Worker_DP0_EP0 pid=9999) INFO {ts_fin} [t=+{el_fin:.3f}s] "
                        f"[eplb_state.py:1438] [EPLB Commit] use_source_aware_lut={is_topo} "
                        f"expected routing (rank 0): self_gpu=15.62% same_switch_peer="
                        f"{100.0 - 15.62 - exp_cross:.2f}% cross_switch={exp_cross:.2f}%\n"
                    )
                    f.write(
                        f"(Worker_DP0_EP0 pid=9999) INFO {ts_fin} [t=+{el_fin:.3f}s] "
                        f"[eplb_state.py:964] Rearranged experts   in {stall_s:.2f} s.\n"
                    )
                    f.flush()
                    next_rebal += 1
                    continue

                # Determine current cross-switch & balancedness based on phase & rebalance state
                in_shock = (
                    (self.phase_duration_s <= el < rebal_times[1])
                    or (2.0 * self.phase_duration_s <= el < rebal_times[2])
                )
                if is_topo:
                    cross_sw = 37.5 if in_shock else 27.8
                    cross_wire = 48.0 if in_shock else 41.5
                    self_gpu = 17.5 if in_shock else 21.2
                    bal = 0.62 if in_shock else 0.76
                else:
                    cross_sw = 51.2 if in_shock else 48.9
                    cross_wire = 57.4 if in_shock else 55.6
                    self_gpu = 12.6
                    bal = 0.59 if in_shock else 0.72
                same_sw = 100.0 - self_gpu - cross_sw
                f.write(
                    f"(Worker_DP0_EP0 pid=9999) INFO {ts_str} [t=+{el:.3f}s] "
                    f"[mccl_all2all.py:209] [McclAll2All Telemetry calls={self._calls} win_tok=4096] "
                    f"assign(self={self_gpu:.2f}% same_sw={same_sw:.2f}% cross_sw={cross_sw:.2f}%) "
                    f"wire_dedup(same_sw=4200 cross_sw={int(4200*cross_wire/(100-cross_wire))} "
                    f"cross_wire={cross_wire:.2f}% avg_remote_ranks=4.15/7)\n"
                )
                f.write(
                    f"(Worker_DP0_EP0 pid=9999) INFO {ts_str} [t=+{el:.3f}s] "
                    f"[eplb_state.py:650] EPLB step: {step} for model mock: "
                    f"avg_tokens=2048.00, max_tokens=2900, balancedness={bal:.4f}, "
                    f"steps until the next rearrangement: 12\n"
                )
                f.flush()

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

            headers = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Transfer-Encoding: chunked\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            writer.write(headers)
            await writer.drain()

            def _chunk(s: str) -> bytes:
                b = s.encode("utf-8")
                return f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n"

            for tok_i in range(max_tokens):
                now = time.perf_counter()
                if now < self._pause_until:
                    await asyncio.sleep(self._pause_until - now)
                else:
                    await asyncio.sleep(0.015)
                ev_obj: dict[str, Any] = {"choices": [{"index": 0, "text": f" t{tok_i}"}]}
                if tok_i == max_tokens - 1:
                    ev_obj["usage"] = {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": max_tokens,
                    }
                writer.write(_chunk(f"data: {json.dumps(ev_obj)}\n\n"))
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
# CSV / JSON Output Helpers & Main Driver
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Part 2B: 15-Minute Continuous Online Domain-Drift Benchmark on vLLM 0.29.1.musa"
    )
    p.add_argument(
        "--variants",
        nargs="+",
        default=["vllm_mccl_default_eplb", "vllm_mccl_topo_eplb"],
        choices=["vllm_mccl_no_eplb", "vllm_mccl_default_eplb", "vllm_mccl_topo_eplb"],
    )
    p.add_argument("--launch-server", action="store_true", help="Auto launch & cleanly stop 8-GPU vLLM per variant")
    p.add_argument("--mock-smoke", action="store_true", help="Run end-to-end against local in-process mock SSE server")
    p.add_argument("--base-url", default="http://127.0.0.1:8000", help="Target vLLM URL when not using --launch-server")
    p.add_argument("--server-log", default=None, help="Existing vLLM log path when not using --launch-server")
    p.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    p.add_argument("--served-model", default="Qwen3-30B-A3B")
    p.add_argument("--tuned-dir", default=DEFAULT_TUNED_DIR)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--phase-duration-s", type=float, default=300.0, help="Duration per phase (300s -> 15 min total)")
    p.add_argument("--phase3-mode", default="mixed", choices=["mixed", "return_a"])
    p.add_argument("--window-s", type=float, default=15.0, help="Telemetry aggregation window in seconds")
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--in-tokens", type=int, default=1024)
    p.add_argument("--out-tokens", type=int, default=128)
    p.add_argument("--warmup-requests", type=int, default=16)
    p.add_argument("--eplb-window-size", type=int, default=512)
    p.add_argument("--eplb-step-interval", type=int, default=192)
    p.add_argument("--num-redundant-experts", type=int, default=32)
    p.add_argument("--mccl-log-every", type=int, default=240)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.72)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--http-backend", default="auto", choices=["auto", "aiohttp", "stdlib"])
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output-dir", default="results/s4000_8gpu/phase3_drift")
    return p.parse_args(argv)


async def async_main(args: argparse.Namespace) -> dict[str, Any]:
    if args.mock_smoke:
        args.phase_duration_s = min(args.phase_duration_s, 2.5)
        args.window_s = min(args.window_s, 1.25)
        args.concurrency = min(args.concurrency, 4)
        args.in_tokens = min(args.in_tokens, 64)
        args.out_tokens = min(args.out_tokens, 6)
        args.warmup_requests = 2

    os.makedirs(args.output_dir, exist_ok=True)
    logs_dir = os.path.join(args.output_dir, "server_logs")
    os.makedirs(logs_dir, exist_ok=True)

    tokenizer = _SimpleFallbackTokenizer() if args.mock_smoke else load_tokenizer_or_fallback(args.model_path)
    generator = DriftWorkloadGenerator(
        phase_duration_s=args.phase_duration_s,
        target_in_tokens=args.in_tokens,
        phase3_mode=args.phase3_mode,
        seed=args.seed,
        tokenizer=tokenizer,
    )
    variant_specs = build_variant_specs(
        eplb_window_size=args.eplb_window_size,
        eplb_step_interval=args.eplb_step_interval,
        num_redundant_experts=args.num_redundant_experts,
    )

    all_ts_rows: list[dict[str, Any]] = []
    all_rebal_rows: list[dict[str, Any]] = []
    variant_summaries: dict[str, Any] = {}

    for variant in args.variants:
        print(
            f"\n{'='*76}\n[08 DRIFT] Variant={variant} | 3 phases x {args.phase_duration_s}s "
            f"(total={3*args.phase_duration_s:.1f}s) | window={args.window_s}s | "
            f"C={args.concurrency} | in={args.in_tokens} out={args.out_tokens}\n{'='*76}",
            flush=True,
        )
        proc: subprocess.Popen[Any] | None = None
        mock_srv: LocalMockVllmServer | None = None
        log_path = args.server_log or os.path.join(logs_dir, f"vllm_drift_{variant}.log")
        target_url = args.base_url

        try:
            if args.mock_smoke:
                log_path = os.path.join(logs_dir, f"mock_drift_{variant}.log")
                mock_srv = LocalMockVllmServer(variant, log_path, args.phase_duration_s)
                port = await mock_srv.start()
                target_url = f"http://127.0.0.1:{port}"
            elif args.launch_server:
                _cleanup_vllm_server_safely(None)
                log_path = os.path.join(logs_dir, f"vllm_drift_{variant}.log")
                proc = launch_vllm_server(
                    variant=variant,
                    spec=variant_specs[variant],
                    model_path=args.model_path,
                    served_model=args.served_model,
                    port=args.port,
                    log_path=log_path,
                    tuned_dir=args.tuned_dir,
                    mccl_log_every=args.mccl_log_every,
                    gpu_mem_util=args.gpu_memory_utilization,
                    max_model_len=args.max_model_len,
                )
                boot_s = _wait_server_health(proc, port=args.port, timeout_s=420)
                print(f"[08 DRIFT] {variant} server ready in {boot_s:.1f}s", flush=True)
                target_url = f"http://127.0.0.1:{args.port}"

            records, t0_epoch, wall_s = await run_continuous_drift_load(
                base_url=target_url,
                served_model=args.served_model,
                generator=generator,
                concurrency=args.concurrency,
                max_tokens=args.out_tokens,
                http_backend=args.http_backend,
                warmup_requests=args.warmup_requests,
                progress_interval_s=0.0 if args.mock_smoke else 30.0,
            )
            # Brief pause so final server log lines flush to disk
            await asyncio.sleep(0.5 if args.mock_smoke else 2.0)
        finally:
            if mock_srv is not None:
                await mock_srv.stop()
            if proc is not None:
                print(f"[08 DRIFT] Stopping {variant} server & waiting for 8 GPUs -> 0 MiB...", flush=True)
                _cleanup_vllm_server_safely(proc)

        log_text = ""
        if log_path and os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                log_text = f.read()

        log_tel = parse_vllm_drift_log(
            log_text=log_text,
            t0_epoch=t0_epoch,
            phase_duration_s=args.phase_duration_s,
            phase3_mode=args.phase3_mode,
        )
        ts_rows, rebal_rows = aggregate_timeseries_windows(
            variant=variant,
            records=records,
            log_telemetry=log_tel,
            phase_duration_s=args.phase_duration_s,
            window_s=args.window_s,
            phase3_mode=args.phase3_mode,
        )
        v_sum = summarize_variant_drift(
            variant=variant,
            records=records,
            ts_rows=ts_rows,
            rebal_events=rebal_rows,
            phase_duration_s=args.phase_duration_s,
            phase3_mode=args.phase3_mode,
        )
        v_sum["wall_s"] = round(wall_s, 3)
        v_sum["server_log_path"] = log_path

        all_ts_rows.extend(ts_rows)
        all_rebal_rows.extend(rebal_rows)
        variant_summaries[variant] = v_sum

        print(
            f"[08 DRIFT SUMMARY | {variant}] ok={v_sum['completed_requests']}/{v_sum['total_requests']} "
            f"| OutTok/s={v_sum['mean_output_tok_s']} | TTFT P99={v_sum['ttft_p99_ms']}ms "
            f"| ITL P99={v_sum['itl_p99_ms']}ms | CrossSW={v_sum['mccl_cross_sw_pct_mean']}% "
            f"| Rebalances={v_sum['rebalance_count']} (mean_stall={v_sum['rebalance_stall_mean_ms']}ms)",
            flush=True,
        )

    # Head-to-head comparison when both default_eplb and topo_eplb were run
    comparison: dict[str, Any] = {}
    if "vllm_mccl_default_eplb" in variant_summaries and "vllm_mccl_topo_eplb" in variant_summaries:
        d = variant_summaries["vllm_mccl_default_eplb"]
        t = variant_summaries["vllm_mccl_topo_eplb"]

        def _delta(a: float | None, b: float | None) -> float | None:
            if a is None or b is None:
                return None
            return round(b - a, 3)

        def _pct_change(base: float | None, new: float | None) -> float | None:
            if base is None or new is None or base == 0:
                return None
            return round(100.0 * (new - base) / base, 2)

        comparison = {
            "baseline": "vllm_mccl_default_eplb",
            "candidate": "vllm_mccl_topo_eplb",
            "output_tok_s_pct_change": _pct_change(d["mean_output_tok_s"], t["mean_output_tok_s"]),
            "cross_sw_assign_pct_delta": _delta(d["mccl_cross_sw_pct_mean"], t["mccl_cross_sw_pct_mean"]),
            "cross_wire_pct_delta": _delta(d["mccl_cross_wire_pct_mean"], t["mccl_cross_wire_pct_mean"]),
            "rebalance_stall_mean_ms_pct_change": _pct_change(
                d["rebalance_stall_mean_ms"], t["rebalance_stall_mean_ms"]
            ),
            "rebalance_window_itl_p99_pct_change": _pct_change(
                d["rebalance_window_itl_p99_max_ms"], t["rebalance_window_itl_p99_max_ms"]
            ),
            "itl_p99_ms_pct_change": _pct_change(d["itl_p99_ms"], t["itl_p99_ms"]),
            "ttft_p99_ms_pct_change": _pct_change(d["ttft_p99_ms"], t["ttft_p99_ms"]),
        }

    ts_csv = os.path.join(args.output_dir, "08_vllm_drift_timeseries.csv")
    rebal_csv = os.path.join(args.output_dir, "08_vllm_drift_rebalance_events.csv")
    sum_json = os.path.join(args.output_dir, "08_vllm_drift_summary.json")

    _write_csv(all_ts_rows, ts_csv)
    _write_csv(all_rebal_rows, rebal_csv)

    summary_doc = {
        "meta": {
            "mock_smoke": bool(args.mock_smoke),
            "variants": args.variants,
            "phase_duration_s": args.phase_duration_s,
            "total_duration_s": 3.0 * args.phase_duration_s,
            "phase3_mode": args.phase3_mode,
            "window_s": args.window_s,
            "concurrency": args.concurrency,
            "in_tokens": args.in_tokens,
            "out_tokens": args.out_tokens,
            "eplb_window_size": args.eplb_window_size,
            "eplb_step_interval": args.eplb_step_interval,
            "num_redundant_experts": args.num_redundant_experts,
            "seed": args.seed,
            "timeseries_csv": ts_csv,
            "rebalance_events_csv": rebal_csv,
        },
        "variants": variant_summaries,
        "comparison_topo_vs_default": comparison,
    }
    with open(sum_json, "w", encoding="utf-8") as f:
        json.dump(summary_doc, f, indent=2, ensure_ascii=False)

    print(f"\n[08 DONE] Saved drift curve artifacts -> {args.output_dir}", flush=True)
    return summary_doc


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
