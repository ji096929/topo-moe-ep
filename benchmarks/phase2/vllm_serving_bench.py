#!/usr/bin/env python3
"""B1: Authentic 4-Domain Async SSE Serving Benchmark Client for vLLM 0.29.1.musa."""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import subprocess
import sys
import time
from typing import Any

import aiohttp
import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, "/root/topo-moe-ep/src")
from topo_moe_ep.workload_builder import DOMAIN_CORPORA

DOMAINS = ("code", "math", "zh", "en")

QUALITY_PROMPTS = [
    (
        "zh_systems",
        "请用简洁专业的技术语言解释：在双 PCIe 5.0 Switch 拓扑的 8 卡 GPU 节点上部署 MoE 专家并行（EP=8）时，"
        "为什么跨 Switch 的 All-to-All 通信会成为主要性能瓶颈？列出两条最有效的优化手段。\n答：",
    ),
    (
        "en_math",
        "Prove concisely why the Total Variation distance TV(d, t) = sum_s max(d_s - t_s, 0) is a lower bound "
        "on the cross-domain routing fraction when mapping domain demand d to replica shares t under uniform replica load.\nProof:\n",
    ),
    (
        "python_code",
        "Complete the following Python function that computes the P50, P90, and P99 percentiles of a list of latencies in milliseconds:\n\n"
        "```python\n"
        "import numpy as np\n\n"
        "def summarize_latencies(latencies_ms: list[float]) -> dict[str, float]:\n",
    ),
]


def query_gpu_mem_mib() -> list[int]:
    try:
        out = subprocess.check_output(
            ["mthreads-gmi", "--query-gpu=memory.used", "--format=csv,noheader"],
            text=True,
            timeout=5,
        )
        vals = []
        for line in out.strip().splitlines():
            line = line.strip().split()[0].replace(",", "")
            vals.append(int(float(line)))
        return vals
    except Exception:
        return []


def build_four_domain_prompts(
    tokenizer: Any,
    num_prompts: int,
    target_in_tokens: int,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Build deterministic, unique 4-domain prompts hitting exact target_in_tokens."""
    rng = np.random.default_rng(seed)
    prompts: list[dict[str, Any]] = []
    # Pre-encode corpus snippets per domain for fast exact-length assembly
    dom_snippet_ids: dict[str, list[list[int]]] = {}
    for dom in DOMAINS:
        dom_snippet_ids[dom] = [
            tokenizer.encode(txt, add_special_tokens=False)
            for txt in DOMAIN_CORPORA[dom]
        ]

    for i in range(num_prompts):
        dom = DOMAINS[i % len(DOMAINS)]
        header = (
            f"[BenchmarkReq #{i:04d} | Domain={dom} | Seed={seed + i * 17}] "
            f"Read the following {dom} technical context carefully and continue with a detailed technical analysis:\n\n"
        )
        ids = tokenizer.encode(header, add_special_tokens=False)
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
        # Re-verify actual encoded length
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


async def run_single_completion(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt_text: str,
    max_tokens: int,
    ignore_eos: bool,
    sem: asyncio.Semaphore,
    req_id: int,
    domain: str,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "prompt": prompt_text,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": ignore_eos,
    }
    async with sem:
        t_start = time.perf_counter()
        ttft_s: float | None = None
        last_tok_t: float | None = None
        itls_ms: list[float] = []
        chunks_text: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        error_msg = None

        try:
            async with session.post(url, json=payload) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    error_msg = f"HTTP {resp.status}: {body[:200]}"
                else:
                    async for raw_line in resp.content:
                        line = raw_line.decode("utf-8", errors="ignore").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            obj = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if obj.get("usage"):
                            prompt_tokens = int(obj["usage"].get("prompt_tokens", prompt_tokens))
                            completion_tokens = int(
                                obj["usage"].get("completion_tokens", completion_tokens)
                            )
                        choices = obj.get("choices") or []
                        if choices:
                            txt = choices[0].get("text", "")
                            if txt:
                                now = time.perf_counter()
                                if ttft_s is None:
                                    ttft_s = now - t_start
                                else:
                                    assert last_tok_t is not None
                                    itls_ms.append((now - last_tok_t) * 1e3)
                                last_tok_t = now
                                chunks_text.append(txt)
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"

        t_end = time.perf_counter()
        e2el_ms = (t_end - t_start) * 1e3
        ttft_ms = (ttft_s * 1e3) if ttft_s is not None else e2el_ms
        n_out = completion_tokens if completion_tokens > 0 else len(chunks_text)
        tpot_ms = (e2el_ms - ttft_ms) / max(n_out - 1, 1) if n_out > 1 else 0.0

        return {
            "req_id": req_id,
            "domain": domain,
            "ok": error_msg is None and n_out > 0,
            "error": error_msg,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": n_out,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "e2el_ms": e2el_ms,
            "itls_ms": itls_ms,
            "text": "".join(chunks_text) if not ignore_eos else "",
        }


async def run_batch(
    base_url: str,
    model: str,
    prompts: list[dict[str, Any]],
    max_tokens: int,
    concurrency: int,
    ignore_eos: bool = True,
) -> tuple[list[dict[str, Any]], float, int]:
    url = base_url.rstrip("/") + "/v1/completions"
    timeout = aiohttp.ClientTimeout(total=600)
    connector = aiohttp.TCPConnector(limit=max(concurrency * 2, 256))
    sem = asyncio.Semaphore(concurrency)
    peak_mem_mib = 0

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        t0 = time.perf_counter()
        tasks = [
            asyncio.create_task(
                run_single_completion(
                    session=session,
                    url=url,
                    model=model,
                    prompt_text=p["prompt"],
                    max_tokens=max_tokens,
                    ignore_eos=ignore_eos,
                    sem=sem,
                    req_id=p["req_id"],
                    domain=p["domain"],
                )
            )
            for p in prompts
        ]
        # Sample GPU memory once mid-flight
        async def _mem_poller():
            nonlocal peak_mem_mib
            while True:
                mems = query_gpu_mem_mib()
                if mems:
                    peak_mem_mib = max(peak_mem_mib, max(mems))
                await asyncio.sleep(2.0)

        poller = asyncio.create_task(_mem_poller())
        try:
            results = await asyncio.gather(*tasks)
        finally:
            poller.cancel()
        wall_s = time.perf_counter() - t0
    return results, wall_s, peak_mem_mib


def pct(arr: list[float], q: float) -> float:
    return float(np.percentile(arr, q)) if arr else 0.0


def summarize_run(
    config_tag: str,
    profile_name: str,
    concurrency: int,
    target_in: int,
    target_out: int,
    results: list[dict[str, Any]],
    wall_s: float,
    peak_mem_mib: int,
    all2all_backend: str,
) -> dict[str, Any]:
    ok_res = [r for r in results if r["ok"]]
    failed = len(results) - len(ok_res)
    ttfts = [r["ttft_ms"] for r in ok_res]
    tpots = [r["tpot_ms"] for r in ok_res]
    e2els = [r["e2el_ms"] for r in ok_res]
    itls = [x for r in ok_res for x in r["itls_ms"]]

    total_in = sum(r["prompt_tokens"] for r in ok_res)
    total_out = sum(r["completion_tokens"] for r in ok_res)
    req_tps = len(ok_res) / wall_s if wall_s > 0 else 0.0
    out_tps = total_out / wall_s if wall_s > 0 else 0.0
    tot_tps = (total_in + total_out) / wall_s if wall_s > 0 else 0.0

    return {
        "config_tag": config_tag,
        "profile": profile_name,
        "all2all_backend": all2all_backend,
        "concurrency": concurrency,
        "target_in_tokens": target_in,
        "target_out_tokens": target_out,
        "num_requests": len(results),
        "completed_requests": len(ok_res),
        "failed_requests": failed,
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": total_in,
        "total_output_tokens": total_out,
        "req_throughput_rps": round(req_tps, 3),
        "output_throughput_tps": round(out_tps, 2),
        "total_throughput_tps": round(tot_tps, 2),
        "ttft_mean_ms": round(float(np.mean(ttfts)) if ttfts else 0.0, 2),
        "ttft_p50_ms": round(pct(ttfts, 50), 2),
        "ttft_p90_ms": round(pct(ttfts, 90), 2),
        "ttft_p99_ms": round(pct(ttfts, 99), 2),
        "tpot_mean_ms": round(float(np.mean(tpots)) if tpots else 0.0, 2),
        "tpot_p50_ms": round(pct(tpots, 50), 2),
        "tpot_p90_ms": round(pct(tpots, 90), 2),
        "tpot_p99_ms": round(pct(tpots, 99), 2),
        "itl_mean_ms": round(float(np.mean(itls)) if itls else 0.0, 2),
        "itl_p50_ms": round(pct(itls, 50), 2),
        "itl_p90_ms": round(pct(itls, 90), 2),
        "itl_p99_ms": round(pct(itls, 99), 2),
        "e2el_mean_ms": round(float(np.mean(e2els)) if e2els else 0.0, 2),
        "e2el_p99_ms": round(pct(e2els, 99), 2),
        "peak_gpu_mem_gib": round(peak_mem_mib / 1024.0, 2),
    }


async def async_main(args: argparse.Namespace) -> None:
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    # 1. Sample quality check (3 authentic multilingual / math / code prompts)
    quality_samples: list[dict[str, Any]] = []
    if args.sample_quality:
        q_prompts = [
            {"req_id": idx, "domain": tag, "prompt": txt}
            for idx, (tag, txt) in enumerate(QUALITY_PROMPTS)
        ]
        q_res, _, _ = await run_batch(
            args.base_url, args.served_model, q_prompts, max_tokens=96, concurrency=3, ignore_eos=False
        )
        print(f"\n=== [{args.config_tag}] QUALITY VERIFICATION (3 SAMPLES) ===", flush=True)
        for r in q_res:
            snippet = r["text"].replace("\n", " ")[:180]
            print(f"  [{r['domain']}] ok={r['ok']} out_toks={r['completion_tokens']} | {snippet}", flush=True)
            quality_samples.append(
                {
                    "domain": r["domain"],
                    "ok": r["ok"],
                    "completion_tokens": r["completion_tokens"],
                    "output_text": r["text"],
                }
            )

    # 2. Warmup to trigger real EPLB statistics & online rebalancing
    if args.warmup_requests > 0:
        print(
            f"\n=== [{args.config_tag}] WARMUP ({args.warmup_requests} requests, in=512, out={args.warmup_out_tokens}, conc={args.warmup_conc}) ===",
            flush=True,
        )
        w_prompts = build_four_domain_prompts(tokenizer, args.warmup_requests, 512, seed=999)
        w_res, w_wall, _ = await run_batch(
            args.base_url,
            args.served_model,
            w_prompts,
            max_tokens=args.warmup_out_tokens,
            concurrency=args.warmup_conc,
            ignore_eos=True,
        )
        w_ok = sum(1 for r in w_res if r["ok"])
        print(f"  Warmup done: {w_ok}/{len(w_res)} ok in {w_wall:.2f}s", flush=True)
        # Brief pause so any async EPLB transfer finishes cleanly before timed runs
        await asyncio.sleep(3.0)

    # Parse optional per-concurrency prompt counts like "16:32 64:64 128:128"
    def parse_conc_map(spec: list[str] | None, default_concs: list[int], default_n: int) -> list[tuple[int, int]]:
        if not spec:
            return [(c, default_n) for c in default_concs]
        pairs = []
        for item in spec:
            c_s, n_s = item.split(":")
            pairs.append((int(c_s), int(n_s)))
        return pairs

    decode_plan = parse_conc_map(args.conc_prompts, args.concurrencies, args.num_prompts)
    prefill_plan = parse_conc_map(args.prefill_conc_prompts, args.concurrencies, args.prefill_num_prompts)

    # 3. Timed benchmark profiles
    records: list[dict[str, Any]] = []
    profiles = [("decode_balanced_1024x128", args.in_tokens, args.out_tokens, decode_plan)]
    if args.include_prefill_heavy:
        profiles.append(("prefill_heavy_1536x32", 1536, 32, prefill_plan))

    for prof_name, in_toks, out_toks, plan in profiles:
        max_n = max(n for _, n in plan)
        all_prompts = build_four_domain_prompts(tokenizer, max_n, in_toks, seed=2026)
        for conc, n_req in plan:
            prompts = all_prompts[:n_req]
            res, wall_s, peak_mib = await run_batch(
                args.base_url,
                args.served_model,
                prompts,
                max_tokens=out_toks,
                concurrency=conc,
                ignore_eos=True,
            )
            rec = summarize_run(
                config_tag=args.config_tag,
                profile_name=prof_name,
                concurrency=conc,
                target_in=in_toks,
                target_out=out_toks,
                results=res,
                wall_s=wall_s,
                peak_mem_mib=peak_mib,
                all2all_backend=args.all2all_backend,
            )
            records.append(rec)
            print(
                f"  [{args.config_tag} | {prof_name} | C={conc:>3}] "
                f"ok={rec['completed_requests']}/{rec['num_requests']} "
                f"Req/s={rec['req_throughput_rps']:5.2f} OutTok/s={rec['output_throughput_tps']:7.1f} "
                f"TotTok/s={rec['total_throughput_tps']:8.1f} | "
                f"TTFT(m/p99)={rec['ttft_mean_ms']:6.1f}/{rec['ttft_p99_ms']:6.1f}ms "
                f"TPOT(m/p99)={rec['tpot_mean_ms']:5.2f}/{rec['tpot_p99_ms']:5.2f}ms "
                f"ITL(p99)={rec['itl_p99_ms']:5.2f}ms E2EL(p99)={rec['e2el_p99_ms']:7.1f}ms "
                f"VRAM={rec['peak_gpu_mem_gib']:.2f}GiB",
                flush=True,
            )

    # Save / append results
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    existing: dict[str, Any] = {"runs": [], "quality_samples": {}}
    if os.path.exists(args.out_json):
        with open(args.out_json, "r", encoding="utf-8") as f:
            existing = json.load(f)
    # Remove any prior runs with the exact same config_tag (clean overwrite on retry)
    existing["runs"] = [r for r in existing.get("runs", []) if r.get("config_tag") != args.config_tag]
    existing["runs"].extend(records)
    if quality_samples:
        existing.setdefault("quality_samples", {})[args.config_tag] = quality_samples
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)

    out_csv = args.out_json.replace(".json", ".csv")
    if existing["runs"]:
        fields = list(existing["runs"][0].keys())
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(existing["runs"])
    print(f"\nSaved {len(records)} benchmark rows -> {args.out_json} & {out_csv}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8123")
    p.add_argument("--model-path", default="/dev/shm/models/Qwen3-30B-A3B")
    p.add_argument("--served-model", default="Qwen3-30B-A3B")
    p.add_argument("--config-tag", required=True)
    p.add_argument("--all2all-backend", default="allgather_reducescatter")
    p.add_argument("--warmup-requests", type=int, default=32)
    p.add_argument("--warmup-out-tokens", type=int, default=160)
    p.add_argument("--warmup-conc", type=int, default=32)
    p.add_argument("--num-prompts", type=int, default=256)
    p.add_argument("--prefill-num-prompts", type=int, default=192)
    p.add_argument("--conc-prompts", nargs="+", default=None)
    p.add_argument("--prefill-conc-prompts", nargs="+", default=None)
    p.add_argument("--in-tokens", type=int, default=1024)
    p.add_argument("--out-tokens", type=int, default=128)
    p.add_argument("--concurrencies", nargs="+", type=int, default=[16, 64, 128])
    p.add_argument("--include-prefill-heavy", action="store_true")
    p.add_argument("--sample-quality", action="store_true")
    p.add_argument(
        "--out-json",
        default="/root/autodl-tmp/s4000_project/phase2_results/csv/vllm_serving_bench.json",
    )
    args = p.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
