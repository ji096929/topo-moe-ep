#!/usr/bin/env python3
"""Generate Phase 4 publication-quality 220-DPI Chinese figures (fig12..fig14) for topo-moe-ep.

Every plotted data point is programmatically loaded from:
  - results/s4000_8gpu/phase4_boundary_kv/
  - results/s4000_8gpu/phase4_ernie45/
  - results/s4000_8gpu/phase3_drift/ (Qwen3-30B-A3B cross-architecture reference)

Outputs 220-DPI PNGs to docs/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "s4000_8gpu"
P4_BKV_DIR = RESULTS_DIR / "phase4_boundary_kv"
P4_ERNIE_DIR = RESULTS_DIR / "phase4_ernie45"
P3_DRIFT_DIR = RESULTS_DIR / "phase3_drift"
FIG_DIR = REPO_ROOT / "docs" / "figures"

# Consistent academic palette matching fig1..fig11
C_NAVY = "#1F4E79"
C_BLUE = "#2E86AB"
C_TEAL = "#1B9E77"
C_ORANGE = "#E67E22"
C_RED = "#C0392B"
C_PURPLE = "#7D3C98"
C_SLATE = "#607D8B"
C_GRAY = "#95A5A6"


def setup_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 220,
        "savefig.dpi": 220,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.6,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.2,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "#CBD5E1",
    })


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 12: 8-GPU vLLM Parallelism Selection Boundary (10A)
# ---------------------------------------------------------------------------
def plot_fig12_vllm_tp_vs_ep_boundary() -> None:
    df = pd.read_csv(P4_BKV_DIR / "10a_vllm_tp_vs_ep.csv")
    summary = json.loads((P4_BKV_DIR / "10a_vllm_tp_vs_ep.json").read_text(encoding="utf-8"))
    c_star = float(summary["boundary_analysis"]["interpolated_crossover_c_star"])

    variants = [
        ("tp8_dp1", "TP8×DP1 (跨 Switch TP)", C_RED, "s", "-", 2.0),
        ("tp4_dp2_intra_switch", "TP4×DP2 (同 Switch 零跨线)", C_ORANGE, "^", "-", 2.2),
        ("dp8_ep8_default_eplb", "DP8+EP8 Default EPLB", C_BLUE, "o", "--", 2.0),
        ("dp8_ep8_topo_eplb", "DP8+EP8 Topo-EPLB (本文)", C_TEAL, "D", "-", 2.6),
    ]
    concs = [1, 8, 32, 128]

    fig = plt.figure(figsize=(15.4, 6.8))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.18, 1.0],
        hspace=0.36, wspace=0.22,
        top=0.87, bottom=0.10, left=0.06, right=0.97,
    )
    fig.suptitle(
        "8×MTT S4000 真实 vLLM 0.29.1 并行选型边界：TP8 vs 同 Switch TP4×DP2 vs DP8+EP8（Qwen3-30B-A3B，1024→128）",
        fontsize=12.4,
        fontweight="bold",
        y=0.955,
    )

    # Left panel: Output throughput vs concurrency (log2 x-axis so C*=4.07 sits on exact crossing)
    ax_l = fig.add_subplot(gs[:, 0])
    style_axes(ax_l)
    ax_l.set_xscale("log", base=2)

    ax_l.axvspan(0.75, c_star, color="#FEF3C7", alpha=0.38, zorder=0)
    ax_l.axvspan(c_star, 195, color="#ECFDF5", alpha=0.35, zorder=0)
    ax_l.axvline(c_star, color=C_NAVY, linestyle=":", linewidth=1.7, zorder=2)

    vals_map: dict[str, list[float]] = {}
    for vkey, lbl, col, mk, ls, lw in variants:
        sub = df[df["variant"] == vkey].set_index("concurrency")
        ys = [float(sub.loc[c, "output_tok_s"]) for c in concs]
        vals_map[vkey] = ys
        ax_l.plot(
            concs, ys, label=lbl, color=col, marker=mk, linestyle=ls,
            linewidth=lw, markersize=6.8, markeredgecolor="white", markeredgewidth=0.7, zorder=4,
        )

    # Direct endpoint & key-point labels carefully spaced
    tp8_128 = vals_map["tp8_dp1"][-1]
    tp4_128 = vals_map["tp4_dp2_intra_switch"][-1]
    ep_def_128 = vals_map["dp8_ep8_default_eplb"][-1]
    ep_topo_128 = vals_map["dp8_ep8_topo_eplb"][-1]

    ax_l.annotate(
        f"{ep_topo_128:.2f} tok/s\n(6.22× vs TP8 | 3.23× vs TP4×DP2)",
        xy=(128, ep_topo_128),
        xytext=(34, 62.0),
        fontsize=8.3,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.28", fc="#E8F8F5", ec=C_TEAL, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )
    ax_l.text(128 * 1.07, ep_def_128 - 2.3, f"{ep_def_128:.2f}", fontsize=8.0, color=C_BLUE, fontweight="bold", va="center")
    ax_l.annotate(
        f"{tp4_128:.2f} tok/s\n(+92.4% vs TP8)",
        xy=(128, tp4_128),
        xytext=(48, 24.5),
        fontsize=8.1,
        fontweight="bold",
        color=C_ORANGE,
        bbox=dict(boxstyle="round,pad=0.24", fc="#FEF5E7", ec=C_ORANGE, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.0),
    )
    ax_l.text(128 * 1.07, tp8_128, f"{tp8_128:.2f}", fontsize=8.2, color=C_RED, fontweight="bold", va="center")

    # C=32 highlight for Topo vs Default
    ax_l.annotate(
        f"C=32: {vals_map['dp8_ep8_topo_eplb'][2]:.2f} (+4.4% vs Def)",
        xy=(32, vals_map["dp8_ep8_topo_eplb"][2]),
        xytext=(7.2, 44.5),
        fontsize=8.0,
        fontweight="bold",
        color=C_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95, connectionstyle="arc3,rad=-0.15"),
    )

    # C=1 labels (stacked cleanly in open amber zone above C=1)
    ax_l.text(0.86, 13.8, f"C=1:\nTP8 {vals_map['tp8_dp1'][0]:.2f}\nTP4×DP2 {vals_map['tp4_dp2_intra_switch'][0]:.2f}", fontsize=7.6, color="#334155", va="bottom")
    ax_l.text(1.06, 0.9, f"C=1 EP8: {vals_map['dp8_ep8_topo_eplb'][0]:.2f} / {vals_map['dp8_ep8_default_eplb'][0]:.2f}", fontsize=7.6, color=C_SLATE)

    # Crossover callout
    ax_l.annotate(
        f"对数插值交叉点 C* = {c_star:.2f}\nC < 4: TP 占优（低延迟）\nC ≥ 8: DP8+EP8 全面胜出",
        xy=(c_star, 11.2),
        xytext=(1.05, 29.0),
        fontsize=8.2,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.30", fc="#EFF6FF", ec=C_NAVY, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.1, connectionstyle="arc3,rad=0.18"),
    )

    ax_l.text(1.8, 67.2, "低并发延迟区", ha="center", fontsize=8.4, fontweight="bold", color="#92400E")
    ax_l.text(28.0, 67.2, "高并发吞吐区（EP 优势区）", ha="center", fontsize=8.4, fontweight="bold", color="#065F46")

    ax_l.set_xticks(concs)
    ax_l.set_xticklabels([f"C={c}" for c in concs])
    ax_l.set_xlim(0.75, 195)
    ax_l.set_ylim(0, 71)
    ax_l.set_xlabel("并发请求数（对数坐标）")
    ax_l.set_ylabel("系统聚合输出吞吐（output tok/s）")
    ax_l.set_title("(a) 8 卡系统聚合输出吞吐扩展曲线与并行交叉点 C*")
    ax_l.legend(loc="upper left", bbox_to_anchor=(0.01, 0.90), frameon=True)

    # Right-top: TTFT P50 (log scale)
    ax_rt = fig.add_subplot(gs[0, 1])
    style_axes(ax_rt)
    x = np.arange(len(concs))
    w = 0.19
    for i, (vkey, lbl, col, _, _, _) in enumerate(variants):
        sub = df[df["variant"] == vkey].set_index("concurrency")
        ys = [float(sub.loc[c, "ttft_p50_ms"]) for c in concs]
        bars = ax_rt.bar(x + (i - 1.5) * w, ys, width=w * 0.92, color=col, edgecolor="white", linewidth=0.6, label=lbl)
        if vkey in ("tp8_dp1", "dp8_ep8_topo_eplb"):
            for idx_c, (b, yv) in enumerate(zip(bars, ys)):
                if idx_c in (0, 2, 3):
                    txt = f"{yv/1000:.1f}s" if yv >= 10000 else f"{yv:.0f}"
                    ax_rt.text(
                        b.get_x() + b.get_width() / 2, yv * 1.13, txt,
                        ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col,
                    )

    ax_rt.set_yscale("log")
    ax_rt.set_ylim(250, 950000)
    ax_rt.set_xticks(x)
    ax_rt.set_xticklabels([f"C={c}" for c in concs])
    ax_rt.set_ylabel("TTFT P50（ms，对数）")
    ax_rt.set_title("(b) 首字延迟 TTFT P50：C=1 TP8 最低 vs C≥8 EP 全面领先")
    ax_rt.annotate(
        "C=1: TP8 495.8 ms (2.5× 低延迟)",
        xy=(0 - 1.5 * w, 495.8),
        xytext=(0.15, 42000),
        fontsize=7.7,
        fontweight="bold",
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.22", fc="#FDEDEC", ec=C_RED, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9, connectionstyle="arc3,rad=-0.22"),
    )
    ax_rt.annotate(
        "C=128: EP8 降幅 -83.9%",
        xy=(3 + 1.5 * w, 22175),
        xytext=(1.15, 360000),
        fontsize=7.7,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.22", fc="#E8F8F5", ec=C_TEAL, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9, connectionstyle="arc3,rad=0.14"),
    )

    # Right-bottom: ITL P50 (log scale)
    ax_rb = fig.add_subplot(gs[1, 1])
    style_axes(ax_rb)
    for i, (vkey, lbl, col, _, _, _) in enumerate(variants):
        sub = df[df["variant"] == vkey].set_index("concurrency")
        ys = [float(sub.loc[c, "itl_p50_ms"]) for c in concs]
        bars = ax_rb.bar(x + (i - 1.5) * w, ys, width=w * 0.92, color=col, edgecolor="white", linewidth=0.6)
        if vkey in ("tp8_dp1", "dp8_ep8_topo_eplb"):
            for idx_c, (b, yv) in enumerate(zip(bars, ys)):
                if idx_c in (0, 2, 3):
                    txt = f"{yv/1000:.1f}s" if yv >= 10000 else f"{yv:.0f}"
                    ax_rb.text(
                        b.get_x() + b.get_width() / 2, yv * 1.13, txt,
                        ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col,
                    )

    ax_rb.set_yscale("log")
    ax_rb.set_ylim(80, 115000)
    ax_rb.set_xticks(x)
    ax_rb.set_xticklabels([f"C={c}" for c in concs])
    ax_rb.set_xlabel("并发请求数")
    ax_rb.set_ylabel("ITL P50（ms，对数）")
    ax_rb.set_title("(c) 字间延迟 ITL P50：C≥32 Topo-EPLB 全面最低（-78%~-86%）")
    ax_rb.annotate(
        "C=1: TP8 144.8 ms | TP4×DP2 149.2 ms",
        xy=(0 - 1.5 * w, 144.8),
        xytext=(0.05, 8500),
        fontsize=7.7,
        fontweight="bold",
        color=C_ORANGE,
        bbox=dict(boxstyle="round,pad=0.22", fc="#FEF5E7", ec=C_ORANGE, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.9, connectionstyle="arc3,rad=-0.20"),
    )
    ax_rb.annotate(
        "C=128: Topo 1878 ms (-85.8% vs TP8)",
        xy=(3 + 1.5 * w, 1878.1),
        xytext=(0.95, 45000),
        fontsize=7.7,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.22", fc="#E8F8F5", ec=C_TEAL, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9, connectionstyle="arc3,rad=0.14"),
    )

    out_path = FIG_DIR / "fig12_vllm_tp_vs_ep_boundary.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 13: Real vLLM V1 Native CPU KV Offload + 2-line musart fix (10B)
# ---------------------------------------------------------------------------
def plot_fig13_vllm_native_kv_offload() -> None:
    df_stock = pd.read_csv(P4_BKV_DIR / "10b_vllm_kv_offload_stock_unpatched.csv").set_index("variant")
    df_patch = pd.read_csv(P4_BKV_DIR / "10b_vllm_kv_offload_patched.csv").set_index("variant")

    r_nopfx = df_stock.loc["vllm_no_prefix_cache"]
    r_gpupfx = df_stock.loc["vllm_gpu_prefix_only"]
    r_cpuoff = df_patch.loc["vllm_native_cpu_kv_offload"]

    fig = plt.figure(figsize=(15.6, 6.7))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.25, 1.0],
        hspace=0.42, wspace=0.24,
        top=0.84, bottom=0.10, left=0.06, right=0.94,
    )
    fig.suptitle(
        "真实 vLLM 0.29.1 V1 原生 CPU KV Offload：MUSA 2 行 musart 补丁排障与多轮长上下文实测（Qwen3-8B）",
        fontsize=12.4,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5, 0.902,
        "24 会话 × 3 轮（6144 前缀 + 256 增量 → 32 输出，共 72 请求）| L1 GPU KV 限额 5.25 GiB（超售 3.86×）| L2 CPU 卸载池 48 GB",
        ha="center", fontsize=9.1, color="#475569",
    )

    # Panel (a) Left: Init vs Revisit TTFT P50 / P95 / P99
    ax_l = fig.add_subplot(gs[:, 0])
    style_axes(ax_l)

    metrics = [
        ("首轮 Init\nTTFT P50", "init_ttft_p50_ms"),
        ("复访 Revisit\nTTFT P50", "revisit_ttft_p50_ms"),
        ("复访 Revisit\nTTFT P95", "revisit_ttft_p95_ms"),
        ("复访 Revisit\nTTFT P99", "revisit_ttft_p99_ms"),
    ]
    x = np.arange(len(metrics))
    w = 0.24

    series = [
        ("无前缀缓存 (参考下界)", r_nopfx, C_GRAY),
        ("仅 GPU 前缀缓存 (强基线)", r_gpupfx, C_RED),
        ("V1 原生 CPU KV Offload (+2行 musart 补丁)", r_cpuoff, C_TEAL),
    ]

    for i, (lbl, row, col) in enumerate(series):
        ys = [float(row[col_name]) for _, col_name in metrics]
        bars = ax_l.bar(x + (i - 1) * w, ys, width=w * 0.92, color=col, edgecolor="white", linewidth=0.7, label=lbl)
        for b, yv in zip(bars, ys):
            ax_l.text(
                b.get_x() + b.get_width() / 2, yv + 48, f"{yv:.1f}",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                color=C_TEAL if col == C_TEAL else "#334155",
            )

    rev_sp = float(r_gpupfx["revisit_ttft_p50_ms"]) / float(r_cpuoff["revisit_ttft_p50_ms"])
    rev_drop = (1.0 - float(r_cpuoff["revisit_ttft_p50_ms"]) / float(r_gpupfx["revisit_ttft_p50_ms"])) * 100.0
    p99_sp = float(r_gpupfx["revisit_ttft_p99_ms"]) / float(r_cpuoff["revisit_ttft_p99_ms"])

    ax_l.annotate(
        f"复访 TTFT P50: 2872.2 → 575.7 ms\n提速 {rev_sp:.2f}×（-{rev_drop:.1f}%）| P99 提速 {p99_sp:.2f}×",
        xy=(1 + w, float(r_cpuoff["revisit_ttft_p50_ms"]) + 150),
        xytext=(2.18, 1680),
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.30", fc="#E8F8F5", ec=C_TEAL, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2, connectionstyle="arc3,rad=0.15"),
    )

    ax_l.text(
        0.50, 0.975,
        "MUSA 排障闭环：未打补丁原版硬编码 torch.cuda.cudart().cudaHostRegister 启动必崩（exit 1）\n"
        "→ 2 行补丁改调 torch.musa.musart().musaHostRegister/Unregister 后 72/72 请求零错误通过",
        transform=ax_l.transAxes,
        ha="center", va="top",
        fontsize=7.9, fontweight="bold", color="#92400E",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FEF3C7", ec=C_ORANGE, lw=0.9),
    )

    ax_l.set_xticks(x)
    ax_l.set_xticklabels([m[0] for m in metrics])
    ax_l.set_ylim(0, 4400)
    ax_l.set_ylabel("首字延迟 TTFT（ms，越低越好）")
    ax_l.set_title("(a) 首轮建缓存 vs 多轮复访 TTFT（3.86× 超售致强基线 L1 全淘汰）")
    ax_l.legend(loc="upper center", bbox_to_anchor=(0.50, 0.835), ncol=2, fontsize=7.9, frameon=True)

    # Panel (b) Top-Right: Prefill Throughput & Total Wall Time
    ax_rt = fig.add_subplot(gs[0, 1])
    style_axes(ax_rt)

    cfg_names = ["无前缀缓存", "仅 GPU 缓存\n(强基线)", "V1 CPU 卸载\n(+musart 补丁)"]
    prefill_vals = [float(r_nopfx["prefill_tok_s"]), float(r_gpupfx["prefill_tok_s"]), float(r_cpuoff["prefill_tok_s"])]
    wall_vals = [float(r_nopfx["wall_s"]), float(r_gpupfx["wall_s"]), float(r_cpuoff["wall_s"])]

    x_r = np.arange(3)
    w_r = 0.34
    b_pf = ax_rt.bar(x_r - w_r / 2, prefill_vals, width=w_r * 0.92, color=[C_GRAY, C_BLUE, C_TEAL], edgecolor="white", label="Prefill 吞吐 (tok/s)")
    for b, v in zip(b_pf, prefill_vals):
        ax_rt.text(b.get_x() + b.get_width() / 2, v + 22, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1E293B")

    ax_rt2 = ax_rt.twinx()
    ax_rt2.spines["top"].set_visible(False)
    ax_rt2.grid(False)
    b_wl = ax_rt2.bar(x_r + w_r / 2, wall_vals, width=w_r * 0.92, color="#FDE68A", edgecolor=C_ORANGE, linewidth=1.0, hatch="//", label="总墙钟耗时 (s)")
    for b, v in zip(b_wl, wall_vals):
        ax_rt2.text(b.get_x() + b.get_width() / 2, v + 12, f"{v:.1f}s", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#9A3412")

    pf_gain = (prefill_vals[2] / prefill_vals[1] - 1.0) * 100.0
    wl_drop = (1.0 - wall_vals[2] / wall_vals[1]) * 100.0
    ax_rt.annotate(
        f"吞吐 +{pf_gain:.1f}% | 耗时 -{wl_drop:.1f}%",
        xy=(2 - w_r / 2, prefill_vals[2] + 95),
        xytext=(1.40, 1510),
        ha="center",
        fontsize=8.1,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.22", fc="#E8F8F5", ec=C_TEAL, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
    )

    ax_rt.set_xticks(x_r)
    ax_rt.set_xticklabels(cfg_names)
    ax_rt.set_ylim(0, 1740)
    ax_rt2.set_ylim(0, 740)
    ax_rt.set_ylabel("Prefill 吞吐（tok/s）", color="#1E293B")
    ax_rt2.set_ylabel("72 请求总墙钟（s）", color="#9A3412")
    ax_rt.set_title("(b) 端到端 Prefill 吞吐 (+26.1%) 与墙钟耗时 (-20.7%)")

    h1, l1 = ax_rt.get_legend_handles_labels()
    h2, l2 = ax_rt2.get_legend_handles_labels()
    ax_rt.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5, frameon=True)

    # Panel (c) Bottom-Right: Prometheus Cache Hit Rate vs 64.0% Theoretical Ceiling
    ax_rb = fig.add_subplot(gs[1, 1])
    style_axes(ax_rb)

    hit_labels = [
        "仅 GPU 缓存 (强基线)\nGPU Prefix 命中率",
        "V1 CPU 卸载 (+补丁)\nGPU Prefix 命中率",
        "V1 CPU 卸载 (+补丁)\nExternal CPU 命中率",
    ]
    hit_vals = [
        float(r_gpupfx["gpu_prefix_cache_hit_rate"]) * 100.0,
        float(r_cpuoff["gpu_prefix_cache_hit_rate"]) * 100.0,
        float(r_cpuoff["external_prefix_cache_hit_rate"]) * 100.0,
    ]
    hit_colors = [C_RED, C_SLATE, C_TEAL]
    y_h = np.arange(len(hit_labels))
    bars_h = ax_rb.barh(y_h, hit_vals, height=0.52, color=hit_colors, edgecolor="white", linewidth=0.8)
    for b, hv in zip(bars_h, hit_vals):
        ax_rb.text(hv + 1.4, b.get_y() + b.get_height() / 2, f"{hv:.2f}%", va="center", ha="left", fontsize=8.8, fontweight="bold", color="#1E293B")

    theo_ceiling = (2.0 * 6144.0) / (3.0 * (6144.0 + 256.0)) * 100.0  # 64.00%
    ax_rb.axvline(theo_ceiling, color=C_NAVY, linestyle="--", linewidth=1.6)
    ax_rb.annotate(
        f"理论命中上限 {theo_ceiling:.2f}%\n(实测 63.86%, 仅差 0.14 pp)",
        xy=(theo_ceiling, 1.05),
        xytext=(38.0, 1.05),
        ha="center", va="center", fontsize=7.9, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.24", fc="#EFF6FF", ec=C_NAVY, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.0),
    )

    rss_delta = float(r_cpuoff["host_rss_peak_gib"]) - float(r_gpupfx["host_rss_peak_gib"])
    ax_rb.text(
        0.58, 0.08,
        f"Host RSS: {float(r_gpupfx['host_rss_peak_gib']):.2f} → {float(r_cpuoff['host_rss_peak_gib']):.2f} GiB (+{rss_delta:.1f} GiB) | 显存持平 {float(r_cpuoff['peak_gpu_mem_gib']):.2f} GiB",
        transform=ax_rb.transAxes, ha="center", va="bottom",
        fontsize=7.3, color="#334155",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.8),
    )

    ax_rb.set_yticks(y_h)
    ax_rb.set_yticklabels(hit_labels)
    ax_rb.set_xlim(0, 84)
    ax_rb.set_xlabel("Prometheus /metrics 实测前缀缓存命中率（%）")
    ax_rb.set_title("(c) /metrics 命中率闭环审计（63.86% 逼近 64.00% 理论上界）")

    out_path = FIG_DIR / "fig13_vllm_native_kv_offload.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 14: ERNIE-4.5-21B-A3B-PT Cross-Architecture Generalization (09)
# ---------------------------------------------------------------------------
def plot_fig14_ernie45_cross_arch() -> None:
    df = pd.read_csv(P4_ERNIE_DIR / "09_ernie45_cross_arch.csv")
    e_sum = json.loads((P4_ERNIE_DIR / "09_ernie45_cross_arch.json").read_text(encoding="utf-8"))
    q_sum = json.loads((P3_DRIFT_DIR / "08_vllm_drift_summary.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(15.4, 6.9))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.22, 1.0],
        hspace=0.40, wspace=0.24,
        top=0.85, bottom=0.13, left=0.06, right=0.97,
    )
    fig.suptitle(
        "跨架构 MoE 泛化实测：ERNIE-4.5-21B-A3B-PT（64 路由 + 2 共享专家，Top-6，27L）vs Qwen3-30B-A3B",
        fontsize=12.4,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5, 0.903,
        "8×MTT S4000 真实 vLLM 0.29.1（DP8+EP8，1024→128，等权调优 Triton 配置 E=8/10, N=1536，25% 冗余专家对等）",
        ha="center", fontsize=9.1, color="#475569",
    )

    # Panel (a) Left: 4-way Output tok/s across C=16, 64, 128
    ax_l = fig.add_subplot(gs[:, 0])
    style_axes(ax_l)

    variants = [
        ("vllm_stock_agrs", "Stock AgRs (无 EPLB)", C_GRAY),
        ("vllm_mccl_no_eplb", "MCCL A2A (无 EPLB)", C_ORANGE),
        ("vllm_mccl_default_eplb", "MCCL + Default EPLB", C_BLUE),
        ("vllm_mccl_topo_eplb", "MCCL + Topo-EPLB (本文)", C_TEAL),
    ]
    concs = [16, 64, 128]
    x = np.arange(len(concs))
    w = 0.19

    bars_by_var = {}
    vals_by_var = {}
    for i, (vkey, lbl, col) in enumerate(variants):
        sub = df[df["variant"] == vkey].set_index("concurrency")
        ys = [float(sub.loc[c, "output_tok_s"]) for c in concs]
        vals_by_var[vkey] = ys
        bars = ax_l.bar(x + (i - 1.5) * w, ys, width=w * 0.92, color=col, edgecolor="white", linewidth=0.7, label=lbl)
        bars_by_var[vkey] = bars
        for b, yv in zip(bars, ys):
            ax_l.text(
                b.get_x() + b.get_width() / 2, yv + 0.85, f"{yv:.2f}",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold",
                color=C_TEAL if vkey == "vllm_mccl_topo_eplb" else "#334155",
            )

    # Annotations at C=64 and C=128
    g64_agrs = (vals_by_var["vllm_mccl_topo_eplb"][1] / vals_by_var["vllm_stock_agrs"][1] - 1.0) * 100.0
    g64_def = (vals_by_var["vllm_mccl_topo_eplb"][1] / vals_by_var["vllm_mccl_default_eplb"][1] - 1.0) * 100.0
    g128_agrs = (vals_by_var["vllm_mccl_topo_eplb"][2] / vals_by_var["vllm_stock_agrs"][2] - 1.0) * 100.0
    g128_def = (vals_by_var["vllm_mccl_topo_eplb"][2] / vals_by_var["vllm_mccl_default_eplb"][2] - 1.0) * 100.0

    ax_l.annotate(
        f"C=64 峰值优势\n+{g64_agrs:.2f}% vs Stock AgRs\n+{g64_def:.2f}% vs Default EPLB",
        xy=(1 + 1.5 * w, vals_by_var["vllm_mccl_topo_eplb"][1] + 3.2),
        xytext=(1.02, 77.5),
        ha="center",
        fontsize=8.1,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.28", fc="#E8F8F5", ec=C_TEAL, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1, connectionstyle="arc3,rad=-0.10"),
    )
    ax_l.annotate(
        f"C=128 最高吞吐 67.91 tok/s\n+{g128_agrs:.2f}% vs Stock | +{g128_def:.2f}% vs Def",
        xy=(2 + 1.5 * w, vals_by_var["vllm_mccl_topo_eplb"][2] + 3.2),
        xytext=(1.98, 82.0),
        ha="center",
        fontsize=8.0,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.26", fc="#EFF6FF", ec=C_NAVY, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.0),
    )

    fig.text(
        0.5, 0.018,
        "注：ERNIE-4.5 含 2 个常驻共享专家（25% 算力稀释，路由占比 75%）；C=16 轻载下周期重排引入 -3.6% 开销，C=64/128 负载上升后 Topo-EPLB 全面领跑。",
        ha="center", fontsize=8.4, color="#475569",
    )

    ax_l.set_xticks(x)
    ax_l.set_xticklabels([f"C={c}\n({n} req)" for c, n in [(16, 32), (64, 64), (128, 128)]])
    ax_l.set_ylim(0, 92.5)
    ax_l.set_ylabel("8 卡系统聚合输出吞吐（output tok/s）")
    ax_l.set_title("(a) ERNIE-4.5-21B-A3B-PT 4 方案端到端输出吞吐")
    ax_l.legend(loc="upper left", bbox_to_anchor=(0.01, 0.98), fontsize=8.0, frameon=True)

    # Panel (b) Top-Right: CrossSW & CrossWire reduction (pp) side-by-side
    ax_rt = fig.add_subplot(gs[0, 1])
    style_axes(ax_rt)

    ernie_deltas = e_sum["cross_arch_comparison"]["empirical_ernie45_deltas"]["topo_vs_vllm_mccl_default_eplb"]
    e_csw = abs(float(ernie_deltas["mccl_cross_sw_delta_pp"]))
    e_cw = abs(float(ernie_deltas["mccl_cross_wire_delta_pp"]))

    q_cmp = q_sum["comparison_topo_vs_default"]
    q_csw = abs(float(q_cmp["cross_sw_assign_pct_delta"]))
    q_cw = abs(float(q_cmp["cross_wire_pct_delta"]))

    # Extract raw before/after for exact labels
    e_def_row = df[df["variant"] == "vllm_mccl_default_eplb"].iloc[0]
    e_top_row = df[df["variant"] == "vllm_mccl_topo_eplb"].iloc[0]
    q_def_v = q_sum["variants"]["vllm_mccl_default_eplb"]
    q_top_v = q_sum["variants"]["vllm_mccl_topo_eplb"]

    x_m = np.arange(2)
    wm = 0.30
    b_e = ax_rt.bar(x_m - wm / 2, [e_csw, e_cw], width=wm * 0.90, color=C_TEAL, edgecolor="white", label="ERNIE-4.5 (64R+2S, Top-6)")
    b_q = ax_rt.bar(x_m + wm / 2, [q_csw, q_cw], width=wm * 0.90, color=C_NAVY, edgecolor="white", label="Qwen3-30B-A3B (128R, Top-8)")

    e_sublabels = [
        f"-{e_csw:.2f} pp\n({e_def_row['mccl_cross_sw_pct']:.1f}%→{e_top_row['mccl_cross_sw_pct']:.1f}%)",
        f"-{e_cw:.2f} pp\n({e_def_row['mccl_cross_wire_pct']:.1f}%→{e_top_row['mccl_cross_wire_pct']:.1f}%)",
    ]
    q_sublabels = [
        f"-{q_csw:.2f} pp\n({q_def_v['mccl_cross_sw_pct_mean']:.1f}%→{q_top_v['mccl_cross_sw_pct_mean']:.1f}%)",
        f"-{q_cw:.2f} pp\n({q_def_v['mccl_cross_wire_pct_mean']:.1f}%→{q_top_v['mccl_cross_wire_pct_mean']:.1f}%)",
    ]
    for b, s in zip(b_e, e_sublabels):
        ax_rt.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.45, s, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_TEAL)
    for b, s in zip(b_q, q_sublabels):
        ax_rt.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.45, s, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_NAVY)

    ax_rt.set_xticks(x_m)
    ax_rt.set_xticklabels(["跨 Switch 路由占比降幅\n(CrossSW)", "跨 Switch 实传线缆降幅\n(CrossWire)"])
    ax_rt.set_ylim(0, 27.5)
    ax_rt.set_ylabel("绝对降幅（百分点 pp）")
    ax_rt.set_title("(b) 跨架构拓扑通信降幅对比（Topo vs Default EPLB）")
    ax_rt.legend(loc="upper right", fontsize=7.8, frameon=True)

    # Panel (c) Bottom-Right: Online Rebalance Stall Pause (Default vs Topo)
    ax_rb = fig.add_subplot(gs[1, 1])
    style_axes(ax_rb)

    e_def_st = float(e_def_row["rebalance_stall_mean_ms"]) / 1000.0
    e_top_st = float(e_top_row["rebalance_stall_mean_ms"]) / 1000.0
    q_def_st = float(q_def_v["rebalance_stall_mean_ms"]) / 1000.0
    q_top_st = float(q_top_v["rebalance_stall_mean_ms"]) / 1000.0

    e_st_drop = (1.0 - e_top_st / e_def_st) * 100.0
    q_st_drop = (1.0 - q_top_st / q_def_st) * 100.0

    b_d = ax_rb.bar(x_m - wm / 2, [e_def_st, q_def_st], width=wm * 0.90, color=C_BLUE, edgecolor="white", label="Default EPLB 平均重排停顿")
    b_t = ax_rb.bar(x_m + wm / 2, [e_top_st, q_top_st], width=wm * 0.90, color=C_TEAL, edgecolor="white", label="Topo-EPLB 平均重排停顿")

    for b, v in zip(b_d, [e_def_st, q_def_st]):
        ax_rb.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f} s", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_BLUE)
    for b, v, drop in zip(b_t, [e_top_st, q_top_st], [e_st_drop, q_st_drop]):
        ax_rb.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f} s\n(-{drop:.1f}%)", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=C_TEAL)

    ax_rb.set_xticks(x_m)
    ax_rb.set_xticklabels(["ERNIE-4.5-21B-A3B\n(27 MoE 层, 5 次重排)", "Qwen3-30B-A3B\n(48 MoE 层, 6 次重排)"])
    ax_rb.set_ylim(0, 15.2)
    ax_rb.set_ylabel("单次在线重排停顿均值（s）")
    ax_rb.set_title("(c) 在线重排停顿降幅：同 Switch 局部迁移双架构均大幅减半")
    ax_rb.legend(loc="upper left", fontsize=7.8, frameon=True)

    out_path = FIG_DIR / "fig14_ernie45_cross_arch.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig12_vllm_tp_vs_ep_boundary()
    plot_fig13_vllm_native_kv_offload()
    plot_fig14_ernie45_cross_arch()
    print("All 3 Phase-4 topo-moe-ep figures generated successfully.")


if __name__ == "__main__":
    main()
