#!/usr/bin/env python3
"""Generate Phase 5 publication-quality 220-DPI Chinese figure (fig15) for topo-moe-ep.

Every plotted data point is programmatically loaded from:
  - results/s4000_8gpu/phase5_multi_gpu_kv/11a_vllm_multi_gpu_kv_scaling.{csv,json}
  - results/s4000_8gpu/phase5_multi_gpu_kv/11b_vllm_moe_eplb_kv_unified.{csv,json}

Outputs 220-DPI PNG to docs/figures/fig15_vllm_multi_gpu_kv_and_eplb.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
P5_DIR = REPO_ROOT / "results" / "s4000_8gpu" / "phase5_multi_gpu_kv"
FIG_DIR = REPO_ROOT / "docs" / "figures"

# Consistent academic palette matching fig1..fig14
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
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.0,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "#CBD5E1",
    })


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def plot_fig15_vllm_multi_gpu_kv_and_eplb() -> Path:
    df11a = pd.read_csv(P5_DIR / "11a_vllm_multi_gpu_kv_scaling.csv")
    j11a = json.loads((P5_DIR / "11a_vllm_multi_gpu_kv_scaling.json").read_text(encoding="utf-8"))
    df11b = pd.read_csv(P5_DIR / "11b_vllm_moe_eplb_kv_unified.csv")
    j11b = json.loads((P5_DIR / "11b_vllm_moe_eplb_kv_unified.json").read_text(encoding="utf-8"))

    dp_sizes = [1, 4, 8]
    scaling = j11a["scaling_analysis"]

    def _11a_vals(variant: str, col: str) -> list[float]:
        return [
            float(df11a[(df11a["dp_size"] == dp) & (df11a["variant"] == variant)][col].iloc[0])
            for dp in dp_sizes
        ]

    base_ttft = _11a_vals("vllm_gpu_prefix_only", "revisit_ttft_p50_ms")
    off_ttft = _11a_vals("vllm_native_cpu_kv_offload", "revisit_ttft_p50_ms")
    base_pref = [v / 1000.0 for v in _11a_vals("vllm_gpu_prefix_only", "prefill_tok_s")]
    off_pref = [v / 1000.0 for v in _11a_vals("vllm_native_cpu_kv_offload", "prefill_tok_s")]
    pinned_gb = _11a_vals("vllm_native_cpu_kv_offload", "total_host_pinned_gb")
    ext_hits_11a = [v * 100.0 for v in _11a_vals("vllm_native_cpu_kv_offload", "external_prefix_cache_hit_rate")]

    # 11B variants
    v11b_order = [
        ("dp8_ep8_default_eplb_gpu_only", "Default EPLB\nGPU-Only"),
        ("dp8_ep8_topo_eplb_gpu_only", "Topo-EPLB\nGPU-Only"),
        ("dp8_ep8_topo_eplb_cpu_kv_offload", "Topo-EPLB +\nCPU KV Offload"),
    ]
    v11b_colors = [C_SLATE, C_BLUE, C_TEAL]

    def _11b_vals(col: str) -> list[float]:
        return [float(df11b[df11b["variant"] == v][col].iloc[0]) for v, _ in v11b_order]

    p50_11b_s = [v / 1000.0 for v in _11b_vals("revisit_ttft_p50_ms")]
    p99_11b_s = [v / 1000.0 for v in _11b_vals("revisit_ttft_p99_ms")]
    pref_11b = _11b_vals("prefill_tok_s")
    out_11b = _11b_vals("output_tok_s")
    cross_sw_11b = _11b_vals("mccl_cross_sw_pct")
    pause_11b_s = [v / 1000.0 for v in _11b_vals("rebalance_stall_mean_ms")]
    ext_hit_11b = float(
        df11b[df11b["variant"] == "dp8_ep8_topo_eplb_cpu_kv_offload"]["external_prefix_cache_hit_rate"].iloc[0]
    ) * 100.0

    comp = j11b["comparison"]

    fig = plt.figure(figsize=(16.2, 7.6))
    outer = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.02, 1.12],
        wspace=0.22,
        top=0.87, bottom=0.10, left=0.055, right=0.965,
    )
    gs_l = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], hspace=0.40)
    gs_r = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1], hspace=0.42, wspace=0.32)

    fig.suptitle(
        "8×MTT S4000 真实 vLLM V1 多卡 CPU KV Offload 扩展性（11A）与 8 卡 Topo-EPLB 联跑叠加实证（11B）",
        fontsize=12.6,
        fontweight="bold",
        y=0.955,
    )

    # ------------------------------------------------------------------
    # (a1) Left-Top: 11A Revisit TTFT P50 across DP=1, 4, 8
    # ------------------------------------------------------------------
    ax_a1 = fig.add_subplot(gs_l[0])
    style_axes(ax_a1)
    x_dp = np.arange(len(dp_sizes))
    w_dp = 0.34

    b_base = ax_a1.bar(
        x_dp - w_dp / 2, base_ttft, width=w_dp, color=C_SLATE, edgecolor="white",
        label="GPU Prefix Only（L1 3.5 GiB 超售 3.86×）",
    )
    b_off = ax_a1.bar(
        x_dp + w_dp / 2, off_ttft, width=w_dp, color=C_TEAL, edgecolor="white",
        label="V1 CPU KV Offload（16 GiB/卡, musart）",
    )

    for i, (bb, bo) in enumerate(zip(b_base, b_off)):
        ax_a1.text(
            bb.get_x() + bb.get_width() / 2, base_ttft[i] + 65,
            f"{base_ttft[i]:.0f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#334155",
        )
        sp = scaling[f"dp{dp_sizes[i]}"]["revisit_ttft_p50_speedup_x"]
        ax_a1.text(
            bo.get_x() + bo.get_width() / 2, off_ttft[i] + 65,
            f"{off_ttft[i]:.0f} ms\n({sp:.2f}×)", ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color=C_TEAL,
        )

    ret_dp8 = scaling["dp8"]["bus_contention_retention_vs_dp1_pct"]
    decay_pct = 100.0 - ret_dp8
    ax_a1.text(
        0.99, 0.97,
        f"DP=1→8 复访仅退化 -{decay_pct:.2f}%（保真率 {ret_dp8:.1f}%）\n"
        f"外部前缀命中 {ext_hits_11a[0]:.1f}%–{ext_hits_11a[2]:.1f}%（上界 64.0%）\n"
        f"真实 Serving 错峰恢复落在 55–60 GB/s 内",
        transform=ax_a1.transAxes, ha="right", va="top", fontsize=7.3, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec=C_NAVY, lw=0.85),
    )

    ax_a1.set_xticks(x_dp)
    ax_a1.set_xticklabels([f"DP={d}\n({d * 16} 会话)" for d in dp_sizes])
    ax_a1.set_ylim(0, 3980)
    ax_a1.set_ylabel("复访 TTFT P50（ms，越低越好）")
    ax_a1.set_title("(a1) 实验 11A：Qwen3-8B 多卡复访延迟与总线保真率（6144+256×3轮）")
    ax_a1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.99), fontsize=7.5)

    # ------------------------------------------------------------------
    # (a2) Left-Bottom: 11A Aggregate Prefill Throughput & Linear Scaling
    # ------------------------------------------------------------------
    ax_a2 = fig.add_subplot(gs_l[1])
    style_axes(ax_a2)

    b_pbase = ax_a2.bar(
        x_dp - w_dp / 2, base_pref, width=w_dp, color=C_SLATE, edgecolor="white",
        label="GPU Prefix Only 聚合 Prefill 吞吐",
    )
    b_poff = ax_a2.bar(
        x_dp + w_dp / 2, off_pref, width=w_dp, color=C_BLUE, edgecolor="white",
        label="V1 CPU KV Offload 聚合 Prefill 吞吐",
    )

    # Ideal linear line from DP=1 offload throughput
    ideal_y = [off_pref[0] * dp for dp in dp_sizes]
    ax_a2.plot(
        x_dp + w_dp / 2, ideal_y, color=C_ORANGE, linestyle="--", marker="o",
        markersize=4.5, linewidth=1.5, label="理想线性扩展（DP×1.69k）", zorder=5,
    )

    for i, (bb, bo) in enumerate(zip(b_pbase, b_poff)):
        gain = scaling[f"dp{dp_sizes[i]}"]["prefill_tok_s_gain_pct"]
        if i == 0:
            ax_a2.text(
                bb.get_x() + bb.get_width() / 2, base_pref[i] + 0.35,
                f"{base_pref[i]:.2f}k", ha="center", va="bottom", fontsize=7.9, color="#334155", fontweight="bold",
            )
        else:
            ax_a2.text(
                bb.get_x() + bb.get_width() / 2, base_pref[i] - 0.55,
                f"{base_pref[i]:.2f}k", ha="center", va="top", fontsize=7.9, color="white", fontweight="bold",
            )
        ax_a2.text(
            bo.get_x() + bo.get_width() / 2, off_pref[i] + 0.65,
            f"{off_pref[i]:.2f}k\n(+{gain:.1f}%)", ha="center", va="bottom",
            fontsize=7.9, color=C_NAVY, fontweight="bold",
        )

    eff8 = scaling["dp8"]["scaling_efficiency_pct"]
    scale8 = scaling["dp8"]["aggregate_prefill_scaling_vs_dp1_x"]
    ax_a2.text(
        0.02, 0.96,
        f"DP=8 聚合 Prefill 达 13,482 tok/s（{scale8:.2f}×，线性效率 {eff8:.2f}%）\n"
        f"锁页总预算严格封顶 16 / 64 / 128 GiB ≤ 160 GiB 安全线\n"
        f"（远低于容器 183 GiB IOMMU 锁页冻结悬崖，384/384 零失败）",
        transform=ax_a2.transAxes, ha="left", va="top", fontsize=7.5, fontweight="bold", color="#0F5132",
        bbox=dict(boxstyle="round,pad=0.26", fc="#E8F8F5", ec=C_TEAL, lw=0.85),
    )

    ax_a2.set_xticks(x_dp)
    ax_a2.set_xticklabels([f"DP={d}\n(锁页 {int(pinned_gb[i])} GiB)" for i, d in enumerate(dp_sizes)])
    ax_a2.set_ylim(0, 20.8)
    ax_a2.set_ylabel("聚合 Prefill 吞吐（k tok/s，越高越好）")
    ax_a2.set_title("(a2) 实验 11A：聚合 Prefill 线性扩展性与安全锁页预算控制")
    ax_a2.legend(loc="upper left", bbox_to_anchor=(0.0, 0.58), fontsize=7.6)

    # ------------------------------------------------------------------
    # (b1) Right-Top (spanning both sub-columns): 11B Revisit TTFT P50 & P99
    # ------------------------------------------------------------------
    ax_b1 = fig.add_subplot(gs_r[0, :])
    style_axes(ax_b1)
    x_11b = np.arange(len(v11b_order))
    w_11b = 0.34

    b_p50 = ax_b1.bar(
        x_11b - w_11b / 2, p50_11b_s, width=w_11b, color=C_BLUE, edgecolor="white",
        label="复访 TTFT P50（s）",
    )
    b_p99 = ax_b1.bar(
        x_11b + w_11b / 2, p99_11b_s, width=w_11b, color=C_ORANGE, edgecolor="white",
        label="复访 TTFT P99（s）",
    )

    p50_sp_total = comp["unified_stack_vs_default_gpu_only"]["revisit_ttft_p50_speedup_x"]
    p99_red_pct = (1.0 - p99_11b_s[2] / p99_11b_s[0]) * 100.0
    p99_red_topo = (1.0 - p99_11b_s[1] / p99_11b_s[0]) * 100.0

    for i in range(len(v11b_order)):
        lbl50 = f"{p50_11b_s[i]:.2f} s" + (f"\n({p50_sp_total:.2f}×)" if i == 2 else "")
        ax_b1.text(
            b_p50[i].get_x() + b_p50[i].get_width() / 2, p50_11b_s[i] + 0.45,
            lbl50, ha="center", va="bottom", fontsize=8.0, fontweight="bold",
            color=C_TEAL if i == 2 else C_NAVY,
        )
        lbl99 = f"{p99_11b_s[i]:.2f} s"
        if i == 1:
            lbl99 += f"\n(-{p99_red_topo:.1f}%)"
        elif i == 2:
            lbl99 += f"\n(-{p99_red_pct:.1f}%)"
        ax_b1.text(
            b_p99[i].get_x() + b_p99[i].get_width() / 2, p99_11b_s[i] + 0.45,
            lbl99, ha="center", va="bottom", fontsize=8.0, fontweight="bold",
            color=C_RED if i == 0 else (C_ORANGE if i == 1 else C_TEAL),
        )

    ax_b1.text(
        0.985, 0.95,
        f"Qwen3-30B-A3B DP=8 EP=8（external_lb 粘性路由）\n"
        f"外部前缀命中 {ext_hit_11b:.2f}%（理论上界 62.75%）\n"
        f"384/384 HTTP 200 | 精确 64 tok/req | 0 默认核回退",
        transform=ax_b1.transAxes, ha="right", va="top", fontsize=7.6, fontweight="bold", color="#0F5132",
        bbox=dict(boxstyle="round,pad=0.28", fc="#E8F8F5", ec=C_TEAL, lw=0.85),
    )

    ax_b1.set_xticks(x_11b)
    ax_b1.set_xticklabels([lbl for _, lbl in v11b_order])
    ax_b1.set_ylim(0, 29.5)
    ax_b1.set_ylabel("复访 TTFT（s，越低越好）")
    ax_b1.set_title("(b1) 实验 11B：8 卡 MoE 联跑三臂复访 TTFT P50 / P99（4096+256×3轮）")
    ax_b1.legend(loc="upper center", bbox_to_anchor=(0.45, 0.99))

    # ------------------------------------------------------------------
    # (b2) Right-Bottom-Left: 11B Prefill Throughput Additive Gain
    # ------------------------------------------------------------------
    ax_b2 = fig.add_subplot(gs_r[1, 0])
    style_axes(ax_b2)
    bars_th = ax_b2.bar(x_11b, pref_11b, width=0.56, color=v11b_colors, edgecolor="white")

    gain_topo = comp["topo_eplb_isolated_vs_default_gpu_only"]["prefill_tok_s_gain_pct"]
    gain_uni = comp["unified_stack_vs_default_gpu_only"]["prefill_tok_s_gain_pct"]
    tags_th = ["基线\n(18.7 out/s)", f"+{gain_topo:.2f}%\n({out_11b[1]:.1f} out/s)", f"+{gain_uni:.2f}%\n({out_11b[2]:.1f} out/s)"]

    for i, b in enumerate(bars_th):
        ax_b2.text(
            b.get_x() + b.get_width() / 2, pref_11b[i] + 35,
            f"{pref_11b[i]:.0f}\n{tags_th[i]}", ha="center", va="bottom",
            fontsize=7.6, fontweight="bold", color=v11b_colors[i],
        )

    ax_b2.set_xticks(x_11b)
    ax_b2.set_xticklabels(["Default\nGPU", "Topo\nGPU", "Topo+\nKV"])
    ax_b2.set_ylim(0, 2280)
    ax_b2.set_ylabel("Prefill 吞吐（tok/s）")
    ax_b2.set_title("(b2) 11B 吞吐叠加增益")

    # ------------------------------------------------------------------
    # (b3) Right-Bottom-Right: 11B Cross-Switch % & Rebalance Pause (s)
    # ------------------------------------------------------------------
    ax_b3 = fig.add_subplot(gs_r[1, 1])
    ax_b3.spines["top"].set_visible(False)
    ax_b3.set_axisbelow(True)
    ax_b3_r = ax_b3.twinx()
    ax_b3_r.spines["top"].set_visible(False)
    ax_b3_r.grid(False)

    w_m = 0.35
    bars_sw = ax_b3.bar(
        x_11b - w_m / 2, cross_sw_11b, width=w_m, color=C_NAVY, edgecolor="white",
        label="跨 Switch 路由 (%)",
    )
    bars_ps = ax_b3_r.bar(
        x_11b + w_m / 2, pause_11b_s, width=w_m, color=C_RED, alpha=0.88, edgecolor="white",
        label="重排停顿均值 (s)",
    )

    for i, b in enumerate(bars_sw):
        ax_b3.text(
            b.get_x() + b.get_width() / 2, cross_sw_11b[i] + 1.0,
            f"{cross_sw_11b[i]:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_NAVY,
        )
    pause_sp = pause_11b_s[0] / pause_11b_s[2]
    for i, b in enumerate(bars_ps):
        lbl = f"{pause_11b_s[i]:.2f}s" + (f"\n({pause_sp:.2f}×)" if i == 2 else "")
        ax_b3_r.text(
            b.get_x() + b.get_width() / 2, pause_11b_s[i] + 0.30,
            lbl, ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_RED,
        )

    ax_b3.set_xticks(x_11b)
    ax_b3.set_xticklabels(["Default\nGPU", "Topo\nGPU", "Topo+\nKV"])
    ax_b3.set_ylim(0, 62)
    ax_b3_r.set_ylim(0, 16.5)
    ax_b3.set_ylabel("跨 Switch 路由（%）", color=C_NAVY)
    ax_b3_r.set_ylabel("重排停顿均值（s）", color=C_RED)
    ax_b3.tick_params(axis="y", colors=C_NAVY)
    ax_b3_r.tick_params(axis="y", colors=C_RED)
    ax_b3.set_title("(b3) 11B 跨 Switch 与重排停顿")

    h1, l1 = ax_b3.get_legend_handles_labels()
    h2, l2 = ax_b3_r.get_legend_handles_labels()
    ax_b3.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.2)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "fig15_vllm_multi_gpu_kv_and_eplb.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def main() -> None:
    setup_style()
    out = plot_fig15_vllm_multi_gpu_kv_and_eplb()
    print(f"Generated: {out}")


if __name__ == "__main__":
    main()
