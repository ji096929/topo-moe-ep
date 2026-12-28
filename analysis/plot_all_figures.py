#!/usr/bin/env python3
"""Generate all 8 publication-quality Chinese analysis figures for topo-moe-ep.

Every plotted data point is programmatically loaded from ``results/s4000_8gpu/``
and ``results/s4000_8gpu/phase2/``. Outputs 220-DPI PNGs to ``docs/figures/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "s4000_8gpu"
PHASE2_DIR = RESULTS_DIR / "phase2"
FIG_DIR = REPO_ROOT / "docs" / "figures"

# Clean academic palette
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
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.3,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "#CBD5E1",
    })


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 1: MCCL Roofline & 8-GPU Channel Sweep
# ---------------------------------------------------------------------------
def plot_fig1_mccl_roofline() -> None:
    df_main = pd.read_csv(RESULTS_DIR / "mccl_roofline.csv")
    df_sweep = pd.read_csv(RESULTS_DIR / "mccl_roofline_w8_sweep.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.3))
    fig.suptitle(
        "8×MTT S4000（4+4 双 PCIe 5.0 Switch）MCCL 集合通信带宽屋顶线与通道扫描",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    curves = [
        ("W4_intra_MPB_BUFF8M_CH16", "AlltoAll", "4卡同Switch AlltoAll (CH=16)", C_NAVY, "-", "o", 2.3),
        ("W2_intra_MPB_BUFF8M_CH16", "AlltoAll", "2卡同Switch AlltoAll (CH=16)", C_BLUE, "--", "s", 1.7),
        ("W4_cross_2x2_BUFF8M_CH16", "AlltoAll", "4卡跨Switch(2+2) AlltoAll", C_ORANGE, "-.", "^", 1.8),
        ("W8_tuned_BUFF8M_CH28", "AlltoAll", "8卡跨Switch(4+4) AlltoAll (CH=28)", C_RED, "-", "D", 2.3),
        ("W8_tuned_BUFF8M_CH28", "AllReduce", "8卡 AllReduce 调优 (BUFF=8M, CH=28)", C_TEAL, "-", "v", 2.0),
        ("W8_default", "AllReduce", "8卡 AllReduce 默认配置", C_GRAY, ":", "x", 1.7),
    ]
    for tag, op, label, color, ls, mk, lw in curves:
        sub = df_main[(df_main["tag"] == tag) & (df_main["op"] == op)].sort_values("size_kb")
        x_mb = sub["size_kb"].values / 1024.0
        y = sub["bus_bw_gbs"].values
        ax1.plot(x_mb, y, label=label, color=color, linestyle=ls, marker=mk, markersize=4.8, linewidth=lw)

    w4_peak = df_main[(df_main["tag"] == "W4_intra_MPB_BUFF8M_CH16") & (df_main["op"] == "AlltoAll") & (df_main["size_kb"] == 262144)]["bus_bw_gbs"].iloc[0]
    w8_ch16 = df_main[(df_main["tag"] == "W8_tuned_BUFF8M_CH16") & (df_main["op"] == "AlltoAll") & (df_main["size_kb"] == 262144)]["bus_bw_gbs"].iloc[0]
    w8_ch28 = df_main[(df_main["tag"] == "W8_tuned_BUFF8M_CH28") & (df_main["op"] == "AlltoAll") & (df_main["size_kb"] == 262144)]["bus_bw_gbs"].iloc[0]
    cliff_ratio = w4_peak / w8_ch16

    ax1.set_xscale("log", base=2)
    ax1.set_xticks([0.125, 0.5, 2, 8, 32, 128, 256])
    ax1.set_xticklabels(["128K", "512K", "2M", "8M", "32M", "128M", "256M"])
    ax1.set_xlabel("单次通信消息大小（对数刻度）")
    ax1.set_ylabel("总线带宽 BusBW (GB/s)")
    ax1.set_title("(a) 2/4/8 卡同/跨 Switch 带宽曲线：AlltoAll 2.46× 物理断崖")
    ax1.set_ylim(0, 47.0)
    ax1.set_xlim(0.09, 380)

    ax1.annotate(
        "",
        xy=(256, w8_ch28 + 0.7),
        xytext=(256, w4_peak - 0.7),
        arrowprops=dict(arrowstyle="<->", color=C_RED, lw=1.9),
    )
    ax1.annotate(
        f"跨 Switch 物理断崖\n{w4_peak:.2f} → {w8_ch28:.2f} GB/s\n({cliff_ratio:.2f}× 带宽直降)",
        xy=(256, (w4_peak + w8_ch28) / 2.0),
        xytext=(26, 40.5),
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF5F5", edgecolor=C_RED, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2, connectionstyle="arc3,rad=-0.12"),
    )
    ax1.legend(loc="upper left", frameon=True, fontsize=8.0)
    style_axes(ax1)

    sweep_ch_list = ["default", "16", "20", "24", "28", "29", "30", "31", "32"]
    ops_cfg = [
        ("AllReduce", C_NAVY, "o", "-"),
        ("AllGather", C_TEAL, "s", "-"),
        ("ReduceScatter", C_ORANGE, "^", "-"),
        ("AlltoAll", C_RED, "D", "--"),
    ]
    x_idx = np.arange(len(sweep_ch_list))

    bw_map: dict[tuple[str, str], float] = {}
    for _, r in df_main[df_main["size_kb"] == 262144].iterrows():
        if r["tag"] == "W8_default":
            bw_map[("default", r["op"])] = float(r["bus_bw_gbs"])
        elif r["tag"] == "W8_tuned_BUFF8M_CH16":
            bw_map[("16", r["op"])] = float(r["bus_bw_gbs"])
        elif r["tag"] == "W8_tuned_BUFF8M_CH28":
            bw_map[("28", r["op"])] = float(r["bus_bw_gbs"])
    for _, r in df_sweep[(df_sweep["size_kb"] == 262144) & (df_sweep["mccl_buffsize"] == 8388608)].iterrows():
        bw_map[(str(int(r["mccl_channels"])), r["op"])] = float(r["bus_bw_gbs"])

    for op, color, mk, ls in ops_cfg:
        ys = [bw_map[(ch, op)] for ch in sweep_ch_list]
        ax2.plot(x_idx, ys, label=op, color=color, marker=mk, linestyle=ls, linewidth=2.1, markersize=5.5)

    peak_idx = sweep_ch_list.index("28")
    ax2.axvline(peak_idx, color=C_NAVY, linestyle="--", linewidth=1.2, alpha=0.65)
    ar_def, ar_28 = bw_map[("default", "AllReduce")], bw_map[("28", "AllReduce")]
    ag_def, ag_28 = bw_map[("default", "AllGather")], bw_map[("28", "AllGather")]
    rs_def, rs_28 = bw_map[("default", "ReduceScatter")], bw_map[("28", "ReduceScatter")]
    a2a_28 = bw_map[("28", "AlltoAll")]

    ax2.annotate(
        f"CH=28 甜点峰值\nAllReduce: {ar_28:.2f} ({ar_28/ar_def:.2f}×)\n"
        f"ReduceScatter: {rs_28:.2f} ({rs_28/rs_def:.2f}×)\nAllGather: {ag_28:.2f} ({ag_28/ag_def:.2f}×)",
        xy=(peak_idx, ar_28),
        xytext=(peak_idx - 3.6, 19.3),
        fontsize=8.2,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#EFF6FF", edgecolor=C_NAVY, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.2),
    )
    ax2.annotate(
        f"AlltoAll 全程锁定 ~{a2a_28:.2f} GB/s\n（调参无法突破跨 Switch 墙）",
        xy=(6.5, bw_map[("30", "AlltoAll")]),
        xytext=(4.3, 18.2),
        fontsize=8.2,
        color=C_RED,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF5F5", edgecolor=C_RED, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
    )

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(["默认" if c == "default" else f"CH={c}" for c in sweep_ch_list])
    ax2.set_xlabel("MCCL 通道数配置（MCCL_BUFFSIZE=8MB，256 MB 载荷）")
    ax2.set_ylabel("8 卡总线带宽 BusBW (GB/s)")
    ax2.set_title("(b) 8 卡 MCCL 通道数扫描：Ring 达 3.06×–3.27×，AlltoAll 纹丝不动")
    ax2.set_ylim(3.5, 23.4)
    ax2.legend(loc="lower right", ncol=2, frameon=True)
    style_axes(ax2)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig1_mccl_roofline.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: 48L Qwen3-30B-A3B Router Skew & Domain Drift
# ---------------------------------------------------------------------------
def plot_fig2_router_skew_and_drift() -> None:
    skew = json.loads((RESULTS_DIR / "qwen3_30b_router_skew.json").read_text(encoding="utf-8"))
    dom = json.loads((RESULTS_DIR / "qwen3_30b_router_skew_domains.json").read_text(encoding="utf-8"))

    layers = [r["layer_idx"] for r in skew["layers"]]
    max_over_mean = [r["expert_max_over_mean"] for r in skew["layers"]]
    ginis = [r["gini_coefficient"] for r in skew["layers"]]
    mean_mm = skew["summary"]["mean_expert_max_over_mean"]
    peak_mm = skew["summary"]["max_expert_max_over_mean"]
    peak_layer = int(np.argmax(max_over_mean))
    mean_gini = skew["summary"]["mean_gini"]

    fig = plt.figure(figsize=(14.2, 5.8))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.08, 1.05], height_ratios=[1.05, 1.08], wspace=0.28, hspace=0.45)
    fig.suptitle(
        "Qwen3-30B-A3B（48 层 128 专家）真实语料路由热点偏斜与跨领域漂移测绘",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Left: 48L Expert Max/Mean & Gini
    ax1 = fig.add_subplot(gs[:, 0])
    bars = ax1.bar(layers, max_over_mean, color=C_BLUE, alpha=0.78, width=0.75, label="逐层专家负载 Max/Mean（左轴）")
    bars[peak_layer].set_color(C_RED)
    ax1.axhline(mean_mm, color=C_NAVY, linestyle="--", linewidth=1.3, label=f"48层 Max/Mean 均值 = {mean_mm:.2f}×")

    ax1_r = ax1.twinx()
    ax1_r.plot(layers, ginis, color=C_ORANGE, marker="o", markersize=3.2, linewidth=1.8, label=f"Gini 偏斜系数（右轴，均值={mean_gini:.3f}）")
    ax1_r.set_ylabel("路由负载 Gini 系数", color=C_ORANGE)
    ax1_r.tick_params(axis="y", colors=C_ORANGE)
    ax1_r.set_ylim(0.30, 0.86)
    ax1_r.spines["top"].set_visible(False)

    ax1.annotate(
        f"峰值层 L{peak_layer}: {peak_mm:.2f}×",
        xy=(peak_layer, peak_mm),
        xytext=(peak_layer + 4.5, peak_mm + 0.35),
        fontsize=8.6,
        fontweight="bold",
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF5F5", edgecolor=C_RED, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
    )
    ax1.set_xlabel("Transformer MoE 层编号（Layer 0 – 47，采样 65,536 tokens）")
    ax1.set_ylabel("专家负载偏斜比（Max / Mean）", color=C_NAVY)
    ax1.set_title("(a) 48 层混合语料逐层 Expert Max/Mean 与 Gini 偏斜分布")
    ax1.set_xlim(-1.2, 48.2)
    ax1.set_ylim(0, 15.8)
    style_axes(ax1)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", ncol=1, frameon=True, fontsize=8.0)

    # Right Top: Representative Layer Top-16 Hot Experts
    per_layer_drift = dom["per_layer_drift"]
    tvs = np.array([d["tv_distance"] for d in per_layer_drift])
    jacs = np.array([d["top16_jaccard"] for d in per_layer_drift])
    mean_tv = dom["drift_summary"]["mean_tv_distance"]
    mean_jac = dom["drift_summary"]["mean_top16_jaccard"]
    mean_cos = dom["drift_summary"]["mean_cosine_similarity"]

    rep_layer = int(np.argmin(np.abs(tvs - mean_tv)))
    cnt_a = np.array(dom["domain_a"]["layer_expert_counts"][rep_layer], dtype=float)
    cnt_b = np.array(dom["domain_b"]["layer_expert_counts"][rep_layer], dtype=float)
    pct_a = cnt_a / cnt_a.sum() * 100.0
    pct_b = cnt_b / cnt_b.sum() * 100.0
    top16_a = np.argsort(-pct_a)[:16]

    ax2_top = fig.add_subplot(gs[0, 1])
    x16 = np.arange(16)
    w = 0.40
    ax2_top.bar(x16 - w / 2, pct_a[top16_a], width=w, color=C_NAVY, label="Domain A（代码+数学）")
    ax2_top.bar(x16 + w / 2, pct_b[top16_a], width=w, color=C_ORANGE, label="Domain B（中文+英文）")
    ax2_top.set_xticks(x16)
    ax2_top.set_xticklabels([f"E{e}" for e in top16_a], rotation=40, ha="right", fontsize=7.6)
    ax2_top.set_ylabel("路由 Token 占比 (%)")
    ax2_top.set_ylim(0, 6.9)
    ax2_top.set_title(f"(b1) 代表层 L{rep_layer}：Domain A Top-16 热点专家在两领域占比差异")
    ax2_top.legend(loc="upper right", ncol=2, frameon=True, fontsize=8.0)
    style_axes(ax2_top)

    # Right Bottom: 48-layer TV distance & Top-16 Jaccard drift (clean top headroom for legend)
    ax2_bot = fig.add_subplot(gs[1, 1])
    ax2_bot.plot(layers, tvs, color=C_RED, linewidth=1.9, marker="o", markersize=2.8, label=f"总变差距离 TV（均值={mean_tv:.3f}）")
    ax2_bot.fill_between(layers, tvs, alpha=0.10, color=C_RED)
    ax2_bot.plot(layers, jacs, color=C_TEAL, linewidth=1.9, marker="s", markersize=2.8, label=f"Top-16 重合度 Jaccard（均值={mean_jac:.3f}）")
    ax2_bot.axhline(mean_tv, color=C_RED, linestyle=":", linewidth=1.0, alpha=0.75)
    ax2_bot.axhline(mean_jac, color=C_TEAL, linestyle=":", linewidth=1.0, alpha=0.75)
    ax2_bot.text(
        23.5,
        0.37,
        f"48 层剧烈领域漂移：Mean TV = {mean_tv:.3f}，Top-16 Jaccard = {mean_jac:.3f}，CosSim = {mean_cos:.3f}",
        ha="center",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#94A3B8", lw=0.85),
    )
    ax2_bot.set_xlabel("MoE 层编号（Layer 0 – 47）")
    ax2_bot.set_ylabel("漂移度量 (0–1)")
    ax2_bot.set_title("(b2) 48 层跨领域路由漂移特征（TV 距离 vs Top-16 Jaccard）")
    ax2_bot.set_xlim(-1.2, 48.2)
    ax2_bot.set_ylim(0.0, 0.96)
    ax2_bot.legend(loc="upper center", ncol=2, frameon=True, fontsize=7.9)
    style_axes(ax2_bot)

    fig.subplots_adjust(left=0.06, right=0.96, top=0.89, bottom=0.10)
    fig.savefig(FIG_DIR / "fig2_router_skew_and_drift.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: 48L Qwen3-30B-A3B Ablation & Perfetto GPU Time Breakdown
# ---------------------------------------------------------------------------
def plot_fig3_moe48l_ablation() -> None:
    df_256 = pd.read_csv(RESULTS_DIR / "moe48l_ablation_b4s256.csv")
    df_512 = pd.read_csv(RESULTS_DIR / "moe48l_ablation_b4s512.csv")
    df_8x512 = pd.read_csv(RESULTS_DIR / "moe48l_ablation_b8s512.csv")
    df_tr = pd.read_csv(RESULTS_DIR / "moe48l_trace_breakdown.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), gridspec_kw={"width_ratios": [1.32, 1.05]})
    fig.suptitle(
        "Qwen3-30B-A3B（48 层 EP=8）受控消融吞吐对比与 Perfetto GPU 时间分解",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    batches = [
        ("b4s256\n(8,192 tok/步)", df_256),
        ("b4s512\n(16,384 tok/步)", df_512),
        ("b8s512\n(32,768 tok/步)", df_8x512),
    ]
    modes = [
        ("baseline", "Baseline (无 EPLB)", C_SLATE),
        ("vllm_default_eplb", "vLLM DefaultEplb", C_GRAY),
        ("topo_eplb_static", "Topo-EPLB (均匀预算)", C_BLUE),
        ("topo_eplb_craft", "Topo-EPLB (CRAFT 自适应)", C_NAVY),
        ("tbo_only", "TBO 单独开启", C_ORANGE),
        ("joint", "Joint (Topo+TBO)", C_RED),
    ]

    x = np.arange(len(batches))
    n_m = len(modes)
    w = 0.13
    for i, (mkey, mlabel, color) in enumerate(modes):
        vals, sps = [], []
        for _, dfb in batches:
            row = dfb[dfb["mode"] == mkey].iloc[0]
            vals.append(float(row["throughput_tok_s"]) / 1000.0)
            sps.append(float(row["speedup_vs_baseline"]))
        offset = (i - (n_m - 1) / 2.0) * w
        bars = ax1.bar(x + offset, vals, width=w * 0.92, color=color, label=mlabel, edgecolor="white", linewidth=0.5)
        for b, sp in zip(bars, sps):
            if mkey in ("baseline", "vllm_default_eplb", "topo_eplb_craft", "tbo_only"):
                lbl = f"{sp:.2f}×" if mkey != "topo_eplb_craft" else f"{sp:.3f}×"
                ax1.text(
                    b.get_x() + b.get_width() / 2.0,
                    b.get_height() + 0.35,
                    lbl,
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold" if mkey == "topo_eplb_craft" else "normal",
                    color=C_NAVY if mkey == "topo_eplb_craft" else "#334155",
                )

    craft_8x512 = df_8x512[df_8x512["mode"] == "topo_eplb_craft"].iloc[0]
    ax1.annotate(
        f"峰值 {craft_8x512['throughput_tok_s']/1000:.2f}k tok/s\n"
        f"{craft_8x512['speedup_vs_baseline']:.3f}× vs Baseline\n"
        f"{craft_8x512['speedup_vs_vllm_default']:.3f}× vs vLLM Default",
        xy=(2 + (3 - 2.5) * w, craft_8x512["throughput_tok_s"] / 1000.0 + 1.25),
        xytext=(1.05, 25.0),
        fontsize=8.3,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#EFF6FF", edgecolor=C_NAVY, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.3),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([b[0] for b in batches])
    ax1.set_ylabel("端到端吞吐量 (千 Tokens/s)")
    ax1.set_title("(a) 三档 Batch 6 种方案吞吐与相对基线加速比（R=32 冗余槽位）")
    ax1.set_ylim(0, 30.2)
    ax1.legend(loc="upper left", ncol=2, frameon=True, fontsize=8.0)
    style_axes(ax1)

    # Right: Perfetto Trace Breakdown at b4s512 (legend cleanly at top, callout above bar 2)
    tr_order = ["baseline", "vllm_default_eplb", "topo_eplb_best"]
    tr_labels = ["Baseline\n(无 EPLB)", "vLLM Default\nEPLB", "Topo-EPLB\n+源端亲和路由"]
    sub_tr = df_tr.set_index("mode").loc[tr_order].reset_index()

    comp = sub_tr["gpu_compute_ms"].values
    mccl_exp = sub_tr["mccl_exposed_ms"].values
    host_gap = sub_tr["host_launch_sync_gap_ms"].values
    wall = sub_tr["trace_wall_step_ms"].values
    x2 = np.arange(3)
    bw = 0.48

    ax2.bar(x2, comp, width=bw, color=C_TEAL, label="GPU 计算时间 (Compute)")
    ax2.bar(x2, mccl_exp, width=bw, bottom=comp, color=C_RED, label="MCCL 暴露 AlltoAll 通信")
    ax2.bar(x2, host_gap, width=bw, bottom=comp + mccl_exp, color="#CBD5E1", edgecolor="#94A3B8", label="宿主 Launch / 同步空泡")

    for i in range(3):
        ax2.text(x2[i], comp[i] / 2, f"{comp[i]:.1f}\nms", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
        ax2.text(x2[i], comp[i] + mccl_exp[i] / 2, f"{mccl_exp[i]:.1f}\nms", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
        ax2.text(x2[i], comp[i] + mccl_exp[i] + host_gap[i] / 2, f"{host_gap[i]:.1f} ms", ha="center", va="center", color="#334155", fontsize=8.2)
        ax2.text(x2[i], wall[i] + 22, f"总计 {wall[i]:.1f} ms\n(GPU忙 {comp[i]+mccl_exp[i]:.1f})", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1E293B")

    red_pct = (1.0 - mccl_exp[2] / mccl_exp[0]) * 100.0
    ax2.annotate(
        f"MCCL 暴露 AlltoAll\n{mccl_exp[0]:.1f} → {mccl_exp[2]:.1f} ms (-{red_pct:.1f}%)",
        xy=(2 + bw / 2.0, comp[2] + mccl_exp[2] * 0.55),
        xytext=(1.88, 1290),
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF5F5", edgecolor=C_RED, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.35, connectionstyle="arc3,rad=-0.38"),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(tr_labels)
    ax2.set_ylabel("单步时间分解 (ms，b4s512 Perfetto Trace)")
    ax2.set_title("(b) b4s512 Perfetto Trace GPU 时间分解")
    ax2.set_ylim(0, 1580)
    ax2.set_xlim(-0.55, 2.75)
    ax2.legend(loc="upper center", ncol=2, frameon=True, fontsize=7.8)
    style_axes(ax2)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig3_moe48l_ablation.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Memory-Communication Pareto & Online Migration
# ---------------------------------------------------------------------------
def plot_fig4_pareto_and_migration() -> None:
    df_p = pd.read_csv(RESULTS_DIR / "moe48l_pareto_sweep.csv")
    df_m = pd.read_csv(RESULTS_DIR / "moe48l_online_migration.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.5))
    fig.suptitle(
        "显存换通信帕累托前沿（R=0..64）与 Domain A→B 在线无损权重迁移实测",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Left: Pareto curve
    craft = df_p[df_p["policy"] == "topo_eplb_craft"].sort_values("redundant_per_layer")
    static = df_p[df_p["policy"] == "topo_eplb_static"].sort_values("redundant_per_layer")
    vram = craft["extra_weight_vram_gb_per_gpu"].values
    sp_craft = craft["speedup_vs_baseline"].values
    sp_static = static["speedup_vs_baseline"].values
    red_craft = craft["cross_switch_reduction_pct"].values
    r_vals = craft["redundant_per_layer"].values

    l1 = ax1.plot(vram, sp_craft, color=C_NAVY, marker="o", linewidth=2.3, markersize=6.5, label="CRAFT 自适应吞吐加速比（左轴）")
    l2 = ax1.plot(vram, sp_static, color=C_BLUE, marker="^", linestyle="--", linewidth=1.6, markersize=5.2, label="均匀预算吞吐加速比（左轴）")

    ax1_r = ax1.twinx()
    l3 = ax1_r.plot(vram, red_craft, color=C_RED, marker="D", linewidth=2.1, markersize=5.8, label="跨 Switch 通信流量降幅 %（右轴）")
    ax1_r.set_ylabel("跨 Switch 流量降幅 (%)", color=C_RED)
    ax1_r.tick_params(axis="y", colors=C_RED)
    ax1_r.set_ylim(-8, 84)
    ax1_r.spines["top"].set_visible(False)

    # Clean non-overlapping offsets for all 5 points
    offsets_sp = [(-0.04, 0.024), (0.04, 0.012), (0.04, 0.012), (0.0, 0.013), (-0.18, 0.012)]
    offsets_red = [(0.24, -4.8), (0.14, -6.8), (0.10, -7.2), (0.05, -7.5), (-0.28, -8.5)]
    for rv, xv, ysp, yred, osp, ored in zip(r_vals, vram, sp_craft, red_craft, offsets_sp, offsets_red):
        ax1.text(xv + osp[0], ysp + osp[1], f"R={int(rv)}\n{ysp:.3f}×", fontsize=8.0, fontweight="bold", color=C_NAVY, ha="center")
        ax1_r.text(xv + ored[0], yred + ored[1], f"-{yred:.1f}%", fontsize=8.0, fontweight="bold", color=C_RED, ha="center")

    ax1.axvline(1.688, color=C_TEAL, linestyle=":", linewidth=1.4, alpha=0.85)
    ax1.text(
        1.75,
        1.088,
        "性价比拐点 R=32\n(+1.69 GB/卡)",
        fontsize=8.1,
        color=C_TEAL,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDF4", edgecolor=C_TEAL, lw=0.8),
    )

    ax1.set_xlabel("每卡额外专家权重显存开销 (GB/卡，共 48 层)")
    ax1.set_ylabel("端到端吞吐加速比（相对 Baseline，b4s512）", color=C_NAVY)
    ax1.set_title("(a) 显存换通信帕累托曲线：+3.38 GB/卡 砍 66.8% 跨 Switch 流量")
    ax1.set_xlim(-0.22, 3.78)
    ax1.set_ylim(0.985, 1.225)
    style_axes(ax1)
    lines = l1 + l2 + l3
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower right", frameon=True, fontsize=8.0)

    # Right: Domain A->B Online Migration (3 strategies)
    order = ["naive_no_slot_reuse", "unaligned_local_reuse", "hungarian_slot_reuse"]
    labels = ["朴素全量重排\n(Naive)", "未对齐本地复用\n(Unaligned Local)", "匈牙利槽位复用\n(Hungarian Reuse)"]
    sub_m = df_m.set_index("strategy").loc[order].reset_index()

    mig_ms = sub_m["migration_ms"].values
    mccl_gb = sub_m["mccl_transferred_gb"].values
    same_slot = sub_m["same_slot_preserved"].values
    same_ratio = sub_m["same_slot_ratio"].values * 100.0
    breakeven = sub_m["breakeven_steps_vs_stale"].values

    x2 = np.arange(3)
    w = 0.34
    b1 = ax2.bar(x2 - w / 2, mig_ms, width=w, color=C_NAVY, label="48 层权重迁移总耗时 (ms，左轴)")
    ax2_r = ax2.twinx()
    b2 = ax2_r.bar(x2 + w / 2, mccl_gb, width=w, color=C_ORANGE, alpha=0.88, label="MCCL 跨卡传输权重 (GB，右轴)")
    ax2_r.set_ylabel("MCCL 跨卡传输权重总量 (GB)", color=C_ORANGE)
    ax2_r.tick_params(axis="y", colors=C_ORANGE)
    ax2_r.set_ylim(0, 108)
    ax2_r.spines["top"].set_visible(False)

    for i in range(3):
        ax2.text(x2[i] - w / 2, mig_ms[i] + 12, f"{mig_ms[i]:.1f} ms\n({breakeven[i]:.1f} 步回本)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_NAVY)
        ax2_r.text(x2[i] + w / 2, mccl_gb[i] + 1.8, f"{mccl_gb[i]:.2f} GB", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#B95800")

    reuse_mult = same_slot[2] / same_slot[0]
    saving_ms = sub_m["saving_vs_stale_ms"].iloc[2]
    ax2.text(
        1.0,
        785,
        f"匈牙利槽位复用亮点（7,680 总物理槽位，权重核验 WDiff = 0.0）：\n"
        f"• 原位零拷贝槽位：{int(same_slot[0])} ({same_ratio[0]:.2f}%) → {int(same_slot[2])} ({same_ratio[2]:.1f}%)，提升 {reuse_mult:.2f}×\n"
        f"• 迁移耗时 {mig_ms[2]:.1f} ms，Domain B 每步提速 {saving_ms:.1f} ms，仅 {breakeven[2]:.1f} step 回本",
        ha="center",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDF4", edgecolor=C_TEAL, lw=1.0),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("48 层全量在线迁移耗时 (ms)", color=C_NAVY)
    ax2.set_title("(b) Domain A→B 在线迁移策略对比（48 层 Qwen3-30B-A3B）")
    ax2.set_ylim(0, 965)
    style_axes(ax2)
    ax2.legend([b1, b2], [b1.get_label(), b2.get_label()], loc="upper center", ncol=2, frameon=True, fontsize=7.8)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig4_pareto_and_migration.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: mp_22 Hardware Findings (Dual-Stream Overlap + 12L TBO + Qwen8B FSDP2 vs HSDP)
# ---------------------------------------------------------------------------
def plot_fig5_mp22_hardware_findings() -> None:
    df_ov = pd.read_csv(RESULTS_DIR / "mp22_dual_stream_overlap.csv").sort_values("mccl_nchannels")
    tr12_sorted = json.loads((RESULTS_DIR / "moe12l_train_summary.json").read_text(encoding="utf-8"))
    tr12_g128 = json.loads((RESULTS_DIR / "moe12l_train_gmm_seq128.json").read_text(encoding="utf-8"))
    tr12_g512 = json.loads((RESULTS_DIR / "moe12l_train_gmm_seq512.json").read_text(encoding="utf-8"))
    df_q8 = pd.read_csv(RESULTS_DIR / "qwen8b_trace_breakdown.csv")

    fig = plt.figure(figsize=(14.2, 6.0))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1.05, 1.0], wspace=0.28, hspace=0.46)
    fig.suptitle(
        "MTT S4000（mp_22）两项反直觉硬件实证：双流重叠天花板与 HSDP RING_LL 劣化",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Left-Top: mp_22 dual-stream GEMM + MCCL overlap microbenchmark
    ax1_top = fig.add_subplot(gs[0, 0])
    chs = [f"CH={int(c)}" for c in df_ov["mccl_nchannels"]]
    x = np.arange(len(chs))
    w = 0.34
    ser = df_ov["serial_sum_ms"].values
    con = df_ov["concurrent_ms"].values
    eff = df_ov["overlap_eff_pct"].values

    ax1_top.bar(x - w / 2, ser, width=w, color=C_SLATE, label="串行总耗时 (GEMM+A2A)")
    ax1_top.bar(x + w / 2, con, width=w, color=C_BLUE, label="双流并发总耗时")
    for i in range(len(chs)):
        ax1_top.text(x[i] - w / 2, ser[i] + 0.25, f"{ser[i]:.2f}", ha="center", va="bottom", fontsize=7.6, color="#334155")
        ax1_top.text(x[i] + w / 2, con[i] + 0.25, f"{con[i]:.2f}", ha="center", va="bottom", fontsize=7.6, color=C_NAVY)
        ax1_top.text(
            x[i],
            max(ser[i], con[i]) + 1.65,
            f"重叠率 {eff[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=C_RED,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFF5F5", edgecolor=C_RED, lw=0.7),
        )

    ax1_top.set_xticks(x)
    ax1_top.set_xticklabels(chs)
    ax1_top.set_ylabel("耗时 (ms)")
    ax1_top.set_title("(a1) mp_22 双流 GEMM+MCCL 并发微基准：重叠率仅 6.1%–12.9%")
    ax1_top.set_ylim(0, 20.5)
    ax1_top.legend(loc="upper right", ncol=2, frameon=True, fontsize=7.8)
    style_axes(ax1_top)

    # Left-Bottom: 12L MoE Training Sync vs TBO
    ax1_bot = fig.add_subplot(gs[1, 0])
    t12_items = [
        ("torch_sorted\nseq=128", tr12_sorted["sync_step_ms"], tr12_sorted["tbo_step_ms"], tr12_sorted["tbo_speedup"]),
        ("grouped_mm\nseq=128", tr12_g128["sync_step_ms"], tr12_g128["tbo_step_ms"], tr12_g128["tbo_speedup"]),
        ("grouped_mm\nseq=512", tr12_g512["sync_step_ms"], tr12_g512["tbo_step_ms"], tr12_g512["tbo_speedup"]),
    ]
    x12 = np.arange(3)
    w12 = 0.33
    sync_ms = [v[1] for v in t12_items]
    tbo_ms = [v[2] for v in t12_items]
    sp12 = [v[3] for v in t12_items]

    ax1_bot.bar(x12 - w12 / 2, sync_ms, width=w12, color=C_TEAL, label="同步 EP=8 训练 (Sync)")
    ax1_bot.bar(x12 + w12 / 2, tbo_ms, width=w12, color=C_RED, alpha=0.86, label="双微批重叠训练 (TBO)")
    for i in range(3):
        ax1_bot.text(x12[i] - w12 / 2, sync_ms[i] + 25, f"{sync_ms[i]:.0f} ms", ha="center", va="bottom", fontsize=7.8, color="#145A32", fontweight="bold")
        ax1_bot.text(x12[i] + w12 / 2, tbo_ms[i] + 25, f"{tbo_ms[i]:.0f} ms\n({sp12[i]:.2f}×)", ha="center", va="bottom", fontsize=7.8, color=C_RED, fontweight="bold")

    ax1_bot.set_xticks(x12)
    ax1_bot.set_xticklabels([v[0] for v in t12_items])
    ax1_bot.set_ylabel("单步训练耗时 (ms)")
    ax1_bot.set_title("(a2) 12 层 MoE 训练态 Sync vs TBO：受硬件天花板制约呈 0.64×–0.74× 负收益")
    ax1_bot.set_ylim(0, 1860)
    ax1_bot.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.8)
    style_axes(ax1_bot)

    # Right: 36L Qwen3-8B FSDP2 vs 2x4 HSDP Perfetto Communication Breakdown (clean legend + no overlap)
    ax2 = fig.add_subplot(gs[:, 1])
    sub_q8 = df_q8.set_index("mode").loc[["fsdp2", "hsdp_2x4"]].reset_index()
    comp_s = sub_q8["compute_union_total_ms"].values / 1000.0
    rs_s = sub_q8["reducescatter_total_ms"].values / 1000.0
    ag_s = sub_q8["allgather_total_ms"].values / 1000.0
    ar_s = sub_q8["allreduce_total_ms"].values / 1000.0
    bub_s = sub_q8["bubble_hostsync_total_ms"].values / 1000.0
    wall_s = sub_q8["wall_total_ms"].values / 1000.0
    step_s = sub_q8["wall_per_step_ms"].values / 1000.0

    xq = np.arange(2)
    bw = 0.46
    ax2.bar(xq, comp_s, width=bw, color=C_TEAL, label="GPU 计算 (Compute)")
    ax2.bar(xq, rs_s, width=bw, bottom=comp_s, color=C_BLUE, label="ReduceScatter (RING_LL)")
    ax2.bar(xq, ag_s, width=bw, bottom=comp_s + rs_s, color=C_PURPLE, label="AllGather (RING_LL)")
    ax2.bar(xq, ar_s, width=bw, bottom=comp_s + rs_s + ag_s, color=C_RED, edgecolor="#922B21", linewidth=0.9, label="跨 Switch AllReduce (RING_LL)")
    ax2.bar(xq, bub_s, width=bw, bottom=comp_s + rs_s + ag_s + ar_s, color="#CBD5E1", edgecolor="#94A3B8", label="宿主空泡 / HostSync")

    for i in range(2):
        ax2.text(xq[i], comp_s[i] / 2, f"{comp_s[i]:.2f} s", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
        ax2.text(xq[i], comp_s[i] + rs_s[i] / 2, f"RS\n{rs_s[i]:.2f} s", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
        ax2.text(xq[i], comp_s[i] + rs_s[i] + ag_s[i] / 2, f"AG\n{ag_s[i]:.2f} s", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
        if ar_s[i] > 0.1:
            ax2.text(xq[i], comp_s[i] + rs_s[i] + ag_s[i] + ar_s[i] / 2, f"AllReduce\n+{ar_s[i]:.2f} s", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
        ax2.text(xq[i], comp_s[i] + rs_s[i] + ag_s[i] + ar_s[i] + bub_s[i] / 2, f"{bub_s[i]:.2f} s", ha="center", va="center", color="#334155", fontsize=8.2)
        ax2.text(xq[i], wall_s[i] + 0.25, f"2步总计 {wall_s[i]:.2f} s\n({step_s[i]:.2f} s/步)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E293B")

    slowdown_pct = (step_s[1] / step_s[0] - 1.0) * 100.0
    ax2.annotate(
        f"MCCL 强制 RING_LL（域内/跨Switch无带宽差）\n"
        f"• 2×4 HSDP 净增 +{ar_s[1]:.2f} s 跨 Switch AllReduce\n"
        f"• < mp_31 禁用 FSDP2 overlap（重叠 0.0%）\n"
        f"• HSDP 端到端反慢 +{slowdown_pct:.1f}%",
        xy=(1 - bw / 2, comp_s[1] + rs_s[1] + ag_s[1] + ar_s[1] * 0.50),
        xytext=(0.05, 13.5),
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#FFF5F5", edgecolor=C_RED, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3, connectionstyle="arc3,rad=0.14"),
    )

    ax2.set_xticks(xq)
    ax2.set_xticklabels(["FSDP2\n(8 卡 1D Mesh)", "2×4 HSDP\n(2 副本 × 4 卡分片)"])
    ax2.set_ylabel("Perfetto Trace 2 步累计时间分解 (s)")
    ax2.set_title("(b) 36 层 Qwen3-8B FSDP2 vs 2×4 HSDP 通信分解")
    ax2.set_ylim(0, 19.3)
    ax2.set_xlim(-0.55, 1.52)
    ax2.legend(loc="upper center", ncol=2, frameon=True, fontsize=7.6)
    style_axes(ax2)

    fig.subplots_adjust(left=0.06, right=0.97, top=0.89, bottom=0.10)
    fig.savefig(FIG_DIR / "fig5_mp22_hardware_findings.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6: Qwen3-8B 91.56 GiB Async DCP Audit & 10-Step Resume Loss Curve
# ---------------------------------------------------------------------------
def plot_fig6_qwen8b_async_dcp() -> None:
    d = json.loads((RESULTS_DIR / "qwen8b_fsdp_dcp_final.json").read_text(encoding="utf-8"))[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), gridspec_kw={"width_ratios": [1.14, 1.0]})
    fig.suptitle(
        "Qwen3-8B（36 层，91.56 GiB 训练态）MUSA 原生 Async DCP 停顿优化与 10 步无损续训审计",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    sync_s = d["sync_dcp_stall_ms"] / 1000.0
    unpin_stage_s = d["native_unpinned_stager_audit"]["staging_completion_ms"] / 1000.0
    unpin_fg_ms = d["native_unpinned_stager_audit"]["fg_trigger_ms"]
    ring_fg_ms = d["async_dcp_foreground_stall_ms"]
    ring_eff_s = d["async_dcp_effective_stall_ms"] / 1000.0
    ring_dma_s = d["async_dcp_d2h_dma_ms"] / 1000.0

    labels = [
        "原生默认 Writer\n/ DefaultStager\n(pin=True)",
        "Sync DCP\n(thread=4 同步)",
        "降级原生 Stager\n(pin=False 无锁页)",
        "MusaPinnedAsyncStager\n(512MiB 环形锁页池)",
    ]
    x = np.arange(len(labels))

    # Crash bar with solid background box for crisp text readability
    ax1.bar(0, 26.0, width=0.52, color="#FEE2E2", edgecolor=C_RED, hatch="///", linewidth=1.2, alpha=0.85)
    ax1.text(
        0,
        13.0,
        "直接崩溃\n\n• thread=1 缺 CPU 迁移\n  (CheckpointException)\n• pin=True 缺 cudart\n  (AttributeError)",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF5F5", edgecolor=C_RED, lw=0.9),
    )

    ax1.bar(1, sync_s, width=0.50, color=C_SLATE, label="同步阻塞停顿 (Sync Stall)")
    ax1.text(1, sync_s + 0.55, f"阻塞停顿\n{sync_s:.2f} s\n(10,959 ms)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#334155")

    ax1.bar(2, unpin_stage_s, width=0.50, color=C_ORANGE, alpha=0.88, label="无锁页后台暂存 (Pageable Staging)")
    ax1.text(2, unpin_stage_s + 0.55, f"暂存耗时 {unpin_stage_s:.2f} s\n(触发 {unpin_fg_ms:.1f} ms)", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#B95800")

    ax1.bar(3 - 0.20, ring_fg_ms / 1000.0, width=0.20, color=C_TEAL, label="环形池前台触发 (48.3 ms)")
    ax1.bar(3 + 0.05, ring_eff_s, width=0.24, color=C_NAVY, label="环形池有效训练停顿 (Event 守卫)")
    ax1.bar(3 + 0.34, ring_dma_s, width=0.22, color=C_BLUE, alpha=0.80, label="环形池 D2H DMA 流水 (46 flushes)")

    ax1.annotate(
        f"触发仅 {ring_fg_ms:.1f} ms\n(比 Sync 降 {d['stall_reduction_ratio']:.1f}×)",
        xy=(3 - 0.20, 0.35),
        xytext=(2.85, 14.5),
        ha="center",
        fontsize=8.0,
        fontweight="bold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDF4", edgecolor=C_TEAL, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.25),
    )
    ax1.text(3 + 0.05, ring_eff_s + 0.45, f"有效停顿\n{ring_eff_s:.2f} s\n(降 {d['effective_stall_reduction_ratio']:.2f}×)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_NAVY)
    ax1.text(3 + 0.38, ring_dma_s + 0.45, f"DMA\n{ring_dma_s:.2f} s", ha="center", va="bottom", fontsize=7.7, color=C_BLUE, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylabel("停顿 / 暂存时间 (s)")
    ax1.set_title("(a) 91.56 GiB 完整训练态 4 种 DCP 方案停顿与暂存对比")
    ax1.set_ylim(0, 32.8)
    ax1.set_xlim(-0.55, 3.72)
    ax1.legend(loc="upper right", fontsize=7.5, frameon=True)
    style_axes(ax1)

    # Right: Step 11-20 Continuous vs Async Resumed Loss Alignment
    cont_all = d["continuous_losses"]
    resumed = d["resumed_losses"]
    max_diff = d["resume_max_abs_diff"]
    steps_11_20 = np.arange(11, 21)
    cont_11_20 = np.array(cont_all[10:20])
    res_11_20 = np.array(resumed)

    ax2.plot(steps_11_20, cont_11_20, color=C_NAVY, linewidth=2.4, marker="o", markersize=6.2, label="连续训练 Loss（Step 11–20，无中断）")
    ax2.plot(
        steps_11_20,
        res_11_20,
        color=C_RED,
        linestyle="None",
        marker="o",
        markersize=10.5,
        markerfacecolor="none",
        markeredgewidth=1.8,
        label="异步 DCP 断点续训 Loss（从 Step 10 恢复）",
    )

    ax2.text(
        15.5,
        min(cont_11_20) - 0.00038,
        f"10 步续训精度核验（Step 11–20）：\n"
        f"MaxLossDiff = {max_diff:.7f}（10 步逐点 0.0 偏差，零 Torn Read）\n"
        f"固定 512 MiB/卡环形锁页池（8 卡共 4.0 GiB），后台 53.9 s 落盘对 Step 12–20 零抖动",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDF4", edgecolor=C_TEAL, lw=1.0),
    )

    ax2.set_xticks(steps_11_20)
    ax2.set_xlabel("训练步数（Step 10 触发异步保存后连续对比 10 步）")
    ax2.set_ylabel("交叉熵训练 Loss")
    ax2.set_title("(b) Step 11–20 连续训练 vs 异步断点续训 Loss 重合曲线")
    ymin, ymax = float(cont_11_20.min()), float(cont_11_20.max())
    ax2.set_ylim(ymin - 0.00075, ymax + 0.00055)
    ax2.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.4f"))
    ax2.legend(loc="upper right", frameon=True, fontsize=8.2)
    style_axes(ax2)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig6_qwen8b_async_dcp.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 7: Real 8-GPU vLLM 0.29.1.musa Online Serving Benchmark & Telemetry
# ---------------------------------------------------------------------------
def plot_fig7_vllm_serving_e2e() -> None:
    df = pd.read_csv(PHASE2_DIR / "vllm_serving_bench.csv")
    jb = json.loads((PHASE2_DIR / "vllm_serving_bench.json").read_text(encoding="utf-8"))
    tel = jb["server_telemetry"]

    fig = plt.figure(figsize=(15.8, 10.8))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.23, left=0.055, right=0.96, top=0.915, bottom=0.065)
    fig.suptitle(
        "8×MTT S4000 真实 vLLM 0.29.1.musa（Qwen3-30B-A3B, EP=8）在线高并发 Serving 端到端评测",
        fontsize=13.5,
        fontweight="bold",
        y=0.972,
    )

    cfg_order = [
        ("vllm_agrs_no_eplb", "原版 AgRs (无 EPLB)", C_GRAY),
        ("vllm_mccl_no_eplb", "MCCL A2A (无 EPLB)", C_SLATE),
        ("vllm_mccl_default_eplb", "MCCL + DefaultEplb", C_ORANGE),
        ("vllm_mccl_topo_eplb", "MCCL + Topo-EPLB (本方案)", C_NAVY),
    ]
    concs = [16, 64, 128]

    # ---- Panel (a): Live Routing Telemetry + Online Rebalance Pause ----
    ax_a = fig.add_subplot(gs[0, 0])
    t_no = tel["vllm_mccl_no_eplb"]
    t_def = tel["vllm_mccl_default_eplb"]
    t_topo = tel["vllm_mccl_topo_eplb"]

    metric_labels = ["本卡命中\n(Self-GPU)", "同 Switch 总命中\n(Self+Peer)", "跨 Switch 路由\n(越低越好)", "去重线跨 Switch\n(越低越好)"]
    v_no = [
        t_no["steady_assign_self_gpu_pct"],
        t_no["steady_assign_self_gpu_pct"] + t_no["steady_assign_same_sw_pct"],
        t_no["steady_assign_cross_sw_pct"],
        t_no["steady_wire_cross_sw_pct"],
    ]
    v_def = [
        t_def["steady_assign_self_gpu_pct"],
        t_def["steady_assign_self_gpu_pct"] + t_def["steady_assign_same_sw_pct"],
        t_def["steady_assign_cross_sw_pct"],
        t_def["steady_wire_cross_sw_pct"],
    ]
    v_topo = [
        t_topo["steady_assign_self_gpu_pct"],
        t_topo["steady_assign_self_gpu_pct"] + t_topo["steady_assign_same_sw_pct"],
        t_topo["steady_assign_cross_sw_pct"],
        t_topo["steady_wire_cross_sw_pct"],
    ]

    x_m = np.arange(len(metric_labels))
    w = 0.25
    b1 = ax_a.bar(x_m - w, v_no, w, label="MCCL A2A (无 EPLB)", color=C_SLATE, edgecolor="white", linewidth=0.6)
    b2 = ax_a.bar(x_m, v_def, w, label="MCCL + DefaultEplb", color=C_ORANGE, edgecolor="white", linewidth=0.6)
    b3 = ax_a.bar(x_m + w, v_topo, w, label="MCCL + Topo-EPLB (本方案)", color=C_NAVY, edgecolor="#0F172A", linewidth=0.8)

    for bars, col in [(b1, "#475569"), (b2, "#B45309"), (b3, C_NAVY)]:
        for bar in bars:
            h = bar.get_height()
            ax_a.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.0,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if col == C_NAVY else "normal",
                color=col,
            )

    # Subtle separator + 5th slot on right y-axis for online rebalance pause duration
    ax_a.axvline(3.58, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax_a2 = ax_a.twinx()
    pause_def = t_def["rearrange_duration_mean_s"]
    pause_topo = t_topo["rearrange_duration_mean_s"]
    pause_red = (1.0 - pause_topo / pause_def) * 100.0
    p_x = 4.15
    bp1 = ax_a2.bar(p_x - 0.16, pause_def, 0.28, color=C_ORANGE, alpha=0.88, edgecolor="white", hatch="//")
    bp2 = ax_a2.bar(p_x + 0.16, pause_topo, 0.28, color=C_TEAL, alpha=0.95, edgecolor="#0F766E", linewidth=0.9, hatch="//")
    ax_a2.text(p_x - 0.16, pause_def + 0.18, f"{pause_def:.2f}s", ha="center", va="bottom", fontsize=7.6, color="#B45309", fontweight="bold")
    ax_a2.text(p_x + 0.16, pause_topo + 0.18, f"{pause_topo:.2f}s", ha="center", va="bottom", fontsize=7.8, color="#0F766E", fontweight="bold")
    ax_a2.annotate(
        f"停顿 -{pause_red:.1f}%\n(匈牙利复用)",
        xy=(p_x + 0.16, pause_topo + 0.9),
        xytext=(p_x + 0.02, 10.05),
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDF4", edgecolor=C_TEAL, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
    )

    cross_red_no = (1.0 - v_topo[2] / v_no[2]) * 100.0
    cross_red_def = (1.0 - v_topo[2] / v_def[2]) * 100.0
    ax_a.annotate(
        f"跨 Switch 路由:\nvs 无EPLB -{cross_red_no:.1f}%\nvs Default -{cross_red_def:.1f}%",
        xy=(2 + w, v_topo[2] + 5.5),
        xytext=(2.35, 72.5),
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor=C_BLUE, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
    )

    ax_a.set_xticks([0, 1, 2, 3, p_x])
    ax_a.set_xticklabels(metric_labels + ["5次重排均值\n(右轴, 秒)"], fontsize=8.3)
    ax_a.set_ylabel("路由 / 流量占比 (%)")
    ax_a2.set_ylabel("单次同步重排停顿 (s)", color="#0F766E")
    ax_a2.tick_params(axis="y", colors="#0F766E")
    ax_a.set_ylim(0, 88)
    ax_a2.set_ylim(0, 11.6)
    ax_a2.grid(False)
    ax_a2.spines["top"].set_visible(False)
    ax_a.set_xlim(-0.55, 4.72)
    ax_a.set_title("(a) 在线四领域路由遥测与 5 次同步重排停顿均值")
    ax_a.legend(loc="upper left", fontsize=7.6, frameon=True)
    style_axes(ax_a)

    # ---- Panel (b): Scenario A (1024x128) Output Throughput ----
    ax_b = fig.add_subplot(gs[0, 1])
    sub_a = df[df["profile"] == "decode_balanced_1024x128"]
    x_c = np.arange(len(concs))
    bw = 0.19
    offsets = [-1.5 * bw, -0.5 * bw, 0.5 * bw, 1.5 * bw]

    for (tag, label, color), off in zip(cfg_order, offsets):
        vals = [sub_a[(sub_a["config_tag"] == tag) & (sub_a["concurrency"] == c)]["output_throughput_tps"].iloc[0] for c in concs]
        edge = "#0F172A" if tag == "vllm_mccl_topo_eplb" else "white"
        lw = 1.0 if tag == "vllm_mccl_topo_eplb" else 0.6
        bars = ax_b.bar(x_c + off, vals, bw, label=label, color=color, edgecolor=edge, linewidth=lw)
        for bar, val in zip(bars, vals):
            ax_b.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.85,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if tag == "vllm_mccl_topo_eplb" else "normal",
                color=C_NAVY if tag == "vllm_mccl_topo_eplb" else "#334155",
            )

    c128 = sub_a[sub_a["concurrency"] == 128].set_index("config_tag")["output_throughput_tps"]
    g_def = (c128["vllm_mccl_topo_eplb"] / c128["vllm_mccl_default_eplb"] - 1.0) * 100.0
    g_no = (c128["vllm_mccl_topo_eplb"] / c128["vllm_mccl_no_eplb"] - 1.0) * 100.0
    g_agrs = (c128["vllm_mccl_topo_eplb"] / c128["vllm_agrs_no_eplb"] - 1.0) * 100.0

    ax_b.annotate(
        f"C=128 全场第一 ({c128['vllm_mccl_topo_eplb']:.1f} tok/s)\n"
        f"vs Default +{g_def:.1f}% | vs 无EPLB +{g_no:.1f}%\n"
        f"vs 原版 AgRs +{g_agrs:.1f}%",
        xy=(2 + 1.5 * bw, c128["vllm_mccl_topo_eplb"] + 4.8),
        xytext=(1.15, 72.8),
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor=C_NAVY, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.2, connectionstyle="arc3,rad=-0.08"),
    )

    ax_b.text(
        0.02,
        44.5,
        "C=16 低并发下原生广播型 AgRs\n少一次 metadata 同步；C≥64 后\n动态 MCCL A2A + Topo-EPLB 反超",
        ha="center",
        va="center",
        fontsize=7.2,
        color="#475569",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )

    ax_b.set_xticks(x_c)
    ax_b.set_xticklabels([f"并发 C={c}\n({32 if c == 16 else c} req)" for c in concs], fontsize=8.8)
    ax_b.set_ylabel("输出吞吐 Output Throughput (tok/s)")
    ax_b.set_ylim(0, 82.0)
    ax_b.set_title("(b) 场景 A（1024×128 均衡解码）三档并发输出吞吐对比")
    ax_b.legend(loc="upper left", fontsize=7.5, frameon=True)
    style_axes(ax_b)

    # ---- Panel (c): Scenario A Latency (TTFT Mean + TPOT Mean / ITL P99) ----
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], wspace=0.28)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])

    markers = ["s", "^", "D", "o"]
    lstyles = [":", "--", "-.", "-"]
    lwidths = [1.8, 1.8, 2.0, 2.6]

    for (tag, label, color), mk, ls, lw in zip(cfg_order, markers, lstyles, lwidths):
        sub_t = sub_a[sub_a["config_tag"] == tag].sort_values("concurrency")
        ttft_s = sub_t["ttft_mean_ms"].values / 1000.0
        tpot_ms = sub_t["tpot_mean_ms"].values
        ax_c1.plot(x_c, ttft_s, label=label, color=color, marker=mk, linestyle=ls, linewidth=lw, markersize=6.0)
        ax_c2.plot(x_c, tpot_ms, label=label, color=color, marker=mk, linestyle=ls, linewidth=lw, markersize=6.0)

    # Annotate key TTFT gains (placed cleanly in open bottom-right area, zero legend overlap)
    c64_a = sub_a[sub_a["concurrency"] == 64].set_index("config_tag")
    c128_a = sub_a[sub_a["concurrency"] == 128].set_index("config_tag")
    c16_a = sub_a[sub_a["concurrency"] == 16].set_index("config_tag")

    ttft_c64_red = (1.0 - c64_a.loc["vllm_mccl_topo_eplb", "ttft_mean_ms"] / c64_a.loc["vllm_agrs_no_eplb", "ttft_mean_ms"]) * 100.0
    ttft_c128_red = (1.0 - c128_a.loc["vllm_mccl_topo_eplb", "ttft_mean_ms"] / c128_a.loc["vllm_agrs_no_eplb", "ttft_mean_ms"]) * 100.0
    ax_c1.annotate(
        f"C=64: {c64_a.loc['vllm_mccl_topo_eplb', 'ttft_mean_ms']/1000:.2f}s\nvs AgRs -{ttft_c64_red:.1f}%",
        xy=(1, c64_a.loc["vllm_mccl_topo_eplb", "ttft_mean_ms"] / 1000.0 - 0.35),
        xytext=(1.05, 4.0),
        ha="center",
        fontsize=7.2,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor=C_BLUE, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
    )
    ax_c1.annotate(
        f"C=128: {c128_a.loc['vllm_mccl_topo_eplb', 'ttft_mean_ms']/1000:.2f}s\nvs AgRs -{ttft_c128_red:.1f}%",
        xy=(2, c128_a.loc["vllm_mccl_topo_eplb", "ttft_mean_ms"] / 1000.0 - 0.50),
        xytext=(1.70, 9.6),
        ha="center",
        fontsize=7.2,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor=C_NAVY, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.0),
    )
    ax_c1.set_xticks(x_c)
    ax_c1.set_xticklabels(["C=16", "C=64", "C=128"], fontsize=8.5)
    ax_c1.set_ylabel("首字延迟 TTFT 均值 (s)")
    ax_c1.set_ylim(0, 30.0)
    ax_c1.set_xlim(-0.15, 2.22)
    ax_c1.set_title("(c1) 场景 A 首字延迟 TTFT 均值", fontsize=10.2)
    ax_c1.legend(loc="upper left", fontsize=6.9, frameon=True)
    style_axes(ax_c1)

    # Annotate C=128 TPOT lowest (placed cleanly in open bottom-right area) + C=16 ITL P99 -50.3%
    tpot_topo_128 = c128_a.loc["vllm_mccl_topo_eplb", "tpot_mean_ms"]
    tpot_def_128 = c128_a.loc["vllm_mccl_default_eplb", "tpot_mean_ms"]
    tpot_no_128 = c128_a.loc["vllm_mccl_no_eplb", "tpot_mean_ms"]
    tpot_red_def = (1.0 - tpot_topo_128 / tpot_def_128) * 100.0
    tpot_red_no = (1.0 - tpot_topo_128 / tpot_no_128) * 100.0
    itl16_def = c16_a.loc["vllm_mccl_default_eplb", "itl_p99_ms"]
    itl16_topo = c16_a.loc["vllm_mccl_topo_eplb", "itl_p99_ms"]
    itl16_red = (1.0 - itl16_topo / itl16_def) * 100.0

    ax_c2.annotate(
        f"C=128 TPOT 全场最低\n{tpot_topo_128:.0f} ms\n(vs Def -{tpot_red_def:.1f}% / 无EPLB -{tpot_red_no:.1f}%)",
        xy=(2, tpot_topo_128 - 35),
        xytext=(1.32, 760),
        ha="center",
        fontsize=7.1,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#EFF6FF", edgecolor=C_NAVY, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.05),
    )
    ax_c2.text(
        0.72,
        2420,
        f"C=16 ITL P99 尾延迟:\nDefault {itl16_def:.0f} → Topo {itl16_topo:.0f} ms (-{itl16_red:.1f}%)",
        ha="center",
        va="center",
        fontsize=7.1,
        fontweight="bold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F0FDF4", edgecolor=C_TEAL, lw=0.85),
    )
    ax_c2.set_xticks(x_c)
    ax_c2.set_xticklabels(["C=16", "C=64", "C=128"], fontsize=8.5)
    ax_c2.set_ylabel("单 Token 生成延迟 TPOT 均值 (ms)")
    ax_c2.set_ylim(250, 2700)
    ax_c2.set_xlim(-0.15, 2.22)
    ax_c2.set_title("(c2) 场景 A TPOT 均值与 ITL P99 对比", fontsize=10.2)
    style_axes(ax_c2)

    # ---- Panel (d): Scenario B (1536x32 Prefill-Heavy) Total Throughput & TTFT ----
    ax_d = fig.add_subplot(gs[1, 1])
    sub_b = df[df["profile"] == "prefill_heavy_1536x32"]

    for (tag, label, color), off in zip(cfg_order, offsets):
        vals = [sub_b[(sub_b["config_tag"] == tag) & (sub_b["concurrency"] == c)]["total_throughput_tps"].iloc[0] for c in concs]
        edge = "#0F172A" if tag == "vllm_mccl_topo_eplb" else "white"
        lw = 1.0 if tag == "vllm_mccl_topo_eplb" else 0.6
        bars = ax_d.bar(x_c + off, vals, bw, label=label, color=color, edgecolor=edge, linewidth=lw)
        for bar, val in zip(bars, vals):
            ax_d.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 26,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if tag in ("vllm_mccl_topo_eplb", "vllm_mccl_default_eplb") else "normal",
                color=C_NAVY if tag == "vllm_mccl_topo_eplb" else "#334155",
            )

    # Overlay TTFT Mean on right axis for AgRs vs Topo-EPLB (scaled to avoid intersecting bar labels)
    ax_d2 = ax_d.twinx()
    ttft_b_agrs = [sub_b[(sub_b["config_tag"] == "vllm_agrs_no_eplb") & (sub_b["concurrency"] == c)]["ttft_mean_ms"].iloc[0] / 1000.0 for c in concs]
    ttft_b_topo = [sub_b[(sub_b["config_tag"] == "vllm_mccl_topo_eplb") & (sub_b["concurrency"] == c)]["ttft_mean_ms"].iloc[0] / 1000.0 for c in concs]
    l1, = ax_d2.plot(x_c, ttft_b_agrs, color=C_RED, linestyle="--", marker="x", linewidth=1.8, markersize=6.5, label="TTFT 均值: 原版 AgRs (右轴)")
    l2, = ax_d2.plot(x_c, ttft_b_topo, color=C_TEAL, linestyle="-", marker="o", linewidth=2.2, markersize=6.2, label="TTFT 均值: Topo-EPLB (右轴)")

    c128_b = sub_b[sub_b["concurrency"] == 128].set_index("config_tag")
    b_topo_vs_agrs = (c128_b.loc["vllm_mccl_topo_eplb", "total_throughput_tps"] / c128_b.loc["vllm_agrs_no_eplb", "total_throughput_tps"] - 1.0) * 100.0
    b_def_vs_no = (c128_b.loc["vllm_mccl_default_eplb", "total_throughput_tps"] / c128_b.loc["vllm_mccl_no_eplb", "total_throughput_tps"] - 1.0) * 100.0
    b_ttft_red = (1.0 - c128_b.loc["vllm_mccl_topo_eplb", "ttft_mean_ms"] / c128_b.loc["vllm_agrs_no_eplb", "ttft_mean_ms"]) * 100.0
    b_gap = (c128_b.loc["vllm_mccl_topo_eplb", "total_throughput_tps"] / c128_b.loc["vllm_mccl_default_eplb", "total_throughput_tps"] - 1.0) * 100.0

    ax_d.text(
        0.52,
        2280,
        f"客观边界（32-tok 极短输出窗）:\n"
        f"• C=128 EPLB 双雄大胜无 EPLB 基线 +{b_topo_vs_agrs:.1f}%–+{b_def_vs_no:.1f}%\n"
        f"• Topo-EPLB TTFT 均值较 AgRs 降 -{b_ttft_red:.1f}% (37.0→30.2s)\n"
        f"• 同步重排触发相位致 Topo vs Default 吞吐差 {b_gap:.1f}%（~2% 波动）",
        ha="center",
        va="center",
        fontsize=7.1,
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor=C_ORANGE, lw=0.85),
    )

    ax_d.set_xticks(x_c)
    ax_d.set_xticklabels([f"并发 C={c}\n({32 if c == 16 else c} req)" for c in concs], fontsize=8.8)
    ax_d.set_ylabel("总吞吐 Total Throughput (tok/s)")
    ax_d2.set_ylabel("首字延迟 TTFT 均值 (s)", color="#0F766E")
    ax_d2.tick_params(axis="y", colors="#0F766E")
    ax_d.set_ylim(0, 3000)
    ax_d2.set_ylim(0, 39.0)
    ax_d2.grid(False)
    ax_d2.spines["top"].set_visible(False)
    ax_d.set_title("(d) 场景 B（1536×32 Prefill 密集）总吞吐与 TTFT 客观对比")
    ax_d2.legend(handles=[l1, l2], loc="upper left", fontsize=7.2, frameon=True)
    style_axes(ax_d)

    fig.savefig(FIG_DIR / "fig7_vllm_serving_e2e.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 8: MCCL 2.11.4 Protocol Sweep (RING_LL Lock) & 36L Qwen3-8B Proof
# ---------------------------------------------------------------------------
def plot_fig8_mccl_proto_simple() -> None:
    sw = pd.read_csv(PHASE2_DIR / "mccl_proto_sweep.csv")
    q8 = pd.read_csv(PHASE2_DIR / "qwen8b_mccl_proto_comparison.csv")
    sw256 = sw[sw["size_mb"] == 256]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.9))
    fig.suptitle(
        "MCCL 2.11.4 协议锁定实证（MCCL_PROTO=Simple 失效）与 36 层 Qwen3-8B 2.41× 调参提速",
        fontsize=13.2,
        fontweight="bold",
        y=0.975,
    )

    # ---- Left (a): 256MB Protocol & Algorithm Sweep ----
    proto_specs = [
        ("pure_default_unconfigured", "原生未调参", C_GRAY),
        ("default_BUFF8M_CH28", "默认 (BUFF8M+CH28)", C_NAVY),
        ("PROTO=Simple_BUFF8M_CH28", "PROTO=Simple", C_BLUE),
        ("PROTO=Simple_ALGO=Ring_BUFF8M_CH28", "Simple+Ring", C_TEAL),
        ("PROTO=Simple_ALGO=Tree_BUFF8M_CH28", "Simple+Tree", C_ORANGE),
        ("PROTO=LL128_BUFF8M_CH28", "PROTO=LL128", C_PURPLE),
    ]
    col_specs = [
        ("W8_full_dual_switch", "AllReduce", "8卡 AllReduce\n(256 MB)"),
        ("W8_full_dual_switch", "ReduceScatter", "8卡 ReduceScatter\n(256 MB)"),
        ("W4_intra_switch", "AlltoAll", "4卡同Switch\nAlltoAll (256 MB)"),
        ("W8_full_dual_switch", "AlltoAll", "8卡跨Switch\nAlltoAll (256 MB)"),
    ]

    x = np.arange(len(col_specs))
    n_bars = len(proto_specs)
    bw = 0.13
    for i, (tag, label, color) in enumerate(proto_specs):
        off = (i - (n_bars - 1) / 2.0) * bw
        vals = [
            sw256[(sw256["topo_group"] == grp) & (sw256["op"] == op) & (sw256["tag"] == tag)]["bus_bw_gbs"].iloc[0]
            for grp, op, _ in col_specs
        ]
        bars = ax1.bar(x + off, vals, bw, label=label, color=color, edgecolor="white", linewidth=0.5)
        # Annotate pure_default and default_BUFF8M_CH28 with clean horizontal spacing
        if tag in ("pure_default_unconfigured", "default_BUFF8M_CH28"):
            for j, (bar, v) in enumerate(zip(bars, vals)):
                bx = bar.get_x() + bar.get_width() / 2.0
                if j >= 2:
                    # Slight horizontal shift so adjacent AlltoAll labels never crowd
                    bx = bx - 0.04 if tag == "pure_default_unconfigured" else bx + 0.05
                    by = v + (0.6 if tag == "pure_default_unconfigured" else 1.55)
                else:
                    by = v + 0.65
                ax1.text(
                    bx,
                    by,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold" if tag == "default_BUFF8M_CH28" else "normal",
                    color=C_NAVY if tag == "default_BUFF8M_CH28" else "#475569",
                )

    w4_a2a = sw256[(sw256["topo_group"] == "W4_intra_switch") & (sw256["op"] == "AlltoAll") & (sw256["tag"] == "default_BUFF8M_CH28")]["bus_bw_gbs"].iloc[0]
    w8_a2a = sw256[(sw256["topo_group"] == "W8_full_dual_switch") & (sw256["op"] == "AlltoAll") & (sw256["tag"] == "default_BUFF8M_CH28")]["bus_bw_gbs"].iloc[0]
    w8_ar_raw = sw256[(sw256["topo_group"] == "W8_full_dual_switch") & (sw256["op"] == "AllReduce") & (sw256["tag"] == "pure_default_unconfigured")]["bus_bw_gbs"].iloc[0]
    w8_ar_tuned = sw256[(sw256["topo_group"] == "W8_full_dual_switch") & (sw256["op"] == "AllReduce") & (sw256["tag"] == "default_BUFF8M_CH28")]["bus_bw_gbs"].iloc[0]

    # Callout: Protocol lock
    ax1.text(
        0.52,
        29.8,
        f"BUFF8M+CH28 提速 {w8_ar_tuned/w8_ar_raw:.2f}×，但全部 5 种\n"
        f"协议/算法带宽完全平齐（波动 < ±0.2%）：\n"
        f"MCCL_DEBUG 虽解析 Simple 并清零 Ring/LL 表，\n"
        f"二进制仍强制锁定 RING_LL 核函数",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#EFF6FF", edgecolor=C_BLUE, lw=0.95),
    )

    # Callout: 2.50x (2.46x @CH16) AlltoAll cross-switch cliff
    ax1.annotate(
        "",
        xy=(2.95, w8_a2a + 2.5),
        xytext=(2.32, w4_a2a - 0.8),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.8, connectionstyle="arc3,rad=-0.18"),
    )
    ax1.text(
        3.02,
        32.5,
        f"AlltoAll 跨 Switch\n物理断崖\n{w4_a2a:.1f} → {w8_a2a:.1f} GB/s\n({w4_a2a/w8_a2a:.2f}× 直降)",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor=C_RED, lw=0.9),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([c[2] for c in col_specs], fontsize=8.6)
    ax1.set_ylabel("总线带宽 BusBW (GB/s)")
    ax1.set_ylim(0, 48.0)
    ax1.set_xlim(-0.55, 3.62)
    ax1.set_title("(a) 256 MB 集合通信协议/算法扫描（±0.2% 全平齐）")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.3, frameon=True)
    style_axes(ax1)

    # ---- Right (b): 36L Qwen3-8B Real Training Step Time & Throughput ----
    bar_labels = [
        "FSDP2\n原生未调参",
        "FSDP2\n默认+BUFF8M\n+CH28",
        "FSDP2\nPROTO=Simple\n+BUFF8M+CH28",
        "2×4 HSDP\n默认+BUFF8M\n+CH28",
        "2×4 HSDP\nPROTO=Simple\n+BUFF8M+CH28",
    ]
    step_s = q8["mean_step_ms"].values / 1000.0
    tps = q8["tokens_per_sec"].values
    mfu = q8["mfu_76_26tf_pct"].values
    exp_mccl = q8["exposed_mccl_pct"].values

    bar_colors = [C_GRAY, C_NAVY, C_BLUE, C_ORANGE, "#D35400"]
    x2 = np.arange(len(bar_labels))
    bars2 = ax2.bar(x2, step_s, width=0.56, color=bar_colors, edgecolor="#1E293B", linewidth=0.75)

    for i, (bar, s_val, t_val, m_val) in enumerate(zip(bars2, step_s, tps, mfu)):
        lbl = f"{s_val:.3f} s" if i >= 1 else f"{s_val:.2f} s"
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            s_val + 0.22,
            f"{lbl}\n({t_val:.0f} tok/s)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold" if i in (0, 1, 2) else "normal",
            color="#0F172A",
        )

    # Speedup arrow 0 -> 1 (clean curved arrow staying left of FSDP2 bracket, zero crossings!)
    speedup = step_s[0] / step_s[1]
    ax2.annotate(
        "",
        xy=(0.76, step_s[1] + 1.35),
        xytext=(0.30, step_s[0] - 0.55),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.7, connectionstyle="arc3,rad=-0.22"),
    )
    ax2.text(
        1.15,
        11.65,
        f"BUFF8M+CH28 调参\n{speedup:.2f}× 端到端提速\nMFU {mfu[0]:.2f}% → {mfu[1]:.2f}%",
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDF4", edgecolor=C_TEAL, lw=0.95),
    )

    # Zero-diff brackets for FSDP2 and HSDP pairs
    for idx_l, idx_r, y_br, label_txt, col in [
        (1, 2, 7.20, f"FSDP2 几乎完全重合\nΔ = {(step_s[2]-step_s[1])/step_s[1]*100:+.2f}% | 暴露 MCCL {exp_mccl[2]:.1f}%", C_BLUE),
        (3, 4, 9.15, f"2×4 HSDP 完全重合\nΔ = {(step_s[4]-step_s[3])/step_s[3]*100:+.2f}% | 暴露 MCCL {exp_mccl[4]:.1f}%", C_RED),
    ]:
        ax2.plot([idx_l, idx_l, idx_r, idx_r], [y_br - 0.25, y_br, y_br, y_br - 0.25], color=col, lw=1.3)
        ax2.text(
            (idx_l + idx_r) / 2.0,
            y_br + 0.20,
            label_txt,
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
            color=col,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=col, lw=0.8),
        )

    ax2.text(
        3.15,
        12.70,
        "Perfetto 实锤（qwen8b_*_simple.json.gz）：\nPROTO=Simple 下 Top Kernel 仍为 RING_LL",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color="#7C2D12",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFF7ED", edgecolor=C_ORANGE, lw=0.9),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(bar_labels, fontsize=8.1)
    ax2.set_ylabel("单步训练耗时 Mean Step Time (s，越低越好)")
    ax2.set_ylim(0, 14.3)
    ax2.set_title("(b) 36 层全量 Qwen3-8B 训练步时与吞吐（8 卡, bsz=2, seq=512）")
    style_axes(ax2)

    plt.tight_layout(rect=[0, 0, 1, 0.935])
    fig.savefig(FIG_DIR / "fig8_mccl_proto_simple.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Chinese analysis figures for topo-moe-ep.")
    parser.add_argument("--phase2-only", action="store_true", help="Only regenerate fig7 and fig8.")
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    if not args.phase2_only:
        plot_fig1_mccl_roofline()
        plot_fig2_router_skew_and_drift()
        plot_fig3_moe48l_ablation()
        plot_fig4_pareto_and_migration()
        plot_fig5_mp22_hardware_findings()
        plot_fig6_qwen8b_async_dcp()
    plot_fig7_vllm_serving_e2e()
    plot_fig8_mccl_proto_simple()
    print("Regenerated figures in:", FIG_DIR)


if __name__ == "__main__":
    main()
