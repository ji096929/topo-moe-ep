#!/usr/bin/env python3
"""Generate Phase 3 publication-quality Chinese figures (fig9..fig11) for topo-moe-ep.

Every plotted data point is programmatically loaded from:
  - results/s4000_8gpu/phase3_3d_usp/
  - results/s4000_8gpu/phase3_l2_kv/
  - results/s4000_8gpu/phase3_drift/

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
P3_3D_DIR = RESULTS_DIR / "phase3_3d_usp"
P3_KV_DIR = RESULTS_DIR / "phase3_l2_kv"
P3_DRIFT_DIR = RESULTS_DIR / "phase3_drift"
FIG_DIR = REPO_ROOT / "docs" / "figures"

# Consistent academic palette matching fig1..fig8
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
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.9,
        "ytick.labelsize": 8.9,
        "legend.fontsize": 8.3,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "#CBD5E1",
    })


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 9: 3D Parallelism (Qwen3-8B / 14B) + 16K-128K Hybrid USP
# ---------------------------------------------------------------------------
def plot_fig9_3d_and_usp() -> None:
    df_8b = pd.read_csv(P3_3D_DIR / "06_3d_parallel_8b.csv")
    df_14b = pd.read_csv(P3_3D_DIR / "06_3d_parallel_14b.csv")
    df_usp = pd.read_csv(P3_3D_DIR / "06_hybrid_usp_16k_128k.csv")

    fig = plt.figure(figsize=(14.8, 8.8))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.25, top=0.90, bottom=0.08, left=0.07, right=0.97)
    fig.suptitle(
        "8×MTT S4000 双 Switch 拓扑感知 3D 并行（Qwen3-8B/14B）与 16K–128K 混合上下文并行（USP）实测",
        fontsize=13.2,
        fontweight="bold",
        y=0.965,
    )

    modes_3d = ["tp4_pp2_blind", "tp4_pp2_topo", "tp2_pp2_dp2_1f1b"]
    labels_3d = ["TP4+PP2 拓扑盲\n(TP 跨 Switch)", "TP4+PP2 拓扑感知\n(TP 锁同 Switch)", "TP2+PP2+DP2\n(1F1B 3D 并行)"]
    colors_3d = [C_RED, C_BLUE, C_TEAL]

    # (a1) 3D Parallel Throughput
    ax_a1 = fig.add_subplot(gs[0, 0])
    style_axes(ax_a1)
    x = np.arange(2)
    w = 0.24
    for i, (m, lbl, col) in enumerate(zip(modes_3d, labels_3d, colors_3d)):
        v8 = float(df_8b.loc[df_8b["mode"] == m, "tokens_per_sec"].iloc[0])
        v14 = float(df_14b.loc[df_14b["mode"] == m, "tokens_per_sec"].iloc[0])
        vals = [v8, v14]
        bars = ax_a1.bar(x + (i - 1) * w, vals, width=w * 0.92, label=lbl.replace("\n", " "), color=col, edgecolor="white", linewidth=0.7)
        for b, v in zip(bars, vals):
            ax_a1.text(b.get_x() + b.get_width() / 2, v + 38, f"{v:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1E293B")

    # Speedup annotations
    v8_blind = float(df_8b.loc[df_8b["mode"] == "tp4_pp2_blind", "tokens_per_sec"].iloc[0])
    v8_3d = float(df_8b.loc[df_8b["mode"] == "tp2_pp2_dp2_1f1b", "tokens_per_sec"].iloc[0])
    v14_blind = float(df_14b.loc[df_14b["mode"] == "tp4_pp2_blind", "tokens_per_sec"].iloc[0])
    v14_topo = float(df_14b.loc[df_14b["mode"] == "tp4_pp2_topo", "tokens_per_sec"].iloc[0])
    v14_3d = float(df_14b.loc[df_14b["mode"] == "tp2_pp2_dp2_1f1b", "tokens_per_sec"].iloc[0])
    ax_a1.annotate(
        f"+{(v8_3d/v8_blind - 1)*100:.1f}% vs 拓扑盲",
        xy=(0 + w, v8_3d + 270),
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.22", fc="#E8F8F5", ec=C_TEAL, lw=0.8),
    )
    ax_a1.annotate(
        f"Topo +{(v14_topo/v14_blind - 1)*100:.1f}% | 3D +{(v14_3d/v14_blind - 1)*100:.1f}%",
        xy=(1 + 0.08, v14_3d + 260),
        ha="center",
        fontsize=8.1,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.22", fc="#EBF5FB", ec=C_BLUE, lw=0.8),
    )
    ax_a1.set_xticks(x)
    ax_a1.set_xticklabels(["Qwen3-8B (36 层, GBS=8, S=1K)", "Qwen3-14B (40 层, GBS=8, S=1K)"])
    ax_a1.set_ylabel("训练吞吐 (tok/s)")
    ax_a1.set_ylim(0, 2900)
    ax_a1.set_title("(a1) 3D 并行端到端吞吐对比（1F1B 流水调度）")
    ax_a1.legend(loc="upper right", frameon=True)

    # (a2) 3D Parallel Cross-Switch Traffic (GiB)
    ax_a2 = fig.add_subplot(gs[1, 0])
    style_axes(ax_a2)
    for i, (m, lbl, col) in enumerate(zip(modes_3d, labels_3d, colors_3d)):
        t8 = float(df_8b.loc[df_8b["mode"] == m, "total_cross_switch_mb"].iloc[0]) / 1024.0
        t14 = float(df_14b.loc[df_14b["mode"] == m, "total_cross_switch_mb"].iloc[0]) / 1024.0
        vals = [t8, t14]
        bars = ax_a2.bar(x + (i - 1) * w, vals, width=w * 0.92, label=lbl.replace("\n", " "), color=col, edgecolor="white", linewidth=0.7)
        for b, v in zip(bars, vals):
            ax_a2.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1E293B")

    t8_b = float(df_8b.loc[df_8b["mode"] == "tp4_pp2_blind", "total_cross_switch_mb"].iloc[0])
    t8_t = float(df_8b.loc[df_8b["mode"] == "tp4_pp2_topo", "total_cross_switch_mb"].iloc[0])
    t14_b = float(df_14b.loc[df_14b["mode"] == "tp4_pp2_blind", "total_cross_switch_mb"].iloc[0])
    t14_t = float(df_14b.loc[df_14b["mode"] == "tp4_pp2_topo", "total_cross_switch_mb"].iloc[0])

    ax_a2.annotate(
        f"TP 锁同域仅剩 P2P\n-{(1 - t8_t/t8_b)*100:.1f}%",
        xy=(0, t8_t / 1024.0 + 3.2),
        xytext=(0.0, 14.5),
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color=C_NAVY,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.22", fc="#EBF5FB", ec=C_BLUE, lw=0.8),
    )
    ax_a2.annotate(
        f"TP 锁同域仅剩 P2P\n-{(1 - t14_t/t14_b)*100:.1f}%",
        xy=(1, t14_t / 1024.0 + 3.2),
        xytext=(1.0, 17.5),
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color=C_NAVY,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.22", fc="#EBF5FB", ec=C_BLUE, lw=0.8),
    )
    ax_a2.set_xticks(x)
    ax_a2.set_xticklabels(["Qwen3-8B (36 层)", "Qwen3-14B (40 层)"])
    ax_a2.set_ylabel("单步跨 Switch 通信总量 (GiB)")
    ax_a2.set_ylim(0, 62)
    ax_a2.set_title("(a2) 单步跨 Switch 通信量：TP4 锁域直降 98.1%–98.3%")
    ax_a2.text(
        0.02,
        0.88,
        "注：TP2+PP2+DP2 的跨 Switch 流量全为步末低频梯度\nAllReduce，步内高频 TP/PP 全锁在同 Switch MPB 内",
        transform=ax_a2.transAxes,
        fontsize=7.9,
        color="#475569",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.7),
    )

    # (b1) 16K-128K USP Total Latency
    ax_b1 = fig.add_subplot(gs[0, 1])
    style_axes(ax_b1)
    seqs = [16384, 32768, 65536, 131072]
    seq_labels = ["16K", "32K", "64K", "128K"]
    xs = np.arange(len(seqs))
    usp_modes = [
        ("ulysses_8", "Ulysses-8 (跨 Switch AlltoAll)", C_ORANGE, "-o"),
        ("ring_8", "Ring-8 (全环形 P2P)", C_RED, "--s"),
        ("hybrid_usp_4x2", "Hybrid USP 4×2 (同域4 × 跨域Ring2)", C_TEAL, "-D"),
    ]
    for m, lbl, col, fmt in usp_modes:
        sub = df_usp[df_usp["mode"] == m].set_index("seq_len")
        y = [float(sub.loc[s, "mean_total_ms"]) for s in seqs]
        ax_b1.plot(xs, y, fmt, label=lbl, color=col, linewidth=2.2, markersize=6.2)

    r64 = float(df_usp[(df_usp["mode"] == "ring_8") & (df_usp["seq_len"] == 65536)]["mean_total_ms"].iloc[0])
    h64 = float(df_usp[(df_usp["mode"] == "hybrid_usp_4x2") & (df_usp["seq_len"] == 65536)]["mean_total_ms"].iloc[0])
    r128 = float(df_usp[(df_usp["mode"] == "ring_8") & (df_usp["seq_len"] == 131072)]["mean_total_ms"].iloc[0])
    h128 = float(df_usp[(df_usp["mode"] == "hybrid_usp_4x2") & (df_usp["seq_len"] == 131072)]["mean_total_ms"].iloc[0])
    u128 = float(df_usp[(df_usp["mode"] == "ulysses_8") & (df_usp["seq_len"] == 131072)]["mean_total_ms"].iloc[0])

    ax_b1.annotate(
        f"64K: 较 Ring-8 快 {r64/h64:.2f}×\n({r64:.1f} → {h64:.1f} ms)",
        xy=(2, h64),
        xytext=(0.45, 200),
        fontsize=8.2,
        fontweight="bold",
        color=C_NAVY,
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0F9FF", ec=C_BLUE, lw=0.8),
    )
    ax_b1.annotate(
        f"128K: 较 Ring-8 快 {r128/h128:.2f}×\n({r128:.1f} → {h128:.1f} ms)\n与 Ulysses-8 ({u128:.1f} ms) 持平",
        xy=(3, h128),
        xytext=(1.15, 315),
        fontsize=8.1,
        fontweight="bold",
        color=C_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="#E8F8F5", ec=C_TEAL, lw=0.8),
    )
    ax_b1.set_xticks(xs)
    ax_b1.set_xticklabels(seq_labels)
    ax_b1.set_xlabel("上下文序列长度（8 卡 Qwen3 Attention 层）")
    ax_b1.set_ylabel("单层总耗时 (ms)")
    ax_b1.set_ylim(0, 585)
    ax_b1.set_title("(b1) 16K–128K 上下文并行单层总耗时（余弦相似度 ≥ 0.999999）")
    ax_b1.legend(loc="upper left", frameon=True)

    # (b2) 16K-128K AlltoAll Communication Latency
    ax_b2 = fig.add_subplot(gs[1, 1])
    style_axes(ax_b2)
    bw = 0.32
    u_a2a = [float(df_usp[(df_usp["mode"] == "ulysses_8") & (df_usp["seq_len"] == s)]["mean_a2a_ms"].iloc[0]) for s in seqs]
    h_a2a = [float(df_usp[(df_usp["mode"] == "hybrid_usp_4x2") & (df_usp["seq_len"] == s)]["mean_a2a_ms"].iloc[0]) for s in seqs]
    b1 = ax_b2.bar(xs - bw / 2, u_a2a, width=bw * 0.92, label="Ulysses-8 跨 Switch AlltoAll (ms)", color=C_ORANGE, edgecolor="white")
    b2 = ax_b2.bar(xs + bw / 2, h_a2a, width=bw * 0.92, label="Hybrid USP 4×2 同 Switch AlltoAll (ms)", color=C_TEAL, edgecolor="white")

    for bi, v in zip(b1, u_a2a):
        ax_b2.text(bi.get_x() + bi.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=8.3, color="#9A3412", fontweight="bold")
    for bi, v in zip(b2, h_a2a):
        ax_b2.text(bi.get_x() + bi.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=8.3, color="#0F766E", fontweight="bold")

    for idx_s, s_lbl in [(2, "64K"), (3, "128K")]:
        ratio = u_a2a[idx_s] / h_a2a[idx_s]
        ax_b2.annotate(
            f"{s_lbl} AlltoAll 提速 {ratio:.2f}×\n(-{(1 - h_a2a[idx_s]/u_a2a[idx_s])*100:.1f}%)",
            xy=(idx_s + bw / 2, h_a2a[idx_s] + 1.4),
            xytext=(idx_s - 0.55 if idx_s == 2 else 2.25, 13.8 if idx_s == 2 else 19.6),
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color=C_NAVY,
            arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.1),
            bbox=dict(boxstyle="round,pad=0.22", fc="#FEF9E7", ec=C_ORANGE, lw=0.8),
        )

    ax_b2.set_xticks(xs)
    ax_b2.set_xticklabels(seq_labels)
    ax_b2.set_xlabel("上下文序列长度（突破 GQA KV-Head=8 跨卡限制）")
    ax_b2.set_ylabel("AlltoAll 集合通信耗时 (ms)")
    ax_b2.set_ylim(0, 24.5)
    ax_b2.set_title("(b2) Hybrid USP 4×2 消除跨 Switch AlltoAll（精确匹配 2.46× 硬件断崖）")
    ax_b2.legend(loc="upper left", frameon=True)

    out_path = FIG_DIR / "fig9_3d_and_usp.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 10: 985 GB Host RAM L2 KV Cache Offload (Crossover + Contention + Replay)
# ---------------------------------------------------------------------------
def plot_fig10_l2_kv_offload() -> None:
    df_cross = pd.read_csv(P3_KV_DIR / "07_l2_kv_crossover.csv")
    df_cont = pd.read_csv(P3_KV_DIR / "07_l2_kv_multi_gpu_contention.csv")
    df_rep = pd.read_csv(P3_KV_DIR / "07_l2_kv_replay.csv")

    fig = plt.figure(figsize=(15.0, 9.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.24, top=0.90, bottom=0.08, left=0.07, right=0.97)
    fig.suptitle(
        "985 GB 主机内存 L2 KV Cache 卸载系统：Prefill 交叉点、8 卡并发 DDR5 竞争拐点与多轮重放 TTFT 评测",
        fontsize=13.0,
        fontweight="bold",
        y=0.965,
    )

    seqs = [512, 1024, 2048, 4096, 8192, 16384, 32768]
    seq_labels = ["512", "1K", "2K", "4K", "8K", "16K", "32K"]
    xs = np.arange(len(seqs))

    # (a1) Qwen3-8B Crossover & (a2) Qwen3-30B-A3B Crossover
    for col_idx, (model_key, title_str, note_txt) in enumerate([
        ("qwen3_8b", "(a1) Qwen3-8B (36层, 144 KiB/tok) 重算 vs L2 卸载交叉点", "KV 误差=0.0 | 输出误差=0.0\n固定锁页池 256 MiB/卡"),
        ("qwen3_30b_a3b", "(a2) Qwen3-30B-A3B (48层 MoE, 96 KiB/tok) 重算 vs L2 卸载", "KV 误差=0.0 (位级精确)\n注：BF16 MoE index_add_ 存在 1 ULP 浮点次序差"),
    ]):
        ax = fig.add_subplot(gs[0, col_idx])
        style_axes(ax)
        sub = df_cross[df_cross["model"] == model_key].set_index("seq_len")
        y_rec = [float(sub.loc[s, "prefill_recompute_ms"]) for s in seqs]
        y_l1 = [float(sub.loc[s, "l1_hit_suffix_only_ms"]) for s in seqs]
        y_sync = [float(sub.loc[s, "restore_sync_plus_suffix_ms"]) for s in seqs]
        y_async = [float(sub.loc[s, "restore_async_pipelined_ms"]) for s in seqs]
        sp32 = float(sub.loc[32768, "speedup_async_vs_recompute"])
        ov32 = float(sub.loc[32768, "pipelined_overlap_gain_pct"])

        ax.plot(xs, y_rec, "-o", color=C_RED, lw=2.3, ms=5.8, label="全量 Prefill 重算 (Recompute)")
        ax.plot(xs, y_sync, "-s", color=C_ORANGE, lw=2.0, ms=5.3, label="同步 L2 恢复 + 后缀计算")
        ax.plot(xs, y_async, "-D", color=C_TEAL, lw=2.3, ms=5.8, label="异步逐层流水 L2 恢复（本文）")
        ax.plot(xs, y_l1, "--^", color=C_BLUE, lw=1.8, ms=5.0, label="GPU 显存 L1 命中上限 (仅后缀)")

        ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels(seq_labels)
        ax.set_xlabel("前缀长度 Prefix Length（追加后缀 = 256 tokens）")
        ax.set_ylabel("单次 TTFT 延迟 (ms，对数刻度)")
        ax.set_ylim(80, 42000)
        ax.set_title(title_str)
        ax.legend(loc="upper left", fontsize=8.0, frameon=True)

        ax.annotate(
            "",
            xy=(6, y_async[-1] * 1.12),
            xytext=(6, y_rec[-1] * 0.88),
            arrowprops=dict(arrowstyle="<->", color=C_TEAL, lw=1.8),
        )
        ax.annotate(
            f"32K 异步 L2 提速 {sp32:.2f}×\n({y_rec[-1]:.0f} → {y_async[-1]:.0f} ms)\n逐层流水掩盖 +{ov32:.1f}%",
            xy=(6, np.sqrt(y_rec[-1] * y_async[-1])),
            xytext=(3.25, 4200 if col_idx == 0 else 5800),
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color=C_NAVY,
            arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
            bbox=dict(boxstyle="round,pad=0.25", fc="#E8F8F5", ec=C_TEAL, lw=0.85),
        )
        ax.text(
            0.02,
            0.04,
            note_txt,
            transform=ax.transAxes,
            fontsize=7.6,
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.7),
        )

    # (b) Multi-GPU Host Contention (1 vs 4 vs 8 GPUs)
    ax_b = fig.add_subplot(gs[1, 0])
    style_axes(ax_b)
    gpu_configs = ["1_gpu_isolated", "4_gpu_same_switch", "8_gpu_dual_switch"]
    gpu_labels = ["1 卡独占\n(单 PCIe 链路)", "4 卡同 Switch\n(左域并发)", "8 卡全机并发\n(双 Switch 抢占 DDR5)"]
    xg = np.arange(len(gpu_configs))

    # Plot aggregate restore GB/s bars for 8B (16K, 32K) and 30B-A3B (8K, 16K, 32K) cleanly
    series = [
        ("qwen3_8b", 16384, "8B 16K (2.25 GiB/卡)", C_NAVY),
        ("qwen3_8b", 32768, "8B 32K (4.50 GiB/卡)", C_BLUE),
        ("qwen3_30b_a3b", 16384, "30B-A3B 16K (1.50 GiB/卡)", C_TEAL),
        ("qwen3_30b_a3b", 32768, "30B-A3B 32K (3.00 GiB/卡)", C_PURPLE),
    ]
    bw = 0.18
    for i, (mk, sl, lbl, col) in enumerate(series):
        agg_vals = []
        per_vals = []
        for gc in gpu_configs:
            row = df_cont[(df_cont["model"] == mk) & (df_cont["seq_len"] == sl) & (df_cont["topology_config"] == gc)].iloc[0]
            agg_vals.append(float(row["aggregate_restore_gbs"]))
            per_vals.append(float(row["per_gpu_restore_gbs"]))
        bars = ax_b.bar(xg + (i - 1.5) * bw, agg_vals, width=bw * 0.90, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        for b, av, pv in zip(bars, agg_vals, per_vals):
            ax_b.text(b.get_x() + b.get_width() / 2, av + 0.9, f"{av:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1E293B")

    ax_b.axhspan(55.0, 60.5, color="#FDEBD0", alpha=0.55, zorder=0)
    ax_b.axhline(57.5, color=C_ORANGE, linestyle="--", linewidth=1.2, zorder=1)
    ax_b.text(
        1.15,
        66.0,
        "主机 DDR5 / Root Complex 聚合带宽天花板（55–60 GB/s）\n8 卡并发单卡带宽由 15.1–16.0 降至 7.4–8.3 GB/s（2.0×–2.16× 降速）",
        ha="center",
        fontsize=7.9,
        fontweight="bold",
        color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec=C_ORANGE, lw=0.8),
    )
    ax_b.set_xticks(xg)
    ax_b.set_xticklabels(gpu_labels)
    ax_b.set_ylabel("整机聚合 H2D 恢复带宽 (GB/s)")
    ax_b.set_ylim(0, 88)
    ax_b.set_title("(b) 1/4/8 卡多卡并发主机内存带宽竞争实测（含真实瓶颈边界）")
    ax_b.legend(loc="upper center", fontsize=7.8, ncol=2, frameon=True)

    # (c) Multi-Turn Agent/RAG Replay Revisit TTFT P99
    ax_c = fig.add_subplot(gs[1, 1])
    style_axes(ax_c)
    rep_modes = [
        ("gpu_prefix_cache_only", "仅 GPU L1 缓存\n(4×超订驱逐后重算)", C_RED),
        ("l2_cpu_offload_sync", "主机内存 L2 卸载\n(同步恢复)", C_ORANGE),
        ("l2_cpu_offload_async_prefetch", "主机内存 L2 卸载\n(异步预取 + 256 MiB 锁页池)", C_TEAL),
    ]
    xr = np.arange(2)
    rw = 0.24
    for i, (rm, lbl, col) in enumerate(rep_modes):
        v8 = float(df_rep[(df_rep["model"] == "qwen3_8b") & (df_rep["mode"] == rm)]["revisit_ttft_p99_ms"].iloc[0])
        v30 = float(df_rep[(df_rep["model"] == "qwen3_30b_a3b") & (df_rep["mode"] == rm)]["revisit_ttft_p99_ms"].iloc[0])
        vals = [v8, v30]
        bars = ax_c.bar(xr + (i - 1) * rw, vals, width=rw * 0.90, label=lbl.replace("\n", " "), color=col, edgecolor="white", linewidth=0.7)
        for b, v in zip(bars, vals):
            ax_c.text(b.get_x() + b.get_width() / 2, v + 32, f"{v:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1E293B")

    v8_l1 = float(df_rep[(df_rep["model"] == "qwen3_8b") & (df_rep["mode"] == "gpu_prefix_cache_only")]["revisit_ttft_p99_ms"].iloc[0])
    v8_as = float(df_rep[(df_rep["model"] == "qwen3_8b") & (df_rep["mode"] == "l2_cpu_offload_async_prefetch")]["revisit_ttft_p99_ms"].iloc[0])
    v30_l1 = float(df_rep[(df_rep["model"] == "qwen3_30b_a3b") & (df_rep["mode"] == "gpu_prefix_cache_only")]["revisit_ttft_p99_ms"].iloc[0])
    v30_as = float(df_rep[(df_rep["model"] == "qwen3_30b_a3b") & (df_rep["mode"] == "l2_cpu_offload_async_prefetch")]["revisit_ttft_p99_ms"].iloc[0])

    ax_c.annotate(
        f"重访 TTFT P99\n-{(1 - v8_as/v8_l1)*100:.1f}% ({v8_l1/v8_as:.2f}×)",
        xy=(0 + rw, v8_as + 115),
        xytext=(0 + rw + 0.05, 840),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color=C_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3),
        bbox=dict(boxstyle="round,pad=0.25", fc="#E8F8F5", ec=C_TEAL, lw=0.85),
    )
    ax_c.annotate(
        f"重访 TTFT P99\n-{(1 - v30_as/v30_l1)*100:.1f}% ({v30_l1/v30_as:.2f}×)",
        xy=(1 + rw, v30_as + 115),
        xytext=(1 + rw - 0.02, 1120),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color=C_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3),
        bbox=dict(boxstyle="round,pad=0.25", fc="#E8F8F5", ec=C_TEAL, lw=0.85),
    )
    ax_c.set_xticks(xr)
    ax_c.set_xticklabels(["Qwen3-8B\n(L2 峰值 18.0 GiB, 命中率 95.3%)", "Qwen3-30B-A3B\n(L2 峰值 12.0 GiB, 命中率 95.3%)"])
    ax_c.set_ylabel("多轮重访 TTFT P99 延迟 (ms)")
    ax_c.set_ylim(0, 2320)
    ax_c.set_title("(c) 多轮 Agent/RAG 重放重访 TTFT P99（32 会话×3 轮，4× 超订）")
    ax_c.legend(loc="upper left", fontsize=7.9, frameon=True)

    out_path = FIG_DIR / "fig10_l2_kv_offload.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 11: 15-Minute Online vLLM Domain-Drift Self-Healing Curve
# ---------------------------------------------------------------------------
def plot_fig11_vllm_drift_self_healing() -> None:
    ts = pd.read_csv(P3_DRIFT_DIR / "08_vllm_drift_timeseries.csv")
    ev = pd.read_csv(P3_DRIFT_DIR / "08_vllm_drift_rebalance_events.csv")
    summary = json.loads((P3_DRIFT_DIR / "08_vllm_drift_summary.json").read_text(encoding="utf-8"))

    ts_def = ts[ts["variant"] == "vllm_mccl_default_eplb"].sort_values("elapsed_s")
    ts_topo = ts[ts["variant"] == "vllm_mccl_topo_eplb"].sort_values("elapsed_s")
    ev_def = ev[ev["variant"] == "vllm_mccl_default_eplb"].sort_values("trigger_elapsed_s")
    ev_topo = ev[ev["variant"] == "vllm_mccl_topo_eplb"].sort_values("trigger_elapsed_s")

    v_def = summary["variants"]["vllm_mccl_default_eplb"]
    v_topo = summary["variants"]["vllm_mccl_topo_eplb"]
    cmp = summary["comparison_topo_vs_default"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.4, 8.6), sharex=True, gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.16})
    fig.subplots_adjust(top=0.90, bottom=0.08, left=0.075, right=0.975)
    fig.suptitle(
        "真实 vLLM 0.29.1.musa 8 卡 15 分钟（900 s）连续在线领域漂移自愈曲线（C=64, 1024×128, 零失败请求）",
        fontsize=12.8,
        fontweight="bold",
        y=0.965,
    )

    # Phase shading on both subplots
    phase_bands = [
        (0, 300, "#EFF6FF", "Phase 1 (0–300 s)：代码 + 数学"),
        (300, 600, "#FEF9E7", "Phase 2 (300–600 s)：中文 + 英文长文"),
        (600, 900, "#ECFDF5", "Phase 3 (600–900 s)：四领域混合"),
    ]
    for ax in (ax1, ax2):
        style_axes(ax)
        for s0, s1, bg, _ in phase_bands:
            ax.axvspan(s0, s1, color=bg, alpha=0.55, zorder=0)
        ax.axvline(300, color="#64748B", linestyle="--", linewidth=1.3, zorder=2)
        ax.axvline(600, color="#64748B", linestyle="--", linewidth=1.3, zorder=2)

    # Top subplot: Cross-Switch Token Ratio (%)
    ax1.plot(
        ts_def["elapsed_s"],
        ts_def["mccl_cross_sw_pct"],
        color=C_RED,
        lw=2.1,
        marker="o",
        ms=3.2,
        alpha=0.88,
        label=f"vLLM Default-EPLB（均值 {v_def['mccl_cross_sw_pct_mean']:.2f}%，拓扑盲平直）",
        zorder=3,
    )
    ax1.plot(
        ts_topo["elapsed_s"],
        ts_topo["mccl_cross_sw_pct"],
        color=C_TEAL,
        lw=2.3,
        marker="D",
        ms=3.6,
        label=f"Topo-EPLB + Source-Aware（均值 {v_topo['mccl_cross_sw_pct_mean']:.2f}%，{cmp['cross_sw_assign_pct_delta']:+.2f} pp）",
        zorder=4,
    )

    # Plot rebalance event markers for Topo-EPLB (after-rebalance levels)
    ax1.scatter(
        ev_topo["finish_elapsed_s"],
        ev_topo["cross_sw_assign_after_pct"],
        s=75,
        marker="*",
        color=C_NAVY,
        edgecolors="white",
        linewidths=0.6,
        zorder=6,
        label="Topo-EPLB 在线重排完成点（共 6 次，匈牙利复用）",
    )

    # Phase banner text at top of ax1
    for s0, s1, _, title_p in phase_bands:
        ax1.text((s0 + s1) / 2, 57.0, title_p, ha="center", va="center", fontsize=9.0, fontweight="bold", color="#334155")

    # Annotate drift spike & self-healing after t=300s (0-based event_idx 2/3/4 = 3rd/4th/5th rebalances)
    e2 = ev_topo.iloc[2]  # 3rd rebalance (Phase 2 #1), trigger ~382.8s: before 38.34 -> after 32.43
    e3 = ev_topo.iloc[3]  # 4th rebalance (Phase 2 #2), trigger ~500.8s: before 31.48 -> after 30.13
    e4 = ev_topo.iloc[4]  # 5th rebalance (Phase 3 #1), trigger ~635.8s: before 29.95 -> after 25.40
    ax1.annotate(
        f"领域切换触发漂移峰值 {e2['cross_sw_assign_before_pct']:.1f}%\n→ 第 3 次重排回落至 {e2['cross_sw_assign_after_pct']:.1f}%\n→ 第 4 次回落至 {e3['cross_sw_assign_after_pct']:.1f}%",
        xy=(e2["trigger_elapsed_s"], e2["cross_sw_assign_before_pct"]),
        xytext=(335, 19.5),
        ha="left",
        fontsize=8.3,
        fontweight="bold",
        color=C_NAVY,
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.3),
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_NAVY, lw=0.9),
        zorder=7,
    )
    ax1.annotate(
        f"Phase 3 第 5 次重排后\n压至 {e4['cross_sw_assign_after_pct']:.1f}%",
        xy=(e4["finish_elapsed_s"], e4["cross_sw_assign_after_pct"]),
        xytext=(685, 18.8),
        ha="left",
        fontsize=8.2,
        fontweight="bold",
        color=C_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="#E8F8F5", ec=C_TEAL, lw=0.85),
        zorder=7,
    )

    ax1.set_ylabel("跨 Switch 路由占比 (%)")
    ax1.set_ylim(10, 61.5)
    ax1.set_xlim(0, 900)
    ax1.set_title("(a) 实时跨 Switch Token 路由占比：领域漂移后触发在线重排并迅速自愈回落", pad=6)
    ax1.legend(loc="lower left", fontsize=8.2, ncol=1, frameon=True)

    # Bottom subplot: 15s-window ITL P99 (ms)
    ax2.plot(
        ts_def["elapsed_s"],
        ts_def["itl_p99_ms"] / 1000.0,
        color=C_RED,
        lw=2.0,
        marker="o",
        ms=3.2,
        alpha=0.88,
        label=f"Default-EPLB（全局 ITL P99={v_def['itl_p99_ms']/1000:.2f} s，重排停顿均值 {v_def['rebalance_stall_mean_ms']/1000:.2f} s，累计 {v_def['rebalance_stall_total_s']:.1f} s）",
        zorder=3,
    )
    ax2.plot(
        ts_topo["elapsed_s"],
        ts_topo["itl_p99_ms"] / 1000.0,
        color=C_TEAL,
        lw=2.2,
        marker="D",
        ms=3.5,
        label=f"Topo-EPLB（全局 ITL P99={v_topo['itl_p99_ms']/1000:.2f} s [{cmp['itl_p99_ms_pct_change']:+.1f}%]，重排停顿 {v_topo['rebalance_stall_mean_ms']/1000:.2f} s [{cmp['rebalance_stall_mean_ms_pct_change']:+.1f}%]）",
        zorder=4,
    )

    # Highlight peak spike of Default-EPLB (15.45s) vs Topo-EPLB (8.35s)
    def_max_row = ev_def.loc[ev_def["window_itl_p99_ms"].idxmax()]
    topo_max_row = ev_topo.loc[ev_topo["window_itl_p99_ms"].idxmax()]
    ax2.annotate(
        f"Default 最高重排尖峰\n{def_max_row['window_itl_p99_ms']/1000:.2f} s（停顿 {def_max_row['stall_ms']/1000:.2f} s）",
        xy=(def_max_row["finish_elapsed_s"], def_max_row["window_itl_p99_ms"] / 1000.0),
        xytext=(695, 16.5),
        ha="left",
        fontsize=8.3,
        fontweight="bold",
        color=C_RED,
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3),
        bbox=dict(boxstyle="round,pad=0.25", fc="#FDEDEC", ec=C_RED, lw=0.85),
        zorder=7,
    )
    ax2.annotate(
        f"Topo-EPLB 最高尖峰仅 {topo_max_row['window_itl_p99_ms']/1000:.2f} s (尖峰 {cmp['rebalance_window_itl_p99_pct_change']:+.1f}%)\n"
        f"总吞吐 {v_topo['mean_output_tok_s']:.2f} vs {v_def['mean_output_tok_s']:.2f} tok/s (+{cmp['output_tok_s_pct_change']:.2f}%) | "
        f"Phase 3 +{(v_topo['per_phase']['phase3_mixed']['mean_output_tok_s']/v_def['per_phase']['phase3_mixed']['mean_output_tok_s'] - 1)*100:.1f}%",
        xy=(topo_max_row["finish_elapsed_s"], topo_max_row["window_itl_p99_ms"] / 1000.0),
        xytext=(318, 15.2),
        ha="left",
        fontsize=8.1,
        fontweight="bold",
        color=C_NAVY,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3),
        bbox=dict(boxstyle="round,pad=0.28", fc="#E8F8F5", ec=C_TEAL, lw=0.85),
        zorder=7,
    )

    ax2.set_xlabel("连续在线服务运行时间 (s，每 15 s 聚合窗口)")
    ax2.set_ylabel("15 s 窗口 ITL P99 延迟 (s)")
    ax2.set_ylim(0, 21.8)
    ax2.set_xticks(np.arange(0, 901, 100))
    ax2.set_title("(b) 15 s 窗口 ITL P99 长尾尖峰：匈牙利原位复用将在线重排停顿减半（-50.0%），全局 P99 降 39.5%", pad=6)
    ax2.legend(loc="upper left", fontsize=8.1, frameon=True)

    out_path = FIG_DIR / "fig11_vllm_drift_self_healing.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig9_3d_and_usp()
    plot_fig10_l2_kv_offload()
    plot_fig11_vllm_drift_self_healing()


if __name__ == "__main__":
    main()
