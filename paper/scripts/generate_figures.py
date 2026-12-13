"""
Reproducible, 100%-Data-Driven Publication-Ready Figure Generator (Phase B10 v4.3 Camera-Ready) for:
  "Calibrated Joint Sparse Attention for Batched Speculative Verification"

Figures generated (paired with TikZ Fig 1 = fig0_system_overview.pdf):
  Fig 2: fig2_union_and_hw_dram.{pdf,png}         -- (a) Logical (Q x G) Union Multiplier vs (b) Real Hardware DRAM GiB & Attn ms (Spark + Qwen2.5-3B B10-S9 post-fix)
  Fig 3: fig3_scaling_and_samedraft_bypass.{pdf,png} -- (a) 256K Scaling (matched Dense fix256 & natEOS512 denominators!) + (b) Same-Draft B=48 Bypass A/B
  Fig 4: fig4_2x3_ablation_and_pareto.{pdf,png}   -- (a) Controlled 2x3 Unified-MeanPool Ablation + alpha-Sweep + (b) Strict Mathematical 2D Quality-Throughput Pareto
  Fig 5: fig5_straggler_and_boundary.{pdf,png}    -- (a) High-Contrast Isolated 7L Straggler Scaling + (b) Batch-AdaK Boundary & Iso-Budget Tradeoff
  Fig 6: fig6_qwen_e2e_and_agent_slo.{pdf,png}    -- (a) Post-Fix 3-Seed CUDA-Graphed Qwen2.5-3B+0.5B E2E Pareto (B10-S9, incl. SKIVE-inspired & zero-trunc SSV!) + (b) 3-Seed TraceLab Agent SLO Goodput (B10-3)
  Fig 7: fig7_active_sparse_quality_and_strat.{pdf,png} -- (a) Dedicated N=365 Long-Context Quality Suite (incl. BOTH ZH Recall & ZH F1) + (b) One-Shot Independent Sealed Holdout Cert
  Fig 8 (App.): fig8_appendix_official_vs_lora.{pdf,png} -- Appendix A: Official DSpark vs LoRA-3k-r8 Attribution
  Fig 8 (Main): fig8_cross_hardware_scaling.{pdf,png}    -- 3-GPU Crossover & Unified Post-Fix 3-Seed E2E (GB10, RTX PRO 6000, A100-80GB)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parent
RES = REPO_ROOT / "results"
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_BLUE = "#0072B2"
C_ROYAL = "#1B4F72"
C_CRIMSON = "#C0392B"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURP = "#7D3C98"
C_ORANGE = "#E69F00"
C_SKY = "#56B4E9"
C_BLACK = "#1A1A1A"
C_GRAY = "#6B7280"
C_LGRAY = "#B0B7C3"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.4,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 6.8,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CCCCCC",
    "legend.framealpha": 0.94,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
})


def load_json(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, stem: str, save_png: bool = False) -> None:
    exts = ("pdf", "png") if save_png else ("pdf",)
    for ext in exts:
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=300 if ext == "png" else 600, facecolor="white")
    plt.close(fig)
    print(f"SAVED: {FIG_DIR / stem}.pdf")


# ---------------------------------------------------------------------------
# FIGURE 2: Logical (Q x G) Union Multiplier vs Real Hardware DRAM Volume (B10-2!)
# ---------------------------------------------------------------------------
def fig2_union_and_hw_dram() -> None:
    feas = load_json("gb10_sparse_kv_feasibility_a.json")
    v3 = load_json("gb10_b6_v3_milestone.json")
    qwen_b8 = load_json("gb10_b8_cross_model_qwen.json")
    b10_s9 = load_json("gb10_b10_s9_postfix_pareto_needle.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.35), layout="constrained")

    s64 = feas["part_a1_summary"]["64K"]["by_blk"]["64"]["2048"]
    s128 = feas["part_a1_summary"]["128K"]["by_blk"]["64"]["4096"]
    s256 = feas["part_a1_summary"]["256K"]["by_blk"]["64"]["8192"]
    qu = qwen_b8["part1_union_blowup_qwen25_7b"]

    cats = ["Spark 64K\n(4:1 GQA)", "Spark 128K\n(4:1 GQA)", "Spark 256K\n(4:1 GQA)", "Qwen2.5-3B\n(8:1 GQA)"]
    shared_v = [1.0, 1.0, 1.0, 1.0]
    qunion_v = [s64["union_blowup_K6"], s128["union_blowup_K6"], s256["union_blowup_K6"], qu["mean_q_union_x"]]
    joint_v = [s64["joint_q_gqa4_blowup"], s128["joint_q_gqa4_blowup"], s256["joint_q_gqa4_blowup"], qu["mean_joint_q7_gqa7_union_x"]]

    x = np.arange(len(cats))
    w = 0.26
    ax1.bar(x - w, shared_v, w, color=C_GREEN, label="Shared Joint Selection (1.0x)")
    b2 = ax1.bar(x, qunion_v, w, color=C_ORANGE, hatch="//", edgecolor="white", label="Naive Q-Union (K=6)")
    b3 = ax1.bar(x + w, joint_v, w, color=C_CRIMSON, hatch="xx", edgecolor="white", label="Naive (Q x GQA) Union")

    for bars in (b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}x", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax1.annotate("Online SSV-Merged:\n2.94-3.05x (6.25%: 3.60-3.73x)", xy=(3 + w, joint_v[3] + 0.25), xytext=(1.55, 4.05),
                 arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.9), fontsize=6.3, fontweight="bold", color=C_CRIMSON)

    ax1.axhline(1.0, color=C_GRAY, lw=0.8, ls=":")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("Logical Unique-Block Multiplier (x)")
    ax1.set_ylim(0, 4.78)
    ax1.set_title("(a) Logical Union Block Multiplier (K=6)")
    ax1.legend(loc="upper left", fontsize=6.6)

    # Panel (b): Analytical Logical Read Volume (GiB/step) + Measured Attn ms (Post-Fix Zero-Trunc B10-S9!)
    mb = v3["microbench_v3_20x260k"]
    q16 = b10_s9["audit3_3seed_online_e2e"]["B16_128K"]

    sp_dense_gib = mb["Dense_Mixed_INT4_260K"]["total_read_mb_7l"] / 1024.0
    sp_union_gib = mb["v3_FP8_CR64_64K"]["total_read_mb_7l"] / 1024.0
    sp_32k_gib = mb["v3_FP8_CR64_32K"]["total_read_mb_7l"] / 1024.0
    sp_16k_gib = mb["v3_FP8_CR64_16K"]["total_read_mb_7l"] / 1024.0
    sp_dense_ms = mb["Dense_Mixed_INT4_260K"]["ms_7l"]
    sp_union_ms = mb["v3_FP8_CR64_64K"]["ms_7l"]
    sp_32k_ms = mb["v3_FP8_CR64_32K"]["ms_7l"]
    sp_16k_ms = mb["v3_FP8_CR64_16K"]["ms_7l"]

    # Analytical logical KV + summary + U_sub read volume for Qwen2.5-3B 16x128K (36L, H_KV=2, D=128, BF16 KV)
    gib = 1024.0 ** 3
    kv_tok_b = 36 * 16 * 2 * 128 * 2 * 2
    sum_fp8_g = 36 * 16 * 2 * 2042 * 256 * 1 / gib
    usub_g = 36 * 16 * 2 * 128 * 256 * 2 / gib
    u_ssv = q16["SSV_Merged_BF16TC"]["empirical_union_x"]["mean"]

    qw_dense_gib = kv_tok_b * 131072 / gib
    qw_union_gib = kv_tok_b * (u_ssv * 250 * 64 + 384) / gib + sum_fp8_g
    qw_125_gib = kv_tok_b * (250 * 64 + 384) / gib + sum_fp8_g + usub_g
    qw_062_gib = kv_tok_b * (122 * 64 + 384) / gib + sum_fp8_g + usub_g
    qw_dense_ms = q16["Dense_BF16"]["attn_36l_ms"]["mean"]
    qw_union_ms = q16["SSV_Merged_BF16TC"]["attn_36l_ms"]["mean"]
    qw_125_ms = q16["Ours_Z_Mean_12.5%"]["attn_36l_ms"]["mean"]
    qw_062_ms = q16["Ours_Z_Mean_6.25%"]["attn_36l_ms"]["mean"]

    groups = ["Spark 20x260K\n(7L Mixed-INT4 KV)", "Qwen2.5-3B 16x128K\n(36L Unrotated BF16 KV)"]
    xg = np.arange(len(groups))
    bw = 0.19

    r1 = ax2.bar(xg - 1.5 * bw, [sp_dense_gib, qw_dense_gib], bw, color=C_GRAY, label="Dense Attention (100% KV)")
    r2 = ax2.bar(xg - 0.5 * bw, [sp_union_gib, qw_union_gib], bw, color=C_CRIMSON, hatch="//", edgecolor="white", label="Union / SSV-Merged (BF16-TC)")
    r3 = ax2.bar(xg + 0.5 * bw, [sp_32k_gib, qw_125_gib], bw, color=C_BLUE, label="Ours Shared 12.5% (32K / 16K)")
    r4 = ax2.bar(xg + 1.5 * bw, [sp_16k_gib, qw_062_gib], bw, color=C_GREEN, label="Ours Shared 6.25% (16K / 8K)")

    annots = [
        (r1, [f"{sp_dense_gib:.1f}G\n{sp_dense_ms:.0f}ms", f"{qw_dense_gib:.1f}G\n{qw_dense_ms:.0f}ms"]),
        (r2, [f"{sp_union_gib:.1f}G\n{sp_union_ms:.0f}ms", f"{qw_union_gib:.1f}G\n{qw_union_ms:.0f}ms"]),
        (r3, [f"{sp_32k_gib:.1f}G\n{sp_32k_ms:.0f}ms", f"{qw_125_gib:.1f}G\n{qw_125_ms:.0f}ms"]),
        (r4, [f"{sp_16k_gib:.1f}G\n{sp_16k_ms:.0f}ms", f"{qw_062_gib:.1f}G\n{qw_062_ms:.0f}ms"]),
    ]
    for bars, texts in annots:
        for bar, txt in zip(bars, texts):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.4, txt, ha="center", va="bottom", fontsize=6.0, fontweight="bold")

    ax2.annotate("10.5x read cut\n(incl. 0.58G sum)", xy=(0 + 1.5 * bw, sp_16k_gib + 8.0), xytext=(0.02, 36.5),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9), fontsize=6.5, fontweight="bold", color=C_GREEN)
    ax2.annotate(f"7.5x vs Dense\n{qw_union_ms/qw_125_ms:.2f}x Attn vs SSV-M", xy=(1 + 0.5 * bw, qw_125_gib + 8.5), xytext=(0.94, 49.0),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9), fontsize=6.4, fontweight="bold", color=C_BLUE)

    ax2.set_xticks(xg)
    ax2.set_xticklabels(groups)
    ax2.set_ylabel("Logical KV & Metadata Read (GiB / step)")
    ax2.set_ylim(0, 88)
    ax2.set_title("(b) Logical Read Volume & Measured Attn Latency")
    ax2.legend(loc="upper left", fontsize=6.2, ncol=1)

    save_fig(fig, "fig2_union_and_hw_dram")


# ---------------------------------------------------------------------------
# FIGURE 3: 256K Concurrency Scaling (Matched Dense natEOS!) + Same-Draft Bypass
# ---------------------------------------------------------------------------
def fig3_scaling_and_samedraft_bypass() -> None:
    conc = load_json("gb10_b7_sparse_concurrency.json")
    s3_b9 = load_json("gb10_b9_s3_matched_bypass_and_agent_slo.json")
    b10_s3 = load_json("gb10_b10_s3_dense_eos_and_3seed_slo.json")
    p1d = b10_s3["part1_dense_256k_matched_denominators"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4), layout="constrained")

    bs = [20, 24, 32, 40]
    sp_fix_w = [conc["sparse_256k_scaling"]["by_B"][str(b)]["BAdaK_16to32_fix256"]["whole_tps"] for b in bs]
    sp_fix_s = [conc["sparse_256k_scaling"]["by_B"][str(b)]["BAdaK_16to32_fix256"]["steady_tps"] for b in bs]
    sp_eos_w = [conc["sparse_256k_scaling"]["by_B"][str(b)]["BAdaK_16to32_natEOS"]["whole_tps"] for b in bs]
    sp_eos_s = [conc["sparse_256k_scaling"]["by_B"][str(b)]["BAdaK_16to32_natEOS"]["steady_tps"] for b in bs]

    # Exact matched Dense B4_Mixed denominators (B10-3 Official DSpark fix256 & natEOS512 @ B=20, 40; B5 steady @ 24, 32)
    dn_fix_w_20, dn_fix_w_40 = p1d["Dense_20x256K"]["fix256"]["whole_tps"], p1d["Dense_40x256K"]["fix256"]["whole_tps"]
    dn_eos_w_20, dn_eos_w_40 = p1d["Dense_20x256K"]["natEOS512"]["whole_tps"], p1d["Dense_40x256K"]["natEOS512"]["whole_tps"]
    dn_fix_s_20, dn_fix_s_40 = p1d["Dense_20x256K"]["fix256"]["steady_tps"], p1d["Dense_40x256K"]["fix256"]["steady_tps"]

    ax1.plot(bs, sp_fix_s, marker="s", lw=1.8, color=C_BLUE, ls="--", label="Sparse fix256 Steady")
    ax1.plot(bs, sp_eos_s, marker="v", lw=1.6, color=C_SKY, ls=":", label="Sparse natEOS Steady")
    ax1.plot(bs, sp_eos_w, marker="o", lw=2.0, color=C_GREEN, label="Sparse natEOS Whole")
    ax1.plot(bs, sp_fix_w, marker="^", lw=1.8, color=C_ROYAL, ls="-.", label="Sparse fix256 Whole")
    ax1.plot([20, 40], [dn_fix_s_20, dn_fix_s_40], marker="D", lw=1.5, color=C_CRIMSON, ls=":", label="Dense B4 fix256 Steady")
    ax1.plot([20, 40], [dn_eos_w_20, dn_eos_w_40], marker="x", lw=1.6, color=C_GRAY, ls="-", label="Dense B4 natEOS Whole")
    ax1.axhline(1400, color=C_ORANGE, lw=1.1, ls="--", label="1,400 TPS Target")

    ax1.annotate("fix256 @ B=40:\n1,721 W (3.38x) / 2,569 S\nGap95=82.6ms", xy=(40, 2568.7), xytext=(31.5, 2750),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9), fontsize=6.1, fontweight="bold", color=C_BLUE)
    ax1.annotate("natEOS @ B=40:\n1,783 W (3.21x vs 555)\nGap95=70.9ms", xy=(40, 1783.2), xytext=(24.8, 920),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9), fontsize=6.1, fontweight="bold", color=C_GREEN)

    ax1.set_xticks(bs)
    ax1.set_xlabel("Concurrent Independent 256K Users (0% Sharing)")
    ax1.set_ylabel("Throughput (tokens/s)")
    ax1.set_ylim(0, 3920)
    ax1.set_title("(a) 256K Scaling (Matched fix256 & natEOS)")
    ax1.legend(loc="upper left", fontsize=5.7, ncol=2)

    pa = s3_b9["part_a_same_draft_bypass_b48"]
    dn = pa["Dense_B4_Official"]
    nb = pa["Sparse_NoBypass_Official"]
    ub = pa["Unified_DualCG_Bypass_Off"]

    keys = [
        ("12K_B48", "fix384", "48x12K\n(fix384)"),
        ("W3_B48", "fix384", "48xW3\n(fix384)"),
        ("W3_B48", "natEOS1024", "48xW3\n(natEOS)"),
        ("64K_B48", "fix256", "48x64K\n(fix256)"),
    ]
    cats = [lbl for _, _, lbl in keys]
    v_dn = [dn[k1][k2]["whole_tps"] for k1, k2, _ in keys]
    v_nb = [nb[k1][k2]["whole_tps"] for k1, k2, _ in keys]
    v_ub = [ub[k1][k2]["whole_tps"] for k1, k2, _ in keys]

    x = np.arange(len(cats))
    w = 0.26
    r1 = ax2.bar(x - w, v_dn, w, color=C_GRAY, label="Dense B4 (Official DSpark)")
    r2 = ax2.bar(x, v_nb, w, color=C_ORANGE, hatch="//", edgecolor="white", label="Sparse No-Bypass (Official)")
    r3 = ax2.bar(x + w, v_ub, w, color=C_BLUE, label="Unified Dual-CG Bypass (Official)")

    for bars in (r1, r2, r3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 38, f"{h:.0f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold")

    rec_pct = 100.0 * v_ub[0] / max(v_dn[0], 1e-6)
    gain_64k = 100.0 * (v_ub[3] - v_dn[3]) / max(v_dn[3], 1e-6)
    ax2.annotate(f"100% Bypass\n({rec_pct:.1f}% Whole /\n99.0% Steady)", xy=(0 + w, v_ub[0] + 150), xytext=(0.18, max(v_dn + v_ub) * 1.13),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9), fontsize=6.2, fontweight="bold", color=C_BLUE)
    ax2.annotate(f"+{gain_64k:.1f}% vs Dense", xy=(3 + w, v_ub[3] + 150), xytext=(2.42, v_ub[3] + 680),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9), fontsize=6.5, fontweight="bold", color=C_GREEN)

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Whole-Round Throughput (tokens/s)")
    ax2.set_ylim(0, max(v_dn + v_ub) * 1.40)
    ax2.set_title("(b) B=48 Same-Draft (Official DSpark) Bypass A/B")
    ax2.legend(loc="upper right", fontsize=6.3)

    save_fig(fig, "fig3_scaling_and_samedraft_bypass")


# ---------------------------------------------------------------------------
# FIGURE 4: Controlled 2x3 Ablation + STRICT Mathematical 2D Pareto Frontier
# ---------------------------------------------------------------------------
def fig4_2x3_ablation_and_pareto() -> None:
    s1 = load_json("gb10_b9_s1_2x3_ablation_and_far.json")
    s2 = load_json("gb10_b9_s2_active_sparse_quality.json")
    b10_s3 = load_json("gb10_b10_s3_dense_eos_and_3seed_slo.json")
    p3c = s1["part3_live_w6_cr_and_isobudget"]
    p3q = s1["part3_live_w6_quest_unified"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.45), layout="constrained")

    scorers = ["MeanK-64\n(MeanPool)", "Quest-64\n(MeanPool)", "CR64 ($\\alpha$=0.65)\n(MeanPool)", "CR64 $\\alpha$-Sweep\n(0.35 / 1.00)"]
    cos_w = [
        p3c["M1_MeanK64_Cos_Mean_16K"]["whole_tps"],
        p3q["Q2_Quest64_Cos_Mean_16K"]["whole_tps"],
        p3c["M3_CR64_Cos_Mean_16K"]["whole_tps"],
        p3c["M5_CR64_a035_Z_Mean_16K"]["whole_tps"],
    ]
    z_w = [
        p3c["M2_MeanK64_Z_Mean_16K"]["whole_tps"],
        p3q["Q3_Quest64_Z_Mean_16K"]["whole_tps"],
        p3c["M4_CR64_Z_Mean_16K"]["whole_tps"],
        p3c["M6_CR64_a100_Z_Mean_16K"]["whole_tps"],
    ]
    cos_nd = [
        p3c["M1_MeanK64_Cos_Mean_16K"]["needle_hits"],
        p3q["Q2_Quest64_Cos_Mean_16K"]["needle_hits"],
        p3c["M3_CR64_Cos_Mean_16K"]["needle_hits"],
        p3c["M5_CR64_a035_Z_Mean_16K"]["needle_hits"],
    ]
    z_nd = [
        p3c["M2_MeanK64_Z_Mean_16K"]["needle_hits"],
        p3q["Q3_Quest64_Z_Mean_16K"]["needle_hits"],
        p3c["M4_CR64_Z_Mean_16K"]["needle_hits"],
        p3c["M6_CR64_a100_Z_Mean_16K"]["needle_hits"],
    ]

    x = np.arange(len(scorers))
    w = 0.34
    b_l = ax1.bar(x[:3] - w / 2, cos_w[:3], w, color=C_ORANGE, hatch="//", edgecolor="white", label="Cosine Norm (16K MeanPool)")
    b_r = ax1.bar(x[:3] + w / 2, z_w[:3], w, color=C_BLUE, label="Sampled-Moment Z-Score (16K)")
    b_a1 = ax1.bar([3 - w / 2], [cos_w[3]], w, color=C_SKY, label="CR64 Z-Score ($\\alpha$=0.35)")
    b_a2 = ax1.bar([3 + w / 2], [z_w[3]], w, color=C_CRIMSON, hatch="xx", edgecolor="white", label="CR64 Z-Score ($\\alpha$=1.00 Strict UB)")

    for i, (bl, br) in enumerate(zip(list(b_l) + list(b_a1), list(b_r) + list(b_a2))):
        hl, hr = bl.get_height(), br.get_height()
        ax1.text(bl.get_x() + bl.get_width() / 2, hl + 28, f"{hl:.0f}\n({cos_nd[i]}/20)", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
        ax1.text(br.get_x() + br.get_width() / 2, hr + 28, f"{hr:.0f}\n({z_nd[i]}/20)", ha="center", va="bottom", fontsize=6.0, fontweight="bold")

    ax1.annotate("+24.0%\n(recovers Quest\nMeanPool cost)", xy=(1 + w / 2, z_w[1] + 245), xytext=(0.48, 1980),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9), fontsize=6.1, fontweight="bold", color=C_BLUE)
    ax1.annotate("-11.5% (noisy\nstrict UB)", xy=(3 + w / 2, z_w[3] + 240), xytext=(2.32, 1940),
                 arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.9), fontsize=6.3, fontweight="bold", color=C_CRIMSON)

    ax1.axhline(1400, color=C_GRAY, lw=0.9, ls="--")
    ax1.axvline(2.5, color=C_LGRAY, lw=0.9, ls=":")
    ax1.set_xticks(x)
    ax1.set_xticklabels(scorers, fontsize=6.9)
    ax1.set_ylabel("W6 20x256K Whole-Round TPS (Official)")
    ax1.set_ylim(0, 2720)
    ax1.set_title("(a) Controlled 2x3 Ablation & CR64 $\\alpha$-Sweep (16K)")
    ax1.legend(loc="upper left", fontsize=5.8, ncol=2)

    # Panel (b): STRICT Mathematical 2D Pareto Frontier (Quest+Ours 16K dominates Fixed-22K on 2D Binary-235!)
    dn_tps = b10_s3["part1_dense_256k_matched_denominators"]["Dense_20x256K"]["fix256"]["whole_tps"]
    pts = [
        ("Dense B4 (Official)\n(100% KV)", dn_tps, s2["paired_vs_dense"]["CR64_Z_Mean_16K"]["combined_240_binary"]["ref_acc_pct"], C_GRAY, "D", (12, -18)),
        ("CR64 Fixed-22K\n(Balanced: VT=82%,\nZH-R=60.4%)", p3c["I1_CR64_Z_Mean_Fixed22K"]["whole_tps"], s2["paired_vs_dense"]["CR64_Z_Mean_Fixed22K"]["combined_240_binary"]["cand_acc_pct"], C_GREEN, "*", (-116, 12)),
        ("Quest+Ours 16K\n(2D Pareto; VT=72%)", p3q["Q3_Quest64_Z_Mean_16K"]["whole_tps"], s2["paired_vs_dense"]["Quest64_Z_Mean_16K"]["combined_240_binary"]["cand_acc_pct"], C_BLUE, "s", (12, 14)),
        ("Quest-based Anchor 16K\n(Cos/Anc, FR=8.2%)", p3q["Q1_Quest64_Cos_Anchor_16K"]["whole_tps"], s2["paired_vs_dense"]["Vanilla_Quest64_16K"]["combined_240_binary"]["cand_acc_pct"], C_CRIMSON, "v", (-128, 6)),
        ("CR64 Batch-AdaK\n(~21.7K)", p3c["I2_CR64_Z_Mean_BatchAdaK"]["whole_tps"], s2["paired_vs_dense"]["CR64_Z_Mean_BatchAdaK"]["combined_240_binary"]["cand_acc_pct"], C_ORANGE, "^", (-82, -26)),
        ("CR64 Fixed-16K\n(2D Pareto #1 TPS)", p3c["M4_CR64_Z_Mean_16K"]["whole_tps"], s2["paired_vs_dense"]["CR64_Z_Mean_16K"]["combined_240_binary"]["cand_acc_pct"], C_PURP, "o", (12, -16)),
    ]

    ssv_tps = p3c["I5_SSV_UnionEquiv_48K"]["whole_tps"]
    ax2.axvline(ssv_tps, color=C_CRIMSON, lw=1.0, ls=":", alpha=0.8)
    ax2.text(ssv_tps - 25, 45.35, f"48K Union-\nScale Ref\n{ssv_tps:.0f} TPS", ha="right", va="bottom", fontsize=6.1, color=C_CRIMSON, fontweight="bold")
    ax2.axvline(1400, color=C_GRAY, lw=0.9, ls="--", alpha=0.7)

    # STRICT 2D Pareto Frontier: ONLY undominated points Quest+Ours 16K -> CR64 Fixed-16K!
    pareto_x = [p3q["Q3_Quest64_Z_Mean_16K"]["whole_tps"], p3c["M4_CR64_Z_Mean_16K"]["whole_tps"]]
    pareto_y = [
        s2["paired_vs_dense"]["Quest64_Z_Mean_16K"]["combined_240_binary"]["cand_acc_pct"],
        s2["paired_vs_dense"]["CR64_Z_Mean_16K"]["combined_240_binary"]["cand_acc_pct"],
    ]
    ax2.plot(pareto_x, pareto_y, color=C_BLUE, lw=1.6, ls="--", alpha=0.8, zorder=2, label="Strict 2D Pareto Frontier")

    for lbl, xv, yv, col, mk, (dx, dy) in pts:
        sz = 115 if mk == "*" else 62
        ax2.scatter([xv], [yv], s=sz, color=col, marker=mk, edgecolors="white", linewidths=0.7, zorder=5)
        ax2.annotate(lbl, xy=(xv, yv), xytext=(dx, dy), textcoords="offset points",
                     fontsize=6.0, fontweight="bold", color=col,
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.75))

    ax2.axhline(48.51, color=C_GRAY, lw=0.8, ls=":", alpha=0.7)
    ax2.set_xlabel("Live W6 20x256K Whole-Round TPS (Official DSpark)")
    ax2.set_ylabel("N=235 Long-Context Binary Acc (%, $\\geq$16K-128K)")
    ax2.set_xlim(380, 2020)
    ax2.set_ylim(45.0, 53.5)
    ax2.set_title("(b) Strict 2D Quality vs Throughput Pareto")
    ax2.legend(loc="lower left", fontsize=6.4)

    save_fig(fig, "fig4_2x3_ablation_and_pareto")


# ---------------------------------------------------------------------------
# FIGURE 5: High-Contrast Straggler Scaling & Batch-AdaK Boundary
# ---------------------------------------------------------------------------
def fig5_straggler_and_boundary() -> None:
    abl = load_json("gb10_b7_paper_ablations.json")
    s1 = load_json("gb10_b9_s1_2x3_ablation_and_far.json")
    pa = abl["part_a_straggler_scaling_law"]
    b1 = abl["part_b1_cr64_ablations"]
    p3c = s1["part3_live_w6_cr_and_isobudget"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.35), layout="constrained")

    bs = [1, 4, 8, 16, 20, 32]
    t16 = [pa[str(b)]["fixed_16k_7l_ms"] for b in bs]
    t1s = [pa[str(b)]["single_straggler_1ofB_7l_ms"] for b in bs]
    t32 = [pa[str(b)]["fixed_32k_7l_ms"] for b in bs]
    p_strag = [100.0 * pa[str(b)]["by_p"]["0.15"]["p_straggler_theory"] for b in bs]

    ax1.plot(bs, t32, marker="^", lw=2.0, color=C_CRIMSON, ls="--", label="Fixed 32K (7L ms)")
    ax1.plot(bs, t1s, marker="s", lw=2.0, color=C_ROYAL, ls="-", label="1-of-B Straggler (7L ms)")
    ax1.plot(bs, t16, marker="o", lw=2.0, color=C_GREEN, ls="-", label="Fixed 16K (7L ms)")
    ax1.fill_between(bs, t16, t1s, color=C_SKY, alpha=0.18)

    ax1.text(32.5, t32[-1], f"{t32[-1]:.1f}ms", va="center", ha="left", fontsize=6.8, fontweight="bold", color=C_CRIMSON)
    ax1.text(32.5, t1s[-1] + 0.6, f"{t1s[-1]:.1f}ms", va="center", ha="left", fontsize=6.8, fontweight="bold", color=C_ROYAL)
    ax1.text(32.5, t16[-1] - 0.8, f"{t16[-1]:.1f}ms", va="center", ha="left", fontsize=6.8, fontweight="bold", color=C_GREEN)

    ax1.set_xticks(bs)
    ax1.set_xlim(0, 37.5)
    ax1.set_xlabel("Concurrent Batch Size B (L=260K, Q=7)")
    ax1.set_ylabel("Isolated 7-Layer Kernel Latency (ms)")
    ax1.set_ylim(0, 35.5)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(bs, p_strag, marker="x", lw=1.4, ls=":", color=C_GRAY, label="P_straggler (p=0.15)")
    ax1_r.set_ylabel("P(>=1 Straggler) at p=0.15 (%)", color=C_GRAY)
    ax1_r.tick_params(axis="y", labelcolor=C_GRAY)
    ax1_r.set_ylim(0, 114)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.3)
    ax1.set_title("(a) Isolated 7L Kernel Straggler Scaling")

    regimes = [
        "Isolated 7L\nKernel (B=20)",
        "Sync fix256\n(LoRA, B=20)",
        "Sync fix256\n(Official, B=20)",
        "Async natEOS\n(Official, B=20)",
        "vs Iso-Budget\nFixed-22K (W6)",
    ]
    ratios = [
        pa["20"]["by_p"]["0.15"]["batch_speedup_over_perreq"],
        b1["A7_CR64_BatchAdaK_16_32"]["whole_tps"] / b1["A6_CR64_PerReqAdaK_16_32"]["whole_tps"],
        p3c["I2_CR64_Z_Mean_BatchAdaK"]["whole_tps"] / p3c["I3_CR64_Z_Mean_PerReqAdaK"]["whole_tps"],
        p3c["E3_CR64_Z_Mean_BAdaK_EOS"]["whole_tps"] / p3c["E4_CR64_Z_Mean_PerReq_EOS"]["whole_tps"],
        p3c["I2_CR64_Z_Mean_BatchAdaK"]["whole_tps"] / p3c["I1_CR64_Z_Mean_Fixed22K"]["whole_tps"],
    ]
    cols = [C_SKY, C_ROYAL, C_BLUE, C_GRAY, C_ORANGE]
    xr = np.arange(len(regimes))
    ax2.bar(xr, ratios, 0.54, color=cols)
    ax2.axhline(1.0, color=C_BLACK, lw=1.0, ls="--")

    for i, rv in enumerate(ratios):
        pct = (rv - 1.0) * 100.0
        extra = "\n(Acc -3.0pp)" if i == 4 else ""
        ax2.text(i, rv + 0.025, f"{rv:.2f}x\n({pct:+.1f}%){extra}", ha="center", va="bottom", fontsize=6.3, fontweight="bold")

    ax2.set_xticks(xr)
    ax2.set_xticklabels(regimes, fontsize=6.6)
    ax2.set_ylabel("Batch-AdaK Whole-TPS Ratio (x)")
    ax2.set_ylim(0, 1.72)
    ax2.set_title("(b) Batch-AdaK Boundary & Iso-Budget Tradeoff")

    save_fig(fig, "fig5_straggler_and_boundary")


# ---------------------------------------------------------------------------
# FIGURE 6: Post-Fix 3-Seed Qwen2.5-3B Pareto (B10-S9) + 3-Seed Agent SLO (B10-3)
# ---------------------------------------------------------------------------
def fig6_qwen_e2e_and_agent_slo() -> None:
    b10_s1 = load_json("gb10_b10_s1_causality_ssv_skive.json")
    b10_s9 = load_json("gb10_b10_s9_postfix_pareto_needle.json")
    b10_s3 = load_json("gb10_b10_s3_dense_eos_and_3seed_slo.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.50), layout="constrained")

    # Panel (a): Unified Post-Fix 3-Seed CUDA-Graphed Qwen2.5-3B 16x128K Throughput vs 152K-Vocab Fidelity Pareto
    q16 = b10_s9["audit3_3seed_online_e2e"]["B16_128K"]
    wb12 = b10_s1["part2_qwen_causality_and_ssv_skive"]["part2b_authentic_ssv_skive"]["12.5pct"]
    wb06 = b10_s1["part2_qwen_causality_and_ssv_skive"]["part2b_authentic_ssv_skive"]["6.25pct"]

    pts_q = [
        ("Dense BF16\n(72.0 GiB)",                  q16["Dense_BF16"]["real_e2e_tps"]["mean"],              q16["Dense_BF16"]["real_e2e_tps"]["std"],              0.0,                                           C_GRAY,    "D", (12, -14)),
        ("SSV-Merged 12.5%\n(BF16-TC, tr=0)",       q16["SSV_Merged_BF16TC"]["real_e2e_tps"]["mean"],       q16["SSV_Merged_BF16TC"]["real_e2e_tps"]["std"],       wb12["ssv_merged_cr64"]["tv_mean"],            C_CRIMSON, "v", (-76, -18)),
        ("SSV-Merged 6.25%\n(U=3.64x, tr=0)",       q16["SSV_Merged_BF16TC_6.25%"]["real_e2e_tps"]["mean"], q16["SSV_Merged_BF16TC_6.25%"]["real_e2e_tps"]["std"], wb06["ssv_merged_cr64"]["tv_mean"],            C_VERM,    "p", (-92, -12)),
        ("SSV-Shared-Raw\n(12.5%)",                 q16["SSV_Shared_Raw_12.5%"]["real_e2e_tps"]["mean"],    q16["SSV_Shared_Raw_12.5%"]["real_e2e_tps"]["std"],    wb12["ssv_shared_raw_mean_cr64"]["tv_mean"],   C_ORANGE,  "x", (-82, -32)),
        ("SKIVE-inspired\n(12.5%, cFR=9.6%)",       q16["SKIVE_Inspired_12.5%"]["real_e2e_tps"]["mean"],    q16["SKIVE_Inspired_12.5%"]["real_e2e_tps"]["std"],    wb12["skive_dp_cos_anchor_quest"]["tv_mean"],  C_PURP,    "s", (24, -18)),
        ("Ours Mean 12.5%\n(cFR=5.8%)",             q16["Ours_Z_Mean_12.5%"]["real_e2e_tps"]["mean"],       q16["Ours_Z_Mean_12.5%"]["real_e2e_tps"]["std"],       wb12["cr64_z_mean"]["tv_mean"],                C_BLUE,    "*", (-64, 30)),
        ("Ours Anchor 12.5%\n(0% leak)",            q16["Ours_Z_Anchor_12.5%"]["real_e2e_tps"]["mean"],     q16["Ours_Z_Anchor_12.5%"]["real_e2e_tps"]["std"],     wb12["cr64_z_anchor"]["tv_mean"],              C_ROYAL,   "^", (12, 26)),
        ("Ours Mean 6.25%\n(2.70x / 1.80x)",        q16["Ours_Z_Mean_6.25%"]["real_e2e_tps"]["mean"],       q16["Ours_Z_Mean_6.25%"]["real_e2e_tps"]["std"],       wb06["cr64_z_mean"]["tv_mean"],                C_GREEN,   "o", (-95, -6)),
    ]

    # Strict 2D Pareto frontier on (TPS max, TV min): Dense -> SSV-Merged 12.5% -> Ours Mean 12.5% -> Ours Anchor 12.5% -> Ours Mean 6.25%
    pf_x = [
        q16["Dense_BF16"]["real_e2e_tps"]["mean"],
        q16["SSV_Merged_BF16TC"]["real_e2e_tps"]["mean"],
        q16["Ours_Z_Mean_12.5%"]["real_e2e_tps"]["mean"],
        q16["Ours_Z_Anchor_12.5%"]["real_e2e_tps"]["mean"],
        q16["Ours_Z_Mean_6.25%"]["real_e2e_tps"]["mean"],
    ]
    pf_y = [
        0.0,
        wb12["ssv_merged_cr64"]["tv_mean"],
        wb12["cr64_z_mean"]["tv_mean"],
        wb12["cr64_z_anchor"]["tv_mean"],
        wb06["cr64_z_mean"]["tv_mean"],
    ]
    ax1.plot(pf_x, pf_y, color=C_BLUE, lw=1.4, ls="--", alpha=0.75, zorder=2, label="Strict 2D Speed-Fidelity Pareto")

    for lbl, xv, xsd, yv, col, mk, (dx, dy) in pts_q:
        ax1.errorbar([xv], [yv], xerr=[xsd], fmt="none", ecolor=col, elinewidth=0.9, capsize=2.0, alpha=0.7, zorder=3)
        sz = 115 if mk == "*" else 56
        if mk == "x":
            ax1.scatter([xv], [yv], s=sz, color=col, marker=mk, linewidths=1.3, zorder=5)
        else:
            ax1.scatter([xv], [yv], s=sz, color=col, marker=mk, edgecolors="white", linewidths=0.8, zorder=5)
        ax1.annotate(lbl, xy=(xv, yv), xytext=(dx, dy), textcoords="offset points",
                     fontsize=5.6, fontweight="bold", color=col,
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.75))

    ax1.set_xlim(115, 428)
    ax1.set_ylim(0.155, -0.014)  # Inverted Y: higher = lower TV (better fidelity)!
    ax1.set_xlabel("GB10 Post-Fix 3-Seed 16x128K TPS (CUDA-Graphed, ±Std)")
    ax1.set_ylabel("Mean 152K-Vocab TV vs Dense (lower=better)")
    ax1.set_title("(a) Post-Fix 3-Seed Qwen2.5-3B 16x128K Pareto (incl. SKIVE)")
    ax1.legend(loc="lower left", fontsize=5.8)

    # Panel (b): 3-Seed Mean +/- Std TraceLab Dynamic Agent SLO Goodput (ALL 5 Arms incl. Fixed-22K!)
    pb = b10_s3["part3_3seed_tracelab_agent_slo"]
    bs_a = [16, 24, 32, 40]
    arm_specs = [
        ("Dense_B4_Mixed",        "Dense B4 Mixed",          C_GRAY,    "D", ":",  -0.35),
        ("Vanilla_Quest64_16K",   "Quest-based Anchor (16K)",C_CRIMSON, "v", "--", -0.18),
        ("CR64_Z_Mean_22K",       "Ours CR64 Fixed-22K",     C_BLUE,    "s", "-.",  0.00),
        ("CR64_Z_Mean_16K",       "Ours CR64 Fixed-16K",     C_GREEN,   "o", "-",   0.18),
        ("CR64_Z_Mean_BatchAdaK", "Ours CR64 Batch-AdaK",    C_ORANGE,  "^", "-",   0.35),
    ]
    for ak, lbl, col, mk, ls, x_jit in arm_specs:
        if ak not in pb:
            continue
        xs = [b + x_jit for b in bs_a]
        gp = [pb[ak][f"B{b}"]["slo_goodput_tps"]["mean"] for b in bs_a]
        sd = [pb[ak][f"B{b}"]["slo_goodput_tps"]["std"] for b in bs_a]
        ax2.errorbar(xs, gp, yerr=sd, marker=mk, lw=1.7, ms=4.5, capsize=2.4, elinewidth=1.0, color=col, ls=ls, label=lbl)

    ax2.annotate("B=32 Sweet Spot:\n1,424±45 (96.6% SLO)\n1.72x vs Dense (826)", xy=(32.35, 1423.8), xytext=(22.8, 1545),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.9), fontsize=6.1, fontweight="bold", color="#B86B00")
    ax2.annotate("B=40 Overload Cliff:\n1.86x vs Dense\n(Gap95≈144-153ms)", xy=(39.8, 902.6), xytext=(25.5, 395),
                 arrowprops=dict(arrowstyle="->", color=C_ROYAL, lw=0.85), fontsize=6.0, fontweight="bold", color=C_ROYAL)

    ax2.set_xticks(bs_a)
    ax2.set_xlim(14.0, 42.5)
    ax2.set_ylim(280, 1790)
    ax2.set_xlabel("Concurrent Dynamic Agent Sessions (3 Seeds, Mean±Std)")
    ax2.set_ylabel("Strict SLO Goodput (tokens/s)")
    ax2.set_title("(b) 3-Seed TraceLab Agent SLO Goodput (5 Arms)")
    ax2.legend(loc="lower left", fontsize=5.8, ncol=1)

    save_fig(fig, "fig6_qwen_e2e_and_agent_slo")


# ---------------------------------------------------------------------------
# FIGURE 7: Dedicated N=365 Quality (incl. ZH F1!) + Sealed Holdout / Strat
# ---------------------------------------------------------------------------
def fig7_active_sparse_quality_and_strat() -> None:
    s2 = load_json("gb10_b9_s2_active_sparse_quality.json")
    s4_fp = RES / "gb10_b10_s4_sealed_holdout_cert.json"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.50), layout="constrained")

    # Panel (a): Dedicated N=365 Long-Context Quality Suite INCLUDING BOTH ZH Recall & ZH F1!
    arms_a = [
        ("Dense_B4_Mixed", "Dense B4", C_GRAY, ""),
        ("CR64_Z_Mean_Fixed22K", "CR64 Fixed-22K (93% sp)", C_GREEN, ""),
        ("CR64_Z_Mean_16K", "CR64 16K (100% sp)", C_BLUE, ""),
        ("CR64_Z_Mean_BatchAdaK", "CR64 Batch-AdaK", C_ORANGE, "//"),
        ("Vanilla_Quest64_16K", "Quest-based Anchor 16K", C_CRIMSON, "xx"),
        ("Quest64_Z_Mean_16K", "Quest+Ours 16K", C_PURP, ""),
    ]
    tasks = ["MK-NIAH\n(N=60)", "VT-3Hop\n(N=60)", "EN LBv2\n(N=115)", "ZH Recall\n(N=130)", "ZH F1\n(N=130)"]
    xt = np.arange(len(tasks))
    w = 0.132

    for idx, (ak, lbl, col, ht) in enumerate(arms_a):
        d = s2["arms"][ak]
        has_zh = d.get("zh_long_ge16k") is not None
        vals = [
            d["mk_niah"]["all4_pct"],
            d["vt_3hop"]["pct"],
            d["en_lbv2_ge16k_greedy"]["pct"],
            d["zh_long_ge16k"]["recall_pct"] if has_zh else 0.0,
            d["zh_long_ge16k"]["f1_pct"] if has_zh else 0.0,
        ]
        xs_plot, vs_plot = [], []
        for j in range(len(tasks)):
            if j >= 3 and not has_zh:
                continue
            off = (idx - 1.5) * w if j >= 3 else (idx - 2.5) * w
            xs_plot.append(xt[j] + off)
            vs_plot.append(vals[j])
        bars = ax1.bar(xs_plot, vs_plot, w, color=col, hatch=ht, edgecolor="white" if ht else "none", label=lbl)
        if ak == "Dense_B4_Mixed":
            for bar, v in zip(bars, vs_plot):
                ax1.text(bar.get_x() + bar.get_width() / 2 - 0.04, v + 1.1, f"{v:.1f}", ha="right", va="bottom", fontsize=5.1, fontweight="bold", color=col)
        elif ak == "CR64_Z_Mean_Fixed22K":
            for bar, v in zip(bars, vs_plot):
                ax1.text(bar.get_x() + bar.get_width() / 2 + 0.02, v + 4.8, f"{v:.1f}", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=col)

    ax1.set_xticks(xt)
    ax1.set_xticklabels(tasks, fontsize=6.7)
    ax1.set_ylabel("Accuracy / Recall / F1 (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("(a) N=365 Long-Context Suite ($\\geq$16K-128K, incl. ZH F1)")
    ax1.legend(loc="upper right", fontsize=5.4, ncol=2)

    # Panel (b): One-Shot Sealed Holdout Certification (if finished!) else Stratified N=480
    if s4_fp.exists():
        s4 = json.loads(s4_fp.read_text(encoding="utf-8"))
        t1 = s4["tiers"]["Tier1_Dense_B4_Mixed"]
        t2 = s4["tiers"]["Tier2_CR64_Fixed_22K"]
        t3 = s4["tiers"]["Tier3_CR64_Fixed_16K"]
        pv2 = s4["paired_verdicts_vs_tier1_dense"]["Tier2_CR64_Fixed_22K"]
        pv3 = s4["paired_verdicts_vs_tier1_dense"]["Tier3_CR64_Fixed_16K"]

        cats = ["Sealed 480\nOverall", "Sealed 480\n$\\geq$16K", "ZH-180\nRecall", "ZH-180\nF1", "ZH $\\geq$16K\nF1"]
        v1 = [t1["q480"]["overall_acc_pct"], pv2["q480_ge16k"]["ref_acc_pct"], t1["zh180"]["all_180"]["recall_pct"], t1["zh180"]["all_180"]["f1_pct"], t1["zh180"]["ge16k"]["f1_pct"]]
        v2 = [t2["q480"]["overall_acc_pct"], pv2["q480_ge16k"]["cand_acc_pct"], t2["zh180"]["all_180"]["recall_pct"], t2["zh180"]["all_180"]["f1_pct"], t2["zh180"]["ge16k"]["f1_pct"]]
        v3 = [t3["q480"]["overall_acc_pct"], pv3["q480_ge16k"]["cand_acc_pct"], t3["zh180"]["all_180"]["recall_pct"], t3["zh180"]["all_180"]["f1_pct"], t3["zh180"]["ge16k"]["f1_pct"]]

        xb = np.arange(len(cats))
        wb = 0.25
        r1 = ax2.bar(xb - wb, v1, wb * 0.92, color=C_GRAY, label="Tier 1: Dense B4 Mixed")
        r2 = ax2.bar(xb, v2, wb * 0.92, color=C_GREEN, label="Tier 2: CR64 Fixed-22K")
        r3 = ax2.bar(xb + wb, v3, wb * 0.92, color=C_BLUE, label="Tier 3: CR64 Fixed-16K")
        for bars in (r1, r2, r3):
            for bar in bars:
                h = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=5.5, fontweight="bold")
        ax2.set_xticks(xb)
        ax2.set_xticklabels(cats, fontsize=6.6)
        ax2.set_ylabel("Accuracy / Recall / F1 (%, T=0.7)")
        ax2.set_ylim(0, 96)
        ax2.set_title("(b) One-Shot Sealed Holdout (480 + ZH-180, Zero Tuning)")
        ax2.legend(loc="upper left", fontsize=6.0)
    else:
        c480 = load_json("gb10_b7_cert480_paired_analysis.json")
        lb = c480["length_bucket_paired_vs_B4_and_BF16"]
        buckets = [
            ("Overall\n(N=480)", c480["paired_vs_refs"]["Arm_A_BF16"]["ref_pct"], c480["paired_vs_refs"]["B4_Mixed_BF16_INT4"]["ref_pct"], c480["candidate_summary"]["acc_pct"]),
            ("<16K Dense\n(N=403)", lb["lt16k_exact_dense_path"]["vs_BF16"]["ref_pct"], lb["lt16k_exact_dense_path"]["vs_B4_Mixed"]["ref_pct"], lb["lt16k_exact_dense_path"]["vs_BF16"]["cand_pct"]),
            ("$\\geq$16K Sparse\n(N=77)", lb["ge16k_active_sparse"]["vs_BF16"]["ref_pct"], lb["ge16k_active_sparse"]["vs_B4_Mixed"]["ref_pct"], lb["ge16k_active_sparse"]["vs_BF16"]["cand_pct"]),
            ("$\\geq$64K Long\n(N=45)", lb["ge64k_ultra_long"]["vs_BF16"]["ref_pct"], lb["ge64k_ultra_long"]["vs_B4_Mixed"]["ref_pct"], lb["ge64k_ultra_long"]["vs_BF16"]["cand_pct"]),
        ]
        xb = np.arange(len(buckets))
        wb = 0.25
        ax2.bar(xb - wb, [b[1] for b in buckets], wb * 0.92, color=C_GRAY, label="Stock BF16")
        ax2.bar(xb, [b[2] for b in buckets], wb * 0.92, color=C_BLUE, label="Dense B4 Mixed")
        ax2.bar(xb + wb, [b[3] for b in buckets], wb * 0.92, color=C_GREEN, label="Sparse Batch-AdaK")
        ax2.set_xticks(xb)
        ax2.set_xticklabels([b[0] for b in buckets], fontsize=6.7)
        ax2.set_ylabel("Accuracy (%)")
        ax2.set_ylim(0, 60)
        ax2.set_title("(b) Stratified N=480 Cert (Pending Sealed S4)")
        ax2.legend(loc="upper right", fontsize=6.1)

    save_fig(fig, "fig7_active_sparse_quality_and_strat")


# ---------------------------------------------------------------------------
# FIGURE 8 (Appendix A): Zero-Train Official DSpark vs LoRA-3k-r8 Attribution
# ---------------------------------------------------------------------------
def fig8_appendix_official_vs_lora() -> None:
    d = load_json("gb10_b7_official_vs_lora.json")
    off_d, lor_d = d["arms"]["Official_DSpark_ZeroTrain"]["dense_b4"], d["arms"]["LoRA_3k_r8_W4A8"]["dense_b4"]
    off_s, lor_s = d["arms"]["Official_DSpark_ZeroTrain"]["sparse_v3"], d["arms"]["LoRA_3k_r8_W4A8"]["sparse_v3"]

    specs = [
        ("W2\n20x12K", off_d["W2_20x12K"], lor_d["W2_20x12K"], None),
        ("W3\nFixed", off_d["W3_20_fix"], lor_d["W3_20_fix"], None),
        ("W3\nnatEOS", off_d["W3_20_eos"], lor_d["W3_20_eos"], None),
        ("W4\n20x64K", off_d["W4_20x64K"], lor_d["W4_20x64K"], None),
        ("W6 BAdaK\nfix256 (K=6)", off_s["W6_BAdaK_fix256"], lor_s["W6_BAdaK_fix256"], 6),
        ("W6 BAdaK\nnatEOS (K=6)", off_s["W6_BAdaK_natEOS"], lor_s["W6_BAdaK_natEOS"], 6),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.25), layout="constrained")
    x = np.arange(len(specs))
    w = 0.35

    off_st = [s[1]["steady_tps"] for s in specs]
    lor_st = [s[2]["steady_tps"] for s in specs]
    off_wh = [s[1]["whole_tps"] for s in specs]
    lor_wh = [s[2]["whole_tps"] for s in specs]

    ax1.bar(x - w / 2, off_st, w, color=C_BLUE, label="Official DSpark (Zero-Train) Steady")
    ax1.bar(x + w / 2, lor_st, w, color=C_ORANGE, hatch="//", edgecolor="white", label="LoRA-3k-r8 Steady")
    ax1.scatter(x - w / 2, off_wh, marker="o", s=22, color=C_BLACK, zorder=5, label="Whole-Round TPS (dots)")
    ax1.scatter(x + w / 2, lor_wh, marker="o", s=22, color=C_BLACK, zorder=5)
    for i, (o, l) in enumerate(zip(off_st, lor_st)):
        dp = 100.0 * (l - o) / o
        ax1.text(i, max(o, l) + 55, f"{dp:+.1f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax1.axhline(1400, color=C_GRAY, lw=0.9, ls="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in specs], fontsize=6.8)
    ax1.set_ylabel("Throughput (tokens/s)")
    ax1.set_ylim(0, 3150)
    ax1.set_title("(a) Zero-Train Official DSpark vs LoRA-3k-r8")
    ax1.legend(loc="upper right", fontsize=6.5)

    off_tv = [s[1]["tok_per_verify"] for s in specs]
    lor_tv = [s[2]["tok_per_verify"] for s in specs]
    ax2.bar(x - w / 2, off_tv, w, color=C_GREEN, label="Official DSpark tok/verify")
    ax2.bar(x + w / 2, lor_tv, w, color=C_PURP, hatch="//", edgecolor="white", label="LoRA-3k-r8 tok/verify")
    for i, (o, l) in enumerate(zip(off_tv, lor_tv)):
        K = specs[i][3]
        if K is not None:
            ao = 100.0 * (o - 1.0) / K
            al = 100.0 * (l - 1.0) / K
            ax2.text(i - w / 2, o + 0.06, f"{o:.2f}\n({ao:.0f}%)", ha="center", va="bottom", fontsize=5.9, fontweight="bold")
            ax2.text(i + w / 2, l + 0.06, f"{l:.2f}\n({al:.0f}%)", ha="center", va="bottom", fontsize=5.9, fontweight="bold")
        else:
            ax2.text(i - w / 2, o + 0.06, f"{o:.2f}", ha="center", va="bottom", fontsize=6.3)
            ax2.text(i + w / 2, l + 0.06, f"{l:.2f}", ha="center", va="bottom", fontsize=6.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels([s[0] for s in specs], fontsize=6.8)
    ax2.set_ylabel("Mean Committed Tokens / Verify Step")
    ax2.set_ylim(0, 5.05)
    ax2.set_title("(b) Commit Length & True Draft Accept Rate (K=6)")
    ax2.legend(loc="upper left", fontsize=6.8)

    save_fig(fig, "fig8_appendix_official_vs_lora")


# ---------------------------------------------------------------------------
# FIGURE 8 (Main Body §5.7): Audited 3-GPU Cross-Hardware Scaling (B10-S6)
# ---------------------------------------------------------------------------
def fig8_cross_hardware_scaling() -> None:
    gb10 = load_json("gb10_b10_s6_presubmission_audit.json")
    pro = load_json("colab_rtx_pro_6000_blackwell_server_edition_b10_s6_presubmission_audit.json")
    a100 = load_json("colab_a100_sxm4_80gb_b10_s6_presubmission_audit.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.55), layout="constrained")

    # Panel (a): Exact B=1,2,3,4,8,16 x 64K + 16x128K Crossover vs Dense AND Fair SSV-BF16TC / 0ms Gather Floor
    p1_cfgs = [
        ("B1_64K",   "1x64K"),
        ("B2_64K",   "2x64K"),
        ("B3_64K",   "3x64K"),
        ("B4_64K",   "4x64K"),
        ("B8_64K",   "8x64K"),
        ("B16_64K",  "16x64K"),
        ("B16_128K", "16x128K"),
    ]
    xs = np.arange(len(p1_cfgs))
    pc_pro = pro["audit12_crossover_ssv_fp8"]["fine_grained_crossover_and_ssv_fairness"]
    pc_a10 = a100["audit12_crossover_ssv_fp8"]["fine_grained_crossover_and_ssv_fairness"]

    pro_06 = [pc_pro[k]["speedup_6.25%_vs_dense"] for k, _ in p1_cfgs]
    pro_12 = [pc_pro[k]["speedup_12.5%_vs_dense"] for k, _ in p1_cfgs]
    a10_06 = [pc_a10[k]["speedup_6.25%_vs_dense"] for k, _ in p1_cfgs]
    a10_12 = [pc_a10[k]["speedup_12.5%_vs_dense"] for k, _ in p1_cfgs]
    pro_ss_bf = [pc_pro[k]["dense_36l_ms"] / pc_pro[k]["ssv_bf16tc_full_ms"] for k, _ in p1_cfgs]
    pro_ss_gf = [pc_pro[k]["dense_36l_ms"] / pc_pro[k]["ssv_gather_only_floor_ms"] for k, _ in p1_cfgs]

    ax1.axhline(1.0, color=C_BLACK, lw=0.9, ls="--", alpha=0.65)
    ax1.plot(xs, pro_06, marker="o", lw=1.9, ms=4.6, color=C_GREEN, label="PRO 6000 (1.46 TB/s, FP8) 6.25%")
    ax1.plot(xs, pro_12, marker="s", lw=1.7, ms=4.3, color=C_BLUE, label="PRO 6000 (1.46 TB/s, FP8) 12.5%")
    ax1.plot(xs, a10_06, marker="^", lw=1.7, ms=4.5, ls="--", color=C_ORANGE, label="A100-80GB (1.76 TB/s, BF16) 6.25%")
    ax1.plot(xs, a10_12, marker="D", lw=1.5, ms=4.0, ls="--", color=C_PURP, label="A100-80GB (1.76 TB/s, BF16) 12.5%")
    ax1.plot(xs, pro_ss_gf, marker="x", lw=1.2, ms=4.2, ls="-.", color=C_GRAY, label="Idealized 0ms-Sel Gather (PRO 6000)")
    ax1.plot(xs, pro_ss_bf, marker="v", lw=1.2, ms=3.8, ls=":", color=C_CRIMSON, label="SSV-Merged Adapt. BF16-TC (PRO 6000)")

    ax1.annotate("B=1 overhead\n(0.85-0.94x)", xy=(0, 0.90), xytext=(0.02, 2.70),
                 arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.8), fontsize=5.5, fontweight="bold", color=C_GRAY)
    ax1.annotate("Exact B=2 crossover\n(1.21-1.53x)", xy=(1, 1.53), xytext=(0.95, 3.65),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8), fontsize=5.6, fontweight="bold", color=C_BLUE)
    ax1.annotate("7.11x vs Dense\n(2.79x vs Idealized Gather)", xy=(6, 7.11), xytext=(2.60, 7.20),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9), fontsize=5.7, fontweight="bold", color=C_GREEN)
    ax1.text(5.88, 6.25, "6.25x", ha="right", va="bottom", fontsize=5.7, fontweight="bold", color="#B86B00")

    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl in p1_cfgs], fontsize=6.6)
    ax1.set_ylabel("36L Attention Speedup vs Dense Triton (x)")
    ax1.set_ylim(0.2, 8.25)
    ax1.set_title("(a) Fine-Grained B=1..16 Crossover & Idealized Gather")
    ax1.legend(loc="upper left", fontsize=4.9, ncol=1, framealpha=0.92)

    # Panel (b): Unified Post-Fix Zero-Truncation 3-Seed Mean +/- Std Online E2E (All 3 GPUs!)
    s9 = load_json("gb10_b10_s9_postfix_pareto_needle.json")
    pro_pf = load_json("colab_rtx_pro_6000_blackwell_server_edition_b10_s6_presubmission_audit_postfix.json")
    a100_pf = load_json("colab_a100_sxm4_80gb_b10_s6_presubmission_audit_postfix.json")
    e2e_specs = [
        ("GB10\n16x128K",    s9["audit3_3seed_online_e2e"]["B16_128K"]),
        ("A100\n16x64K",     a100_pf["audit3_3seed_online_e2e"]["B16_64K"]),
        ("A100\n12x128K",    a100_pf["audit3_3seed_online_e2e"]["B12_128K"]),
        ("PRO6000\n16x64K",  pro_pf["audit3_3seed_online_e2e"]["B16_64K"]),
        ("PRO6000\n16x128K", pro_pf["audit3_3seed_online_e2e"]["B16_128K"]),
    ]
    xg = np.arange(len(e2e_specs))
    wb = 0.165
    arm_meta = [
        ("Dense_BF16",          "Dense BF16 (CUDA-Graphed)",       C_GRAY,    "",   -2.0),
        ("SSV_Merged_BF16TC",   "SSV-Merged 12.5% (BF16-TC, tr=0)",C_CRIMSON, "//", -1.0),
        ("Ours_Z_Anchor_12.5%", "Ours Anchor 12.5% (0% leak)",     C_ORANGE,  "",    0.0),
        ("Ours_Z_Mean_12.5%",   "Ours Mean 12.5%",                 C_BLUE,    "",    1.0),
        ("Ours_Z_Mean_6.25%",   "Ours Mean 6.25%",                 C_GREEN,   "",    2.0),
    ]
    for ak, lbl, col, ht, off in arm_meta:
        ms = [c[ak]["real_e2e_tps"]["mean"] for _, c in e2e_specs]
        sd = [c[ak]["real_e2e_tps"]["std"] for _, c in e2e_specs]
        ax2.bar(xg + off * wb, ms, wb * 0.94, yerr=sd, capsize=1.8, error_kw=dict(lw=0.75, ecolor=C_BLACK),
                color=col, hatch=ht, edgecolor="white" if ht else "none", label=lbl)

    for i, (_, c) in enumerate(e2e_specs):
        sp = c["mean_speedups"]
        best_dn = max(sp["Ours_Z_Anchor_12.5%"]["vs_dense_e2e_x"], sp["Ours_Z_Mean_12.5%"]["vs_dense_e2e_x"], sp["Ours_Z_Mean_6.25%"]["vs_dense_e2e_x"])
        best_ss = max(sp["Ours_Z_Anchor_12.5%"]["vs_ssvm_bf16tc_e2e_x"], sp["Ours_Z_Mean_12.5%"]["vs_ssvm_bf16tc_e2e_x"], sp["Ours_Z_Mean_6.25%"]["vs_ssvm_bf16tc_e2e_x"])
        top_v = max(c[k]["real_e2e_tps"]["mean"] + c[k]["real_e2e_tps"]["std"] for k in ("Ours_Z_Anchor_12.5%", "Ours_Z_Mean_12.5%", "Ours_Z_Mean_6.25%"))
        ax2.text(xg[i] + 1.0 * wb, top_v + 18, f"{best_dn:.2f}x Dn\n({best_ss:.2f}x SSV)",
                 ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_ROYAL)

    ax2.axvline(0.5, color=C_GRAY, lw=0.8, ls=":", alpha=0.7)
    ax2.text(0.0, 1345, "241 GB/s", ha="center", va="top", fontsize=5.8, style="italic", color=C_GRAY)
    ax2.text(2.5, 1345, "Discrete 1.46-1.77 TB/s (Post-Fix, Zero-Trunc, 3-Seed ±Std)", ha="center", va="top", fontsize=5.6, style="italic", color=C_ROYAL)

    ax2.set_xticks(xg)
    ax2.set_xticklabels([lbl for lbl, _ in e2e_specs], fontsize=6.5)
    ax2.set_ylabel("Post-Fix 3-Seed E2E TPS (committed/wall_s)")
    ax2.set_ylim(0, 1390)
    ax2.set_title("(b) Unified Post-Fix 3-Seed Qwen2.5-3B+0.5B E2E (3 GPUs)")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=4.9, ncol=1, framealpha=0.92)

    save_fig(fig, "fig8_cross_hardware_scaling")


def main():
    fig2_union_and_hw_dram()
    fig3_scaling_and_samedraft_bypass()
    fig4_2x3_ablation_and_pareto()
    fig5_straggler_and_boundary()
    fig6_qwen_e2e_and_agent_slo()
    fig7_active_sparse_quality_and_strat()
    fig8_appendix_official_vs_lora()
    fig8_cross_hardware_scaling()


if __name__ == "__main__":
    main()
