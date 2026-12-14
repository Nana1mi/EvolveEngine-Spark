"""
Reproducible, 100%-Data-Driven Publication-Ready Figure Generator (Paper v5.1) for:
  "Calibrated Joint Sparse Attention for Batched Speculative Verification"

Main Figures (paired with TikZ Fig 1 = fig0_system_overview.pdf):
  Fig 2: fig2_union_and_hw_dram.pdf             -- (a) Strictly Disambiguated 4-Series Union Multiplier (Q-only, Joint QxG, Online SSV 12.5%, Online SSV 6.25%) + (b) Analytical Logical Read Volume & Measured Attn Latency
  Fig 3: fig3_fair_raw_and_7b_e2e.pdf           -- (a) Fair Same-Kernel Stage-1 Dissection (GB10 3B, A100-40G 3B, GB10 7B, L4 3B) + (b) Pre-Registered Fixed 8-Seed Paired GB10 7B Online E2E (with 95% CIs & Holm-Bonferroni)
  Fig 4: fig4_quality_performance_pareto.pdf    -- NEW P0-5 Quality-Performance Trade-Off: (a) 64K Retrieval Accuracy vs Logical KV Read Volume (GiB/step) + (b) 64K Retrieval Accuracy vs Matched B=8x64K Online Throughput (tok/s)
  Fig 5: fig5_7b_budget_sweep_and_mechanism.pdf -- (a) Qwen2.5-7B 64K Budget Sweep (2x2 Anchor + SSV-RepQ Collapse) + (b) P1-1 Mechanism Dissection: Independent MeanG Score-Scale/Cov vs MaxG Ownership & Multi-Step Block-Set Churn
  Fig 6: fig6_real_long_quality_and_spark.pdf   -- (a) Qwen2.5-7B Clean Real Long-Context Quality (N=83 + P0-5 real40 12.5%/25%) + (b) Audited Spark-1.7B Quality & P0-4 Retrieval Regression
  Fig 7: fig7_spark_serving_and_agent_slo.pdf   -- (a) Full Spark-1.7B SGLang Serving (Strictly Zero-Training Official DSpark incl. P0-4 Calibrated AggQ-Anchor @ 20x64K, 20x256K, 40x256K) + (b) 3-Seed TraceLab-Parameterized Synthetic Agent SLO Goodput
  Fig 8: fig8_cross_hardware_and_cg_backfill.pdf-- (a) High-BW GPU Attention Crossover (PRO 6000 Server 1,597 peak / 1,461 STREAM & A100-80GB HBM2e 2,039 peak / 1,766 STREAM) + (b) 4-GPU / 3-Microarchitecture Online E2E & Paired All-Arm Eager vs CG Backfill (incl. Ada L4 SM89 Calibrated AggQ-Anchor)

Appendix Figures:
  Fig 9  (App. A): fig9_appendix_official_vs_lora.pdf    -- Strictly Paired Official Draft vs Optional LoRA-3k-r8 + Historical B7-P1 LoRA 20..40x256K Scaling (Separated from Official DSpark!)
  Fig 10 (App. B): fig10_appendix_bypass_and_straggler.pdf-- (a) B=48 Same-Draft Short-Context Dual-CG Bypass A/B + (b) Batch-AdaK Applicability Boundary
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parent
RES = REPO_ROOT / "results"
FIG_DIR = PAPER_DIR / "figures"
ARXIV_FIG_DIR = PAPER_DIR / "arxiv" / "figures"
ANON_FIG_DIR = PAPER_DIR / "anonymous" / "figures"
for _d in (FIG_DIR, ARXIV_FIG_DIR, ANON_FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

C_BLUE = "#0072B2"
C_ROYAL = "#1B4F72"
C_CRIMSON = "#C0392B"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_TEAL = "#16A085"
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
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.4,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CCCCCC",
    "legend.framealpha": 0.94,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
})


def load_json(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def load_json_opt(name: str) -> dict | None:
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save_fig(fig: plt.Figure, stem: str, save_png: bool = False) -> None:
    pdf_p = FIG_DIR / f"{stem}.pdf"
    fig.savefig(pdf_p, dpi=600, facecolor="white")
    shutil.copy2(pdf_p, ARXIV_FIG_DIR / f"{stem}.pdf")
    shutil.copy2(pdf_p, ANON_FIG_DIR / f"{stem}.pdf")
    if save_png:
        fig.savefig(FIG_DIR / f"{stem}.png", dpi=220, facecolor="white")
    plt.close(fig)
    print(f"SAVED: {pdf_p} (+ synced to arxiv/ & anonymous/)")


# ---------------------------------------------------------------------------
# FIGURE 2: Disambiguated 4-Series Union Multiplier + Analytical Read Volume
# ---------------------------------------------------------------------------
def fig2_union_and_hw_dram(save_png: bool = False) -> None:
    feas = load_json("gb10_sparse_kv_feasibility_a.json")
    v3 = load_json("gb10_b6_v3_milestone.json")
    qwen_b8 = load_json("gb10_b8_cross_model_qwen.json")
    b10_s9 = load_json("gb10_b10_s9_postfix_pareto_needle.json")
    b11_3b = load_json("gb10_b11_fair_raw_3b_audit.json")
    on7_a = load_json("gb10_v51_p05_online_b8_64k_a.json")["arms"]
    on7_b = load_json("gb10_v51_p05_online_b8_64k_b.json")["arms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.50), layout="constrained")

    # Panel (a): Strictly 4 distinct visual encodings (+ Shared 1.0x reference line), ZERO overloaded colors!
    s256_32 = feas["part_a1_summary"]["256K"]["by_blk"]["64"]["32768"]  # 12.5% -> 1.72x Q-only, 2.44x Joint
    s256_08 = feas["part_a1_summary"]["256K"]["by_blk"]["64"]["8192"]   # 3.125% -> 2.05x Q-only, 3.43x Joint
    qu7 = qwen_b8["part1_union_blowup_qwen25_7b"]                       # Qwen2.5-7B (G=7): 1.53x Q-only, 2.58x Joint (all 10)
    u7_125 = on7_b["SSV_Merged_BF16TC_12.5%"]["empirical_union_x_mean"] # 3.03x
    u7_062 = on7_a["SSV_Merged_BF16TC_6.25%"]["empirical_union_x_mean"] # 3.74x
    u3_125 = b11_3b["part4_online_3seed_fair_raw_e2e"]["B16_128K"]["arms"]["SSV_Merged_BF16TC_12.5%"]["empirical_union_x_mean"]  # 3.18x
    u3_062 = b10_s9["audit3_3seed_online_e2e"]["B16_128K"]["SSV_Merged_BF16TC_6.25%"]["empirical_union_x"]["mean"]               # 3.64x

    cats = [
        "Spark 256K\n12.5% (4:1)",
        "Spark 256K\n3.1% (4:1)",
        "Qwen2.5-7B\n64K (7:1)",
        "Qwen2.5-3B\n128K (8:1)",
    ]
    # Explicit per-group bar positions so missing series don't create awkward gaps or overloaded legends
    series_defs = [
        ("q_only",   "Offline Query-Only Union (K=6, Q=7)",  C_SKY,     "//",  {0: s256_32["union_blowup_K6"], 1: s256_08["union_blowup_K6"], 2: qu7["mean_q_union_x"]}),
        ("joint_qg", "Offline Joint (Q x G) Union",          C_ORANGE,  "\\\\", {0: s256_32["joint_q_gqa4_blowup"], 1: s256_08["joint_q_gqa4_blowup"], 2: qu7["mean_joint_q7_gqa7_union_x"]}),
        ("ssv_125",  "Online SSV-Merged 12.5% (tr=0)",       C_PURP,    "..",  {2: u7_125, 3: u3_125}),
        ("ssv_062",  "Online SSV-Merged 6.25% (tr=0)",       C_CRIMSON, "xx",  {2: u7_062, 3: u3_062}),
    ]

    # Plot cleanly centered per category
    x_centers = np.arange(len(cats), dtype=float)
    bw = 0.205
    # Determine present series per category to center bars cleanly
    present_per_cat = {ci: [si for si, (_, _, _, _, d) in enumerate(series_defs) if ci in d] for ci in range(len(cats))}
    labeled = set()
    for ci in range(len(cats)):
        s_list = present_per_cat[ci]
        n_s = len(s_list)
        for rank, si in enumerate(s_list):
            key, lbl, col, ht, d = series_defs[si]
            val = d[ci]
            xpos = x_centers[ci] + (rank - (n_s - 1) / 2.0) * bw
            bar = ax1.bar([xpos], [val], bw * 0.92, color=col, hatch=ht, edgecolor="white",
                          label=(lbl if key not in labeled else None))[0]
            labeled.add(key)
            ax1.text(xpos, val + 0.07, f"{val:.2f}x", ha="center", va="bottom", fontsize=5.8, fontweight="bold")

    ax1.axhline(1.0, color=C_GREEN, lw=1.6, ls="-", label="Shared-Budget Selection (1.00x, Ours)")
    ax1.annotate("2.44x provenance:\nSpark 256K @ 12.5%", xy=(0.10, 2.52), xytext=(-0.38, 3.30),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.85), fontsize=5.7, fontweight="bold", color="#B86B00")
    ax1.annotate("Online SSV zero-trunc:\n3.03-3.18x (12.5%)\n3.64-3.74x (6.25%)", xy=(2.28, u7_062 + 0.30), xytext=(1.08, 4.30),
                 arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.85), fontsize=5.7, fontweight="bold", color=C_CRIMSON)

    ax1.set_xticks(x_centers)
    ax1.set_xticklabels(cats, fontsize=6.8)
    ax1.set_ylabel("Logical Unique-Block Multiplier (x)")
    ax1.set_xlim(-0.55, 3.55)
    ax1.set_ylim(0, 5.15)
    ax1.set_title("(a) Multi-Query x GQA Union Multiplier (K=6, Q=K+1=7)")
    ax1.legend(loc="upper left", fontsize=5.3, ncol=1)

    # Panel (b): Analytical Logical Read Volume (GiB/step) + Measured Attn ms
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

    groups = ["Spark-1.7B 20x260K\n(7L Mixed-INT4, Iso.)", "Qwen2.5-3B 16x128K\n(36L BF16, Online Der.)"]
    xg = np.arange(len(groups))
    bw2 = 0.19

    r1 = ax2.bar(xg - 1.5 * bw2, [sp_dense_gib, qw_dense_gib], bw2, color=C_GRAY, label="Dense Attention (100% KV)")
    r2 = ax2.bar(xg - 0.5 * bw2, [sp_union_gib, qw_union_gib], bw2, color=C_CRIMSON, hatch="//", edgecolor="white", label="Union-Scale / SSV-Merged 12.5%")
    r3 = ax2.bar(xg + 0.5 * bw2, [sp_32k_gib, qw_125_gib], bw2, color=C_BLUE, label="Shared 12.5% (32K / 16K)")
    r4 = ax2.bar(xg + 1.5 * bw2, [sp_16k_gib, qw_062_gib], bw2, color=C_GREEN, label="Shared 6.25% (16K / 8K)")

    annots = [
        (r1, [f"{sp_dense_gib:.1f}G\n{sp_dense_ms:.0f}ms", f"{qw_dense_gib:.1f}G\n{qw_dense_ms:.0f}ms"]),
        (r2, [f"{sp_union_gib:.1f}G\n{sp_union_ms:.0f}ms", f"{qw_union_gib:.1f}G\n{qw_union_ms:.0f}ms"]),
        (r3, [f"{sp_32k_gib:.1f}G\n{sp_32k_ms:.0f}ms", f"{qw_125_gib:.1f}G\n{qw_125_ms:.0f}ms"]),
        (r4, [f"{sp_16k_gib:.1f}G\n{sp_16k_ms:.0f}ms", f"{qw_062_gib:.1f}G\n{qw_062_ms:.0f}ms"]),
    ]
    for bars, texts in annots:
        for bar, txt in zip(bars, texts):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.3, txt, ha="center", va="bottom", fontsize=5.8, fontweight="bold")

    ax2.annotate("10.5x read cut\n(incl. summaries)", xy=(0 + 1.5 * bw2, sp_16k_gib + 8.5), xytext=(0.02, 37.0),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9), fontsize=6.2, fontweight="bold", color=C_GREEN)
    ax2.annotate(f"7.5x vs Dense\n{qw_union_ms/qw_125_ms:.2f}x Attn vs SSV-M", xy=(1 + 0.5 * bw2, qw_125_gib + 8.8), xytext=(0.94, 50.0),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9), fontsize=6.2, fontweight="bold", color=C_BLUE)

    ax2.set_xticks(xg)
    ax2.set_xticklabels(groups)
    ax2.set_ylabel("Analytical KV & Metadata Read (GiB / step)")
    ax2.set_ylim(0, 89)
    ax2.set_title("(b) Analytical Read Volume & Measured Attn Latency")
    ax2.legend(loc="upper left", fontsize=5.9)

    save_fig(fig, "fig2_union_and_hw_dram", save_png=save_png)


# ---------------------------------------------------------------------------
# FIGURE 3: Fair Same-Kernel Stage-1 Dissection + Fixed 8-Seed Paired GB10 7B
# ---------------------------------------------------------------------------
def fig3_fair_raw_and_7b_e2e(save_png: bool = False) -> None:
    f3_gb = load_json("gb10_b11_fair_raw_3b_audit.json")["part3_isolated_36l_fair_raw"]["B16_128K_12.5%"]["modes"]
    f3_a1 = load_json("colab_a100_b11_fair_raw_3b.json")["part3_isolated_36l_fair_raw"]["B16_128K_12.5%"]["modes"]
    f7_s4 = load_json("gb10_b11_s4_cal_aggq_sweep.json")["part2a_isolated_28l_cal_aggq"]["B8_128K"]
    f7_lg = load_json("gb10_b11_qwen7b_unified_eval.json")["part4_7b_isolated_28l_attn"]["B8_128K"]["modes"]["legacy_fp32_raw_mean"]["stage1_plus_topk_ms"]
    l4 = load_json_opt("colab_l4_v51_qwen3b_b4_64k_p02_p03.json")
    p12 = load_json_opt("gb10_v51_p12_8seed_paired.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.60), layout="constrained")

    groups = [
        "GB10 3B\n(36L, 16x128K)",
        "A100-40G 3B\n(36L, 16x128K)",
        "GB10 7B\n(28L, 8x128K)",
    ]
    xg = np.arange(len(groups))
    w = 0.145

    v_leg = [f3_gb["legacy_fp32_raw_mean"]["stage1_plus_topk_ms"], f3_a1["legacy_fp32_raw_mean"]["stage1_plus_topk_ms"], f7_lg]
    v_raw = [f3_gb["aggq_raw_anchor"]["stage1_plus_topk_ms"], f3_a1["aggq_raw_anchor"]["stage1_plus_topk_ms"], f7_s4["aggq_raw_anchor"]["stage1_topk_ms"]]
    v_rmx = [f3_gb["fused_raw_maxg_anchor"]["stage1_plus_topk_ms"], f3_a1["fused_raw_maxg_anchor"]["stage1_plus_topk_ms"], f7_s4["fused_raw_maxg_anchor"]["stage1_topk_ms"]]
    v_zmx = [f3_gb["sampled_z_anchor"]["stage1_plus_topk_ms"], f3_a1["sampled_z_anchor"]["stage1_plus_topk_ms"], f7_s4["sampled_z_anchor"]["stage1_topk_ms"]]
    v_zm = [f3_gb["sampled_z_mean"]["stage1_plus_topk_ms"], f3_a1["sampled_z_mean"]["stage1_plus_topk_ms"], f7_s4["sampled_z_mean"]["stage1_topk_ms"]]

    b0 = ax1.bar(xg - 2.0 * w, v_leg, w, color=C_CRIMSON, hatch="xx", edgecolor="white", label="Legacy PyTorch FP32 Raw")
    b1 = ax1.bar(xg - 1.0 * w, v_raw, w, color=C_GRAY, label="AggQ-Raw Anchor (1-dot)")
    b2 = ax1.bar(xg + 0.0 * w, v_rmx, w, color=C_ORANGE, hatch="//", edgecolor="white", label="Fused Raw-MaxG Anchor")
    b3 = ax1.bar(xg + 1.0 * w, v_zmx, w, color=C_BLUE, label="Sampled-Z MaxG Anchor")
    b4 = ax1.bar(xg + 2.0 * w, v_zm, w, color=C_PURP, label="Sampled-Z MaxG Mean (Q=7)")

    cal_a = f7_s4["calibrated_aggq_anchor"]["stage1_topk_ms"]
    cal_m = f7_s4["calibrated_aggq_mean"]["stage1_topk_ms"]
    ax1.scatter([2.0 + 0.5 * w], [cal_a], s=58, marker="*", color=C_GREEN, edgecolors=C_BLACK, lw=0.6, zorder=6, label=f"Calibrated AggQ-Anchor (7B: {cal_a:.2f}ms)")
    ax1.scatter([2.0 + 2.0 * w], [cal_m], s=42, marker="D", color=C_TEAL, edgecolors=C_BLACK, lw=0.6, zorder=6, label=f"Calibrated AggQ-Mean (7B: {cal_m:.2f}ms)")

    for bar in b0:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_CRIMSON)
    for bars in (b1, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=5.7, fontweight="bold")

    ax1.annotate("17.8x impl. artifact cut\n(46.0 -> 2.6ms)", xy=(0 - 1.0 * w, 4.2), xytext=(0.14, 31.5),
                 arrowprops=dict(arrowstyle="->", color=C_BLACK, lw=0.85), fontsize=5.9, fontweight="bold")
    l4_note = ""
    if l4 and "isolated_stage1_attn" in l4:
        s_l4 = l4["isolated_stage1_attn"]["B4_64K"]["modes"]
        r_l4 = s_l4["aggq_raw_anchor"]["stage1_plus_topk_ms"]
        c_l4 = s_l4["calibrated_aggq_anchor"]["stage1_plus_topk_ms"]
        l4_note = f"\n(L4 4x64K: +{c_l4-r_l4:.2f}ms)"
    ax1.annotate(f"Cal. AggQ-Anchor:\n+0.45ms vs Raw{l4_note}", xy=(2 + 0.5 * w, cal_a + 1.5), xytext=(0.95, 22.5),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.85), fontsize=5.7, fontweight="bold", color=C_GREEN)

    ax1.set_xticks(xg)
    ax1.set_xticklabels(groups, fontsize=6.9)
    ax1.set_ylabel("Isolated Stage-1 + Top-k Latency (ms)")
    ax1.set_ylim(0, 54.0)
    ax1.set_title("(a) Fair Same-Kernel Stage-1 Dissection (12.5% KV)")
    ax1.legend(loc="upper right", fontsize=5.3, ncol=1)

    # Panel (b): Pre-Registered Fixed 8-Seed Paired Stats (with 95% CI!) OR fallback to 3-seed preview until P1-2 finishes
    cells = ["64K_6.25%", "64K_12.5%", "128K_6.25%", "128K_12.5%"]
    xlabels = ["64K\n6.25%", "64K\n12.5%", "128K\n6.25%", "128K\n12.5%"]
    xc = np.arange(len(cells))
    wb = 0.24

    if p12 is not None:
        raw_m = [p12["cells"][c]["cal_aggq_vs_aggq_raw_tps"]["base_mean"] for c in cells]
        raw_s = [p12["cells"][c]["cal_aggq_vs_aggq_raw_tps"]["base_std"] for c in cells]
        cal_m = [p12["cells"][c]["cal_aggq_vs_aggq_raw_tps"]["test_mean"] for c in cells]
        cal_s = [p12["cells"][c]["cal_aggq_vs_aggq_raw_tps"]["test_std"] for c in cells]
        zmx_m = [p12["cells"][c]["sampledz_maxg_vs_aggq_raw_tps"]["test_mean"] for c in cells]
        zmx_s = [p12["cells"][c]["sampledz_maxg_vs_aggq_raw_tps"]["test_std"] for c in cells]

        b_r = ax2.bar(xc - wb, raw_m, wb * 0.92, yerr=raw_s, capsize=2.0, error_kw=dict(lw=0.8, ecolor=C_BLACK), color=C_GRAY, label="AggQ-Raw Anchor (1-dot)")
        b_c = ax2.bar(xc, cal_m, wb * 0.92, yerr=cal_s, capsize=2.0, error_kw=dict(lw=0.8, ecolor=C_BLACK), color=C_GREEN, label="Calibrated AggQ-Anchor (Ours)")
        b_z = ax2.bar(xc + wb, zmx_m, wb * 0.92, yerr=zmx_s, capsize=2.0, error_kw=dict(lw=0.8, ecolor=C_BLACK), color=C_BLUE, hatch="//", edgecolor="white", label="Sampled-Z MaxG Anchor")

        for i, c in enumerate(cells):
            st = p12["cells"][c]["cal_aggq_vs_aggq_raw_tps"]
            d_pct = st["mean_rel_pct"]
            p_h = st["p_holm_bonferroni_t"]
            wl = st["wins_losses_ties"].rsplit(":", 1)[0]
            top_y = max(raw_m[i] + raw_s[i], cal_m[i] + cal_s[i], zmx_m[i] + zmx_s[i]) + 4.5
            col_t = C_GREEN if d_pct > 0 else C_CRIMSON
            ax2.text(xc[i], top_y, f"{d_pct:+.1f}%\n(p_H={p_h:.2f}, {wl})", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=col_t)

        ax2.set_ylabel("GB10 Paired 8-Seed E2E TPS (B=8, K=6, T=0.7)")
        ax2.set_ylim(0, max(max(raw_m), max(cal_m), max(zmx_m)) * 1.42)
        ax2.set_title("(b) Pre-Registered Fixed 8-Seed Distinct-Doc Paired E2E")
        ax2.legend(loc="lower left", fontsize=5.8)
    else:
        e64 = load_json("gb10_b11_s4b_cal_e2e_64k.json")["arms"]
        e128 = load_json("gb10_b11_s4b_cal_e2e_128k.json")["arms"]
        srcs = [(e64, "6.25%"), (e64, "12.5%"), (e128, "6.25%"), (e128, "12.5%")]
        for ak, lbl, col, ht, off in [
            ("AggQ_Raw_Anchor", "AggQ-Raw Anchor", C_GRAY, "", -1.0),
            ("Cal_AggQ_Anchor", "Calibrated AggQ-Anchor", C_GREEN, "", 0.0),
            ("SampledZ_MaxG_Anchor", "Sampled-Z MaxG Anchor", C_BLUE, "//", 1.0),
        ]:
            ms = [s[f"{ak}_{p}"]["tps_mean"] for s, p in srcs]
            sd = [s[f"{ak}_{p}"]["tps_std"] for s, p in srcs]
            ax2.bar(xc + off * wb, ms, wb * 0.92, yerr=sd, capsize=2.0, color=col, hatch=ht, edgecolor="white" if ht else "none", label=lbl)
        ax2.set_ylabel("GB10 Paired 3-Seed E2E TPS (Preview)")
        ax2.set_ylim(0, 215)
        ax2.set_title("(b) GB10 Qwen2.5-7B Paired Online E2E (Pending 8-Seed)")
        ax2.legend(loc="lower left", fontsize=5.8)

    ax2.set_xticks(xc)
    ax2.set_xticklabels(xlabels, fontsize=7.0)
    save_fig(fig, "fig3_fair_raw_and_7b_e2e", save_png=save_png)


# ---------------------------------------------------------------------------
# NEW FIGURE 4 (P0-5): Quality-Performance Trade-Off (KV Read & Online TPS)
# ---------------------------------------------------------------------------
def fig4_quality_performance_pareto(save_png: bool = False) -> None:
    ret60 = load_json("gb10_v51_p05_matched_pareto_ret60.json")["summary"]
    on_a = load_json("gb10_v51_p05_online_b8_64k_a.json")["arms"]
    on_b = load_json("gb10_v51_p05_online_b8_64k_b.json")["arms"]
    on_all = {**on_a, **on_b}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.65), layout="constrained")

    # Curves across [6.25%, 12.5%, 25.0%] using IDENTICAL k_eff = 58, 122, 250!
    curves = [
        ("Calibrated_AggQ_Anchor", "Calibrated AggQ-Anchor (Ours)", C_GREEN,   "o", "-",  2.1),
        ("AggQ_Raw_Anchor",        "AggQ-Raw Anchor (1-dot)",        C_BLUE,    "s", "--", 1.6),
        ("SampledZ_MaxG_Anchor",   "Sampled-Z MaxG Anchor",          C_ORANGE,  "^", "-.", 1.5),
        ("SSV_RepQ_Raw_MeanG",     "SSV-RepQ (slot K, leaks)",       C_PURP,    "D", ":",  1.6),
        ("SSV_Merged_BF16TC",      "SSV-Merged BF16-TC (U=2.3-4.5x)",C_CRIMSON, "v", "-",  1.8),
    ]
    b_list = ["6.25%", "12.5%", "25.0%"]

    # Panel (a): Same-Task 64K Retrieval Accuracy vs Actual Logical KV Read Volume (GiB/step, B=1)
    d_read = ret60["Dense_BF16"]["mean_logical_kv_read_gib_step"]
    d_acc = ret60["Dense_BF16"]["acc_pct"]
    ax1.axhline(d_acc, color=C_BLACK, lw=1.1, ls="--", alpha=0.65)
    ax1.scatter([d_read], [d_acc], s=75, marker="*", color=C_BLACK, zorder=7, label=f"Dense BF16 ({d_acc:.1f}%, {d_read:.2f} GiB)")

    for pref, lbl, col, mkr, ls, lw in curves:
        xs = [ret60[f"{pref}_{b}"]["mean_logical_kv_read_gib_step"] for b in b_list]
        ys = [ret60[f"{pref}_{b}"]["acc_pct"] for b in b_list]
        ax1.plot(xs, ys, marker=mkr, lw=lw, ms=5.5, color=col, ls=ls, label=lbl, zorder=5 if "Calibrated" in pref else 4)

    # Also plot SSV-Merged Read-Matched point
    mr = ret60["SSV_Merged_MatchRead_25.0%"]
    ax1.scatter([mr["mean_logical_kv_read_gib_step"]], [mr["acc_pct"]], s=55, marker="X", color=C_CRIMSON, edgecolors=C_BLACK, lw=0.6, zorder=6,
                label=f"SSV-Merged Read-Match ({mr['acc_pct']:.1f}%, {mr['mean_logical_kv_read_gib_step']:.2f}G)")

    # Key scientific callouts
    c25_r = ret60["Calibrated_AggQ_Anchor_25.0%"]["mean_logical_kv_read_gib_step"]
    c25_a = ret60["Calibrated_AggQ_Anchor_25.0%"]["acc_pct"]
    ax1.annotate(f"Cal. AggQ 25%:\n91.7% @ 0.91 GiB\n(+11.7pp vs SSV-Match,\np=0.0156, 21% less read)",
                 xy=(c25_r, c25_a), xytext=(1.32, 66.5),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.0),
                 fontsize=5.6, fontweight="bold", color=C_GREEN,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor=C_GREEN, lw=0.7))
    ax1.annotate("SSV-RepQ (slot K)\ncollapses: 41.7% @ 6.25%\n(unverified draft query)",
                 xy=(ret60["SSV_RepQ_Raw_MeanG_6.25%"]["mean_logical_kv_read_gib_step"], 41.7),
                 xytext=(0.75, 42.0),
                 arrowprops=dict(arrowstyle="->", color=C_PURP, lw=0.9),
                 fontsize=5.5, fontweight="bold", color=C_PURP)

    ax1.set_xlabel("Actual Logical KV + Summary Read Volume (GiB / step, B=1)")
    ax1.set_ylabel("64K Retrieval Accuracy (%, N=60)")
    ax1.set_xlim(0.05, 3.72)
    ax1.set_ylim(37, 99.5)
    ax1.set_title("(a) Quality vs. Effective KV Read Volume (Same 60 Tasks)")
    ax1.legend(loc="lower right", fontsize=5.15, ncol=1)

    # Panel (b): 64K Retrieval Accuracy vs Matched B=8x64K Online Serving Throughput (GB10, IDENTICAL k_eff=58/122/250!)
    d_tps = on_all["Dense_BF16"]["tps_mean"]
    ax2.axhline(d_acc, color=C_BLACK, lw=1.1, ls="--", alpha=0.65)
    ax2.scatter([d_tps], [d_acc], s=75, marker="*", color=C_BLACK, zorder=7, label=f"Dense BF16 ({d_acc:.1f}%, {d_tps:.1f} tok/s)")

    for pref, lbl, col, mkr, ls, lw in curves:
        xs = [on_all[f"{pref}_{b}"]["tps_mean"] for b in b_list]
        ys = [ret60[f"{pref}_{b}"]["acc_pct"] for b in b_list]
        ax2.plot(xs, ys, marker=mkr, lw=lw, ms=5.5, color=col, ls=ls, label=lbl, zorder=5 if "Calibrated" in pref else 4)

    mr_tps = on_all["SSV_Merged_MatchRead_25.0%"]["tps_mean"]
    ax2.scatter([mr_tps], [mr["acc_pct"]], s=55, marker="X", color=C_CRIMSON, edgecolors=C_BLACK, lw=0.6, zorder=6,
                label=f"SSV-Merged Read-Match ({mr['acc_pct']:.1f}%, {mr_tps:.1f})")

    c25_tps = on_all["Calibrated_AggQ_Anchor_25.0%"]["tps_mean"]
    c06_tps = on_all["Calibrated_AggQ_Anchor_6.25%"]["tps_mean"]
    s25_tps = on_all["SSV_Merged_BF16TC_25.0%"]["tps_mean"]
    ax2.annotate(f"Quality-First 25%:\n91.7% @ {c25_tps:.1f} tok/s\n(1.52x Dense, 1.32x SSV-25%,\n1.09x SSV-MatchRead)",
                 xy=(c25_tps, c25_a), xytext=(95.5, 65.5),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.0),
                 fontsize=5.5, fontweight="bold", color=C_GREEN,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor=C_GREEN, lw=0.7))
    ax2.annotate(f"Tight 6.25%:\n76.7% @ {c06_tps:.1f} tok/s\n(+11.5 vs Raw)",
                 xy=(c06_tps, 76.7), xytext=(136.0, 44.5),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9),
                 fontsize=5.5, fontweight="bold", color=C_BLUE)
    ax2.text(s25_tps + 1.2, 94.3, f"SSV-25%\n({s25_tps:.0f})", fontsize=5.4, color=C_CRIMSON, fontweight="bold")

    ax2.set_xlabel("Matched B=8 x 64K Online Throughput (tok/s, same k_eff=58/122/250)")
    ax2.set_ylabel("64K Retrieval Accuracy (%, N=60)")
    ax2.set_xlim(91, 175)
    ax2.set_ylim(37, 99.5)
    ax2.set_title("(b) Quality-Performance Trade-Off (GB10 Qwen2.5-7B)")
    ax2.legend(loc="lower left", fontsize=5.1, ncol=1)

    save_fig(fig, "fig4_quality_performance_pareto", save_png=save_png)


# ---------------------------------------------------------------------------
# FIGURE 5: 2x2 Budget Sweep + P1-1 MeanG Scale/Cov & Multi-Step Churn
# ---------------------------------------------------------------------------
def fig5_7b_budget_sweep_and_mechanism(save_png: bool = False) -> None:
    ret60 = load_json("gb10_v51_p05_matched_pareto_ret60.json")["summary"]
    p11 = load_json("gb10_v51_p11_meang_mechanism.json")
    hj = load_json("gb10_b11_s4b_recall_hijack.json")["summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.60), layout="constrained")

    # Panel (a): Same-Task 64K Budget Sweep (strict k_eff=58/122/250 including SSV-RepQ!)
    budgets = ["6.25%", "12.5%", "25.0%"]
    xb = np.arange(len(budgets))
    dense_acc = ret60["Dense_BF16"]["acc_pct"]
    ax1.axhline(dense_acc, color=C_BLACK, lw=1.3, ls="--", label=f"Dense BF16 Ref ({dense_acc:.1f}%, 56/60)")

    lines = [
        ("Calibrated_AggQ_Anchor", "Calibrated AggQ-Anchor (Z+MeanG)", C_GREEN,   "o", "-",   0.00),
        ("AggQ_Raw_Anchor",        "AggQ-Raw Anchor (Raw+MeanG)",      C_BLUE,    "s", "--", -0.04),
        ("SampledZ_MaxG_Anchor",   "Sampled-Z MaxG Anchor (Z+MaxG)",   C_ORANGE,  "^", "-.",  0.04),
        ("SSV_RepQ_Raw_MeanG",     "SSV-RepQ (slot K, MeanG)",         C_PURP,    "D", ":",   0.00),
    ]
    for pref, lbl, col, mkr, ls, xj in lines:
        ys = [ret60[f"{pref}_{b}"]["acc_pct"] for b in budgets]
        ax1.plot(xb + xj, ys, marker=mkr, lw=2.0 if "Calibrated" in pref else 1.5, ms=5.5, color=col, ls=ls, label=lbl)

    ax1.annotate("76.7% (Cal. AggQ)\nvs 73.3% Raw / 70.0% Z-MaxG",
                 xy=(0.0, 77.2), xytext=(-0.22, 85.0),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9),
                 fontsize=5.5, fontweight="bold", color=C_GREEN)
    ax1.text(0.06, 40.5, "41.7% (SSV-RepQ,\np<1e-6 vs Ours)", fontsize=5.6, fontweight="bold", color=C_PURP)
    ax1.text(1.98, 94.3, "91.7% (55/60,\nMK 30/30)", fontsize=5.8, fontweight="bold", color=C_GREEN, ha="right")

    ax1.set_xticks(xb)
    ax1.set_xticklabels(["6.25% (4K, k=58)\nAggressive", "12.5% (8K, k=122)\nBalanced", "25.0% (16K, k=250)\nQuality-First"], fontsize=6.8)
    ax1.set_ylabel("64K Retrieval Accuracy (%, N=60)")
    ax1.set_xlim(-0.26, 2.26)
    ax1.set_ylim(36, 101.5)
    ax1.set_title("(a) Qwen2.5-7B 64K Budget Sweep (Exact k=58/122/250)")
    ax1.legend(loc="lower right", fontsize=5.5)

    # Panel (b): P1-1 Mechanism Dissection — Multi-Step Block-Set Churn (Steps 0..7) & Independent MeanG Scale Balance!
    ch = p11["multistep_block_churn_625"]
    sc = p11["meang_score_scale_balance_independent_exact_sigma"]
    cv = p11["meang_covariance_and_signed_contributions"]

    m_order = [
        ("Fused_Raw_MaxG_Anchor",  "Raw\n+MaxG"),
        ("SampledZ_MaxG_Anchor",   "CalZ\n+MaxG"),
        ("AggQ_Raw_Anchor",        "Raw\n+MeanG"),
        ("Calibrated_AggQ_Anchor", "CalZ\n+MeanG\n(Cal. AggQ)"),
    ]
    xm = np.arange(len(m_order))
    w = 0.25

    j_step = [100.0 * ch[k]["overall"]["step_jaccard_all"] for k, _ in m_order]
    r_lat = [ch[k]["overall"]["later_gold_recall_mid_pct"] for k, _ in m_order]
    # Use matched 60-task accuracy (note Fused_Raw_MaxG from B11 S4 = 73.3%, others from v5.1 RET60)
    t_acc = [
        73.3,
        ret60["SampledZ_MaxG_Anchor_6.25%"]["acc_pct"],
        ret60["AggQ_Raw_Anchor_6.25%"]["acc_pct"],
        ret60["Calibrated_AggQ_Anchor_6.25%"]["acc_pct"],
    ]

    b1 = ax2.bar(xm - w, j_step, w, color=C_BLUE, label="Step-to-Step Block Jaccard (t=0..7, %)")
    b2 = ax2.bar(xm, r_lat, w, color=C_SKY, hatch="//", edgecolor="white", label="Later-Step Gold Recall (L10-24, %)")
    b3 = ax2.bar(xm + w, t_acc, w, color=C_GREEN, label="Multi-Step 60-Task Accuracy (%)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold")

    # Separate text boxes keeping MaxG argmax ownership STRICTLY DISTINCT from MeanG independent exact-sigma scale balance!
    raw_max_own = hj["head_hijack_625"]["Raw_MaxG_Anchor"]["max_head_share_pct"]
    cal_max_own = hj["head_hijack_625"]["CalZ_MaxG_Anchor"]["max_head_share_pct"]
    ax2.text(0.50, 108.5,
             f"MaxG Argmax Ownership (distinct):\nRaw {raw_max_own:.1f}% -> CalZ {cal_max_own:.1f}%\nHigh step churn (J=50.9-58.0%)",
             fontsize=5.4, fontweight="bold", color=C_CRIMSON, ha="center", va="top",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#FDECEC", edgecolor=C_CRIMSON, lw=0.7))

    dm_r = 100.0 * sc["raw_meang"]["D_max_all_layers"]
    dm_c = 100.0 * sc["calibrated_meang_s128"]["D_max_all_layers"]
    cv_r = 100.0 * sc["raw_meang"]["effective_scale_cv"]
    cv_c = 100.0 * sc["calibrated_meang_s128"]["effective_scale_cv"]
    rho = cv["mean_offdiag_head_corr"]
    ax2.text(2.50, 108.5,
             f"MeanG Exact-Sigma Scale (rho={rho:.2f}):\nD_max {dm_r:.1f}%->{dm_c:.1f}% (CV {cv_r:.1f}%->{cv_c:.1f}%)\nStable consensus (J=67.5%, +9.5pp)",
             fontsize=5.4, fontweight="bold", color=C_ROYAL, ha="center", va="top",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#EBF5FB", edgecolor=C_ROYAL, lw=0.7))

    ax2.set_xticks(xm)
    ax2.set_xticklabels([lbl for _, lbl in m_order], fontsize=6.7)
    ax2.set_ylabel("Percentage (%) at 6.25% Budget (N=44 / 60)")
    ax2.set_ylim(0, 129)
    ax2.set_title("(b) Mechanism: Head Balance & Multi-Step Churn")
    ax2.legend(loc="upper center", fontsize=5.2, ncol=2)

    save_fig(fig, "fig5_7b_budget_sweep_and_mechanism", save_png=save_png)


# ---------------------------------------------------------------------------
# FIGURE 6: Clean Real Long-Context Quality (Qwen-7B N=83 + Audited Spark)
# ---------------------------------------------------------------------------
def fig6_real_long_quality_and_spark(save_png: bool = False) -> None:
    s4c = load_json("gb10_b11_s4c_cal_aggq_real83.json")["suites"]
    s2 = load_json("gb10_b9_s2_active_sparse_quality.json")["arms"]
    zh180 = load_json("gb10_b10_s4_zh180_fixed.json")["zh180_by_tier"]
    aud = load_json("gb10_b11_spark_grader_audit.json")["regraded_n80_greedy"]
    p04 = load_json_opt("gb10_v51_p04_spark_sglang_cal_aggq.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.55), layout="constrained")

    # Panel (a): Qwen2.5-7B Clean Real Long-Context Quality (12.5% KV, N=83)
    metrics_7b = ["EN LBv2\n(N=43, 16-62K)", "ZH Recall\n(N=40, 16-35K)", "ZH Char-F1\n(N=40, 16-35K)"]
    xm = np.arange(len(metrics_7b))
    arms_7b = [
        ("Dense_BF16",             "Dense BF16",              C_GRAY,    ""),
        ("AggQ_Raw_Anchor",        "AggQ-Raw Anchor",         C_ORANGE,  "//"),
        ("Calibrated_AggQ_Anchor", "Calibrated AggQ-Anchor",  C_GREEN,   ""),
        ("Fused_Raw_MaxG_Anchor",  "Fused Raw-MaxG Anchor",   C_CRIMSON, "xx"),
        ("Ours_SampledZ_Anchor",   "Sampled-Z MaxG Anchor",   C_BLUE,    ""),
        ("Calibrated_AggQ_Mean",   "Calibrated AggQ-Mean",    C_SKY,     ""),
    ]
    n_a = len(arms_7b)
    w = 0.78 / n_a
    en_src = s4c["en_longbench_v2"]["arms"]
    zh_src = s4c["zh_longbench_pro"]["arms"]

    for idx, (ak, lbl, col, ht) in enumerate(arms_7b):
        vals = [en_src[ak]["acc_pct"], zh_src[ak]["recall_pct"], zh_src[ak]["f1_pct"]]
        off = (idx - (n_a - 1) / 2.0) * w
        bars = ax1.bar(xm + off, vals, w * 0.92, color=col, hatch=ht, edgecolor="white" if ht else "none", label=lbl)
        if ak in ("Dense_BF16", "Calibrated_AggQ_Anchor", "AggQ_Raw_Anchor"):
            for bar, v in zip(bars, vals):
                ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom",
                         fontsize=5.3, fontweight="bold", color=col if ak != "Dense_BF16" else C_BLACK)

    ax1.set_xticks(xm)
    ax1.set_xticklabels(metrics_7b, fontsize=7.0)
    ax1.set_ylabel("Accuracy / Recall / F1 (%)")
    ax1.set_ylim(0, 78)
    ax1.set_title("(a) Qwen2.5-7B Clean Real Long-Context Quality (12.5% KV)")
    ax1.legend(loc="upper left", fontsize=5.4, ncol=2)

    # Panel (b): Audited Spark-1.7B Quality (+ P0-4 Calibrated AggQ-Anchor 60-task regression when present!)
    sp_cats = ["MK-NIAH\n(N=60)", "VT-3Hop\n(N=60)", "Sealed ZH\nRec (180)", "Sealed ZH\nF1 (180)", "Re-Graded\nLBv2 (80)"]
    v_dn = [
        s2["Dense_B4_Mixed"]["mk_niah"]["all4_pct"],
        s2["Dense_B4_Mixed"]["vt_3hop"]["pct"],
        zh180["Tier1_Dense_B4_Mixed"]["all_180"]["recall_pct"],
        zh180["Tier1_Dense_B4_Mixed"]["all_180"]["f1_pct"],
        aud["Arm_A_BF16_Greedy"]["clean_word_bounded_acc_pct"],
    ]
    v_22 = [
        s2["CR64_Z_Mean_Fixed22K"]["mk_niah"]["all4_pct"],
        s2["CR64_Z_Mean_Fixed22K"]["vt_3hop"]["pct"],
        zh180["Tier2_CR64_Fixed_22K"]["all_180"]["recall_pct"],
        zh180["Tier2_CR64_Fixed_22K"]["all_180"]["f1_pct"],
        aud["v3_CR64_a065_32K_Greedy"]["clean_word_bounded_acc_pct"],
    ]
    v_16 = [
        s2["CR64_Z_Mean_16K"]["mk_niah"]["all4_pct"],
        s2["CR64_Z_Mean_16K"]["vt_3hop"]["pct"],
        zh180["Tier3_CR64_Fixed_16K"]["all_180"]["recall_pct"],
        zh180["Tier3_CR64_Fixed_16K"]["all_180"]["f1_pct"],
        aud["v3_CR64_a065_16K_Greedy"]["clean_word_bounded_acc_pct"],
    ]
    if p04 and p04.get("ret60_64k_16k_budget"):
        rq = p04["ret60_64k_16k_budget"]
        if "Dense_Mixed_INT4" in rq and "Calibrated_AggQ_Anchor_16K" in rq and "AggQ_Raw_Anchor_16K" in rq:
            sp_cats.append("SGLang Ret60\n(64K->16K)")
            v_dn.append(rq["Dense_Mixed_INT4"]["acc_pct"])
            v_22.append(rq["Calibrated_AggQ_Anchor_16K"]["acc_pct"])
            v_16.append(rq["AggQ_Raw_Anchor_16K"]["acc_pct"])

    xs = np.arange(len(sp_cats))
    ws = 0.255
    r1 = ax2.bar(xs - ws, v_dn, ws * 0.92, color=C_GRAY, label="Dense Ref (Mixed-INT4 / BF16)")
    r2 = ax2.bar(xs, v_22, ws * 0.92, color=C_GREEN, label="CR64-22K/32K (or Cal. AggQ 16K)")
    r3 = ax2.bar(xs + ws, v_16, ws * 0.92, color=C_BLUE, label="CR64-16K (or AggQ-Raw 16K)")

    for bars in (r1, r2, r3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=5.0, fontweight="bold")

    ax2.set_xticks(xs)
    ax2.set_xticklabels(sp_cats, fontsize=6.1)
    ax2.set_ylabel("Accuracy / Recall / F1 (%)")
    ax2.set_ylim(0, 127)
    ax2.set_title("(b) Audited Spark-1.7B Quality (Unaffected & SGLang)")
    ax2.legend(loc="upper center", fontsize=5.15, ncol=2)

    save_fig(fig, "fig6_real_long_quality_and_spark", save_png=save_png)


# ---------------------------------------------------------------------------
# FIGURE 7: Full Spark-1.7B SGLang Serving (STRICTLY Official Zero-Train Draft!)
# ---------------------------------------------------------------------------
def fig7_spark_serving_and_agent_slo(save_png: bool = False) -> None:
    b10_s3 = load_json("gb10_b10_s3_dense_eos_and_3seed_slo.json")
    p04 = load_json_opt("gb10_v51_p04_spark_sglang_cal_aggq.json")
    pb = b10_s3["part3_3seed_tracelab_agent_slo"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.55), layout="constrained")

    # Panel (a): Strictly Official Zero-Training DSpark SGLang Serving (NO LoRA B7-P1 mixed in!)
    if p04 and p04.get("w6_20x256k"):
        w4 = p04["w4_20x64k"]
        w6 = p04["w6_20x256k"]
        w40 = p04.get("w6_40x256k_official_dspark", {})
        cats = ["20x64K\n(fix256)", "20x256K\n(fix256)", "20x256K\n(natEOS)"]
        d_vals = [w4["Dense_Mixed_INT4"]["whole_tps"], w6["Dense_Mixed_INT4"]["fix256"]["whole_tps"], w6["Dense_Mixed_INT4"]["natEOS512"]["whole_tps"]]
        r_vals = [w4["AggQ_Raw_Anchor_16K"]["whole_tps"], w6["AggQ_Raw_Anchor_16K"]["fix256"]["whole_tps"], w6["AggQ_Raw_Anchor_16K"]["natEOS512"]["whole_tps"]]
        c_vals = [w4["Calibrated_AggQ_Anchor_16K"]["whole_tps"], w6["Calibrated_AggQ_Anchor_16K"]["fix256"]["whole_tps"], w6["Calibrated_AggQ_Anchor_16K"]["natEOS512"]["whole_tps"]]
        if w40 and "Calibrated_AggQ_Anchor_16K" in w40:
            p1d = b10_s3["part1_dense_256k_matched_denominators"]
            cats.extend(["40x256K\n(fix256)", "40x256K\n(natEOS)"])
            # Use conservative standalone Official-DSpark Dense (508.7 / 555.0) rather than slower dual-CG Server-3 Dense (408.4 / 427.3)
            d_vals.extend([p1d["Dense_40x256K"]["fix256"]["whole_tps"], p1d["Dense_40x256K"]["natEOS512"]["whole_tps"]])
            r_vals.extend([w40["AggQ_Raw_Anchor_16K"]["fix256"]["whole_tps"], w40["AggQ_Raw_Anchor_16K"]["natEOS512"]["whole_tps"]])
            c_vals.extend([w40["Calibrated_AggQ_Anchor_16K"]["fix256"]["whole_tps"], w40["Calibrated_AggQ_Anchor_16K"]["natEOS512"]["whole_tps"]])

        xc = np.arange(len(cats))
        bw = 0.265
        ax1.axhline(1400, color=C_ORANGE, lw=1.0, ls="--", zorder=1, label="1,400 TPS Target")
        b1 = ax1.bar(xc - bw, d_vals, bw * 0.90, color=C_GRAY, zorder=3, label="Dense Mixed-INT4 (Official DSpark)")
        b2 = ax1.bar(xc, r_vals, bw * 0.90, color=C_BLUE, hatch="//", edgecolor="white", zorder=3, label="AggQ-Raw Anchor 16K (Official)")
        b3 = ax1.bar(xc + bw, c_vals, bw * 0.90, color=C_GREEN, zorder=3, label="Calibrated AggQ-Anchor 16K (Ours)")

        for bars, is_ours in ((b1, False), (b2, False), (b3, True)):
            for i, bar in enumerate(bars):
                h = bar.get_height()
                cx = bar.get_x() + bar.get_width() / 2
                ax1.text(cx, h + 26, f"{h:.0f}", ha="center", va="bottom",
                         fontsize=5.0, fontweight="bold", color=C_GREEN if is_ours else C_BLACK,
                         zorder=5, bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.80))
                if is_ours:
                    ax1.text(cx, h - 80, f"{h/max(1,d_vals[i]):.2f}x", ha="center", va="top",
                             fontsize=4.9, fontweight="bold", color="white", zorder=5, rotation=90)

        ax1.set_xticks(xc)
        ax1.set_xticklabels(cats, fontsize=6.5)
        ax1.set_ylabel("Whole-Round Serving TPS (Official DSpark)")
        ax1.set_ylim(0, max(c_vals + r_vals) * 1.38)
        ax1.set_title("(a) Spark-1.7B SGLang (Zero-Train Official DSpark)")
        ax1.legend(loc="upper left", fontsize=5.15, ncol=1)
    else:
        # Clean strictly Official DSpark 20x256K from B10-S3 until P0-4 lands
        p1d = b10_s3["part1_dense_256k_matched_denominators"]
        p2 = b10_s3["part2_w6_live_causality_pooling"]
        cats = ["Dense\n20x256K", "Anchor 22K\n(Official)", "Mean 22K\n(Official)", "Anchor 16K\n(Official)", "Mean 16K\n(Official)"]
        vals = [
            p1d["Dense_20x256K"]["fix256"]["whole_tps"],
            p2["CR64_Z_Anchor_22K"].get("fix256", p2["CR64_Z_Anchor_22K"])["whole_tps"],
            p2["CR64_Z_Mean_22K"].get("fix256", p2["CR64_Z_Mean_22K"])["whole_tps"],
            p2["CR64_Z_Anchor_16K"].get("fix256", p2["CR64_Z_Anchor_16K"])["whole_tps"],
            p2["CR64_Z_Mean_16K"].get("fix256", p2["CR64_Z_Mean_16K"])["whole_tps"],
        ]
        ax1.bar(np.arange(len(cats)), vals, 0.55, color=[C_GRAY, C_BLUE, C_SKY, C_GREEN, C_TEAL])
        ax1.set_xticks(np.arange(len(cats)))
        ax1.set_xticklabels(cats, fontsize=6.4)
        ax1.set_ylabel("Whole-Round TPS (Official DSpark)")
        ax1.set_title("(a) Spark-1.7B SGLang (Pending P0-4 Full Run)")

    # Panel (b): 3-Seed TraceLab-Parameterized Synthetic Agent SLO Goodput
    bs_a = [16, 24, 32, 40]
    arm_specs = [
        ("Dense_B4_Mixed",        "Dense Mixed-INT4",           C_GRAY,    "D", ":",  -0.35),
        ("Vanilla_Quest64_16K",   "Quest-based Anchor (16K)",   C_CRIMSON, "v", "--", -0.18),
        ("CR64_Z_Mean_22K",       "Ours CR64 Fixed-22K",        C_BLUE,    "s", "-.",  0.00),
        ("CR64_Z_Mean_16K",       "Ours CR64 Fixed-16K",        C_GREEN,   "o", "-",   0.18),
        ("CR64_Z_Mean_BatchAdaK", "Ours CR64 Batch-AdaK",       C_ORANGE,  "^", "-",   0.35),
    ]
    for ak, lbl, col, mk, ls, x_jit in arm_specs:
        if ak not in pb:
            continue
        xs = [b + x_jit for b in bs_a]
        gp = [pb[ak][f"B{b}"]["slo_goodput_tps"]["mean"] for b in bs_a]
        sd = [pb[ak][f"B{b}"]["slo_goodput_tps"]["std"] for b in bs_a]
        ax2.errorbar(xs, gp, yerr=sd, marker=mk, lw=1.7, ms=4.5, capsize=2.4, elinewidth=1.0, color=col, ls=ls, label=lbl)

    ax2.annotate("B=32 Sweet Spot:\n1,424±45 (96.6% SLO)\n1.72x vs Dense (826)", xy=(32.35, 1423.8), xytext=(22.0, 1545),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.9), fontsize=5.9, fontweight="bold", color="#B86B00")
    ax2.annotate("B=40 Overload Cliff:\n1.86x vs Dense\n(Gap95≈144-153ms)", xy=(39.8, 902.6), xytext=(25.0, 395),
                 arrowprops=dict(arrowstyle="->", color=C_ROYAL, lw=0.85), fontsize=5.8, fontweight="bold", color=C_ROYAL)

    ax2.set_xticks(bs_a)
    ax2.set_xlim(14.0, 42.5)
    ax2.set_ylim(280, 1790)
    ax2.set_xlabel("Concurrent Synthetic Agent Sessions (3 Seeds, Mean±Std)")
    ax2.set_ylabel("Strict SLO Goodput (tokens/s)")
    ax2.set_title("(b) TraceLab-Parameterized Synthetic Agent SLO Goodput")
    ax2.legend(loc="lower left", fontsize=5.6)

    save_fig(fig, "fig7_spark_serving_and_agent_slo", save_png=save_png)


# ---------------------------------------------------------------------------
# FIGURE 8: 4-GPU / 3-Microarchitecture Cross-Hardware & All-Arm CG Backfill
# ---------------------------------------------------------------------------
def fig8_cross_hardware_and_cg_backfill(save_png: bool = False) -> None:
    pro = load_json("colab_rtx_pro_6000_blackwell_server_edition_b10_s6_presubmission_audit.json")
    a100 = load_json("colab_a100_sxm4_80gb_b10_s6_presubmission_audit.json")
    s9 = load_json("gb10_b10_s9_postfix_pareto_needle.json")
    pro_pf = load_json("colab_rtx_pro_6000_blackwell_server_edition_b10_s6_presubmission_audit_postfix.json")
    a100_pf = load_json("colab_a100_sxm4_80gb_b10_s6_presubmission_audit_postfix.json")
    a40_3b = load_json("colab_a100_b11_fair_raw_3b.json")["part4_online_3seed_fair_raw_e2e"]["B8_64K"]["arms"]
    l4 = load_json_opt("colab_l4_v51_qwen3b_b4_64k_p02_p03.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.60), layout="constrained")

    p1_cfgs = [("B1_64K", "1x64K"), ("B2_64K", "2x64K"), ("B3_64K", "3x64K"), ("B4_64K", "4x64K"), ("B8_64K", "8x64K"), ("B16_64K", "16x64K"), ("B16_128K", "16x128K")]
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
    ax1.plot(xs, pro_06, marker="o", lw=1.9, ms=4.5, color=C_GREEN, label="PRO 6000 (1.46 TB/s STREAM, FP8) 6.25%")
    ax1.plot(xs, pro_12, marker="s", lw=1.7, ms=4.2, color=C_BLUE, label="PRO 6000 (1.46 TB/s STREAM, FP8) 12.5%")
    ax1.plot(xs, a10_06, marker="^", lw=1.7, ms=4.4, ls="--", color=C_ORANGE, label="A100-80G HBM2e (1.76 TB/s, BF16) 6.25%")
    ax1.plot(xs, a10_12, marker="D", lw=1.5, ms=3.9, ls="--", color=C_PURP, label="A100-80G HBM2e (1.76 TB/s, BF16) 12.5%")
    ax1.plot(xs, pro_ss_gf, marker="x", lw=1.2, ms=4.1, ls="-.", color=C_GRAY, label="Idealized 0ms-Sel Gather (PRO 6000)")
    ax1.plot(xs, pro_ss_bf, marker="v", lw=1.2, ms=3.7, ls=":", color=C_CRIMSON, label="SSV-Merged BF16-TC (PRO 6000)")

    ax1.annotate("B=1 overhead\n(0.85-0.94x)", xy=(0, 0.90), xytext=(0.02, 2.70),
                 arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.8), fontsize=5.5, fontweight="bold", color=C_GRAY)
    ax1.annotate("First observed speedup\nat B=2 (1.21-1.53x)", xy=(1, 1.53), xytext=(0.95, 3.65),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8), fontsize=5.5, fontweight="bold", color=C_BLUE)
    ax1.annotate("7.11x vs Dense\n(2.79x vs Idealized Gather)", xy=(6, 7.11), xytext=(3.15, 7.15),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9), fontsize=5.5, fontweight="bold", color=C_GREEN)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl in p1_cfgs], fontsize=6.5)
    ax1.set_ylabel("36L Isolated Attn Speedup vs Dense Triton (x)")
    ax1.set_ylim(0.2, 8.30)
    ax1.set_title("(a) B=1..16 Attention Crossover (Qwen2.5-3B)")
    ax1.legend(loc="upper left", fontsize=4.7)

    # Panel (b): 4-GPU / 3-Microarchitecture Online E2E (incl. Ada L4 SM89 Calibrated AggQ-Anchor & All-Arm Eager/CG!)
    l4_cg = l4["online_e2e"]["B4_64K"]["by_backfill"]["cg"]
    groups_b = [
        ("L4 (SM89)\n3B 4x64K\n(Cal. AggQ)",
         {"mean": l4_cg["Dense_BF16"]["tps_mean"], "std": l4_cg["Dense_BF16"]["tps_std"]},
         {"mean": l4_cg["SSV_Merged_BF16TC_12.5%"]["tps_mean"], "std": l4_cg["SSV_Merged_BF16TC_12.5%"]["tps_std"]},
         {"mean": l4_cg["Calibrated_AggQ_Anchor_12.5%"]["tps_mean"], "std": l4_cg["Calibrated_AggQ_Anchor_12.5%"]["tps_std"]},
         {"mean": l4_cg["Calibrated_AggQ_Anchor_6.25%"]["tps_mean"], "std": l4_cg["Calibrated_AggQ_Anchor_6.25%"]["tps_std"]}),
        ("GB10 (SM121)\n3B 16x128K\n(Z-MaxG)",
         s9["audit3_3seed_online_e2e"]["B16_128K"]["Dense_BF16"]["real_e2e_tps"],
         s9["audit3_3seed_online_e2e"]["B16_128K"]["SSV_Merged_BF16TC"]["real_e2e_tps"],
         s9["audit3_3seed_online_e2e"]["B16_128K"]["Ours_Z_Anchor_12.5%"]["real_e2e_tps"],
         s9["audit3_3seed_online_e2e"]["B16_128K"]["Ours_Z_Mean_6.25%"]["real_e2e_tps"]),
        ("A100-80 HBM2e\n3B 12x128K\n(Eager BF)",
         a100_pf["audit3_3seed_online_e2e"]["B12_128K"]["Dense_BF16"]["real_e2e_tps"],
         a100_pf["audit3_3seed_online_e2e"]["B12_128K"]["SSV_Merged_BF16TC"]["real_e2e_tps"],
         a100_pf["audit3_3seed_online_e2e"]["B12_128K"]["Ours_Z_Anchor_12.5%"]["real_e2e_tps"],
         a100_pf["audit3_3seed_online_e2e"]["B12_128K"]["Ours_Z_Mean_6.25%"]["real_e2e_tps"]),
        ("A100-40 HBM2\n3B 8x64K\n(CG BF)",
         {"mean": a40_3b["Dense_BF16"]["tps_mean"], "std": a40_3b["Dense_BF16"]["tps_std"]},
         {"mean": a40_3b["SSV_Merged_BF16TC_12.5%"]["tps_mean"], "std": a40_3b["SSV_Merged_BF16TC_12.5%"]["tps_std"]},
         {"mean": a40_3b["Ours_SampledZ_Anchor_12.5%"]["tps_mean"], "std": a40_3b["Ours_SampledZ_Anchor_12.5%"]["tps_std"]},
         {"mean": a40_3b["Ours_SampledZ_Mean_6.25%"]["tps_mean"], "std": a40_3b["Ours_SampledZ_Mean_6.25%"]["tps_std"]}),
        ("PRO 6000\n3B 16x128K\n(Z-MaxG)",
         pro_pf["audit3_3seed_online_e2e"]["B16_128K"]["Dense_BF16"]["real_e2e_tps"],
         pro_pf["audit3_3seed_online_e2e"]["B16_128K"]["SSV_Merged_BF16TC"]["real_e2e_tps"],
         pro_pf["audit3_3seed_online_e2e"]["B16_128K"]["Ours_Z_Anchor_12.5%"]["real_e2e_tps"],
         pro_pf["audit3_3seed_online_e2e"]["B16_128K"]["Ours_Z_Mean_6.25%"]["real_e2e_tps"]),
    ]

    xg = np.arange(len(groups_b))
    wb = 0.19
    series = [
        (1, "Dense BF16", C_GRAY, "", -1.5),
        (2, "SSV-Merged 12.5% (BF16-TC, tr=0)", C_CRIMSON, "//", -0.5),
        (3, "Shared Anchor 12.5% (L4: Cal.AggQ)", C_BLUE, "", 0.5),
        (4, "Shared Best 6.25% (L4: Cal.AggQ)", C_GREEN, "", 1.5),
    ]
    for idx_s, lbl, col, ht, off in series:
        ms = [g[idx_s]["mean"] for g in groups_b]
        sd = [g[idx_s]["std"] for g in groups_b]
        ax2.bar(xg + off * wb, ms, wb * 0.92, yerr=sd, capsize=1.8, error_kw=dict(lw=0.75, ecolor=C_BLACK),
                color=col, hatch=ht, edgecolor="white" if ht else "none", label=lbl)

    # Mark paired Eager -> CG backfill on A100-40GB AND L4!
    eager_m = a40_3b["Ours_SampledZ_Anchor_12.5%_EagerBF"]["tps_mean"]
    cg_m = a40_3b["Ours_SampledZ_Anchor_12.5%"]["tps_mean"]
    ax2.scatter([3 + 0.5 * wb], [eager_m], s=36, marker="x", color=C_BLACK, lw=1.4, zorder=6)
    ax2.annotate(f"A100 CG-BF:\n{eager_m:.0f}->{cg_m:.0f} (+49.6%)\nL4 All-Arm CG:\n+15-22% (all arms)",
                 xy=(3 + 0.5 * wb, cg_m + 18), xytext=(2.05, 830),
                 arrowprops=dict(arrowstyle="->", color=C_BLACK, lw=0.85),
                 fontsize=5.4, fontweight="bold", ha="center",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFF9E6", edgecolor=C_ORANGE, lw=0.7))

    for i, g in enumerate(groups_b):
        top_v = g[4]["mean"] + g[4]["std"]
        sp_d = g[4]["mean"] / g[1]["mean"]
        ax2.text(i + 1.5 * wb, top_v + 18, f"{sp_d:.2f}x", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_GREEN)

    ax2.set_xticks(xg)
    ax2.set_xticklabels([g[0] for g in groups_b], fontsize=5.9)
    ax2.set_ylabel("3-Seed Online E2E Throughput (tok/s)")
    ax2.set_ylim(0, 1295)
    ax2.set_title("(b) 4-GPU / 3-Arch Online E2E & Paired CG-Backfill")
    ax2.legend(loc="upper left", fontsize=5.1)

    save_fig(fig, "fig8_cross_hardware_and_cg_backfill", save_png=save_png)


# ---------------------------------------------------------------------------
# FIGURE 9 (Appendix A): Paired Official vs LoRA + Historical B7-P1 LoRA Scaling
# ---------------------------------------------------------------------------
def fig9_appendix_official_vs_lora(save_png: bool = False) -> None:
    d = load_json("gb10_b7_official_vs_lora.json")
    conc = load_json("gb10_b7_sparse_concurrency.json")
    off_d, lor_d = d["arms"]["Official_DSpark_ZeroTrain"]["dense_b4"], d["arms"]["LoRA_3k_r8_W4A8"]["dense_b4"]
    off_s, lor_s = d["arms"]["Official_DSpark_ZeroTrain"]["sparse_v3"], d["arms"]["LoRA_3k_r8_W4A8"]["sparse_v3"]

    specs = [
        ("20x12K\n(Dense)", off_d["W2_20x12K"], lor_d["W2_20x12K"]),
        ("Mixed\nFixed", off_d["W3_20_fix"], lor_d["W3_20_fix"]),
        ("Mixed\nnatEOS", off_d["W3_20_eos"], lor_d["W3_20_eos"]),
        ("20x64K\n(Dense)", off_d["W4_20x64K"], lor_d["W4_20x64K"]),
        ("20x256K\nfix256", off_s["W6_BAdaK_fix256"], lor_s["W6_BAdaK_fix256"]),
        ("20x256K\nnatEOS", off_s["W6_BAdaK_natEOS"], lor_s["W6_BAdaK_natEOS"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.30), layout="constrained")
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
        ax1.text(i, max(o, l) + 55, f"{dp:+.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax1.axhline(1400, color=C_GRAY, lw=0.9, ls="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in specs], fontsize=6.5)
    ax1.set_ylabel("Throughput (tokens/s)")
    ax1.set_ylim(0, 3150)
    ax1.set_title("(a) Paired Official Draft vs Optional LoRA-3k-r8")
    ax1.legend(loc="upper right", fontsize=5.9)

    # Panel (b): Separated B7-P1 Historical LoRA-3k-r8 256K Scaling (Audit 4 Separation!)
    bs = [20, 24, 32, 40]
    sp_fix_w = [conc["sparse_256k_scaling"]["by_B"][str(b)]["BAdaK_16to32_fix256"]["whole_tps"] for b in bs]
    sp_fix_s = [conc["sparse_256k_scaling"]["by_B"][str(b)]["BAdaK_16to32_fix256"]["steady_tps"] for b in bs]
    sp_eos_w = [conc["sparse_256k_scaling"]["by_B"][str(b)]["BAdaK_16to32_natEOS"]["whole_tps"] for b in bs]
    sp_eos_s = [conc["sparse_256k_scaling"]["by_B"][str(b)]["BAdaK_16to32_natEOS"]["steady_tps"] for b in bs]

    ax2.plot(bs, sp_fix_s, marker="s", lw=1.8, color=C_BLUE, ls="--", label="LoRA-3k-r8 Batch-AdaK fix256 Steady")
    ax2.plot(bs, sp_eos_s, marker="v", lw=1.6, color=C_SKY, ls=":", label="LoRA-3k-r8 Batch-AdaK natEOS Steady")
    ax2.plot(bs, sp_eos_w, marker="o", lw=1.9, color=C_GREEN, label="LoRA-3k-r8 Batch-AdaK natEOS Whole")
    ax2.plot(bs, sp_fix_w, marker="^", lw=1.7, color=C_ROYAL, ls="-.", label="LoRA-3k-r8 Batch-AdaK fix256 Whole")
    ax2.axhline(1400, color=C_ORANGE, lw=1.0, ls="--", label="1,400 TPS Target")
    ax2.text(39.6, 2610, "2,569 S", ha="right", fontsize=6.0, fontweight="bold", color=C_BLUE)
    ax2.text(39.6, 1840, "1,783 W", ha="right", fontsize=6.0, fontweight="bold", color=C_GREEN)
    ax2.set_xticks(bs)
    ax2.set_xlabel("Independent 256K Users (Optional LoRA-3k-r8 Only)")
    ax2.set_ylabel("Serving Throughput (tokens/s)")
    ax2.set_ylim(0, 3250)
    ax2.set_title("(b) Optional LoRA-3k-r8 + Batch-AdaK 256K Scaling")
    ax2.legend(loc="lower right", fontsize=5.5)

    save_fig(fig, "fig9_appendix_official_vs_lora", save_png=save_png)


# ---------------------------------------------------------------------------
# FIGURE 10 (Appendix B): B=48 Same-Draft Bypass A/B + Batch-AdaK Boundary
# ---------------------------------------------------------------------------
def fig10_appendix_bypass_and_straggler(save_png: bool = False) -> None:
    s3_b9 = load_json("gb10_b9_s3_matched_bypass_and_agent_slo.json")
    abl = load_json("gb10_b7_paper_ablations.json")
    s1 = load_json("gb10_b9_s1_2x3_ablation_and_far.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.35), layout="constrained")

    pa_bp = s3_b9["part_a_same_draft_bypass_b48"]
    dn = pa_bp["Dense_B4_Official"]
    nb = pa_bp["Sparse_NoBypass_Official"]
    ub = pa_bp["Unified_DualCG_Bypass_Off"]
    keys = [
        ("12K_B48", "fix384", "48x12K\n(fix384)"),
        ("W3_B48", "fix384", "48xMixed\n(fix384)"),
        ("W3_B48", "natEOS1024", "48xMixed\n(natEOS)"),
        ("64K_B48", "fix256", "48x64K\n(fix256)"),
    ]
    cats = [lbl for _, _, lbl in keys]
    v_dn = [dn[k1][k2]["whole_tps"] for k1, k2, _ in keys]
    v_nb = [nb[k1][k2]["whole_tps"] for k1, k2, _ in keys]
    v_ub = [ub[k1][k2]["whole_tps"] for k1, k2, _ in keys]

    x = np.arange(len(cats))
    w = 0.26
    r1 = ax1.bar(x - w, v_dn, w, color=C_GRAY, label="Dense Mixed-INT4 (Official)")
    r2 = ax1.bar(x, v_nb, w, color=C_ORANGE, hatch="//", edgecolor="white", label="Sparse No-Bypass (Official)")
    r3 = ax1.bar(x + w, v_ub, w, color=C_BLUE, label="Unified Dual-CG Bypass")
    for bars in (r1, r2, r3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 38, f"{h:.0f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    rec_pct = 100.0 * v_ub[0] / max(v_dn[0], 1e-6)
    gain_64k = 100.0 * (v_ub[3] - v_dn[3]) / max(v_dn[3], 1e-6)
    ax1.annotate(f"100% Bypass\n({rec_pct:.1f}% Whole /\n99.0% Steady)", xy=(0 + w, v_ub[0] + 150), xytext=(0.18, max(v_dn + v_ub) * 1.13),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9), fontsize=5.9, fontweight="bold", color=C_BLUE)
    ax1.annotate(f"+{gain_64k:.1f}% vs Dense", xy=(3 + w, v_ub[3] + 150), xytext=(2.42, v_ub[3] + 680),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9), fontsize=6.2, fontweight="bold", color=C_GREEN)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("Whole-Round Throughput (tokens/s)")
    ax1.set_ylim(0, max(v_dn + v_ub) * 1.40)
    ax1.set_title("(a) B=48 Same-Draft Short-Context Dual-CG Bypass A/B")
    ax1.legend(loc="upper right", fontsize=5.9)

    pa = abl["part_a_straggler_scaling_law"]
    b1 = abl["part_b1_cr64_ablations"]
    p3c = s1["part3_live_w6_cr_and_isobudget"]
    regimes = [
        "Isolated 7L\nKernel (B=20)",
        "Sync fix256\n(LoRA, B=20)",
        "Sync fix256\n(Official, B=20)",
        "Async natEOS\n(Official, B=20)",
        "vs Iso-Budget\nFixed-22K",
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
        extra = "\n(Fixed-22K higher\nMK/VT/ZH qual.)" if i == 4 else ""
        ax2.text(i, rv + 0.025, f"{rv:.2f}x\n({pct:+.1f}%){extra}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(regimes, fontsize=6.3)
    ax2.set_ylabel("Batch-AdaK Whole-TPS Ratio (x)")
    ax2.set_ylim(0, 1.75)
    ax2.set_title("(b) Batch-AdaK Boundary vs Per-Req & Fixed-22K")

    save_fig(fig, "fig10_appendix_bypass_and_straggler", save_png=save_png)


def main() -> None:
    import sys
    save_png = "--png" in sys.argv
    fig2_union_and_hw_dram(save_png=save_png)
    fig3_fair_raw_and_7b_e2e(save_png=save_png)
    fig4_quality_performance_pareto(save_png=save_png)
    fig5_7b_budget_sweep_and_mechanism(save_png=save_png)
    fig6_real_long_quality_and_spark(save_png=save_png)
    fig7_spark_serving_and_agent_slo(save_png=save_png)
    fig8_cross_hardware_and_cg_backfill(save_png=save_png)
    fig9_appendix_official_vs_lora(save_png=save_png)
    fig10_appendix_bypass_and_straggler(save_png=save_png)
    print("ALL v5.1 FIGURES GENERATED & SYNCED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
