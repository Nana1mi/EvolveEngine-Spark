# Sanitized Experimental Result Artifacts

This directory contains the **22 raw experimental JSON logs** backing all tables, ablations, quality audits, figures, and cross-hardware curves in *Calibrated Joint Sparse Attention for Batched Speculative Verification*. Local hostnames, workspace directory prefixes, and internal node identifiers have been redacted; all numerical measurements, seeds, and statistical outputs are preserved verbatim.

| File | Paper Tables / Figures | Experiment Summary |
|---|---|---|
| `gb10_b10_s8_p0_correctness_audit.json` | **Table 2**, **Table 8**, **Fig. 7b**, §3.2, §5.6 | P0 correctness audit: forced all-accept Draft KV backfill unit test, post-FP8 vs. pre-FP8 $\bar{u}$ residual-bias audit, paired before/after GB10 3-seed online E2E (`16×64K`/`16×128K`), B10-S7 post-fix 3-seed re-audit, and zero-truncation `SSV-BF16TC` (`U_cap=9k`, `0/55,296` & `0/41,472`) |
| `gb10_b10_s7_anchor_calibration_ablation.json` | **Table 2**, §3.2, §5.2 | Controlled 4-way `Anchor × Calibration` (`Raw`, `Cosine`, `Exact-Z`, `Sampled-Z`) on `Qwen2.5-3B+0.5B` (white-box TV/Jaccard/Cos, L2-aware Stage-1 latency, 3-seed online acceptance, `6.25%` Needle) |
| `gb10_b10_s1_causality_ssv_skive.json` | **Table 3**, §4, §5.2 | White-box mechanism comparison (`SSV-Merged` adapt., `SSV-Shared`, `SKIVE-inspired`, `Quest`-based Anchor, `Ours` + `AP75`), counterfactual slot-0 causality, and 1,000-trial boundary page-ID cache stress test |
| `gb10_b10_s2_qwen_real_multistep_e2e.json` | **Table 4**, **Fig. 6a** | GB10 eager online multi-step `Qwen2.5-3B+0.5B` `16×128K` throughput–fidelity Pareto (incl. `SKIVE-inspired` & `SSV-Merged` adapt.) + live `6.25%` Needle (`N=12`) |
| `gb10_b10_s3_dense_eos_and_3seed_slo.json` | **Fig. 6b**, **Table 1 (P1–P3)** | 3-seed TraceLab dynamic multi-turn agent strict-SLO goodput (`B=16..40`), matched `40×256K` Dense `fix256`/`natEOS`, and live `Anchor`/`Anchor75` `W6` control |
| `gb10_b10_s4_sealed_holdout_cert.json` & `gb10_b10_s4_zh180_fixed.json` | **Table 6**, **Fig. 7b** | Strictly one-shot sealed holdout audit (`Q480`, `ZH-180`, `W6 20×256K`) across frozen tiers (`Official DSpark`); includes `zh180_grader_fix_audit` disclosure |
| `gb10_b10_s6_presubmission_audit.json` & `gb10_b10_s6_128k.json` | **Table 7**, **Fig. 8** | GB10 (LPDDR5X, 241 GB/s) CUDA-Graphed `B=1..16` crossover, FP8 vs. BF16 ablation, BF16-TC `SSV-Merged` adapt., Idealized Gather Baseline, and 3-seed online E2E |
| `colab_rtx_pro_6000_blackwell_server_edition_b10_s6_presubmission_audit.json` & `..._p2.json` | **Table 7**, **Fig. 8** | RTX PRO 6000 Blackwell (GDDR7, 1,461 GB/s) `B=2` crossover, FP8 vs. BF16 ablation, 3-seed online E2E (`16×64K`, `16×128K`), live `6.25%` Needle, and counterfactual causality |
| `colab_a100_sxm4_80gb_b10_s6_presubmission_audit.json` | **Table 7**, **Fig. 8** | A100-SXM4-80GB (HBM2e, 1,760 GB/s) `B=2` crossover, 3-seed online E2E (`16×64K`, `8×128K`, `12×128K`), live `6.25%` Needle, and counterfactual causality |
| `gb10_b9_s1_2x3_ablation_and_far.json` | **Table 1**, **Fig. 4a**, §3.2 | Live `W6 20×256K` `2×3` Scorer × Calibration ablation (`MeanK`, `CR64`, `Quest`), $\alpha$-sweep, and $S=128$ numerical audit (`Official DSpark`) |
| `gb10_b9_s2_active_sparse_quality.json` | **Table 5**, **Fig. 7a** | Dedicated $N=365$ active-sparse long-context quality suite (`MK-NIAH`, `VT-3Hop`, `EN-LBv2`, `ZH-130`) |
| `gb10_b9_s3_matched_bypass_and_agent_slo.json` | §5.4 | Matched same-draft short-context dense CUDA-Graph bypass verification (`48×12K`) |
| `gb10_b7_official_vs_lora.json` | **App. A**, **Fig. 8 (App.)** | Same-engine A/B attribution between zero-training `Official Spark DSpark` and optional `LoRA-3k-r8` |
| `gb10_b7_sparse_concurrency.json` | **Fig. 2**, §5.1 | Independent-user `256K` concurrency scaling (`B=20..40`, up to `10.45M` hot tokens, `0` retractions) and `48×64K` |
| `gb10_sparse_kv_feasibility_a.json` & `gb10_b8_cross_model_qwen.json` | **Fig. 2a** | Empirical `(Q × G)` per-query union-blowup measurements across Spark (4:1 GQA) and Qwen2.5-3B (8:1 GQA) |
| `gb10_b6_v3_milestone.json`, `gb10_b7_paper_ablations.json`, & `gb10_b7_cert480_paired_analysis.json` | **Fig. 2b**, **Fig. 5 (App. B)**, **Fig. 7** | Stage-1/Stage-3 breakdown, isolated 7L straggler scaling (`B=1..32`), and paired `N=480` statistical analysis |
