# Reproduction Guide (`REPRODUCE.md`)

This guide walks through reproducing the experimental claims in *Calibrated Joint Sparse Attention for Batched Speculative Verification* from a clean clone of `EvolveEngine-Spark`.

---

## 1. Environment & Pinned Dependencies

- **Python**: `3.12+`
- **Core stack** (see [`requirements-pinned.txt`](requirements-pinned.txt)):
  - PyTorch (`2.7+` / CUDA `12.8+` on Blackwell SM120/SM121; CUDA `12.4+` on Ampere SM80)
  - Triton (`3.3+`)
  - Transformers (`4.49+`)
  - **SGLang `0.5.20`** (required *only* for Track B: full GB10 `Spark-X2.6-1.7B-FP8` serving; **not** required for Track A standalone `Qwen2.5-3B + 0.5B` benchmarks)

Install the package and verify CPU-safe packaging, preset synchronization, standalone benchmark imports, and repo hygiene:

```bash
git clone https://github.com/Nana1mi/EvolveEngine-Spark.git
cd EvolveEngine-Spark
pip install -e .
pytest -q tests/test_repo_and_presets.py
```

---

## 2. Track A — Standalone Cross-Hardware & Ablation Benchmarks (Any CUDA GPU, No SGLang Required)

All scripts in `benchmarks/` are 100% self-contained (relying only on `benchmarks/_bench_helpers.py` + PyTorch / Triton / Transformers) and automatically download public `Qwen/Qwen2.5-3B-Instruct` and `Qwen/Qwen2.5-0.5B-Instruct` weights from Hugging Face unless overridden via `--target-model` / `--draft-model` or `EE_QWEN_TARGET_MODEL` / `EE_QWEN_DRAFT_MODEL`.

### 2.1 Quick Smoke Test (~15–30 seconds on any CUDA GPU)
Verifies STREAM memory bandwidth, CUDA-Graphed 36-layer Triton attention kernels (Dense, `SSV-Merged` adaptation, `Ours`), and multi-lane CUDA-Graph capture:

```bash
python benchmarks/run_colab_h100_cross_hw_e2e.py --smoke
python benchmarks/run_b10_s6_presubmission_audit.py --smoke --stage audit12   # offline kernel/CUDA-Graph smoke
python benchmarks/run_208_b10_s7_anchor_calibration_ablation.py --help
```

### 2.2 Cross-Hardware 3-Seed Audit (Table 7 & Figure 8)
Reproduces the fine-grained $B \in \{1,2,3,4,8,16\}$ 64K crossover, FP8 vs. BF16 summary ablation (on SM $\ge 8.9$), BF16-TC `SSV-Merged` adaptation vs. Idealized $0\text{ ms}$-Selection Gather Baseline, 3-seed CUDA-Graphed online multi-step E2E (`16×64K`, `8×128K`, `12×128K`, `16×128K`), live `6.25%` Needle ($N=12$), and counterfactual slot-0 causality audit:

```bash
python benchmarks/run_b10_s6_presubmission_audit.py \
  --out results/my_gpu_b10_s6_audit.json
```

### 2.3 Controlled 4-Way `Anchor × Calibration` Ablation (Table 2)
Reproduces the controlled 4-way comparison (`Raw Anchor`, `Cosine Anchor`, `Exact Z-Score Anchor`, `Sampled Z-Score Anchor`) across both `CR64` ($\alpha=0.65$) and `Quest-64` at `12.5%` and `6.25%` budgets, L2-aware Stage-1 latency (separating Two-Pass Score-Materialization vs. Recomputation), 3-seed online acceptance, and live `6.25%` Needle:

```bash
python benchmarks/run_208_b10_s7_anchor_calibration_ablation.py \
  --target-model Qwen/Qwen2.5-3B-Instruct \
  --draft-model Qwen/Qwen2.5-0.5B-Instruct \
  --out results/my_gpu_b10_s7_ablation.json
```

*(Pass `--prompts-jsonl /path/to/prompts.jsonl.gz` to supply custom 32K–64K documents; if omitted, the script uses deterministic built-in technical prose prompts for standalone clean-clone reproduction.)*

---

## 3. Track B — Full GB10 `Spark-X2.6-1.7B-FP8` Serving Reproduction (SGLang `0.5.20`)

All primary paper tiers use **unmodified public Official Spark DSpark weights** (zero LoRA training) and frozen production sampling parameters ([`configs/sampling_prod_frozen.json`](configs/sampling_prod_frozen.json): `temperature=0.7, top_p=0.95, top_k=-1, min_p=0.0, enable_thinking=True`).

### 3.1 Verify Environment & Dry-Run Launch Command
```bash
ee-spark doctor
ee-spark list-presets

ee-spark launch \
  --preset sparse-cr64-mean-22k \
  --model-path /path/to/Spark-X2.6-1.7B-FP8 \
  --draft-model-path /path/to/official-dspark \
  --dry-run
```

### 3.2 Launch Paper Deployment Tiers
| Paper Tier | Preset Name | Turnkey Script |
|---|---|---|
| Causality-First Fixed-22K (`0.000000` leak) | `sparse-cr64-anchor-22k` | `bash deploy/run_sparse_cr64_anchor_22k.sh` |
| Tier 2: Quality-Priority Fixed-22K | `sparse-cr64-mean-22k` | `bash deploy/run_sparse_cr64_mean_22k.sh` |
| Tier 3: Throughput-Priority Fixed-16K | `sparse-cr64-mean-16k` | `bash deploy/run_sparse_cr64_mean_16k.sh` |
| Tier 1: General-Purpose Dense Mixed-KV | `b4-mixed-int4-dynk` | `bash deploy/run_b4_mixed_int4_dynk.sh` |
| Conservative FP8-KV Baseline | `b3-fp8-lossless` | `bash deploy/run_b3_fp8_lossless.sh` |
| Optional Adaptive `Batch-AdaK` (App. B) | `b5-sparse-cr64-badak-256k` | `bash deploy/run_b5_sparse_cr64_badak_256k.sh` |

Example launch:
```bash
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 \
DRAFT_MODEL_PATH=/path/to/official-dspark \
PORT=30000 \
bash deploy/run_sparse_cr64_mean_22k.sh
```

---

## 4. Paper Figures, LaTeX Build, & Artifact-to-Result Mapping

Regenerate all paper figures directly from the sanitized JSONs in `results/` and recompile [`paper/manuscript.pdf`](paper/manuscript.pdf):

```bash
python paper/scripts/generate_figures.py
(cd paper && pdflatex manuscript.tex && bibtex manuscript && pdflatex manuscript.tex && pdflatex manuscript.tex)
```

Every raw sanitized JSON artifact backing the paper's tables and figures is archived in [`results/`](results/README.md) with full SHA-256 bank provenance and per-seed breakdowns:
- **Table 1 / Fig. 3**: `results/gb10_b7_sparse_concurrency.json`, `results/gb10_b9_s3_matched_bypass_and_agent_slo.json`, `results/gb10_b10_s3_dense_eos_and_3seed_slo.json`
- **Table 2**: `results/gb10_b10_s7_anchor_calibration_ablation.json`, `results/gb10_b10_s8_p0_correctness_audit.json`
- **Table 3 / Fig. 4**: `results/gb10_b9_s1_2x3_ablation_and_far.json`, `results/gb10_b10_s3_dense_eos_and_3seed_slo.json`
- **Table 4**: `results/gb10_b10_s1_causality_ssv_skive.json`
- **Table 5 / Fig. 2b / Fig. 5a**: `results/gb10_b10_s9_postfix_pareto_needle.json`
- **Fig. 5b**: `results/gb10_b10_s3_dense_eos_and_3seed_slo.json`
- **Table 6 / Fig. 6a**: `results/gb10_b9_s2_active_sparse_quality.json`
- **Table 7 / Fig. 6b**: `results/gb10_b10_s4_sealed_holdout_cert.json`, `results/gb10_b10_s4_zh180_fixed.json`
- **Table 8 / Fig. 7**: `results/gb10_b10_s6_*.json`, `results/gb10_b10_s8_p0_correctness_audit.json`, `results/gb10_b10_s9_postfix_pareto_needle.json`, `results/colab_rtx_pro_6000_*_postfix.json`, `results/colab_a100_*_postfix.json`
- **Appendix A / Fig. 8**: `results/gb10_b7_official_vs_lora.json`
- **Appendix B / Fig. 9**: `results/gb10_b7_paper_ablations.json`
