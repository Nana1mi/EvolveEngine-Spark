# Reproduction Guide (`REPRODUCE.md`)

This guide walks through reproducing the experimental claims in *Calibrated Joint Sparse Attention for Batched Speculative Verification* (**v5.1**, frozen final research closure) from a clean clone of `EvolveEngine-Spark`.

---

## 1. Environment & Pinned Dependencies

- **Python**: `3.11+` / `3.12+`
- **Core stack** (see [`requirements-pinned.txt`](requirements-pinned.txt)):
  - PyTorch (`2.7+` / CUDA `12.8+` on Blackwell SM120/SM121; CUDA `12.4+` on Ada SM89 & Ampere SM80)
  - Triton (`3.3+`)
  - Transformers (`4.49+`)
  - **SGLang `0.5.20`** (required *only* for Track B: full GB10 `Spark-X2.6-1.7B-FP8` serving; **not** required for Track A standalone `Qwen2.5-3B` / `Qwen2.5-7B` benchmarks)

Install the package and verify CPU-safe packaging, preset synchronization, word-bounded graders, and repository hygiene (zero hardcoded private paths or IPs):

```bash
git clone https://github.com/Nana1mi/EvolveEngine-Spark.git
cd EvolveEngine-Spark
pip install -e .
pytest -q tests
```

---

## 2. Track A — Standalone Parameterized `Qwen2.5-7B` / `Qwen2.5-3B` Benchmarks (Any CUDA GPU, No SGLang Required)

All benchmarks in `benchmarks/` are self-contained (using `benchmarks/ee_qwen_param_verifier.py` + PyTorch / Triton / Transformers) and default to public Hugging Face checkpoints (`Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-0.5B-Instruct`).

### 2.1 Stage-9 10-Item Kernel & Rejection-Sampling Correctness Audit
Verifies `G=7` non-power-of-2 dense/sparse Triton parity, cross-vocab (`152,064` vs. `151,936`) zero-probability padding & Leviathan Monte Carlo distribution parity, 5-step CG vs. Eager backfill parity, bit-exact Anchor causality, zero SSV union truncation across all logs, and deterministic raw-text re-grading:

```bash
python tests/run_v51_stage9_correctness_audit.py \
  --target-7b Qwen/Qwen2.5-7B-Instruct \
  --draft-05b Qwen/Qwen2.5-0.5B-Instruct \
  --results-dir results \
  --out results/my_gpu_stage9_audit.json
```

### 2.2 Quality–Performance Trade-Off & `SSV-RepQ` Causality (Tables 2–3, Fig. 4, Fig. 5a, §5.3)
Reproduces exact matched $k \in \{58, 122, 250\}$ (`6.25% / 12.5% / 25%`) retrieval accuracy + logical read volume (`N=60`), timed real bilingual long-context (`N=40`), matched `B=8×64K` 3-seed online serving, and all-slot (`i=0..5`) causality including `SSV-RepQ` (slot $K$):

```bash
python benchmarks/run_v51_p0_5_iso_quality_and_ssv_repq.py --part matched_pareto_ret60 --out results/my_gpu_ret60.json
python benchmarks/run_v51_p0_5_iso_quality_and_ssv_repq.py --part matched_pareto_real40 --out results/my_gpu_real40.json
python benchmarks/run_v51_p0_5_iso_quality_and_ssv_repq.py --part online_b8_64k_a --out results/my_gpu_online_b8_a.json
python benchmarks/run_v51_p0_5_iso_quality_and_ssv_repq.py --part online_b8_64k_b --out results/my_gpu_online_b8_b.json
python benchmarks/run_v51_p0_5_iso_quality_and_ssv_repq.py --part ssv_repq_causality --out results/my_gpu_ssv_repq_causality.json
```

### 2.3 Mechanism Dissection & Pre-Registered Fixed 8-Seed Paired Stats (Tables 1, 4, Figs. 3b, 5b)
Reproduces independent exact-$\sigma_g$ `MeanG` scale balance, full $G\times G$ covariance $C_{gh}$, multi-step block-set churn (`t=0..7`), and the pre-registered fixed 8-seed distinct-document paired test (`64K/128K × 6.25%/12.5%`, Holm–Bonferroni):

```bash
python benchmarks/run_v51_p1_1_meang_mechanism.py --out results/my_gpu_p11_mechanism.json
python benchmarks/run_v51_p1_2_8seed_paired.py --out results/my_gpu_p12_8seed.json
```

### 2.4 Cross-Hardware Generalization & All-Arm Paired CG Backfill (Table 7, Figs. 3a, 8)
Runs `Calibrated AggQ-Anchor`, `AggQ-Raw Anchor`, `SSV-Merged`, and `SSV-RepQ` with all-arm paired Eager vs. CG draft backfill on Ada L4 (`4×64K`), A100, or PRO 6000:

```bash
python benchmarks/run_v51_p0_2_cross_hw_cal_aggq.py \
  --target Qwen/Qwen2.5-3B-Instruct --draft Qwen/Qwen2.5-0.5B-Instruct \
  --prompts /path/to/prompts.jsonl.gz --configs B4_64K \
  --include-25pct --paired-backfill --out results/my_gpu_cross_hw.json
python benchmarks/run_b11_fair_raw_and_3b_audit.py --out results/my_gpu_b11_fair_raw_3b.json
python benchmarks/run_b11_s4c_cal_aggq_real83.py --n-en 43 --n-zh 40 --max-real-len 65536
```

---

## 3. Track B — Full GB10 `Spark-X2.6-1.7B-FP8` Serving Reproduction (SGLang `0.5.20`)

All primary serving evaluations use **unmodified public Official Spark DSpark weights** (zero LoRA training) and frozen production sampling parameters ([`configs/sampling_prod_frozen.json`](configs/sampling_prod_frozen.json): `temperature=0.7, top_p=0.95, top_k=-1, min_p=0.0, enable_thinking=True`).

```bash
ee-spark doctor
ee-spark list-presets
ee-spark launch --preset sparse-cr64-cal-aggq-anchor-22k \
  --model-path /path/to/Spark-X2.6-1.7B-FP8 \
  --draft-model-path /path/to/official-dspark \
  --dry-run

# Verify all 6 GPU invariants of the SGLang Calibrated AggQ-Anchor Triton kernel
pytest -q tests/test_v51_spark_cal_aggq.py
```
The full SGLang `0.5.20` Official-DSpark serving matrix (`20×12K` bypass, `20×64K`, `20×256K`, `40×256K`, `Ret60`) is archived verbatim in [`results/gb10_v51_p04_spark_sglang_cal_aggq.json`](results/gb10_v51_p04_spark_sglang_cal_aggq.json).

---

## 4. Paper v5.1 Figures & Dual LaTeX Builds (arXiv & Double-Blind Anonymous)

Regenerate all 9 data-driven vector PDFs from `results/*.json`, compile the TikZ architecture diagram, and build both the non-anonymous arXiv preprint (`acmart[sigconf,nonacm]`) and the double-blind conference submission (`acmart[sigplan,10pt,anonymous,review,nonacm]`):

```bash
python paper/scripts/generate_figures.py
(cd paper/figures && pdflatex -interaction=nonstopmode fig0_system_overview.tex)
(cd paper/arxiv && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex)
(cd paper/anonymous && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex)
```

See [`results/README.md`](results/README.md) and [`results/paper_claims_provenance.json`](results/paper_claims_provenance.json) for the complete machine-verifiable claim-to-JSON mapping across all 47 sanitized JSON artifacts.
