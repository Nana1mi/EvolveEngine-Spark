# EvolveEngine-Spark

> **Calibrated Joint Block-Sparse Speculative Verification & Hardware-Aware SGLang `0.5.20` Serving Overlay for Long-Context LLMs.**

`EvolveEngine-Spark` packages the full **Calibrated Joint Sparse Verification** engine (single-pass sampled-moment Z-score calibration, causality–coverage pooling dial `Anchor` / `Anchor75` / `MeanPool`, FP8 `CR-Bound` summaries, per-block boundary page-verified summary caching, mixed-precision `Sink-128 + Recent-256` BF16 + `INT4-G64+FWHT` body KV, and zero-overhead short-context dense CUDA-Graph bypass) as a lightweight `PYTHONPATH` overlay on stock **SGLang 0.5.20** for **NVIDIA GB10 (DGX Spark, SM121)**, plus **100% standalone PyTorch/Triton cross-hardware & ablation benchmarks** (`Qwen2.5-3B + 0.5B`) verified across **GB10 (LPDDR5X)**, **RTX PRO 6000 Blackwell (GDDR7)**, and **A100-SXM4-80GB (HBM2e)**.

> **Paper**: [*Calibrated Joint Sparse Attention for Batched Speculative Verification*](paper/manuscript.pdf) ([LaTeX source & reproducible figures](paper/README.md)).

> **Zero-Training Official DSpark Default**: All primary paper presets (`sparse-cr64-anchor-22k`, `sparse-cr64-mean-22k`, `sparse-cr64-mean-16k`, and dense `b4-mixed-int4-dynk`) run with **public, unmodified Official Spark DSpark weights** (zero LoRA training required). Every benchmark table below explicitly separates **Official Zero-Training DSpark** from optional **`LoRA-3k-r8`** runs, and explicitly separates fixed-output (`fix256` / `fix384`) from natural-EOS (`natEOS`) workloads.

---

## Key Capabilities

1. **Calibrated Joint Block-Sparse Speculative Verification (Paper v4 Core)**
   - **Single-Pass Sampled-Moment Z-Score Calibration**: Computes exact FP32 summary means $\bar{u}$ and estimates query-dependent variance $\hat{\sigma}^2(q)$ from $S=128$ uniformly strided centered summaries $U_{\text{sub}}$ ($8.00\times$ smaller than full covariance), executing calibrated scoring in **one DRAM pass** via FP32-centered BF16 Tensor Cores (`0.908–0.938` top-$k$ Jaccard to exact two-pass Z-score; `1.52×–7.03×` faster than two-pass baselines on L2-overflowing layers).
   - **Causality–Coverage Pooling Dial (`EE_SPARSE_POOL`)**:
     - `anchor` (`sparse-cr64-anchor-22k`): Strictly window-conditional causal (`0.000000` measured slot-0 future-draft $\Delta\mathrm{TV}$ across GB10, PRO 6000, and A100; fixed budget with `Batch-AdaK` disabled).
     - `mean` (`sparse-cr64-mean-22k` / `sparse-cr64-mean-16k`): Shared multi-query $\times$ GQA pooling (`1.0×` union factor vs. `2.4×–4.4×` naive per-query union).
     - `anchor75`: Score-weighted slot-0 emphasis ($w_0=0.75$) inside the same single-pass kernel.
   - **Tunable FP8 E4M3 `CR-Bound` Anti-Dilution Summaries** ($s = q\cdot k_{\text{mean}} + 0.65|q|\cdot k_{\text{rad}}$) + **Per-Block Boundary Page-Verified Summary Cache** (verifying per-block start/end physical page IDs; `0/1,000` observed false hits across adversarial RadixCache stress tests; `0.045 ms` at $B=48\times 64\text{K}$).
   - **Zero-Overhead Dual CUDA-Graph Short-Context Dense Bypass (`EE_SPARSE_SHORT_BYPASS=1`)**: Dispatches short batches ($\max_b L_b \le B_{\text{tok}}$) directly to the native dense CUDA Graph (`w{W}_d`) with `0.001 ms` host check, `0` summary builds, and `rel_l2 = 0.000000` dense parity (`99.0%` steady-state recovery on $48\times 12\text{K}$).
2. **Mixed-Precision 7-Layer Full KV (`OPT-011`, Phase B4)**
   - Protects exact BF16 Attention Sinks (`[0..128)`) + Recent Window (`[L-256..L)`) in a `448 MiB` CUDA-Graph-safe sidecar (`ee_gb10_mixed_full_kv.py`) while storing the 99.5% body in `FWHT_K + Split-Half INT4_asym_G64` (`-43.8%` vs. FP8) and keeping all 21 SWA-512 layers in stock FP8.
3. **SM121 Kernels, Multi-Width Dynamic Speculation, & Streaming-Safe Scheduling**
   - Multi-width CUDA-Graphed speculation ($K \in \{7,6,4,2,0\}$), `W4A8_FP8` Draft `lm_head` + fused INT4 Markov sampler, `BLOCK_M=32` Triton GQA-MQ SWA kernels, Draft SWA-512 KV pool (`25.46 → 4.94 GB`), and streaming-safe bounded hot-short admission (`W5 MaxGap ≈ 194–207 ms`).

---

## Certified Presets (`configs/presets.json`, 12 Presets)

| Preset | Purpose | Sparse Budget | Pooling | Adaptive `Batch-AdaK` | Recommended Tier |
|---|---|---:|---|---|---|
| **`sparse-cr64-anchor-22k`** | **v4 Causality-First Fixed-Budget** | `22,528` (22K) | `anchor` (strictly causal) | **Off** (`0.0`) | Strict window-conditional causality |
| **`sparse-cr64-mean-22k`** | **v4 Long-Context Quality-Priority** | `22,528` (22K) | `mean` | **Off** (`0.0`) | Long-context quality (`Fixed-22K`) |
| **`sparse-cr64-mean-16k`** | **v4 Long-Context Throughput-Priority** | `16,384` (16K) | `mean` | **Off** (`0.0`) | Long-context throughput (`Fixed-16K`) |
| **`b4-mixed-int4-dynk`** | **General-Purpose Dense Default** | Dense | — | — | Default serving (`204/480`, passes `-1.5 pp` NI vs. BF16) |
| **`b3-fp8-lossless`** | **Conservative FP8-KV Baseline** | Dense (28L FP8) | — | — | Target KV untouched |
| `b5-sparse-cr64-badak-256k` | Optional Adaptive 256K Tier (App. B) | `16K ↔ 32K` | `mean` | On (`0.33`) | Synchronized high-concurrency dynamic expansion |
| `b5-sparse-cr64-badak-office` | Optional Adaptive 48-User Office Tier | `16K ↔ 32K` | `mean` | On (`0.33`) | Mixed office with short-context dense bypass |
| `b4-mixed-int4-k6-256k` | Dense 20×256K Reference | Dense | — | — | Dense 256K reference |
| `b3-int4-{k6,dynk,k6-256k}`, `b2-k4-baseline` | Preserved Legacy Baselines | Dense | — | — | Historical ablation reproducibility |

---

## Audited Paper Results (Draft Model & Output Spec Explicitly Separated)

All raw sanitized JSON artifacts backing these tables are archived under [`results/`](results/README.md).

### 1. Zero-Training Official DSpark — `Spark-X2.6-1.7B-FP8` on Single GB10 (`W6 20×256K` & Sealed Holdout)

Platform: Single NVIDIA GB10 (48 SMs, 128 GiB LPDDR5X, 241 GB/s STREAM), **unmodified Official Spark DSpark**, $K=6$, $T=0.7$, $\text{top\_p}=0.95$, Thinking ON, `0%` cross-user prefix sharing, `0` retractions.

| Preset / Arm (**Official Zero-Train DSpark**) | `W6` Dev `fix256` Whole / Steady TPS | Sealed `W6` `fix256` Whole / Steady TPS | Sealed `W6` `natEOS512` Whole / Steady TPS | Sealed `W6` `Gap95` (`fix` / `natEOS`) | Sealed `W6` Needle (`fix` / `natEOS`) | Sealed `Q480` Overall | Sealed `ZH-180` All / `≥64K` (R / F1) |
|---|---:|---:|---:|---:|---:|---:|---|
| Dense `b4-mixed-int4-k6-256k` (Ref) | — | `569` / `653` | `561` / `638` | `130.7` / `122.5 ms` | `19/20` / `20/20` | `40.42%` | `54.2 / 72.3` · `55.5 / 74.5` |
| **`sparse-cr64-anchor-22k`** (`0%` leak) | `1,436.0` / `1,931.7` | — | — | `47.9 ms` (dev `fix`) | `19/20` (dev `fix`) | — | — |
| **`sparse-cr64-mean-22k`** (`Fixed-22K`) | `1,406.9` / `2,018.7` | **`1,432`** / `1,988` | `1,177` / `1,863` | `51.5` / `50.0 ms` | **`20/20`** / **`20/20`** | `40.21%` | `57.1 / 74.3` · **`59.3 / 76.7`** |
| **`sparse-cr64-mean-16k`** (`Fixed-16K`) | **`1,596.4`** / **`2,148.3`** | `1,413` / **`2,101`** | **`1,317`** / **`2,020`** | **`49.2`** / **`47.8 ms`** | **`20/20`** / **`20/20`** | **`42.08%`**$^\star$ | **`58.8 / 75.4`**$^\star$ · `55.3 / 71.4` |

> $^\star$ Clears the pre-specified `-1.5 pp` paired non-inferiority margin vs. Dense (`Q480` `LCB95 = -1.12 pp`, `~26%` active sparse steps; `ZH-180` Recall `LCB95 ≥ -1.5 pp`). `Fixed-22K` does not clear `-1.5 pp` NI on `Q480` (`LCB95 = -2.97 pp`) and shows non-significant dips on small `Q480 ≥16K/≥64K` slices while leading `ZH ≥64K`. See [`results/gb10_b10_s4_sealed_holdout_cert.json`](results/gb10_b10_s4_sealed_holdout_cert.json) (including the disclosed single re-generation of `ZH-180` after fixing a grader key bug).

### 2. Zero-Training Official DSpark — High-Concurrency `48`-User Office & Short-Context Bypass (Single GB10)

| Workload (`48` Independent Users, **Official Zero-Train DSpark**, `b5-sparse-cr64-badak-office`) | Output Spec | Whole TPS | Steady TPS | P20 TPS/User | `Gap95` | Bypass / Sparse Steps |
|---|---|---:|---:|---:|---:|---:|
| **`48 × 12K`** (100% Short Bypass) | `fix384` | **`2,775.0`** | **`3,640.6`** | `66.6` | **`44.8 ms`** | `195 / 0` (`rel_l2 = 0.000000`) |
| **`48 × W3`** (`12K–64K` Office Mix) | `fix384` | **`2,292.2`** | **`2,883.3`** | `55.9` | `62.3 ms` | `0 / 187` |
| **`48 × W3`** (`12K–64K` Office Mix) | `natEOS` (cap 1024) | **`2,310.2`** | **`2,691.2`** | `57.7` | `57.7 ms` | `0 / 464` |
| **`48 × 64K`** | `fix256` | **`1,767.7`** | **`2,546.7`** | `41.2` | `112.1 ms` | `0 / 120` |

### 3. Cross-Hardware 3-Seed Validation — `Qwen2.5-3B-Instruct + Qwen2.5-0.5B-Instruct` (`benchmarks/`)

CUDA-Graphed continuous rejection sampling ($K=6, T=0.7, \text{top\_p}=0.95$, seeds `{2026, 2027, 2028}`, mean ± std TPS) across three GPUs spanning two microarchitectures and three memory subsystems, compared against Dense BF16 and our BF16-TC **`SSV-Merged` adaptation**:

| GPU (Bandwidth, Summary Dtype) | Workload | Dense BF16 | `SSV-Merged` 12.5% (BF16-TC, `tr=0`) | Ours `Anchor 12.5%` (Causal) | Ours `Mean 12.5%` | Ours `Mean 6.25%` | Best vs. Dense / SSV |
|---|---|---:|---:|---:|---:|---:|---:|
| **NVIDIA GB10** (241 GB/s LPDDR5X, FP8) | `16 × 128K` | `138.2 ± 5.1` | `207.0 ± 2.1` | `332.3 ± 8.2` | `324.9 ± 10.1` | **`373.4 ± 19.7`** | **`2.70×` / `1.80×`** |
| **RTX PRO 6000** (1,461 GB/s GDDR7, FP8) | `16 × 128K` | `566.7 ± 11.0` | `777.1 ± 8.8` | `991.1 ± 48.5` | `1,000.8 ± 31.9` | **`1,063.4 ± 41.8`** | **`1.88×` / `1.37×`** |
| **A100-SXM4-80GB** (1,766 GB/s HBM2e, BF16) | `12 × 128K` | `334.7 ± 3.9` | `377.8 ± 23.0` | `430.9 ± 24.3` | `441.9 ± 24.1` | **`458.4 ± 20.2`** | **`1.37×` / `1.21×`** |
| **A100-SXM4-80GB** (1,766 GB/s HBM2e, BF16) | `8 × 128K` | `263.8 ± 5.7` | `306.1 ± 18.7` | `343.0 ± 17.4` | `340.7 ± 11.4` | **`350.8 ± 2.0`** | **`1.33×` / `1.15×`** |

- **Crossover**: Both server GPUs cross over at exact **$B=2$** at 64K (`1.37×/1.53×` PRO 6000, `1.21×/1.38×` A100; `4.0×–9.9×` 36L attention speedups at `128K`).
- **Unified Post-Fix 3-GPU Counterfactual Causality & `6.25%` Needle ($N=12$)**: After adding exact `n_acc == K` Draft KV backfill and inter-arm KV resets to `greedy_spec_needle()`, `CR64+Z+Anchor` hits **`12/12`** Needle and **`0.000000`** Real/Adversarial $\Delta\mathrm{TV}$ on **all three GPUs** (GB10, PRO 6000, A100; `Mean` `11/12` on all three; `Quest-Anchor` `10/12` GB10/A100, `11/12` PRO 6000).
- **Unified Post-Fix Correctness Audit (B10-S8 / B10-S9, All 3 GPUs)**: Exact `n_acc == K` Draft KV backfill yields a substantial numerical consistency improvement on the 3-step forced all-accept unit test (Draft KV `RelL2 0.0401 → 0.0015`, next-step TV `0.388 → 0.027`, Top-1 `50% → 100%`; not bit-exact due to BF16 reduction order), post-FP8 $\bar{u}$ centering cuts worst-case residual bias `3.32σ → 3.2×10⁻⁵σ`, and `SSV-Merged` `U_cap = min(M, max(9k, k+64))` equals `M` at `12.5%` (exact) and observes `0` truncations across `>350,000` union instances at `6.25%` across all 3 GPUs (guarded by a runtime overflow assertion; iso-budget `6.25%` E2E wins vs. zero-truncation `SSV-6.25%`: `1.50×` GB10, `1.26×` PRO 6000, `1.17×` A100 `12×128K`).
- **Controlled 4-Way `Anchor × Calibration` Ablation (B10-S7/S8, GB10 post-fix)**: `Sampled-Z` achieves `0.908–0.938` Jaccard to `Exact-Z`; under tight `CR64 6.25%`, it beats `Cosine` by `+3.38 pp` acceptance / `+3.9%` TPS (`53.30 ± 0.76%`, `393.3 ± 5.2` vs. `49.92%`, `378.6`) while beating `Raw` (`391.5 ± 8.4`) by `+0.45%` TPS, cuts `Quest 6.25%` `cFR` `9.27% → 6.78%`, and runs `1.52×–7.03×` faster than two-pass implementations on L2-overflowing layers (`32×256K` 7L).

### 4. Optional `LoRA-3k-r8` Draft Scaling (`40 × 256K`, `10.45M` Hot Tokens, Separate from Official DSpark)

> The rows below explicitly use the optional domain-adapted **`LoRA-3k-r8`** draft (`+2.6%–+7.0%` steady gain over Official DSpark; same-engine attribution in [`results/gb10_b7_official_vs_lora.json`](results/gb10_b7_official_vs_lora.json)), with **`fix256`** and **`natEOS`** reported in separate rows.

| Concurrency × Context (`LoRA-3k-r8`, `b5-sparse-cr64-badak-256k`) | Output Spec | Sparse Whole / Steady TPS | Matched Dense `B4` Whole / Steady TPS | Speedup (Whole / Steady) | P20 TPS/User | `Gap95` |
|---|---|---:|---:|---:|---:|---:|
| **`20 × 256K`** | `fix256` | `1,504.1` / `2,076.5` | `417.7` / `556.0` | `3.60×` / `3.73×` | `96.9` | `44.2 ms` |
| **`40 × 256K`** (`10.45M` hot tok) | `fix256` | `1,720.7` / **`2,568.7`** | `508.7` / `613.4` | `3.38×` / **`4.19×`** | `57.7` | `82.6 ms` |
| **`40 × 256K`** (`10.45M` hot tok) | `natEOS` | **`1,783.2`** / `2,377.1` | `555.0` / `574.0` | `3.21×` / `4.14×` | `64.8` | `70.9 ms` |

See [docs/benchmarks_b3.md](docs/benchmarks_b3.md) for the historical B3 + B4 dense optimization breakdown (`W1`–`W6`, McNemar tests, and CUDA-event profiling).

---

## Quick Start & Reproduction

See **[REPRODUCE.md](REPRODUCE.md)** for the full step-by-step paper reproduction guide (hardware/software pins, standalone `Qwen2.5-3B` cross-hardware & ablation commands, GB10 SGLang serving presets, and result-to-table mapping).

```bash
# 1. Install editable package and run CPU-safe integrity + standalone benchmark audit
pip install -e .
pytest -q tests/test_repo_and_presets.py

# 2. Inspect all 12 certified presets & environment
ee-spark list-presets
ee-spark doctor

# 3. Launch v4 Fixed-Budget Presets on GB10 (Official unmodified Spark DSpark)
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 DRAFT_MODEL_PATH=/path/to/official-dspark \
  bash deploy/run_sparse_cr64_anchor_22k.sh   # Causality-first (0.000000 future-draft leak)

MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 DRAFT_MODEL_PATH=/path/to/official-dspark \
  bash deploy/run_sparse_cr64_mean_22k.sh     # Long-context quality priority (Fixed-22K)

MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 DRAFT_MODEL_PATH=/path/to/official-dspark \
  bash deploy/run_sparse_cr64_mean_16k.sh     # Long-context throughput priority (Fixed-16K)

# 4. Run standalone Qwen2.5-3B + 0.5B benchmarks on ANY SM80/SM90/SM120/SM121 GPU (no SGLang needed)
python benchmarks/run_colab_h100_cross_hw_e2e.py --smoke
python benchmarks/run_b10_s6_presubmission_audit.py --smoke --stage audit12
python benchmarks/run_208_b10_s7_anchor_calibration_ablation.py --help
```

---

## Repository Layout

```text
EvolveEngine-Spark/
├── benchmarks/
│   ├── _bench_helpers.py                               # Self-contained Triton prefill, summaries, SKIVE-inspired allocator & coupled metrics
│   ├── run_colab_h100_cross_hw_e2e.py                  # Standalone Qwen2.5-3B+0.5B CUDA-Graphed verifier & crossover suite
│   ├── run_b10_s6_presubmission_audit.py               # 3-GPU 3-seed crossover, SSV-Merged fairness, Needle & causality audit
│   ├── run_208_b10_s7_anchor_calibration_ablation.py   # Standalone controlled 4-way Anchor x Calibration ablation
│   └── run_b10_s8_p0_correctness_audit.py              # Forced all-accept Draft KV parity, post-FP8 mean & SSV truncation audit
├── configs/
│   ├── presets.json                                    # Exported preset catalog (12 certified presets incl. v4 fixed-budget tiers)
│   ├── repro_manifest.json                             # Full 4-layer machine-readable parameter manifest
│   └── sampling_prod_frozen.json                       # Frozen T=0.7 / top_p=0.95 / Thinking ON spec
├── deploy/
│   ├── prepare_draft_width_bridge.py                   # Non-destructive draft K-width config bridge helper
│   ├── run_sparse_cr64_anchor_22k.sh                   # [v4] Causality-first Fixed-22K Anchor launcher
│   ├── run_sparse_cr64_mean_22k.sh                     # [v4] Quality-priority Fixed-22K MeanPool launcher
│   ├── run_sparse_cr64_mean_16k.sh                     # [v4] Throughput-priority Fixed-16K MeanPool launcher
│   ├── run_b5_sparse_cr64_badak_{256k,office}.sh       # Optional Appendix B Batch-AdaK launchers
│   ├── run_b4_mixed_int4_{dynk,k6_256k}.sh             # General-purpose Dense Mixed-KV launchers
│   └── run_b3_{fp8_lossless,int4_k6,int4_dynk,int4_k6_256k}.sh # Preserved B3 baselines
├── docs/
│   ├── architecture.md                                 # Engine stack, Mixed-KV & Calibrated Joint Sparse architecture map
│   ├── benchmarks_b3.md                                # Historical B3 + B4 audited tables & profiling
│   └── reproduction_config.md                          # Default vs. Modified parameter checklist
├── paper/
│   ├── manuscript.pdf                                  # Compiled 15-page paper PDF (v4.3: 13p main + 1p refs + 1p appendix)
│   ├── manuscript.tex, references.bib                  # Full LaTeX source & 23 verified BibTeX entries
│   ├── manuscript_readable.md, README.md               # Markdown mirror & PDF build instructions
│   ├── figures/                                        # 9 vector PDF figures + TikZ architecture source
│   └── scripts/generate_figures.py                     # 100% data-driven figure generator reading ../results/
├── results/
│   ├── README.md                                       # Index mapping all 25 JSON artifacts to paper tables/figures
│   └── *.json                                          # Sanitized raw experimental JSONs (GB10, RTX PRO 6000, A100)
├── src/evolveengine_spark/
│   ├── builder.py, cli.py, presets.py, probe_hooks.py  # Packaging, CLI & certified presets
│   ├── patchers/                                       # SGLang 0.5.20 patchers (Dynamic K, 7L INT4/Mixed KV, Sparse + Dual-CG Bypass)
│   └── runtime/                                        # Certified GPU kernels & runtime modules (13 modules)
├── tests/
│   ├── test_repo_and_presets.py                        # CPU-safe packaging, preset, benchmark import & hygiene tests
│   └── test_{fast_accept_unit,fused_markov_and_accept}.py # GPU kernel parity tests
├── CITATION.cff                                        # Academic citation metadata
├── REPRODUCE.md                                        # Step-by-step paper reproduction guide
└── requirements-pinned.txt                             # Pinned software stack
```

## Citation & License

See [CITATION.cff](CITATION.cff) for citation metadata. Licensed under Apache-2.0 ([LICENSE](LICENSE)).
