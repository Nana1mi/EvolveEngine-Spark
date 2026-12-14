# EvolveEngine-Spark

> **Calibrated Joint Sparse Attention for Batched Speculative Verification (Paper v5.1 — Frozen Research Closure)**  
> Hardware-aware SGLang `0.5.20` serving overlay for **NVIDIA GB10 (DGX Spark, SM121)** + standalone multi-GPU PyTorch/Triton verifier across **GB10 (SM121)**, **NVIDIA L4 (Ada SM89)**, **RTX PRO 6000 Server (SM120)**, and **A100-SXM4-40GB/80GB (SM80)**.

- **Paper (v5.1)**: [arXiv Preprint PDF (16p, `sigconf`)](paper/arxiv/arxiv_preprint_v51.pdf) · [Double-Blind Companion PDF (17p, `sigplan`)](paper/anonymous/anonymous_submission.pdf) · [LaTeX Source & 10 Vector Figures](paper/README.md) · [arXiv Upload Package](paper/arxiv/arxiv_source.zip)
- **Claim Provenance & Raw Logs**: [`results/paper_claims_provenance.json`](results/paper_claims_provenance.json) · [`results/README.md`](results/README.md) (47 sanitized JSON artifacts, including full raw generation texts for audited long-context evaluations)
- **Reproduction Guide**: [`REPRODUCE.md`](REPRODUCE.md)

> **Zero-Training Official DSpark Default**: All primary SGLang serving results and presets (`sparse-cr64-cal-aggq-anchor-22k`, `sparse-cr64-cal-aggq-anchor-16k`, `sparse-cr64-anchor-22k`, `sparse-cr64-mean-{22k,16k}`, and `b4-mixed-int4-dynk`) run with **unmodified public Official Spark DSpark weights** (zero LoRA training). Historical optional `LoRA-3k-r8` scaling runs are strictly separated into Appendix A.

---

## Key Contributions & Honest Attribution (v5.1)

1. **Shared-Budget Sparse Verification (`1.0×` Union Factor)**
   - Eliminates multi-query × GQA block union blowup (`2.44×–3.43×` on Spark 4:1, `2.58×–3.74×` on Qwen2.5-7B 7:1, `2.96×–3.64×` on Qwen2.5-3B 8:1) inside a static CUDA-Graphed 3-stage pipeline with Split-K indirect KV gather (supporting both mixed `BF16+FWHT-INT4` and pure `BF16` KV), boundary page-verified summary caching (`0/1,000` false hits), Dual-CG short-context dense bypass, and all-arm CUDA-Graphed `n_acc == K` draft backfill (`+15%–22%` across all arms on L4; `+49.6%` on A100-40GB).
2. **Window-Conditional Causality (Proposition 3.2, L2 ≠ L3)**
   - Fixed-budget `Anchor` (slot-0) routing achieves strict **`0.000000` $\Delta$TV and `0/48` Top-1 flips** across all verification slots $i \in \{0..K-1\}$ under both realistic alternative $T=0.7$ drafts and adversarial random suffixes, whereas longest-prefix **`SSV-RepQ` (slot $K$)** suffers `8.3%–10.4%` causality flips and collapses 64K retrieval accuracy to `41.7% / 68.3% / 83.3%` across `6.25% / 12.5% / 25%` budgets.
3. **Calibrated Query Pre-Aggregation (`Calibrated AggQ-Anchor`, Proposition 3.1)**
   - Scales each GQA head query by an $S=128$ sampled-moment standard deviation $\hat{\sigma}_g$ before consensus `MeanG` pre-aggregation ($\hat{v} = \frac{1}{G}\sum_g v_g/\hat{\sigma}_g$), proving exact-arithmetic centering invariance ($\operatorname{TopK}_m[\hat{v}^\top(u_m-\bar{u})] = \operatorname{TopK}_m[\hat{v}^\top u_m]$) for single-dot Stage-1 execution (`+0.45 ms` on GB10 7B; `+0.57 ms` on L4 3B; `2.47×–3.04×` faster than calibrated multi-slot `MaxG`).
   - **Honest Null Attribution vs. Fair `AggQ-Raw`**: Our pre-registered fixed 8-seed distinct-document paired test (`Qwen2.5-7B`, 40 shuffled real docs, Holm–Bonferroni) confirms statistical throughput parity between `Calibrated AggQ-Anchor` and fair same-kernel `AggQ-Raw` (**`-0.06 tok/s`, 95% CI `[-4.54, +4.43]`, $p_t = 0.977$**), explained mechanistically by mild `MeanG` scale variance (`CV 22.1% → 2.7%`, $\bar\rho_{gh}=+0.78$, Raw–Cal top-$k$ Jaccard `0.916`) versus severe `MaxG` head monopoly (`86.1% → 28.6%`) and `+9.5–16.6 pp` higher multi-step block-set churn under `MaxG`.

---

## Certified Presets (`configs/presets.json`, 14 Presets)

| Preset | Purpose | Sparse Budget | Aggregation / Pooling | Adaptive `Batch-AdaK` |
|---|---|---:|---|---|
| **`sparse-cr64-cal-aggq-anchor-22k`** | **v5.1 Default Causality + Quality-Priority** | `22,528` (22K) | `aggq` + `zscore` + `anchor` | **Off** (`0.0`) |
| **`sparse-cr64-cal-aggq-anchor-16k`** | **v5.1 Causality + Throughput-Priority** | `16,384` (16K) | `aggq` + `zscore` + `anchor` | **Off** (`0.0`) |
| `sparse-cr64-anchor-22k` | Legacy `SampledZ-MaxG` Fixed-22K Anchor | `22,528` (22K) | `maxg` + `zscore` + `anchor` | Off (`0.0`) |
| `sparse-cr64-mean-22k` / `mean-16k` | Fixed-Budget Multi-Slot `Mean` | `22K` / `16K` | `maxg` + `zscore` + `mean` | Off (`0.0`) |
| **`b4-mixed-int4-dynk`** | **General-Purpose Dense Mixed-KV Default** | Dense | — | — |
| `b3-fp8-lossless`, `b4-mixed-int4-k6-256k`, `b5-sparse-cr64-badak-{256k,office}`, `b3-int4-*`, `b2-k4-baseline` | Preserved Baselines & Optional Appendix B Adaptive Tiers | Dense / `16K↔32K` | — | Off / `0.33` |

---

## Audited v5.1 Summary Results

### 1. Quality–Performance Trade-Off on `Qwen2.5-7B` (`64K`, Exact $k \in \{58, 122, 250\}$, Zero Truncation)

| Arm (`Qwen2.5-7B + 0.5B`, GB10, $K=6$) | 64K Ret60 Acc (`MK/VT`) | $p$ vs. Dense | B1 Read / Step | B8 Read / Step | B8 Online E2E (3-sd) |
|---|---:|---:|---:|---:|---:|
| `Dense BF16` (`100%` KV) | **`56/60` (`93.3%`, 30/26)** | — | `3.50 GiB` | `28.00 GiB` | `97.0 ± 3.9` (`1.00×`) |
| `SSV-Merged` adapt. `25.0%` ($U=2.33\times$) | `56/60` (`93.3%`, 30/26) | `1.000` | `2.25 GiB` | `16.31 GiB` | `111.5 ± 2.5` (`1.15×`) |
| `SSV-Merged` Read-Match ($k=79, U=3.41\times$) | `48/60` (`80.0%`, 26/22) | `0.022` | `1.15 GiB` | `8.11 GiB` | `135.1 ± 6.7` (`1.39×`) |
| `SSV-RepQ` adapt. (slot $K$) `6.25% / 12.5% / 25%` | `41.7% / 68.3% / 83.3%` | `<1e-6 / .0003 / .07` | `0.25–0.90 GiB` | `1.97–7.22 GiB` | `163.5 / 163.1 / 146.7` |
| `AggQ-Raw Anchor` `6.25% / 12.5% / 25%` | `73.3% / 85.0% / 91.7%` | `.002 / .125 / 1.00` | `0.25–0.90 GiB` | `1.97–7.22 GiB` | `155.4 / 156.5 / 148.8` |
| **`Calibrated AggQ-Anchor 25%` (Quality-First)** | **`55/60` (`91.7%`, 30/25)** | **`1.000`** | **`0.91 GiB`** | **`7.28 GiB`** | **`147.1 ± 5.9` (`1.52×`)** |
| **`Calibrated AggQ-Anchor 6.25%` (Aggressive)** | `46/60` (`76.7%`, 24/22) | `0.006` | `0.25 GiB` | `2.02 GiB` | **`166.9 ± 8.6` (`1.72×`)** |

At `25%`, `Calibrated AggQ-Anchor` outperforms read-matched `SSV-Merged` by **`+11.7 pp` (`7:0`, exact McNemar $p=0.0156$)** while reading `21%` less KV and sustaining `1.09×` higher online throughput (`1.32×` over nominal `SSV-Merged 25%`).

### 2. Full Single-GB10 SGLang `0.5.20` Serving (`Spark-X2.6-1.7B`, Strictly Zero-Training Official DSpark)

| Workload & Mode (`0%` Cross-User Sharing, `0` Retractions) | Whole TPS | Steady TPS | `Gap95` | Needle / `Ret60` | vs. Dense |
|---|---:|---:|---:|---:|---:|
| `20 × 12K` Dense / `Cal. AggQ` Dual-CG Bypass | `1,886.7` / **`1,981.2`** | `2,464.2` / **`2,672.6`** | `26.1` / **`25.8 ms`** | `100%` bypass | `1.05×` W / `1.08×` S |
| `20 × 64K` Dense / `Cal. AggQ-Anchor 16K` | `1,159.8` / **`1,352.6`** | `1,459.0` / **`2,105.3`** | `46.8` / **`40.0 ms`** | **`60/60`** (`100%`) | `1.17×` W / **`1.44×`** S |
| `20 × 256K` Dense (`fix256` / `natEOS512`) | `539.2` / `537.7` | `612.6` / `552.9` | `124.5` / `124.9 ms` | `19/20` / `20/20` | `1.00×` |
| `20 × 256K` **`Cal. AggQ-Anchor 16K`** | `1,324.9` / `1,192.5` | `1,971.8` / **`1,899.1`** | **`39.5` / `43.1 ms`** | `19/20` / **`20/20`** | `2.46×` / `2.22×` (W) |
| `40 × 256K` Dense Ref (`fix256` / `natEOS512`, `10.45M` hot) | `508.7` / `555.0` | `613.4` / `574.0` | `257.9` / `264.9 ms` | `0` retractions | `1.00×` |
| `40 × 256K` **`Cal. AggQ-Anchor 16K`** (`Official DSpark`) | **`1,655.5` / `1,479.7`** | **`2,434.9` / `2,394.7`** | `87.3` / **`69.2 ms`** | `0` retractions | **`3.25×` / `2.67×`** (W) |

### 3. Cross-Hardware 3-Seed E2E Validation Across 4 GPUs / 3 Microarchitectures

| GPU (Official Peak / Measured STREAM BW) | Model / Workload | Dense BF16 | `SSV-M 12.5%` | Shared `12.5%` | Shared `6.25%` | Best / SSV |
|---|---|---:|---:|---:|---:|---:|
| **NVIDIA L4** (Ada SM89, 300 / `231.4 GB/s`, FP8; `Cal. AggQ`) | 3B `4×64K` (CG-BF) | `111.2 ± 7.6` | `128.4 ± 3.6` | `146.0 ± 13.4` | **`158.3 ± 7.3`** | **`1.42×` / `1.23×`** |
| **NVIDIA GB10** (SM121, 273 / `241 GB/s`, FP8) | 3B `16×128K` / 7B `8×128K` | `138.2` / `64.5` | `207.0` / `98.5` | `332.3` / `141.9` | **`373.4` / `147.6`** | **`2.70×` / `2.29×`** |
| **RTX PRO 6000 Server** (SM120, 1,597 / `1,461 GB/s`, FP8) | 3B `16×128K` | `566.7 ± 11` | `777.1 ± 9` | `991.1 ± 48` | **`1,063 ± 42`** | **`1.88×` / `1.37×`** |
| **A100-SXM4-80GB** (HBM2e, 2,039 / `1,766 GB/s`, BF16) | 3B `12×128K` (Eager-BF) | `334.7 ± 4` | `377.8 ± 23` | `430.9 ± 24` | **`458.4 ± 20`** | `1.37×` / `1.21×` |
| **A100-SXM4-40GB** (HBM2, 1,555 peak, BF16) | 3B `8×64K` / 7B `4×64K` (CG-BF) | `463.7` / `239.7` | `493.3` / `257.0` | `568.4` / `283.8` | **`583.8` / `306.0`** | `1.26×` / `1.28×` |

---

## Quick Start & Tests

```bash
pip install -e .
pytest -q tests
ee-spark list-presets
ee-spark doctor
```

See [`REPRODUCE.md`](REPRODUCE.md) for full Track A (standalone `Qwen2.5-7B/3B`) and Track B (SGLang `Spark-X2.6-1.7B`) reproduction commands.

## Citation & License

See [`CITATION.cff`](CITATION.cff) for citation metadata. Licensed under Apache-2.0 ([`LICENSE`](LICENSE)).
