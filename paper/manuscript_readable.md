# Calibrated Joint Sparse Attention for Batched Speculative Verification

**EvolveEngine-Spark Research Team**  
`https://github.com/Nana1mi/EvolveEngine-Spark`  
*Revised Manuscript (v4.3) — December 2026*

---

## Abstract

Long-context LLM serving under high concurrency is bounded by key–value (KV) cache memory bandwidth. When speculative decoding verifies $K+1$ tokens in parallel across $G$ grouped-query attention (GQA) heads, independent per-query/per-head block sparsity inflates unique KV block fetches by $2.44\times$–$3.72\times$ (4:1 GQA) and $2.58\times$–$3.05\times$ mean at $12.5\%$ ($3.60\times$–$3.73\times$ at $6.25\%$, $4.32\times$ peak, 8:1 GQA). Enforcing a shared block budget eliminates this union blowup, but exposes cross-head scale mismatch, future-draft counterfactual routing leakage, and batched serving overhead.

We present *calibrated joint sparse verification* and an open-source serving engine (`EvolveEngine-Spark v0.5.3`). First, **single-pass sampled-moment Z-score calibration** pairs post-quantization exact summary means with $S=128$ strided centered projections ($8.00\times$ smaller than full covariance) via FP32-centered BF16 Tensor Cores. Second, we formalize **window-conditional causality** in shared selection, showing multi-slot pooling induces observed slot-0 drift under future-draft perturbations whereas `Calibrated Anchor` eliminates future-draft leakage ($0.000000$ $\Delta$TV) at comparable throughput. Third, we co-design tunable `CR-Bound` scoring, mixed-precision `BF16+FWHT-INT4` KV, boundary page-verified summary caching, and dual CUDA-Graph short-context bypassing.

On one GB10 (241 GB/s), our engine serves 40 independent 256K users at **1,720.7 whole / 2,568.7 steady tok/s** ($3.38\times$/$4.19\times$ vs. dense), lifts 3-seed TraceLab SLO goodput $1.47\times$–$1.86\times$, and passes overall sealed holdout non-inferiority under `MeanPool` (`Fixed-16K` `Q480`, `ZH-180`). Across three GPUs (GB10, RTX PRO 6000, A100-80GB), unified post-fix 3-seed CUDA-Graphed `Qwen2.5-3B+0.5B` verification pinpoints an exact $B=2$ crossover and achieves **$2.35\times$–$2.70\times$** (GB10), **$1.75\times$–$1.88\times$** (PRO 6000), and **$1.29\times$–$1.37\times$** (A100) $128\text{K}$ E2E speedups ($1.14\times$–$1.80\times$ vs. a zero-truncation BF16-TC `SSV-Merged` adaptation; $4.0\times$–$9.9\times$ 36L attention speedups).

---

## 1. Introduction

Enterprise agentic and document-analysis services run dozens of concurrent sessions with private 64K–256K contexts (0% cross-user prefix sharing). On unified-memory accelerators such as NVIDIA DGX Spark GB10 (128 GiB LPDDR5X, 241 GB/s STREAM), even compressing Full-Attention KV caches to 4-bit mixed-precision INT4 leaves dense attention pinned near memory bandwidth saturation ($210$–$238$ GB/s), capping $20\times 256\text{K}$ at $529.5$–$547.1$ tok/s and $40\times 256\text{K}$ at $508.7$–$555.0$ tok/s ($13.7$–$15.7$ tok/s/user, Gap95 $>250$ ms).

Concurrent works (`SSV`, `SKIVE`) show that composing speculative decoding with dynamic block-sparse target verification exposes three core algorithmic and systems tensions:
1. **Cross-Head Scale Mismatch & Two-Pass Calibration Cost:** Uncalibrated pooling lets high-baseline GQA heads dominate selection, while uncalibrated anchor-only selection starves later slots (raising coupled false rejection to $8.19\%$ on `Spark-X2.6` and $8.81\%$ on `Qwen2.5-3B`). Standard two-pass Z-score calibration forces either a *score-materialization* pass ($244.6$ MiB R+W on Spark 7L; $1.00$ GiB R+W on Qwen 36L) or a *recomputation* pass streaming FP8 summaries twice ($+554.9$ MiB on Spark 7L; $+574.3$ MiB on Qwen 36L).
2. **Shared Selection Causality vs. Multi-Slot Coverage:** Multi-slot pooling introduces counterfactual routing coupling where perturbing unaccepted future drafts $d_{1..K}$ shifts slot-0 probabilities even under standard causal masks (up to $0.115$–$0.153$ adversarial $\Delta$TV and $16.7\%$ Top-1 flips on server GPUs), motivating strict window-conditional `Calibrated Anchor`.
3. **Quantized Scoring & Batched Serving Overheads:** Centroid summaries (`MeanK`) dilute isolated facts ($16/20$ 256K Needle), whereas strict upper bounds over-select high-variance distractors under rotated low-bit KV; short contexts suffer a $-17.8\%$ sparse tax unless bypassed, and naive 7-offset RadixCache fingerprints fail $1,000/1,000$ adversarial stress cases.

### Contributions
1. **Single-Pass Sampled-Moment Z-Score Calibration (§3.2):** Exact per-request summary means $\bar{u}$ paired with $S=128$ strided centered projections $U_{\text{sub}}$ ($8.00\times$ smaller than exact covariance) executed in one DRAM pass via FP32-centered BF16 Tensor Cores, plus an L2-aware latency audit separating score-materialization vs. recomputation two-pass strategies.
2. **Formal Causality Analysis & Tunable Scoring (§3.3–§3.4):** Proposition 1 proving window-conditional suffix-perturbation invariance (distinguishing window-conditional causality L2 from dense autoregressive equivalence L3 and noting `Batch-AdaK` budget coupling), cross-model/cross-GPU counterfactual audits, and Proposition 2 characterizing tunable quantization-aware `CR-Bound` vs. `Quest`.
3. **Co-Designed Serving System & Cross-Hardware Validation (§4–§5):** Mixed-precision `BF16(Sink-128+Recent-256)+FWHT-INT4` KV, per-block boundary page-verified summary caching ($0/1,000$ observed adversarial false hits, $0.045$ ms, with explicit allocator invariants), dual CUDA-Graph bypassing, controlled 4-way `Anchor × Calibration` ablation, same-kernel `SSV-Merged` adaptation and `SKIVE`-inspired per-layer allocation Pareto analysis, 3-seed TraceLab SLOs, $N=365$ active-sparse quality, one-shot sealed holdout audit, and 3-seed cross-hardware validation across three GPUs spanning two microarchitectures and three memory subsystems.

---

## 2. Background and Problem Formulation

### 2.1 Metrics
We track: (1) mean committed tokens per verify step $E[C]\in[1, K+1]$; (2) true draft acceptance ratio $\text{Acc}_{\text{draft}}=(E[C]-1)/K$; and (3) coupled verification fidelity (`cFA`, `cFR`, `PM`) under shared rejection uniforms.

### 2.2 Logical Union Multiplier vs. Logical KV and Metadata Read Volume
Reported `GiB/step` figures are **analytical logical read volumes** summed from accessed KV blocks (scaled by empirical $\rho_{\text{union}}$), FP8/BF16 summaries, $U_{\text{sub}}$, and Sink/Recent sidecars (not hardware performance counters), paired with **measured GPU attention latencies**:
- **Logical Union Multiplier (Figure 2a):** On `Spark-X2.6` ($G=4, K=6$), $(Q\times G)$ union inflates unique blocks $2.92\times$–$3.43\times$ (up to $3.72\times$). On `Qwen2.5-3B` ($G=8, K=6$), static union averages $2.58\times$ ($4.32\times$ peak), and online zero-truncation `SSV-Merged` adaptation reaches **$2.94\times$–$3.05\times$** at $12.5\%$ and **$3.60\times$–$3.73\times$** at $6.25\%$.
- **Logical KV & Metadata Read Volume (Figure 2b):** On Spark $20\times 260\text{K}$ (7L mixed-INT4), dense logical reads total $19.87$ GiB/step ($94.65$ ms measured) vs. our 16K shared pipeline $1.90$ GiB/step ($13.57$ ms, **$10.48\times$ logical read cut, $6.97\times$ speedup**). On Qwen $16\times 128\text{K}$ (36L BF16, post-fix CUDA-Graphed GB10), dense logical reads total $72.00$ GiB ($332.3$ ms), zero-truncation BF16-TC `SSV-Merged` adaptation ($U=2.96\times$) reads $26.79$ GiB ($162.5$ ms), and our shared $12.5\%$ ($6.25\%$) reads $9.63$ GiB ($5.13$ GiB) — **$7.48\times$ ($14.0\times$) logical read cut** and **$6.05\times$ ($9.93\times$) attention speedup** ($2.96\times$ faster attention than `SSV-Merged`).

---

## 3. Calibrated Joint Sparse Verification Design

### 3.1 Shared Multi-Query × GQA Block Pooling
$$P_{b,h_{KV}}[m] = \sum_{q=0}^{K} w_q \max_{g\in\{1..G\}} \tilde{s}_{b,h_{KV},g,q}[m]$$
Spanning strictly anchor-driven `Anchor` ($w_0=1, w_{q>0}=0$), score-weighted `Anchor75` ($w_0=0.75, w_{q>0}=0.25/K$ inside our single-pass kernel), index-protected `AP75` (locking $75\%$ of block indices from slot $0$ and $25\%$ from calibrated `MeanPool` in white-box analysis), geometric `SurvPool` ($w_q \propto 0.72^q$), and uniform `MeanPool`.

### 3.2 Single-Pass Sampled-Moment Z-Score Calibration
Standard two-pass Z-score calibration forces either *score-materialization* ($244.6$ MiB R+W Spark 7L; $1.00$ GiB Qwen 36L $Q=7$, $143.6$ MiB $Q=1$) or *recomputation* (streaming FP8 summaries twice: $+554.9$ MiB Spark 7L; $+574.3$ MiB Qwen 36L). Exploiting summary linearity $s(q,m)=v(q)^\top u_m$, we combine exact $\mu(q)=v(q)^\top \bar{u}$ with $S=128$ strided centered summaries $U_{\text{sub}}$ in BF16:
$$\widehat{\sigma}^2(q) = \frac{1}{S}\|U_{\text{sub}} v(q)\|_2^2 + \varepsilon, \qquad \tilde{s}(q,m)=\frac{v(q)^\top (u_m - \bar{u})}{\widehat{\sigma}(q)}$$
Cutting variance state **$8.00\times$** ($280.0\to 35.0$ MiB), achieving $0.9997$ pooled-score cosine ($0.9981$–$0.9994$ on real Qwen Anchor heads, $0.908$–$0.938$ top-$k$ Jaccard), and eliminating BF16 cancellation ($\text{RelL2}=0.047 \to <10^{-6}$) via FP32 register centering.

**L2-Aware Stage-1 Latency Audit (GB10, 24 MiB L2):**
- When per-layer FP8 summaries fit inside L2 (`Qwen 16×128K`, $16.0$ MiB/layer), *score-materialization* balloons to $20.40$ ms at $Q=7$ ($3.65\times$ slower than our $5.59$ ms `Sampled-Z`), whereas *recomputation* gets intra-layer L2 hits ($3.85$ ms at $Q=1$, $6.49$ ms at $Q=7$ vs. our $4.08$/$5.59$ ms).
- Once per-layer summaries overflow L2 (`32×256K`, $63.9$ MiB/layer, 7L), *both* two-pass strategies spill to DRAM and single-pass `Sampled-Z` decisively wins against both: **$2.56$ ms** vs. $3.97$ ms score-mat ($1.55\times$) and $3.90$ ms recomputation ($1.52\times$) for `Anchor` ($Q=1$), and **$3.45$ ms** vs. $24.25$ ms ($7.03\times$) and $4.67$ ms ($1.35\times$) for multi-slot ($Q=7$).

### 3.3 Causality–Fidelity Tradeoff (Proposition 1)
We distinguish three nested correctness levels: **(L1)** slot-0 suffix-perturbation invariance for a fixed verify window; **(L2)** all-slot window-conditional suffix-perturbation invariance; and **(L3)** distributional equivalence to the original dense autoregressive model.

**Proposition 1 (Window-Conditional Suffix-Perturbation Invariance):** Fixing verified KV history $\mathcal{H}$ and verify window starting at $x_0$, if at every sparse layer (i) $\mathcal{S}^{(\ell)}$ depends solely on slot-0 query $q_0^{(\ell)}$ and history summaries (`Anchor`), (ii) block budget $k^{(\ell)}$ does not depend on future queries $q_{1..K}$, and (iii) causal attention masks restrict position $i$ to $\{0..i\}$, then for every verify position $i\in\{0..K\}$, target logits $z_i$ and $p_{\text{sp}}(\cdot \mid \mathcal{H}, x_0, d_{1..i})$ are strictly invariant to perturbations of future candidates $d_{i+1..K}$.

**Scope Boundaries:** (1) Eliminating future-draft leakage (L2) is necessary but **not sufficient** for dense equivalence (L3), since sparse pruning approximates dense attention and different commit boundaries select different anchors $x_0$; (2) enabling `Batch-AdaK` (Appendix B) violates condition (ii) because $\overline{\delta_Q}$ averages across slots $0..K$, re-introducing indirect future-draft dependence through $k^{(\ell)}$ even under `Anchor` pooling.

### 3.4 Auxiliary Quantization-Aware Scoring (`CR-Bound`, Proposition 2)
$$s_{\text{CR}}(q,m;\alpha) = q^\top k_{\text{mean},m} + \alpha |q|^\top k_{\text{rad},m}, \qquad \alpha\in[0,1]$$
**Proposition 2:** In exact real arithmetic, $\max_{t\in m} q^\top k_t \le s_{\text{Quest}}(q,m) \le s_{\text{CR}}(q,m;\alpha=1)$ ($100.00\%$ verified in FP32; FP8 storage adds $\text{RelL2}=0.0025$–$0.0029$). Thus `CR-Bound` is a tunable, quantization-aware estimator complementing `Quest`, while our Z-score calibration applies orthogonally to `Quest` as well.

---

## 4. System Implementation

- **Mixed-Precision `FWHT-INT4` & Pure BF16 Co-Design:** Spark runs 21 SWA-512 + 7 Full layers (`BF16` Sink-128+Recent-256 + `FWHT-INT4-G64`, $576$ B/tok/layer; SWA-512 Draft $4.94$ GB); Qwen runs 36 pure Full BF16 layers with identical 3-stage Triton kernels (`RelL2=0.00251`–`0.00268`).
- **Incremental Per-Block Boundary Page-Verified Summary Cache:** Old 7-offset fingerprinting failed $1,000/1,000$ adversarial stress cases. Storing start/end physical page IDs per complete 64-token block ($2$ MiB GPU buffer, $0.045$ ms at $B=48\times 64\text{K}$) + incremental tail updates yields **$0/1,000$ observed adversarial false hits** and $250/250$ hot hits. *Allocator Invariant:* Boundary checks guarantee exact block equivalence only under contiguous 64-token block allocation (or immutable block-aligned RadixTree nodes); under arbitrary token-granularity (`page_size=1`) remapping, interior offsets $1..62$ could theoretically diverge unless full-token hashing or `page_size >= 64` is enforced.
- **Dual CUDA-Graph Short-Context Bypass:** Host `seq_lens_cpu` dispatches dense (`w{W}_d`) vs. sparse (`w{W}_s`) graphs with zero GPU sync ($0.001$ ms exit, $\text{RelL2}=0.000000$).

---

## 5. Evaluation

### 5.1 Methodology
Primary Spark serving and quality run on one uncontended NVIDIA GB10 (241 GB/s LPDDR5X, SGLang `0.5.20`, zero-training `Official Spark DSpark`, $T=0.7$, `top_p=0.95`, Thinking ON, 0% cross-user sharing). Cross-hardware `Qwen2.5-3B+0.5B` runs across three GPUs spanning two microarchitectures (Blackwell SM120/SM121, Ampere SM80) and three memory subsystems (LPDDR5X 241 GB/s, GDDR7 1,461 GB/s, HBM2e 1,760 GB/s).

### 5.2 Independent-User Scaling ($20$–$40\times 256\text{K}$) & Same-Draft Bypass
- **$48\times 12\text{K}$ Bypass (Official DSpark):** Recovers **99.0% steady** ($3,651.6$ vs. $3,689.3$) and **92.9% whole** ($2,623.6$ vs. $2,824.8$), while accelerating $48\times 64\text{K}$ by **$+35.8\%$ whole / $+47.9\%$ steady** ($1,877.1 / 2,612.4$).
- **$40\times 256\text{K}$ Scaling (0% sharing, 0 retractions):** **1,720.7 whole / 2,568.7 steady tok/s** on `fix256` ($3.38\times$/$4.19\times$ vs. matched dense $508.7/613.4$, Gap95 $82.6$ ms) and **1,783.2 whole / 2,377.1 steady tok/s** on `natEOS512` ($3.21\times$/$4.14\times$ vs. matched dense $555.0/574.0$, Gap95 $70.9$ ms).

### 5.3 Controlled Ablations: `Anchor × Calibration` (Table 2), `2×3` Matrix, & `SSV`/`SKIVE`

**Table 2 — Controlled 4-Way `Anchor × Calibration` Ablation (GB10, `Qwen2.5-3B+0.5B`, fixed scorer/budget/candidates/hardware):**

| Scorer / Budget | Anchor Calib. | TV (Max) | Top-1 | cFR | Jac vs ExZ | Cos vs ExZ | Online Acc (3-sd) | Online TPS (3-sd) | S1 L2-Ovf ($Q{=}1$) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CR64` 12.5% | Raw Anchor | 0.0942 (0.257) | 87.1% | 7.52% | 0.5382 | 0.9001 | 50.96±2.91% | 362.6±15.9 | 2.12 ms |
| `CR64` 12.5% | Cosine Anchor | 0.0888 (0.229) | 87.1% | **6.65%** | 0.5528 | 0.9095 | 51.26±1.75% | 362.7±8.9 | 2.16 ms |
| `CR64` 12.5% | Exact Z Anchor | **0.0871** (0.218) | **88.6%** | 7.99% | 1.0000 | 1.0000 | **52.37±4.13%** | **365.7±22.3** | 3.97 / 3.90 ms |
| `CR64` 12.5% | **Sampled Z (Ours)** | 0.0886 (0.228) | 87.1% | 7.06% | **0.9382** | **0.9994** | 51.56±4.32% | 361.5±23.0 | **2.56 ms** |
| `CR64` 6.25% | Raw Anchor | 0.1195 (0.258) | 87.1% | **7.52%** | 0.4673 | 0.8966 | 52.26±1.48% | 391.5±8.4 | 2.12 ms |
| `CR64` 6.25% | Cosine Anchor | **0.1125** (0.277) | **88.6%** | 7.90% | 0.4804 | 0.9065 | 49.92±1.17% | 378.6±5.9 | 2.16 ms |
| `CR64` 6.25% | Exact Z Anchor | 0.1184 (0.285) | 85.7% | 8.96% | 1.0000 | 1.0000 | 52.17±2.41% | 387.3±13.0 | 3.97 / 3.90 ms |
| `CR64` 6.25% | **Sampled Z (Ours)** | 0.1143 (0.267) | 84.3% | 8.76% | **0.9083** | **0.9991** | **53.30±0.76%** | **393.3±5.2** | **2.56 ms** |
| `Quest-64` 12.5% | Raw / Cos / ExZ / **SampZ** | 0.0983 / **0.0910** / 0.1035 / 0.1045 | 90.0 / 88.6 / 87.1 / 85.7% | 6.87 / 8.81 / 9.86 / 8.40% | 0.546 / 0.560 / 1.0 / **0.922** | 0.909 / 0.919 / 1.0 / **0.998** | — | — | 2.12 / 2.16 / 3.97 / **2.56 ms** |
| `Quest-64` 6.25% | Raw / Cos / ExZ / **SampZ** | 0.1282 / 0.1346 / **0.1157** / 0.1230 | 87.1 / 82.9 / **88.6** / 87.1% | 7.49 / 9.27 / 7.27 / **6.78%** | 0.481 / 0.491 / 1.0 / **0.908** | 0.906 / 0.919 / 1.0 / **0.999** | — | — | 2.12 / 2.16 / 3.97 / **2.56 ms** |

- Post-fix (`16×64K` Dense ref $50.07\pm 0.59\%$, $201.9\pm 1.8$ tok/s): `Sampled Z` reproduces `Exact Z` with **$0.908$–$0.938$ top-$k$ Jaccard** ($0.9981$–$0.9994$ cosine). Under tight `CR64 6.25%`, `Sampled Z` beats `Cosine` by $+3.38$ pp acceptance and $+3.9\%$ TPS ($53.30\pm 0.76\%$, $393.3\pm 5.2$ tok/s vs. Cosine $49.92\%$, $378.6$), while its margin over `Raw` ($52.26\%$, $391.5\pm 8.4$) is only $+0.45\%$ TPS (within run-to-run variance); on `Quest 6.25%` it cuts `cFR` $9.27\%\to 6.78\%$, and on L2-overflowing `32×256K` 7L it runs **$1.52\times$–$7.03\times$** faster than two-pass Exact-Z (while `2P-Recomp` edges out `Sampled Z` on L2-resident `16×64K`). Thus sampled-moment calibration delivers an improved fidelity–acceptance–efficiency tradeoff under tight sparsity rather than being the primary driver of end-to-end speedup. Post-FP8 $\bar{u}$ cuts worst-case residual head bias from $1.67$–$3.32\sigma$ to $2.2$–$3.2\times 10^{-5}\sigma$.

### 5.4 `Qwen2.5-3B` Post-Fix 3-Seed Speed–Fidelity Pareto (incl. `SKIVE`-Inspired) & 3-Seed Agent SLO
- **Unified Post-Fix 3-Seed Pareto (Figure 6a, Table 4):** On GB10 $16\times 128\text{K}$ (CUDA-Graphed, exact $n_{\text{acc}}{=}K$ Draft KV backfill, zero-truncation SSV), `SKIVE`-inspired ($325.5\pm 6.2$ tok/s, $53.9$ ms attn), `Ours Mean 12.5%` ($324.9\pm 10.1$ tok/s), and strictly causal `Ours Anchor 12.5%` ($332.3\pm 8.2$ tok/s, $2.40\times$ Dense / $1.61\times$ SSV-12.5%) achieve statistically overlapping throughput while our calibrated tiers deliver lower 152K-vocab TV ($0.0846$–$0.0886$ vs. $0.0947$) and lower coupled false rejection ($5.78\%$–$7.06\%$ vs. $9.57\%$), strictly dominating zero-truncation `SSV-Merged 6.25%` ($249.2\pm 11.3$ tok/s, $0.0956$ TV) and `SSV-Shared-Raw 12.5%` ($271.4\pm 11.8$ tok/s, $0.1043$ TV) on both axes. `Ours 6.25%` extends the frontier to **$373.4\pm 19.7$ tok/s** ($2.70\times$ Dense, $1.80\times$ SSV-12.5%, $1.50\times$ iso-budget SSV-6.25%).
- **3-Seed TraceLab Dynamic Agent SLO Goodput (Figure 6b):** At the $B=32$ sweet spot, `Dense` collapses to $826.3\pm 63.0$ tok/s ($64.6\%$ SLO), while our sparse tiers sustain $1,215.0$–$1,423.8$ tok/s ($83.3\%$–$96.6\%$ SLO, $1.47\times$–$1.72\times$ dense); at $B=40$ overload, sparse tiers deliver $1.73\times$–$1.86\times$ higher goodput with larger cross-seed variance near the $120$ ms cutoff.

### 5.5 Active-Sparse Quality ($N=365$) & One-Shot Sealed Holdout
- **$N=365$ Dedicated Long-Context Suite:** `CR64 Fixed-22K` ($93.4\%$ active sparse) reaches $50.64\%$ vs. $48.51\%$ Dense combined binary ($\Delta=+2.13$ pp, $p=0.53$), tying Dense on `MK-NIAH` ($50/60$) and `VT-3Hop` ($49/60$) while trailing $-1.9$ pp on dev `ZH-130` F1 ($71.7\%$ vs. $73.6\%$).
- **One-Shot Sealed Holdout (Table 7, Figure 6b):** Overall `Q480` ($\sim 26\%$ active sparse steps) passes $-1.5$ pp NI for `Tier 3 Fixed-16K` ($42.08\%$ vs. $40.42\%$ dense, $\text{LCB}_{95}=-1.12$ pp), while `Tier 2 Fixed-22K` ($40.21\%$, $\text{LCB}_{95}=-2.97$ pp) does not clear $-1.5$ pp NI and shows non-significant dips on small `Q480` $\ge 16\text{K}$/$64\text{K}$ slices ($14.7\%$ vs. $20.0\%$; $10.4\%$ vs. $14.6\%$). On sealed `ZH-180` (re-generated and scored once under identical frozen tiers after fixing an initial grader key bug; `Q480` and `W6` were never re-run), `Tier 2 Fixed-22K` exceeds dense on every slice (`All` $57.1\%/74.3\%$ vs. $54.2\%/72.3\%$; $\ge 64\text{K}$ $59.3\%/76.7\%$ vs. $55.5\%/74.5\%$), consistent with split-to-split sampling variance, while `Tier 3 Fixed-16K` passes $-1.5$ pp NI overall ($58.8\%/75.4\%$) with a $-3.0$ pp F1 dip on $\ge 64\text{K}$. Both sparse tiers hit $20/20$ unseen 256K Needle on `fix256` and `natEOS` at $2.48\times$–$3.22\times$ speedup.

### 5.6 Cross-Hardware Validation Across Three GPUs (Table 8, Figure 7)
Across **GB10** (Blackwell SM121, 241 GB/s LPDDR5X, FP8), **RTX PRO 6000 Blackwell** (Blackwell SM120, 1,461 GB/s GDDR7, FP8), and **A100-SXM4-80GB** (Ampere SM80, 1,760 GB/s HBM2e, BF16):
- **Exact $B=2$ Crossover & Same-GPU FP8 Ablation:** Both server GPUs are overhead-bound at $B=1\times 64\text{K}$ ($0.85\times$–$0.94\times$) and cross over at **$B=2\times 64\text{K}$** ($1.37\times$/$1.53\times$ PRO 6000; $1.21\times$/$1.38\times$ A100), scaling to $4.14\times$–$7.11\times$ at $16\times 128\text{K}$. Same-GPU FP8 vs. BF16 ablation on PRO 6000 measures **$1.58\times$ from native FP8 E4M3** ($3.04\to 1.92$ ms), while the remaining $1.68\times$ gap to A100 BF16 ($5.11$ ms) reflects combined cross-GPU hardware/microarchitectural differences.
- **Fairness vs. Idealized Gather-Only Baseline:** Upgrading our `SSV-Merged` adaptation to BF16-TC cuts its latency $7\%$–$16\%$, yet our complete three-stage pipeline still beats an **Idealized $0.00$ ms-Selection Gather-Only Baseline** by **$1.61\times$–$2.43\times$** (A100), **$1.77\times$–$2.79\times$** (PRO 6000), and **$2.38\times$–$4.04\times$** (GB10) at $16\times 128\text{K}$.
- **Unified Post-Fix 3-GPU Online E2E, Zero-Truncation `SSV-Merged`, & Fixed Needle ($128\text{K}$):** Exact $n_{\text{acc}}{=}K$ Draft KV backfill (in both the online loop and `greedy_spec_needle()`) delivers a *substantial numerical consistency improvement* on the 3-step forced all-accept test (Draft KV `RelL2` $0.0401\to 0.0015$, next-step TV $0.388\to 0.027$, Top-1 $50\%\to 100\%$; not bit-exact due to BF16 reduction order). Raised `SSV-Merged` $U_{\text{cap}}=\min(M,\max(9k,k+64))$ equals $M$ at $12.5\%$ (exact) and achieves empirically observed **$0$ truncations across $>350{,}000$ union instances** at $6.25\%$ across all three GPUs, guarded by a runtime overflow assertion. Unified post-fix 3-seed $128\text{K}$ E2E speedups: **GB10** **$2.35\times$–$2.70\times$** vs. dense and **$1.57\times$–$1.80\times$** vs. SSV-12.5% ($324.9$–$373.4$ vs. $138.2$/$207.0$; $1.50\times$ vs. SSV-6.25% $249.2$); **PRO 6000** **$1.75\times$–$1.88\times$** vs. dense and **$1.28\times$–$1.37\times$** vs. SSV-12.5% ($991.1$–$1{,}063.4$ vs. $566.7$/$777.1$; $1.26\times$ vs. SSV-6.25% $841.8$; $6.98\times$ 36L attn); **A100** **$1.29\times$–$1.37\times$** vs. dense and **$1.14\times$–$1.21\times$** vs. SSV-12.5% at $12\times 128\text{K}$ ($430.9$–$458.4$ vs. $334.7$/$377.8$; $1.17\times$ vs. SSV-6.25% $392.9$; $3.99\times$ 36L attn; $1.29\times$–$1.33\times$ at $8\times 128\text{K}$), where un-graphed eager 24-layer Draft KV backfill adds a constant host-launch floor across all arms ($\sim 8.4$ ms PRO 6000, $\sim 34$ ms A100 virtualized host CPU). Strictly causal `Anchor 12.5%` achieves comparable mean throughput to `Mean 12.5%`, hits **$12/12$ fixed live $6.25\%$ Needle on all three GPUs** (`Mean` $11/12$, `Quest-Anc` $10/12$ GB10/A100, $11/12$ PRO 6000), and maintains strictly **$0.000000$ counterfactual $\Delta$TV**.

---

## 6–8. Related Work, Limitations, Conclusion, & Appendices

- **Limitations (§7):** H100 (HBM3, 3.35 TB/s) and H200/B200 (HBM3e, 4.8–8 TB/s) crossover thresholds (analytically hypothesized around $B\approx 4$–$8$ at 64K) remain unverified projections; `Anchor` proves window-conditional causality (L2) rather than dense autoregressive equivalence (L3) and requires disabling `Batch-AdaK`; per-block boundary cache verification assumes contiguous 64-token block allocation (or block-aligned RadixTree nodes); cold 256K prefill ($\sim 800$ s) requires orthogonal prefill sparsity; small long-context holdout slices ($N=48$–$75$) have wide CIs under $T=0.7$ reasoning.
- **Appendices:** **Appendix A** reports same-engine attribution between zero-training `Official Spark DSpark` and optional `LoRA-3k-r8` ($+2.6\%$–$+7.0\%$ steady TPS); **Appendix B** presents the isolated 7L batch-straggler scaling law and `Batch-AdaK` applicability boundary (Figure 9).
