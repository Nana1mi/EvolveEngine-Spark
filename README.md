# EvolveEngine-Spark

> **Hardware-aware SGLang `0.5.20` optimization overlay for `Spark-X2.6-1.7B-FP8` + `DSpark` speculative serving on NVIDIA GB10 (DGX Spark, SM121).**

`EvolveEngine-Spark` packages the certified **B0 → B2 → B3 → B4 → B5/B7 Sparse** system, kernel, mixed-precision quantized-KV, joint block-sparse speculative verification, and mixed-batch scheduling optimizations as a lightweight, self-contained `PYTHONPATH` overlay on top of stock **SGLang 0.5.20**—no full SGLang fork required.

> **Zero-Training Official DSpark Default (v0.5.0)**: All turnkey presets default to **public unmodified Official Spark DSpark weights** (zero custom LoRA training required!). Controlled same-engine A/B attribution confirms Official DSpark reproduces **`W2 20×12K = 1,880.6 whole / 2,593.6 steady TPS`** and **`W6 20×256K Sparse = 1,400.0 whole / 1,946.5 steady TPS` (`20/20` natEOS Needle)**; optional `LoRA-3k-r8` adds `+2%–+7%` steady throughput.

---

## Key Capabilities

0. **Calibrated Joint Block-Sparse Speculative Verification + Short-Context Dense Bypass (`Phase B5–B10`, `v0.5.0`)**
   - Co-designs **Single-Pass Sampled-Moment Z-Score Calibration** (exact FP32 summary means $\bar{u}$ + $S=128$ strided centered projections $U_{\text{sub}}$, $8.00\times$ smaller than full covariance, executed in one DRAM pass via FP32-centered BF16 Tensor Cores), **Shared Multi-Query $\times$ GQA Block Pooling** with a causality--coverage dial (`Anchor` for strictly window-conditional $0.000000$ future-draft leakage vs. score-weighted `Anchor75` and `MeanPool`), tunable FP8 E4M3 **`CR-Bound`** anti-dilution summaries ($s = q\cdot k_{\text{mean}} + 0.65|q|\cdot k_{\text{rad}}$), and **Per-Block Boundary Page-Verified Summary Caching** (`0/1,000` observed false hits across adversarial stress tests; `0.045 ms` at $B=48\times 64\text{K}$).
   - **Zero-Overhead Dual CUDA-Graph Short-Context Bypass (`EE_SPARSE_SHORT_BYPASS=1`)**: dispatches pure short batches (`max_seq_len <= budget_tok`) directly to the native Dense `B4` CUDA Graph (`w{W}_d`) with `0.001 ms` host sync, `0` summary builds, and `rel_l2 = 0.000000` dense parity (`99.0%` steady-state recovery on same-draft $48\times 12\text{K}$).
   - **Scales a single GB10 to `40` independent `256K` users (`10.45M` hot tokens, `0%` cross-user prefix sharing, `0` retractions)**: `1,720.7` whole / `2,568.7` steady TPS on `fix256` (`3.38× / 4.19×` vs. matched dense `508.7 / 613.4`) and `1,783.2` whole / `2,377.1` steady TPS on `natEOS` (`3.21× / 4.14×` vs. matched dense `555.0 / 574.0`, `Gap95 = 70.9 ms`), and lifts 3-seed TraceLab dynamic agent strict-SLO goodput by `1.47×–1.86×`.
   - **Cross-Hardware Generalization (`benchmarks/`)**: Audited 3-seed CUDA-Graphed `Qwen2.5-3B + 0.5B` verification across three GPUs spanning two microarchitectures and three memory subsystems (**GB10** 241 GB/s LPDDR5X, **RTX PRO 6000 Blackwell** 1,461 GB/s GDDR7, **A100-SXM4-80GB** 1,760 GB/s HBM2e) pinpoints an exact $B=2$ crossover and delivers `2.58×–2.94×` (GB10), `2.00×–2.15×` (PRO 6000), and `1.48×–1.61×` (A100) $128\text{K}$ E2E speedups (`1.30×–1.78×` vs. a BF16-TC `SSV-Merged` adaptation).
   - **Honest Quality Tiering**: Dense `b4-mixed-int4-dynk` (`204/480 = 42.50%`, passes `-1.5 pp` NI vs. Stock BF16) remains the general-purpose default tier (`b3-fp8-lossless` conservative FP8-KV preset). On the independent one-shot sealed holdout audit (`Official DSpark`, $T=0.7$, Thinking ON), `Fixed-16K` passes `-1.5 pp` NI on overall `Q480` (`42.08%` vs. `40.42%` dense, `LCB95 = -1.12 pp`, `~26%` sparse steps) and `ZH-180` (`58.8%/75.4%` R/F1), while `Fixed-22K` leads long `ZH ≥64K` (`59.3%/76.7%` vs. `55.5%/74.5%` dense) and both tiers achieve `20/20` unseen 256K Needle across `fix256` and `natEOS`.

1. **Mixed-Precision 7-Layer Full KV (`OPT-011`, Phase B4)**
   - Protects **Exact BF16 Attention Sinks (`[0..128)`) + Exact BF16 Recent Window (`[L-256..L)`)** in a `448 MiB` (`0.35%` of 128 GiB) CUDA-Graph-safe & RadixCache-safe sidecar (`ee_gb10_mixed_full_kv.py`), while running the 99.5% body on the zero-branch `FWHT_K + Split-Half INT4_asym_G64` kernel (`576 B/tok/layer`, `-43.8%` vs FP8) and keeping all **21 SWA-512 layers** in stock FP8.
   - Cuts attention `RelL2` error vs BF16 by **`-91.8%`** at `L=4096` (`0.2196 → 0.0181`), recovers English LongBench-v2 `T=0.7` accuracy by **`+7.50 pp`** (`11.88% → 19.38%`, `31/160`, Greedy #1 at `20.00%`), boosts `20×64K` (`W4`) by **`+4.96% / +7.76%`**, and sets a new **`20×256K` (`W6`) hot decode record of `566.75 TPS`** (`20/20` Needle, `100%` cache hit, `0/0` retractions).
   - Controlled via `int4_full_sink_tokens=128, int4_full_recent_tokens=256` and `EE_INT4_SINK_TOKENS` / `EE_INT4_RECENT_TOKENS` (`0/0` preserves pure INT4 `B3` bit-for-bit).
2. **V2 3-Way Mixed Prefill/Decode Dispatch for Quantized Full KV (`OPT-007`)**
   - (i) Heavy prefix prefill (`el >= 256, plv >= 8192`) batched-dequantizes to a reusable BF16 workspace (substituting exact BF16 Sink+Recent tiles when mixed mode is active) → FlashInfer FA2; (ii) co-running `el == 1` decode requests pack into a single 48-SM load-balanced Split-K + base-2 LSE kernel; (iii) remaining short chunks run in a single parallel Triton pass (`o_err <= 6e-5`).
   - *Note*: Aggressive `OPT-013` V3 parameters (`EE_INT4_EXTEND_V3=1` / `SplitK_Q16`, `max_work=288`, `EE_IDLE_PREFILL_CHUNK_SIZE=16384`) regressed in live serving (`W3_fix -9.1%`, `W5 MaxGap 2.33× worse`) and are **deliberately excluded** from this repository.
3. **Multi-Width Zero-Overhead CUDA-Graph Dynamic Speculation (`OPT-008`)**
   - Pre-captures Target verification widths `{8, 7, 5, 3, 1}` and Draft widths `{7, 6, 4, 2}` in a single server instance (`100%` CUDA Graph coverage across 7,000+ steps).
   - Dynamically selects width $K(B, L, \hat{\alpha})$ without host sync bubbles; instantly falls back to $K=0$ ordinary decode on stateful penalties (`repetition_penalty`, etc.) or grammar constraints.
4. **Target-Distribution-Preserving Draft Acceleration (`OPT-009`)**
   - `W4A8_FP8` Draft `lm_head` (142.6 MB vs 268.4 MB FP8; symmetric INT4 exact in `float8_e4m3fn`) + single-pass fused `INT4-G64` Markov GEMM + Add + Online Softmax + in-register Philox Gumbel sampling (`-0.91 ~ -0.98 ms/step`, zero acceptance loss, 100% lossless Target distribution).
5. **GB10 (SM121) Specialized Kernels & Streaming-Safe Scheduling (`OPT-001 ~ OPT-005`)**
   - `BLOCK_M=32` Triton GQA-MQ FP8 attention for 21L Target SWA + 5L Draft SWA; Draft SWA-512 KV pool (`25.46 GB → 4.94 GB`) + `swa_retain_floor` (100% 20×256K full-hot residency).
   - SM121 L2-swizzled FP8 GEMM (`M <= 160`) + bit-exact Triton BF16 Target `lm_head` + 7-op fused `g_proj` + single-pass fused KV scale/cast/store + fast exact accept/residual sampling (`-93% ~ -96%`).
   - Bounded hot-short admission + idle chunk 8192 + selective non-mixed tiny refill (`EE_SKIP_MIXED_MAX_TOKENS=384`) keeping `W3_fix Gap95 < 120 ms` and `W5 MaxGap ≈ 194–207 ms`.

---

## Certified Benchmarks (Single NVIDIA GB10 / SM121)

Platform: Single NVIDIA GB10 (48 SM, 128 GiB LPDDR5X, 241 GB/s STREAM), `XHToken/Spark-X2.6-1.7B-FP8` + `StageB_LoRA_3k_r8` DSpark, SGLang `0.5.20`, frozen production sampling (`T=0.7, top_p=0.95, top_k=-1, min_p=0.0, enable_thinking=True`).

### End-to-End Serving Performance (`baseline_cert`)

| Workload | Concurrency & Input | Output Spec | Stock FP8 (`G0`) | `b3-fp8-lossless` *(28L FP8 KV)* | `b3-int4-dynk` *(Pure INT4)* | `b3-int4-k6` *(Pure INT4)* | **`b4-mixed-int4-dynk`** *(Sink-128 + Rec-256 + INT4)* |
|---|---|---|---:|---:|---:|---:|---:|
| **W1** Single 12K | 1 × 12.3K (hot) | Fixed 384 (1 turn) | `80.35` | **`277.08`** (`st 283.0`) | `263.12` (`st 269.1`) | `276.04` (`st 282.8`) | `252.05` (`st 257.6`) |
| **W2** 20×12K | 20 × 11.6K avg (hot) | Fixed `[384, 512]` (2 turns) | `991.66` | `1,922.39` (`st 2,254.1`) | `2,131.96` (`st 2,570.3`) | **`2,136.68`** (`st 2,524.3`) | `2,018.61` (`st 2,451.5`)† |
| **W3 Fixed** Office Mix | 20 × 12K–64K (5 hot / 13 inc / 2 cold) | Fixed `[384, 384]` (2 turns) | `680.47` | `1,299.93` (`Gap95 116.8ms`) | **`1,449.14`** (`Gap95 106.5ms`) | `1,380.12` (`Gap95 96.8ms`) | `1,412.11` (`Gap95 107.4ms`)† |
| **W3 EOS** Office Mix | 20 × 12K–64K | Natural EOS, cap 2048 (3 turns) | `696.96` | `1,478.69` (`st 1,830.7`) | `1,681.59` (`st 2,001.2`) | **`1,736.88`** (`st 2,105.9`) | `1,703.12` (**`st 2,110.4`**)† |
| **W4** 20×64K | 20 × 64.5K avg (hot) | Fixed 256 (1 turn) | `369.69` | `854.36` (`st 968.9`) | `1,203.24` (`st 1,555.9`) | **`1,243.91`** (`st 1,638.7`) | `1,211.26` (**`st 1,669.7`**)† |
| **W5** Mixed Long+Short | 16 hot (12–32K) + 4 cold (98–131K) | Short 2×256 + Long 1×128 | `24,700+ ms` | `245.9 ms` (MaxGap) | `207.2 ms` (MaxGap) | `206.6 ms` (MaxGap) | **`194.5 ms`** (MaxGap, `0` > 200ms)† |
| **W6** 20×256K Hot / Cold | 20 × 261.4K (`5.23M` tok) | Cold EOS cap 768; Hot fixed 256 | `110.61` (`1,128s`) | Inherits FP8 `355+` | — | `548.36–560.75` (`771.8s` cold) | **`566.75`** (`p20=30.93`, `775.3s` cold, `20/20` Needle, `100%` hit)\* |

> † Same-session paired comparison vs `INT4_G64_pure` (`swa_ratio=0.16, mem_fraction=0.80`): `b4-mixed-int4-dynk` is within `-0.05%` on `W3_fix`, `-0.30%` on `W2`, and **`+4.96%` whole / `+7.76%` steady faster on `W4`** (higher `tok/verify`: `3.218` vs `3.065`!).  
> \* `W6` `566.75 TPS` record was certified on **`b4-mixed-int4-k6-256k`** (`EE_DYNK_POLICY=fixed_6`, `swa_ratio=0.12`, `mem_fraction=0.80`).

### Long-Context Quality Recovery (Phase B4 Five-Arm Audit)

| Benchmark | Stock BF16 (no SD) | `b3-fp8-lossless` (FP8 KV) | Pure INT4-G64 (`b3-int4-*`) | **`b4-mixed-int4-dynk`** (`Sink-128 + Rec-256`) |
|---|---:|---:|---:|---:|
| **EN LongBench-v2 Greedy** (`N=80`) | `16.25%` (`13/80`) | `13.75%` (`11/80`) | `16.25%` (`13/80`) | **`20.00%` (`16/80`, #1)** |
| **EN LongBench-v2 `T=0.7` Pooled** (`N=160`) | `16.88%` (`27/160`) | **`23.75%`** (`38/160`) | `11.88%` (`19/160`, *p*=0.00055 vs FP8) | **`19.38%` (`31/160`, +7.50 pp vs Pure INT4)** |
| **ZH 60-Item Long Context** (`8k–128k`) | `53.56%` rec / `1,330s` | `55.03%` rec / `511s` (`2.60×`) | **`58.75%`** rec / `412s` (`3.23×`) | **`54.42%`** rec / `528s` (`2.52×`) |
| **256K Needle Retrieval** (`20 × ~261K`) | `20/20` (`100%`) | `20/20` (`100%`) | `20/20` (`100%`) | **`20/20` (`100%`)** |

See [docs/benchmarks_b3.md](docs/benchmarks_b3.md) for full B3 + B4 audited tables, McNemar statistical tests, and CUDA-event step-time breakdowns.

### Phase B5–B8 Joint Sparse & High-Concurrency Benchmarks (`v0.5.0`, Single GB10, 0% Cross-User Sharing, 0 Retractions)

#### 1. Zero-Training Official DSpark Reproducibility (`b5-sparse-cr64-badak-office` with Dual-CG Short-Context Bypass)

| Workload (`48` Independent Users, **Official Zero-Training DSpark**) | Whole TPS | Steady TPS | P20 TPS/User | `Gap95` | `tok/verify` | Bypass / Sparse Steps | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **`48 × 12K`** (`fix384`) | **`2,775.0`** | **`3,640.6`** | `66.6` | **`44.8 ms`** | `3.022` | **`195 / 0`** (`100%` bypass) | `0` summary builds, `rel_l2=0.000000` vs Dense B4 (`+22.4%` whole / `+38.3%` steady vs pre-bypass) |
| **`48 × W3`** (`12K–64K` `fix384`) | **`2,292.2`** | **`2,883.3`** | `55.9` | **`62.3 ms`** | `3.307` | `0 / 187` | Seamless transition to Sparse CR64 MeanPool + Batch-AdaK |
| **`48 × W3`** (`12K–64K` `natEOS1024`) | **`2,310.2`** | **`2,691.2`** | `57.7` | **`57.7 ms`** | `3.245` | `0 / 464` | Beats frozen Dense B4 (`2,266.4`, `Gap95 74.8ms`) with zero LoRA training |
| **`48 × 64K`** (`fix256`) | **`1,767.7`** | **`2,546.7`** | `41.2` | `112.1 ms` | `2.933` | `0 / 120` | `+26.8%` whole / `+43.5%` steady vs frozen Dense B4 (`1,394.6 / 1,775.0`); LoRA `48×64K` reaches `1,965–2,177 / 2,480–3,033` |

#### 2. Ultra-Long-Context `256K` Independent-User Scaling (`b5-sparse-cr64-badak-256k`, `B = 20 → 40`, up to `10.45M` Hot Tokens)

| Concurrency × Context | Draft Weights | Mode | Whole TPS | Steady TPS | P20 TPS/User | `Gap95` | 256K Needle | Speedup vs Dense `B4` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`20 × 256K`** | **Official Zero-Train** | `Batch-AdaK fix256` / `natEOS` | **`1,400.0`** / `1,362.0` | **`1,946.5`** / `1,795.5` | `90.8` / `98.3` | `45.4` / `42.8 ms` | `19/20` / **`20/20`** | **`3.35× / 3.50×`** |
| **`20 × 256K`** | `LoRA-3k-r8` | `Batch-AdaK fix256` | **`1,504.1`** | **`2,076.5`** | `96.9` | `44.2 ms` | **`20/20`** (`fix` & `eos`) | **`3.60× / 3.73×`** |
| **`24 × 256K`** | `LoRA-3k-r8` | `Batch-AdaK fix256` / `natEOS` | `1,526.1` / `1,490.5` | `2,238.2` / `2,087.7` | `81.6` / `92.2` | `48.8` / `50.8 ms` | `100%` hit | `2.72× / 3.43×` |
| **`32 × 256K`** | `LoRA-3k-r8` | `Batch-AdaK fix256` / `natEOS` | `1,638.1` / `1,699.2` | `2,379.1` / `2,222.4` | `67.0` / `74.3` | `79.2` / `61.2 ms` | `100%` hit | `— / 3.62×` |
| **`40 × 256K`** | `LoRA-3k-r8` | **`Batch-AdaK fix256` / `natEOS`** | **`1,720.7` / `1,783.2`** | **`2,568.7` / `2,377.1`** | **`57.7` / `64.8`** | **`82.6` / `70.9 ms`** | `100%` hit, `0` retr | **`3.23–3.35× / 4.21×`** |

> **Honest Quality Tiering**: Full `N=480` certification (`T=0.7, top_p=0.95, Thinking ON, max_new=4096`) yields `199/480 (41.46%)` for `Batch-AdaK` vs `196/480 (40.83%)` Stock BF16 (`+0.62 pp, p=0.8013, LCB95=-2.10 pp -> NI INCONCLUSIVE` at `-1.5/-2.0 pp`), `203/480` FP8, and `204/480` Dense `b4-mixed-int4-dynk` (`>=64K` subset: `5/45` tying BF16 and beating Dense B4 `4/45`; ZH-60 `54.50% Recall / 70.81% F1`; EN LongBench-v2 160-trial item-clustered vs B4 `Δ=-1.88 pp, 95% CI [-9.36, +5.61], p=0.6235`). Keep `b4-mixed-int4-dynk` (or `b3-fp8-lossless`) as the default general-purpose tier and use `b5-sparse-cr64-badak-*` for the `>=32K/64K–256K` long-context acceleration tier.

---

## Quick Start

### 1. Install (Editable)
```bash
# Requires SGLang 0.5.20 + PyTorch + Triton + FlashInfer environment (see requirements-pinned.txt)
pip install -e .
```

### 2. Inspect Presets & Environment
```bash
ee-spark list-presets
ee-spark doctor
```

### 3. One-Click Packaged Reproduction (Recommended on GB10)
Full parameter-by-parameter specification (Stock SGLang defaults vs. Modified vs. Added `EE_*` env vars & overlay toggles):
- Human-readable spec: [docs/reproduction_config.md](docs/reproduction_config.md)
- Machine-readable manifest: [configs/repro_manifest.json](configs/repro_manifest.json)

```bash
# [NEW v0.5.0 — Long-Context Tier, 20-40 x 256K, Official Zero-Training DSpark Default!]
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 \
DRAFT_MODEL_PATH=/path/to/official-dspark-draft-dir \
bash deploy/run_b5_sparse_cr64_badak_256k.sh

# [NEW v0.5.0 — Unified 48-User Office & 64K Tier with Zero-Overhead <=16K Dense Bypass]
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 \
DRAFT_MODEL_PATH=/path/to/official-dspark-draft-dir \
bash deploy/run_b5_sparse_cr64_badak_office.sh

# [Frozen General-Purpose Default] Phase B4 Mixed-Precision Champion (Sink-128+Recent-256 BF16 + Body-INT4 G64)
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 \
DRAFT_MODEL_PATH=/path/to/official-dspark-draft-dir \
bash deploy/run_b4_mixed_int4_dynk.sh

# Phase B4 20x256K Full-Hot Record Profile (566.75 TPS hot decode, 20/20 Needle, 100% cache hit)
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 \
DRAFT_MODEL_PATH=/path/to/dspark-draft-dir \
bash deploy/run_b4_mixed_int4_k6_256k.sh

# Preserved B3 Target-KV Lossless FP8 Champion (100% unmodified 28L FP8 KV)
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 \
DRAFT_MODEL_PATH=/path/to/dspark-draft-dir \
bash deploy/run_b3_fp8_lossless.sh

# Preserved B3 Pure INT4 Profiles (fixed K=6 / Dynamic K / 20x256K)
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 DRAFT_MODEL_PATH=/path/to/dspark-draft-dir bash deploy/run_b3_int4_k6.sh
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 DRAFT_MODEL_PATH=/path/to/dspark-draft-dir bash deploy/run_b3_int4_dynk.sh
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 DRAFT_MODEL_PATH=/path/to/dspark-draft-dir bash deploy/run_b3_int4_k6_256k.sh
```

Or invoke `ee-spark` directly (`--dry-run` prints the full resolved command and env without launching):
```bash
ee-spark launch \
  --preset b4-mixed-int4-dynk \
  --model-path /path/to/Spark-X2.6-1.7B-FP8 \
  --draft-model-path /path/to/dspark-k7 \
  --port 30000 \
  --dry-run
```

### 4. Build Overlay Only (for Custom Launchers)
```bash
ee-spark build-overlay --preset b4-mixed-int4-dynk --output ./overlays/b4_mixed_int4_dynk
PYTHONPATH=./overlays/b4_mixed_int4_dynk:$PYTHONPATH python -m sglang.launch_server ...
```

---

## Repository Layout

```text
EvolveEngine-Spark/
├── benchmarks/
│   ├── run_colab_h100_cross_hw_e2e.py              # Standalone Qwen2.5-3B+0.5B Triton verifier
│   ├── run_b10_s6_presubmission_audit.py           # 3-GPU 3-seed crossover, SSV fairness & causality suite
│   └── run_208_b10_s7_anchor_calibration_ablation.py # Controlled 4-way Anchor x Calibration ablation
├── configs/
│   ├── presets.json                  # Exported B2/B3/B4/B5-Sparse preset catalog (9 presets)
│   ├── repro_manifest.json           # Full 4-layer machine-readable parameter manifest
│   └── sampling_prod_frozen.json     # Frozen T=0.7 / top_p=0.95 / Thinking ON spec
├── deploy/
│   ├── prepare_draft_width_bridge.py # Non-destructive draft K-width config bridge helper
│   ├── run_b5_sparse_cr64_badak_256k.sh   # [NEW v0.5.0] 20-40x256K Sparse Tier (Official DSpark default)
│   ├── run_b5_sparse_cr64_badak_office.sh # [NEW v0.5.0] 48-user Unified Bypass/Sparse Tier (Official DSpark default)
│   ├── run_b4_mixed_int4_dynk.sh     # [Default Frozen] Phase B4 Mixed-KV Dynamic-K turnkey launcher
│   ├── run_b4_mixed_int4_k6_256k.sh  # Phase B4 20x256K 566.75 TPS dense record launcher
│   ├── run_b3_fp8_lossless.sh        # Preserved B3 FP8 conservative precision launcher
│   ├── run_b3_int4_k6.sh             # Preserved B3 Pure INT4 K=6 launcher
│   ├── run_b3_int4_dynk.sh           # Preserved B3 Pure INT4 Dynamic-K launcher
│   └── run_b3_int4_k6_256k.sh        # Preserved B3 Pure INT4 20x256K launcher
├── docs/
│   ├── architecture.md               # Optimization stack, Mixed-KV & Joint Sparse architecture map
│   ├── benchmarks_b3.md              # Full audited B3 + B4 throughput & quality report
│   └── reproduction_config.md        # Default vs Modified parameter checklist (CN)
├── src/evolveengine_spark/
│   ├── builder.py                    # Self-contained SGLang 0.5.20 overlay builder
│   ├── cli.py                        # `ee-spark` CLI (list-presets / build-overlay / launch / doctor)
│   ├── presets.py                    # Certified B2 / B3 / B4 / B5-Sparse presets & env vars
│   ├── probe_hooks.py                # Pre-sampler & verify-logit verification hooks
│   ├── patchers/                     # SGLang patchers (Dynamic K, 7L INT4/Mixed KV, Sparse + Dual-CG Bypass)
│   └── runtime/                      # Verbatim certified GPU kernels & runtime modules (13 modules)
└── tests/
    ├── test_repo_and_presets.py      # CPU-safe packaging, syntax, preset, hygiene & V3-exclusion tests
    ├── test_fast_accept_unit.py      # GPU exact accept/residual sampling parity & microbench
    └── test_fused_markov_and_accept.py # GPU fused Markov + CUDA-Graph parity & microbench
```

## License

Apache-2.0. See [LICENSE](LICENSE).
