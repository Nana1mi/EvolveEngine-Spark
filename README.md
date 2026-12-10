# EvolveEngine-Spark

> **Hardware-aware SGLang `0.5.20` optimization overlay for `Spark-X2.6-1.7B-FP8` + `DSpark` speculative serving on NVIDIA GB10 (DGX Spark, SM121).**

`EvolveEngine-Spark` packages the certified **B0 → B2 → B3 → B4** system, kernel, mixed-precision quantized-KV, speculative decoding, and mixed-batch scheduling optimizations as a lightweight, self-contained `PYTHONPATH` overlay on top of stock **SGLang 0.5.20**—no full SGLang fork required.

---

## Key Capabilities

1. **Mixed-Precision 7-Layer Full KV (`OPT-011`, Phase B4 — New)**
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
# Phase B4 Mixed-Precision Champion (Sink-128 BF16 + Recent-256 BF16 + Body-INT4 G64, Dynamic K)
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 \
DRAFT_MODEL_PATH=/path/to/dspark-draft-dir \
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
├── configs/
│   ├── presets.json                  # Exported B2/B3/B4 preset catalog
│   ├── repro_manifest.json           # Full 4-layer machine-readable parameter manifest
│   └── sampling_prod_frozen.json     # Frozen T=0.7 / top_p=0.95 / Thinking ON spec
├── deploy/
│   ├── prepare_draft_width_bridge.py # Non-destructive draft K-width config bridge helper
│   ├── run_b4_mixed_int4_dynk.sh     # Phase B4 Mixed-KV Dynamic-K turnkey launcher
│   ├── run_b4_mixed_int4_k6_256k.sh  # Phase B4 20x256K 566.75 TPS record launcher
│   ├── run_b3_fp8_lossless.sh        # Preserved B3 FP8 lossless launcher
│   ├── run_b3_int4_k6.sh             # Preserved B3 Pure INT4 K=6 launcher
│   ├── run_b3_int4_dynk.sh           # Preserved B3 Pure INT4 Dynamic-K launcher
│   └── run_b3_int4_k6_256k.sh        # Preserved B3 Pure INT4 20x256K launcher
├── docs/
│   ├── architecture.md               # 5-layer optimization architecture & module map
│   ├── benchmarks_b3.md              # Full audited B3 + B4 throughput & quality report
│   └── reproduction_config.md        # Default vs Modified parameter checklist (CN)
├── src/evolveengine_spark/
│   ├── builder.py                    # Self-contained SGLang 0.5.20 overlay builder
│   ├── cli.py                        # `ee-spark` CLI (list-presets / build-overlay / launch / doctor)
│   ├── presets.py                    # Certified B2 / B3 / B4 presets & recommended env vars
│   ├── probe_hooks.py                # Pre-sampler & verify-logit verification hooks
│   ├── patchers/                     # SGLang patchers (Dynamic K & 7L INT4 / Mixed Full KV)
│   └── runtime/                      # Verbatim certified GPU kernels & runtime modules (12 modules)
└── tests/
    ├── test_repo_and_presets.py      # CPU-safe packaging, syntax, preset, hygiene & V3-exclusion tests
    ├── test_fast_accept_unit.py      # GPU exact accept/residual sampling parity & microbench
    └── test_fused_markov_and_accept.py # GPU fused Markov + CUDA-Graph parity & microbench
```

## License

Apache-2.0. See [LICENSE](LICENSE).
