# EvolveEngine-Spark

> **Hardware-aware SGLang `0.5.20` optimization overlay for `Spark-X2.6-1.7B-FP8` + `DSpark` speculative serving on NVIDIA GB10 (DGX Spark, SM121).**

`EvolveEngine-Spark` packages the certified **B0 → B2 → B3** system, kernel, quantized-KV, speculative decoding, and mixed-batch scheduling optimizations as a lightweight, self-contained `PYTHONPATH` overlay on top of stock **SGLang 0.5.20**—no full SGLang fork required.

---

## Key Capabilities

1. **Multi-Width Zero-Overhead CUDA-Graph Dynamic Speculation (`OPT-008`)**
   - Pre-captures Target verification widths `{8, 7, 5, 3, 1}` and Draft widths `{7, 6, 4, 2}` in a single server instance (`100%` CUDA Graph coverage across 7,000+ steps).
   - Dynamically selects width $K(B, L, \hat{\alpha})$ without host sync bubbles; instantly falls back to $K=0$ ordinary decode on stateful penalties (`repetition_penalty`, etc.) or grammar constraints.
2. **Selective 7-Layer 4-bit Full KV Cache + V2 3-Way Mixed Prefill Dispatch (`OPT-007`)**
   - Keeps all **21 SWA-512 layers** in stock FP8 and quantizes **only the 7 Full Attention layers** (`[3, 7, 11, 15, 19, 23, 27]`) with `FWHT_K` (256-dim Walsh-Hadamard rotation) + `Split-Half INT4_asym_G64` (`576 B/tok/layer`, `-43.8%` vs FP8; `12.3M` Full KV slots on 128 GiB GB10).
   - **V2 3-Way Mixed Attention Dispatch**: (i) heavy prefix prefill (`el >= 256, plv >= 8192`) batched-dequantizes to a reusable BF16 workspace → FlashInfer FA2; (ii) co-running `el == 1` decode requests pack into a single 48-SM load-balanced Split-K + base-2 LSE kernel; (iii) remaining short chunks run in a single parallel Triton pass (`o_err <= 6e-5`).
3. **Target-Distribution-Preserving Draft Acceleration (`OPT-009`)**
   - `W4A8_FP8` Draft `lm_head` (142.6 MB vs 268.4 MB FP8; symmetric INT4 exact in `float8_e4m3fn`) + single-pass fused `INT4-G64` Markov GEMM + Add + Online Softmax + in-register Philox Gumbel sampling (`-0.91 ~ -0.98 ms/step`, zero acceptance loss, 100% lossless Target distribution).
4. **GB10 (SM121) Specialized Kernels & Speculative Verification Pipeline (`OPT-001 ~ OPT-004`)**
   - `BLOCK_M=32` Triton GQA-MQ FP8 attention for 21L Target SWA + 5L Draft SWA; Draft SWA-512 KV pool (`25.46 GB → 4.94 GB`) + `swa_retain_floor` (100% 20×256K full-hot residency).
   - SM121 L2-swizzled FP8 GEMM (`M <= 160`) + bit-exact Triton BF16 Target `lm_head` + 7-op fused `g_proj` + single-pass fused KV scale/cast/store + fast exact accept/residual sampling (`-93% ~ -96%`).
5. **Streaming-Safe Mixed Chunked Prefill Scheduling (`OPT-005`)**
   - Bounded hot-short admission + idle chunk 8192 + selective non-mixed tiny refill (`EE_SKIP_MIXED_MAX_TOKENS=384`) preventing decode starvation while keeping `W3_fix Gap95 < 120 ms` and `W5 MaxGap ≈ 207 ms`.

---

## Certified Benchmarks (Single NVIDIA GB10 / SM121)

Platform: Single NVIDIA GB10 (48 SM, 128 GiB LPDDR5X, 241 GB/s STREAM), `XHToken/Spark-X2.6-1.7B-FP8` + `StageB_LoRA_3k_r8` DSpark, SGLang `0.5.20`, frozen production sampling (`T=0.7, top_p=0.95, top_k=-1, min_p=0.0, enable_thinking=True`).

### End-to-End Serving Performance (Same-Session Paired `baseline_cert`)

| Workload | Concurrency & Input | Output Spec | Stock FP8 (`G0`) | `B2_K4_ref` | **`b3-fp8-lossless`** *(Target KV 100% unchanged)* | **`b3-int4-dynk`** | **`b3-int4-k6`** |
|---|---|---|---:|---:|---:|---:|---:|
| **W1** Single 12K | 1 × 12.3K (hot) | Fixed 384 (1 turn) | `80.35` | `238.02` | **`277.08`** (`st 283.0`) | `263.12` (`st 269.1`) | **`276.04`** (`st 282.8`) |
| **W2** 20×12K | 20 × 11.6K avg (hot) | Fixed `[384, 512]` (2 turns) | `991.66` | `1,871.69` | **`1,922.39`** (`st 2,254.1`) | `2,131.96` (**`st 2,570.3`**) | **`2,136.68`** (`st 2,524.3`) |
| **W3 Fixed** Office Mix | 20 × 12K–64K (5 hot / 13 inc / 2 cold) | Fixed `[384, 384]` (2 turns) | `680.47` | `1,230.24` (`102.9ms`) | **`1,299.93`** (`Gap95 116.8ms`) | **`1,449.14`** (`Gap95 106.5ms`) | `1,380.12` (**`Gap95 96.8ms`**) |
| **W3 EOS** Office Mix | 20 × 12K–64K | Natural EOS, cap 2048 (3 turns) | `696.96` | `1,391.86` | **`1,478.69`** (`st 1,830.7`) | `1,681.59` (`st 2,001.2`) | **`1,736.88`** (**`st 2,105.9`**) |
| **W4** 20×64K | 20 × 64.5K avg (hot) | Fixed 256 (1 turn) | `369.69` | `801.56` | **`854.36`** (`st 968.9`) | `1,203.24` (`st 1,555.9`) | **`1,243.91`** (**`st 1,638.7`**) |
| **W5** Mixed Long+Short | 16 hot (12–32K) + 4 cold (98–131K) | Short 2×256 + Long 1×128 | `24,700+ ms` | `247.0 ms` | **`245.9 ms`** (MaxGap) | **`207.2 ms`** (Long P50 `27.1s`) | **`206.6 ms`** (Long P50 `27.4s`) |
| **W6** 20×256K Hot / Cold | 20 × 261.4K (`5.23M` tok) | Cold EOS cap 768; Hot fixed 256 | `110.61` (`1,128s`) | `355.08` (`1,133s`, B2 K6) | Inherits FP8 `355+` | — | **`548.36–560.75`** (`771.8s` cold, `20/20` Needle, `100%` hit) |

See [docs/benchmarks_b3.md](docs/benchmarks_b3.md) for the full 3-arm quality audit (BF16 vs FP8 KV vs INT4 KV across 480 tasks, 60 ZH long-context tasks, 256K Needle, and honest statistical power caveats) and CUDA-event step-time breakdowns.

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
# Default Target-KV lossless B3 champion (auto-bridges draft width K=7 + builds overlay + launches SGLang)
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 \
DRAFT_MODEL_PATH=/path/to/dspark-draft-dir \
bash deploy/run_b3_fp8_lossless.sh

# High-throughput / 64K INT4 Full KV champion (auto-bridges draft width K=6)
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 \
DRAFT_MODEL_PATH=/path/to/dspark-draft-dir \
bash deploy/run_b3_int4_k6.sh

# Mixed-workload Dynamic-K + INT4 Full KV champion (W3_fix 1,449 TPS)
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 \
DRAFT_MODEL_PATH=/path/to/dspark-draft-dir \
bash deploy/run_b3_int4_dynk.sh

# 20x256K 100% full-hot residency profile
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 \
DRAFT_MODEL_PATH=/path/to/dspark-draft-dir \
bash deploy/run_b3_int4_k6_256k.sh
```

Or invoke `ee-spark` directly (`--dry-run` prints the full resolved command and env without launching):
```bash
ee-spark launch \
  --preset b3-int4-k6 \
  --model-path /path/to/Spark-X2.6-1.7B-FP8 \
  --draft-model-path /path/to/dspark-k6 \
  --port 30000 \
  --dry-run
```

### 4. Build Overlay Only (for Custom Launchers)
```bash
ee-spark build-overlay --preset b3-int4-dynk --output ./overlays/b3_int4_dynk
PYTHONPATH=./overlays/b3_int4_dynk:$PYTHONPATH python -m sglang.launch_server ...
```

---

## Repository Layout

```text
EvolveEngine-Spark/
├── configs/
│   ├── presets.json                  # Exported preset catalog
│   └── sampling_prod_frozen.json     # Frozen T=0.7 / top_p=0.95 / Thinking ON spec
├── docs/
│   ├── architecture.md               # 5-layer optimization architecture & module map
│   └── benchmarks_b3.md              # Full audited W1–W6 throughput & 3-arm quality report
├── src/evolveengine_spark/
│   ├── builder.py                    # Self-contained SGLang 0.5.20 overlay builder
│   ├── cli.py                        # `ee-spark` CLI (list-presets / build-overlay / launch / doctor)
│   ├── presets.py                    # Certified B2 / B3 presets & recommended env vars
│   ├── probe_hooks.py                # Pre-sampler & verify-logit verification hooks
│   ├── patchers/                     # SGLang patchers (Dynamic K & 7L INT4 Full KV)
│   └── runtime/                      # Verbatim certified GPU kernels & runtime modules
└── tests/
    ├── test_repo_and_presets.py      # CPU-safe packaging, syntax, preset & CLI tests
    ├── test_fast_accept_unit.py      # GPU exact accept/residual sampling parity & microbench
    └── test_fused_markov_and_accept.py # GPU fused Markov + CUDA-Graph parity & microbench
```

## License

Apache-2.0. See [LICENSE](LICENSE).
