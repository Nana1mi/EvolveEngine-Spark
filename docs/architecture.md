# Architecture Overview

`EvolveEngine-Spark` applies modular, toggleable patches on top of **SGLang `0.5.20`** via `build_stage_a_engine_overlay()` in [builder.py](../src/evolveengine_spark/builder.py), copying the installed `sglang` package into an isolated overlay directory and injecting the certified runtime modules under `sglang/srt/speculative/` and `sglang/srt/models/spark_dspark.py`.

## Five-Layer Optimization Stack

```mermaid
flowchart LR
    Sched["1. Scheduling & Dynamic K<br/>ee_dynamic_k.py + scheduler patch<br/>K in {7,6,4,2,0}, 100% CUDA Graph<br/>Bounded hot-short + selective mix384"] --> Draft["2. Draft Acceleration<br/>ee_gb10_draft_opt.py + ee_fp8_draft_quant.py<br/>W4A8_FP8 lm_head (142.6 MB)<br/>Fused INT4-G64 Markov + Philox Gumbel"]
    Draft --> FullKV["3. 7L Full Attention Quantized KV<br/>ee_gb10_int4_full_attn.py + ee_gb10_mixed_full_kv.py<br/>OPT-011: Sink-128 + Recent-256 Exact BF16 (448 MiB)<br/>+ Zero-Branch FWHT_K INT4-G64 Body + V2 3-Way Dispatch"]
    FullKV --> SWAVerify["4. 21L SWA-512 & SM121 Kernels<br/>ee_gb10_gqa_mq_attn.py + ee_gb10_sm121_kernels.py<br/>BLOCK_M=32 Triton GQA-MQ (Target+Draft)<br/>SM121 FP8 GEMM + BF16 LM Head + 7-op g_proj"]
    SWAVerify --> Accept["5. Fast Exact Verification<br/>ee_fast_accept_sampling.py<br/>Zero large FP32 buffers (-93~96%)<br/>Exact top_k -> top_p -> min_p + K=0 guard"]
```

## Mixed-Precision Full KV Sidecar (`OPT-011`)

In Phase B4 (`ee_gb10_mixed_full_kv.py`), each of the 7 Full Attention layers (`[3, 7, 11, 15, 19, 23, 27]`) augments `GB10Int4FullKVPool` with a lightweight Exact BF16 sidecar (`GB10MixedInt4FullKVPool`) while leaving all 21 SWA-512 layers in stock FP8:

1. **Disjoint Precision Partition**:
   - **Attention Sinks `[0, 128)`** + **Recent Window `[L - 256, L)`**: pinned in Exact BF16 (stored in the identical FWHT-K rotated basis so queries rotate only once) inside a `32,768`-slot ring (`8,192` sink + `24,576` recent = **`448 MiB`** across 7 layers, `0.35%` of 128 GiB GB10).
   - **Body `[128, L - 256)`**: runs with **zero inner-loop branching** on the exact existing `235 GB/s` `_gb10_int4_full_workplanned_v2_kernel` (`Split-Half INT4_asym_G64`, `576 B/tok/layer`).
2. **Free Split-K Merge**:
   - `plan_mixed_body_worklist_cpu` reserves split slot `sp = n_body` for `_gb10_exact_sink_recent_kernel` (`grid=(bs, 2)`), which merges seamlessly with all INT4 body splits via the existing `_gb10_int4_full_merge_kernel`.
   - When `kv_len <= N_sink + N_recent`, `n_body == 0` and the exact kernel writes BF16 output directly.
3. **100% CUDA-Graph & RadixCache Safe**:
   - Decode/verify allocations update GPU-resident ring cursor `_rec_ptr` inside `_alloc_exact_recent_ring_kernel` without host syncs.
   - Every token is **also** persisted in the INT4 pool (`fused_int4_pack_store_kv`), so exact-ring eviction under extreme RadixCache reuse degrades seamlessly to INT4 fallback.
4. **Heavy Chunked Prefill Consistency (`gb10_mixed_varlen_extend`)**:
   - Preserves clean certified V2 thresholds (`el >= 256` and `plv >= 8192`); `_dequant_mixed_seq_to_bf16_kernel` substitutes exact BF16 Sink+Recent tiles while touching zero sidecar memory on 99.5% body tiles.

## Module Map

| File | Role |
|---|---|
| `src/evolveengine_spark/builder.py` | End-to-end SGLang `0.5.20` overlay builder with strict single-match anchor verification, Python AST compile checks, and `int4_full_sink_tokens` / `int4_full_recent_tokens` switches |
| `src/evolveengine_spark/patchers/ee_dynamic_k_patcher.py` | Patches DSpark worker, CUDA-Graph runner (`_metadata_glue` width key), and `batch_result_processor` for zero-overhead multi-width `K` switching |
| `src/evolveengine_spark/patchers/ee_int4_full_patcher.py` | Patches KV pool and FlashInfer backend to route 7 Full Attention layers to `GB10Int4FullKVPool` (4-tuple, pure INT4) or `GB10MixedInt4FullKVPool` (7-tuple, Sink+Recent BF16 + INT4 body, `max_bs=128`) |
| `src/evolveengine_spark/patchers/ee_sparse_full_patcher.py` | **Phase B5–B8**: Patches FlashInfer backend and Target `decode_cuda_graph_runner` for Joint Block-Sparse INT4 Full Attention with Zero-Overhead Dual CUDA-Graph Short-Context Dense Bypass (`w{W}_d` vs `w{W}_s`) |
| `src/evolveengine_spark/runtime/ee_gb10_sparse_int4_attn.py` | **Phase B5–B10**: `GB10SparseInt4Coordinator`, Single-Pass Sampled-Moment FP32-centered BF16-TC Z-Score, FP8 E4M3 `CR-Bound` / `Quest` block summaries, `S=128` strided variance, `Anchor`/`Anchor75`/`MeanPool`/`SurvPool` pooling dial, static CUDA-Graph `Batch-AdaK (16K<->32K)`, per-block boundary physical page-verified summary cache (`0/1,000` observed adversarial false hits), and `seq_len<=budget` zero-overhead dense bypass |
| `src/evolveengine_spark/runtime/spark_dspark.py` | `SparkDSparkDraftModel` (5L SWA-512 backbone + GELU-tanh MLP + headwise gate) |
| `src/evolveengine_spark/runtime/ee_gb10_mixed_full_kv.py` | **Phase B4 `OPT-011`**: `GB10MixedInt4FullKVPool`, `GB10MixedInt4FullAttnManager`, `_gb10_exact_sink_recent_kernel`, `_dequant_mixed_seq_to_bf16_kernel`, and `gb10_mixed_varlen_extend` |
| `src/evolveengine_spark/runtime/ee_gb10_int4_full_attn.py` | Clean V2 256-dim `FWHT_K` + Split-Half `INT4_asym_G64` KV pool, register on-the-fly Split-K verify/decode kernel (`max_work=192`), and V2 3-way mixed prefill dispatcher (rejected V3 params excluded) |
| `src/evolveengine_spark/runtime/ee_dynamic_k.py` | `DynamicKController` using concurrency `B`, host `seq_lens_cpu`, and width-independent geometric acceptance EMA |
| `src/evolveengine_spark/runtime/ee_gb10_draft_opt.py` | `W4A8_FP8` Draft `lm_head` + single-pass fused `INT4-G64` Markov GEMM/Add/Softmax/Gumbel kernel |
| `src/evolveengine_spark/runtime/ee_fp8_draft_quant.py` | FP8 draft quantization hooks (Backbone, LM Head, Markov) |
| `src/evolveengine_spark/runtime/ee_fused_markov_sample.py` | Fused in-place Markov correction + Philox Gumbel sampling + precomputed `draft_logz/qcand` |
| `src/evolveengine_spark/runtime/ee_fast_accept_sampling.py` | Exact rejection & residual sampler (`top_k -> top_p -> min_p`) with stateful-penalty `K=0` fallback |
| `src/evolveengine_spark/runtime/ee_gb10_gqa_mq_attn.py` | Direct-write & Split-K Triton GQA-MQ FP8 attention (`BLOCK_M=32`) for Target 21L SWA and Draft 5L SWA |
| `src/evolveengine_spark/runtime/ee_gb10_sm121_kernels.py` | SM121 L2-swizzled FP8 GEMM (`M<=160`), bit-exact BF16 LM Head, 7-op fused `g_proj`, single-pass fused KV store |
| `src/evolveengine_spark/runtime/ee_draft_swa_kv.py` | Draft SWA-512 KV pool index translation (`full_to_swa_index_mapping`) |
| `src/evolveengine_spark/runtime/ee_stage_a_swa_verify.py` | Row-wise SWA verification manager (available via `swa_verify_mode="hybrid_rw"`) |

## B3 CUDA-Event Step Breakdown (`B=20, 12K`, `graph_frac=1.00`)

| Component | `B2_K4_ref` (`K=4`) | `b3-fp8-lossless` (`DynK`) | `b3-int4-k6` (`K=6`) |
|---|---:|---:|---:|
| Draft (5L + LM Head + Markov) | `4.337 ms` | `3.651 ms` | `4.184 ms` |
| Target Verify (28L + BF16 LM Head) | `21.173 ms` | `21.135 ms` | `18.795 ms` |
| Accept + Commit | `1.075 ms` | `1.098 ms` | `1.330 ms` |
| **Total Step Latency** | **`26.599 ms`** | **`25.898 ms`** | **`24.323 ms`** |

At `24.32 ms/step` on GB10 (241 GB/s STREAM), the 28L FP8 target weights + 537 MB BF16 `lm_head` + 21L SWA path (`~14.3 ms`) is already operating at ~88% of physical memory bandwidth. Adding the `OPT-011` exact BF16 Sink-128 + Recent-256 split adds only `~0.1 ms` per step on 12K–64K and is more than offset on `20×64K` (`W4`) by higher speculative acceptance (`3.218` vs `3.065 tok/verify`, `+4.96%` whole / `+7.76%` steady).

## Compatibility Notes

- Overlay patch anchors are strictly verified against **`sglang==0.5.20`** (see [requirements-pinned.txt](../requirements-pinned.txt)).
- Target model architecture assumed by the Spark kernels: `Spark2_5ForCausalLM` (`28L` = `21L SWA-512` + `7L Full` at `[3, 7, 11, 15, 19, 23, 27]`, `H_Q=8`, `H_KV=2`, `D=256`, `vocab=131072`).
- Draft model path supplied to `--speculative-draft-model-path` must match the preset's `max_spec_width` (`K=6` for `b3-int4-k6` / `b3-int4-k6-256k`, `K=7` for `b4-mixed-int4-dynk` / `b4-mixed-int4-k6-256k` / `b3-fp8-lossless` / `b3-int4-dynk`).
