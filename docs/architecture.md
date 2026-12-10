# Architecture Overview

`EvolveEngine-Spark` applies modular, toggleable patches on top of **SGLang `0.5.20`** via `build_stage_a_engine_overlay()` in [builder.py](../src/evolveengine_spark/builder.py), copying the installed `sglang` package into an isolated overlay directory and injecting the certified runtime modules under `sglang/srt/speculative/` and `sglang/srt/models/spark_dspark.py`.

## Five-Layer Optimization Stack

```mermaid
flowchart LR
    Sched["1. Scheduling & Dynamic K<br/>ee_dynamic_k.py + scheduler patch<br/>K in {7,6,4,2,0}, 100% CUDA Graph<br/>Bounded hot-short + selective mix384"] --> Draft["2. Draft Acceleration<br/>ee_gb10_draft_opt.py + ee_fp8_draft_quant.py<br/>W4A8_FP8 lm_head (142.6 MB)<br/>Fused INT4-G64 Markov + Philox Gumbel"]
    Draft --> FullKV["3. 7L Full Attention 4-bit KV<br/>ee_gb10_int4_full_attn.py<br/>FWHT_K + Split-Half INT4-G64 (576 B/tok)<br/>V2 3-Way Mixed Prefill/Decode Dispatch"]
    FullKV --> SWAVerify["4. 21L SWA-512 & SM121 Kernels<br/>ee_gb10_gqa_mq_attn.py + ee_gb10_sm121_kernels.py<br/>BLOCK_M=32 Triton GQA-MQ (Target+Draft)<br/>SM121 FP8 GEMM + BF16 LM Head + 7-op g_proj"]
    SWAVerify --> Accept["5. Fast Exact Verification<br/>ee_fast_accept_sampling.py<br/>Zero large FP32 buffers (-93~96%)<br/>Exact top_k -> top_p -> min_p + K=0 guard"]
```

## Module Map

| File | Role |
|---|---|
| `src/evolveengine_spark/builder.py` | End-to-end SGLang `0.5.20` overlay builder with strict single-match anchor verification and Python AST compile checks |
| `src/evolveengine_spark/patchers/ee_dynamic_k_patcher.py` | Patches DSpark worker, CUDA-Graph runner (`_metadata_glue` width key), and `batch_result_processor` for zero-overhead multi-width `K` switching |
| `src/evolveengine_spark/patchers/ee_int4_full_patcher.py` | Patches KV pool and FlashInfer backend to route only Full Attention layers to `GB10Int4FullKVPool` and V2 mixed dispatch |
| `src/evolveengine_spark/runtime/spark_dspark.py` | `SparkDSparkDraftModel` (5L SWA-512 backbone + GELU-tanh MLP + headwise gate) |
| `src/evolveengine_spark/runtime/ee_gb10_int4_full_attn.py` | 256-dim `FWHT_K` + Split-Half `INT4_asym_G64` KV pool, register on-the-fly Split-K V3 verify/decode kernel, and V2 3-way mixed prefill dispatcher |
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

At `24.32 ms/step` on GB10 (241 GB/s STREAM), the 28L FP8 target weights + 537 MB BF16 `lm_head` + 21L SWA path (`~14.3 ms`) is already operating at ~88% of physical memory bandwidth.

## Compatibility Notes

- Overlay patch anchors are strictly verified against **`sglang==0.5.20`** (see [requirements-pinned.txt](../requirements-pinned.txt)).
- Target model architecture assumed by the Spark kernels: `Spark2_5ForCausalLM` (`28L` = `21L SWA-512` + `7L Full` at `[3, 7, 11, 15, 19, 23, 27]`, `H_Q=8`, `H_KV=2`, `D=256`, `vocab=131072`).
- Draft model path supplied to `--speculative-draft-model-path` must match the preset's `max_spec_width` (`K=6` for `b3-int4-k6`, `K=7` for `b3-fp8-lossless` / `b3-int4-dynk`).
