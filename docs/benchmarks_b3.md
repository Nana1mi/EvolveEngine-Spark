# Audited B3 & Phase B4 Benchmarks and Multi-Arm Quality Certification

All numbers below are audited directly from paired certification runs on single-GPU NVIDIA GB10 (SM121 / 48 SM / 128 GiB LPDDR5X / 241 GB/s STREAM), with frozen production sampling:
`temperature=0.7, top_p=0.95, top_k=-1, min_p=0.0, penalties=1.0/0/0, enable_thinking=True`.

> **Important Scope Notice**: All benchmarks were executed on `baseline_cert` / `dev` splits only (`final_holdout_sealed` remained untouched). Neither FP8 KV nor INT4 / Mixed-INT4 KV is claimed "100% lossless" where statistical power is inconclusive.

---

## 1. Phase B4 Mixed-Precision Full KV (`OPT-011`: Sink-128 BF16 + Recent-256 BF16 + Body-INT4 G64)

### 1.1 Numerical Attention Accuracy (`ee_gb10_mixed_full_kv.py` Unit Verification)

Against exact FP32 PyTorch SDPA with realistic sink (`pos 0..15`) and recent-context spikes:

| Sequence Length | Pure `INT4_G64` `RelL2` | Mixed `Sink-128 + Rec-256` `RelL2` | Error Reduction | Mixed Max Abs Err |
|---|---:|---:|---:|---:|
| `L = 256` (100% exact BF16) | `0.136429` | **`0.003203`** | **`-97.65%`** | `0.007411` (PASS) |
| `L = 4096` (`Sink-128 + Body-3712 INT4 + Rec-256`) | `0.219648` | **`0.018069`** | **`-91.77%`** | — |

### 1.2 English LongBench-v2 (`N=80`) Five-Arm Root-Cause Diagnosis & Recovery

All 5 arms evaluated the identical 80 `long_context_qa` items from `Q_tasks_baseline_cert.jsonl.gz` (`max_new_tokens=4096`, Thinking ON, identical `grade_mcq` grader):

| Arm | Greedy (`T=0.0`) | `T=0.7 s=1001` | `T=0.7 s=2002` | `T=0.7` Pooled (`N=160`) | `T=0.7 ≥64K` (`N=90`) | `T=0.7` Multi-Doc QA (`N=52`) | ZH 60-Item Recall / Exact (Wall) | 256K Needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stock BF16** (`Arm A`, no SD) | `13/80` (`16.25%`) | `13/80` (`16.25%`) | *(Step2: `14/80`)* | *(2-run: `16.88%`)* | *(2-run: `11.1%`)* | — | `53.56%` / `48.33%` (`1,330s`) | `20/20` |
| **`b3-fp8-lossless`** (28L FP8 KV) | `11/80` (`13.75%`) | `15/80` (`18.75%`) | `23/80` (`28.75%`) | **`38/160` (`23.75%`)** | `17/90` (`18.9%`) | `10/52` (`19.2%`) | `55.03%` / `48.33%` (`511s`, `2.60×`) | `20/20` |
| **Pure `INT4_G64`** (`b3-int4-*`) | `13/80` (`16.25%`) | `8/80` (`10.00%`) | `11/80` (`13.75%`) | `19/160` (`11.88%`) | `8/90` (`8.9%`) | `2/52` (`3.8%`) | **`58.75%`** / **`55.00%`** (`412s`, `3.23×`) | `20/20` |
| Pure `INT4_G32` *(diagnostic)* | `10/80` (`12.50%`) | `12/80` (`15.00%`) | — | — | *(s1: `7/45`)* | — | — | — |
| **`b4-mixed-int4-dynk`** (`Sink-128 + Rec-256`) | **`16/80` (`20.00%`, #1)** | **`16/80` (`20.00%`)** | **`15/80` (`18.75%`)** | **`31/160` (`19.38%`)** | **`15/90` (`16.7%`)** | **`6/52` (`11.5%`)** | **`54.42%` / `50.00%`** (`528s`, `2.52×`) | **`20/20`** |

**Exact Paired McNemar Tests (Pooled `s1001 + s2002`, `N=160`)**:
- **Pure `INT4_G64` vs `b3-fp8-lossless`**: `FP8_only = 24`, `INT4_only = 5` → two-sided **`p = 0.00055`** (statistically significant degradation on Multi-Doc QA `p = 0.0078` and `≥64K` `p = 0.0490`).
- **`b4-mixed-int4-dynk` vs Pure `INT4_G64`**: `Pure_only = 13`, `Mixed_only = 25` (**`+7.50 pp`**, one-sided **`p = 0.0365`**, two-sided `p = 0.0730`); beats Pure `INT4_G64` on **all 3 passes** (Greedy `+3`, `s1001 +8`, `s2002 +4`).
- **`b4-mixed-int4-dynk` vs `b3-fp8-lossless`**: `FP8_only = 21`, `Mixed_only = 14` → **`p = 0.3105`** (no statistically significant difference; beats FP8 on Greedy `16/80` vs `11/80`, and beats Stock BF16 on both Greedy `16/80` vs `13/80` and `T=0.7` `19.38%` vs `16.88%`).

### 1.3 Stratified Chinese 60-Item Long-Context Breakdown (`b4-mixed-int4-dynk`, `8k–128k`)

- Overall: **Recall `54.42%`**, **Char-F1 `68.38%`**, **Exact-All `50.00%`**, mean output `3,580.0` tok, truncation `68.33%`, wall **`528.4 s`** (`2.52×` faster than Stock BF16's `1,330.4 s`, beating BF16's `53.56%` recall / `48.33%` exact-all).
- Per-bucket Recall / Char-F1 / Exact-All: `8k`: `56.25% / 75.69% / 50.00%` (`42.4s`) · `16k`: `33.33% / 52.44% / 33.33%` (`61.7s`) · `32k`: `75.00% / 79.14% / 75.00%` (`77.2s`) · `64k`: `67.50% / 77.72% / 58.33%` (`123.0s`) · `128k`: `40.00% / 56.92% / 33.33%` (`224.2s`).

### 1.4 Same-Session Paired Serving Speed (`Pure INT4_G64` vs `b4-mixed-int4-dynk`) & `W6 20×256K` Record

Same-session paired benchmark (`swa_ratio=0.16, mem_fraction=0.80`, Dynamic K `HIGH_BS_K=6`, clean V2 hybrid extend):

| Workload | `INT4_G64_pure` (Paired Ref) | **`b4-mixed-int4-dynk`** (`Sink-128 + Rec-256`) | Relative Delta | Notes |
|---|---:|---:|---:|---|
| **W1** Single 12K | `258.27` (`st 264.25`) | `252.05` (`st 257.63`) | `-2.40%` | `tok/verify 3.616`, `0` retr |
| **W2** 20×12K | `2,024.57` (`st 2,518.55`) | **`2,018.61`** (`st 2,451.52`) | **`-0.30%`** whole | `Gap95 36.23 ms`, `0` retr |
| **W3 Fixed** Office Mix | `1,412.80` (`Gap95 86.45 ms`) | **`1,412.11`** (`Gap95 107.43 ms`) | **`-0.05%`** | `< 120 ms` SLO OK, `tok/verify 3.320` |
| **W3 Natural EOS** | `1,725.84` (`st 2,020.63`) | **`1,703.12`** (**`st 2,110.39`**) | **`-1.32%`** whole / **`+4.44%`** steady | `Gap95 42.91 ms`, `0` retr |
| **W4** 20×64K | `1,154.11` (`st 1,549.47`) | **`1,211.26`** (**`st 1,669.68`**) | **`+4.96%` / `+7.76%`** | Higher acceptance (`3.218` vs `3.065 tok/verify`) |
| **W5** Mixed Long+Short | MaxGap `193.39 ms` (`0` > 200ms) | **`194.48 ms`** (`0` > 200ms, P95 `186.0 ms`) | `+1.09 ms` | Long P50 TTFT `15.23 s`, `0` retr |
| **W6** 20×256K (`b4-mixed-int4-k6-256k`) | `548.36–560.75` (B3 Cert) | **`566.75 TPS`** (`p20=30.93`, `Gap95=124.09 ms`) | **NEW RECORD (`+1.1%–+3.4%`)** | Cold `775.28 s` (`+0.46%`), `20/20` Needle, `100.0%` Hot Cache Hit, `0/0` retr, `19/20` cold natural EOS\* |

> \* In `W6` cold wave, `19/20` lanes terminated via natural EOS while `1/20` hit the `768`-token generation cap (all `20/20` answered the 256K needle correctly).

### 1.5 Rejected Aggressive V3 Parameters (`OPT-013`, Excluded from Repository)

Isolated microbenchmarks suggested `max_work=288`, `SplitK_Q16` (`2 <= el <= 48`), `EXTEND_V3` (`el >= 49, plv >= 4096`), and `EE_IDLE_PREFILL_CHUNK_SIZE=16384`. However, paired live A/B serving falsified the combined V3 config:
- `W2`: `2,126.1 → 2,043.0 TPS` (`-3.9%`)
- `W3_fix`: `1,322.5 → 1,201.5 TPS` (`-9.1%`)
- `W5 MaxGap`: `426.6 → 994.0 ms` (`2.33×` worse due to `16384` chunk stall and $O(Q^2)$ causal prefill)
- `W6 Cold`: `771.8 → 856.7 s` (`+11.0%` slower); `W6 Hot`: `548.4 → 538.3 TPS` (`-1.8%`)

Therefore, **`OPT-013` V3 code and parameters are strictly excluded** from `EvolveEngine-Spark` (clean certified V2 defaults `max_work=192`, `idle_chunk=8192`, `el >= 256 & plv >= 8192` are preserved across all presets).

---

## 2. Preserved B3 Same-Session Paired Benchmarks (`W1–W6`, `swa_ratio=0.25`)

| Workload | Exact Input Tokens (per lane / sum) | Exact Output Budget | `b2-k4-baseline` | `b3-fp8-lossless` | `b3-int4-dynk` | `b3-int4-k6` |
|---|---|---|---:|---:|---:|---:|
| **W1** Single 12K | 1 lane: `12,269` (`L-1` hot) | 1 turn × fixed `384` (`ignore_eos=True`) | `238.02` (`st 241.98`) | **`277.08`** (`st 283.01`) | `263.12` (`st 269.12`) | `276.04` (`st 282.76`) |
| **W2** 20×12K | 20 lanes: `9,871–12,271` (sum `232,270`, hot) | 2 turns × fixed `[384, 512]` (`17,920` tok/run) | `1,871.69` (`st 2,198.78`) | `1,922.39` (`st 2,254.14`) | `2,131.96` (**`st 2,570.28`**) | **`2,136.68`** (`st 2,524.27`) |
| **W3 Fixed** | 20 lanes: `12,194–65,517` (sum `724,535`; 5 hot, 13 inc, 2 cold `61,366`) | 2 turns × fixed `384` (`15,360` tok/run) | `1,230.24` (`Gap95 102.9ms`) | `1,299.93` (`Gap95 116.8ms`) | **`1,449.14`** (`st 1,500.17`, `Gap95 106.5ms`) | `1,380.12` (`st 1,453.73`, **`Gap95 96.8ms`**) |
| **W3 Natural EOS** | Same 20 lanes + 2 followup turns | 3 turns (`60` reqs), cap `2048`, `ignore_eos=False` | `1,391.86` (`st 1,657.44`) | `1,478.69` (`st 1,830.67`) | `1,681.59` (`st 2,001.18`) | **`1,736.88`** (**`st 2,105.93`**) |
| **W4** 20×64K | 20 lanes: `50,205–65,518` (sum `1,289,667`, hot) | 1 turn × fixed `256` (`5,120` tok/run) | `801.56` (`st 938.50`) | `854.36` (`st 968.89`) | `1,203.24` (`st 1,555.91`) | **`1,243.91`** (**`st 1,638.74`**) |
| **W5** Long+Short Mix | 16 hot (`11.9K–32.7K`) + 4 cold (`98.3K–131.0K`, sum `458,638`) | Short `2×256` + Long `1×128` (`8,704` tok) | MaxGap `247.0ms`, Long P50 `33.7s` | MaxGap `245.9ms`, Long P50 `33.9s` | MaxGap `207.2ms`, Long P50 **`27.1s`** | MaxGap **`206.6ms`**, Long P50 `27.4s` |
| **W6** 20×256K | 20 lanes: `261,302–261,369` (sum `5,227,056`) | Cold: EOS cap `768`; Hot: fixed `256` (`5,120` tok) | — | — | — | Hot **`548.36`** (`560.75` on B2_K6_INT4), Cold **`771.76s`** (`~6,773 in-tok/s`), `20/20` Needle, `100%` hit |

---

## 3. Preserved B3 Three-Arm 480-Task Quality Certification (BF16 vs FP8 KV vs Pure INT4 KV)

| Metric | Stock BF16 (`Arm A`, no SD) | FP8 KV (`B2_K6_FP8_ref`) | Pure INT4 Full KV (`B2/B3 INT4-G64+FWHT`) |
|---|---:|---:|---:|
| **480-Task Overall Accuracy** (`max=4096`) | `40.83%` (`196/480`) | **`42.29%`** (`203/480`) | `42.08%` (`202/480`) |
| — `agent_tool_calling` (100) | `55.0%` | `57.0%` | `56.0%` |
| — `code_generation` (100) | `22.0%` | `22.0%` | `23.0%` |
| — `general_qa` (100) | `39.0%` | `40.0%` | `41.0%` |
| — `math_reasoning` (100) | `66.0%` | `69.0%` | `71.0%` |
| — `long_context_qa` (EN LongBench-v2, 80) | `17.50%` (`14/80`) | `18.75%` (`15/80`) | `13.75%` (`11/80`) *(recovered to `19.38%` in Phase B4)* |
| **480-Task Mean Output / Truncation / Wall** | `2,363 tok` / `35.6%` / `3,637s` | `2,240 tok` / `33.5%` / `1,674s` | `2,256 tok` / `33.1%` / **`1,257s` (`2.89×`)** |
| **ZH Long-Context 60-Task Recall / Char-F1** (`8k–128k`) | `53.56%` / `0.6878` | `55.03%` / `0.7253` | **`58.75%`** / **`0.7266`** |
| **ZH 60-Task Mean Output / Wall** | `3,468 tok` / `1,330s` (`1.00×`) | `3,465 tok` / `511s` (`2.60×`) | `3,405 tok` / **`412s` (`3.23×`)** |
| **256K Needle Retrieval** (`20 × ~261K`) | `20/20` (`100%`) | `20/20` (`100%`) | `20/20` (`100%`) |

### Statistical Caveats
1. **Paired non-inferiority (`Pure INT4 KV` vs `FP8 KV`, `N=480`)**: Observed delta is `-0.208 pp` (`31` wins vs `32` losses), with discordant rate `13.12%` under `T=0.7`, yielding two-sided 95% CI `[-3.45, +3.04] pp` and one-sided lower bound `-2.93 pp` (`INCONCLUSIVE` under a strict `1.5 pp` margin).
2. **Tier Selection Guide**:
   - **Recommended general + long-context default**: **`b4-mixed-int4-dynk`** (and **`b4-mixed-int4-k6-256k`** for 20×256K) — resolves Pure INT4's EN LongBench-v2 regression (`+7.50 pp` recovery, Greedy #1) with near-zero overhead on W2/W3/W5, `+5.0%` faster on W4, and `566.75 TPS` on W6.
   - **Strict zero Target-KV modification tier**: **`b3-fp8-lossless`** (`12k_hot TV=3e-6`, `64k_hot TV=0.0`, 100% Target weight/KV/LM-Head untouched).
   - **Legacy Pure INT4 baselines**: **`b3-int4-k6`**, **`b3-int4-dynk`**, **`b3-int4-k6-256k`** remain fully preserved bit-for-bit (`EE_INT4_SINK_TOKENS=0, EE_INT4_RECENT_TOKENS=0`).
