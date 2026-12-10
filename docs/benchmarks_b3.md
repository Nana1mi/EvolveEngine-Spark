# Audited B3 Benchmarks & Three-Arm Quality Certification

All numbers below are audited directly from same-session paired certification runs on single-GPU NVIDIA GB10 (SM121 / 48 SM / 128 GiB LPDDR5X / 241 GB/s STREAM), with frozen production sampling:
`temperature=0.7, top_p=0.95, top_k=-1, min_p=0.0, penalties=1.0/0/0, enable_thinking=True`.

> **Important Scope Notice**: All benchmarks were executed on `baseline_cert` splits (`dev` / `baseline_cert` only; `final_holdout_sealed` remained untouched).

---

## 1. Serving Throughput & Streaming Latency (`W1–W6`, Same-Session Paired)

| Workload | Exact Input Tokens (per lane / sum) | Exact Output Budget | `B2_K4_ref` | `b3-fp8-lossless` | `b3-int4-dynk` | `b3-int4-k6` |
|---|---|---|---:|---:|---:|---:|
| **W1** Single 12K | 1 lane: `12,269` (`L-1` hot) | 1 turn × fixed `384` (`ignore_eos=True`) | `238.02` (`st 241.98`) | **`277.08`** (`st 283.01`) | `263.12` (`st 269.12`) | `276.04` (`st 282.76`) |
| **W2** 20×12K | 20 lanes: `9,871–12,271` (sum `232,270`, hot) | 2 turns × fixed `[384, 512]` (`17,920` tok/run) | `1,871.69` (`st 2,198.78`) | `1,922.39` (`st 2,254.14`) | `2,131.96` (**`st 2,570.28`**) | **`2,136.68`** (`st 2,524.27`) |
| **W3 Fixed** | 20 lanes: `12,194–65,517` (sum `724,535`; 5 hot, 13 inc, 2 cold `61,366`) | 2 turns × fixed `384` (`15,360` tok/run) | `1,230.24` (`Gap95 102.9ms`) | `1,299.93` (`Gap95 116.8ms`) | **`1,449.14`** (`st 1,500.17`, `Gap95 106.5ms`) | `1,380.12` (`st 1,453.73`, **`Gap95 96.8ms`**) |
| **W3 Natural EOS** | Same 20 lanes + 2 followup turns | 3 turns (`60` reqs), cap `2048`, `ignore_eos=False` | `1,391.86` (`st 1,657.44`) | `1,478.69` (`st 1,830.67`) | `1,681.59` (`st 2,001.18`) | **`1,736.88`** (**`st 2,105.93`**) |
| **W4** 20×64K | 20 lanes: `50,205–65,518` (sum `1,289,667`, hot) | 1 turn × fixed `256` (`5,120` tok/run) | `801.56` (`st 938.50`) | `854.36` (`st 968.89`) | `1,203.24` (`st 1,555.91`) | **`1,243.91`** (**`st 1,638.74`**) |
| **W5** Long+Short Mix | 16 hot (`11.9K–32.7K`) + 4 cold (`98.3K–131.0K`, sum `458,638`) | Short `2×256` + Long `1×128` (`8,704` tok) | MaxGap `247.0ms`, Long P50 `33.7s` | MaxGap `245.9ms`, Long P50 `33.9s` | MaxGap `207.2ms`, Long P50 **`27.1s`** | MaxGap **`206.6ms`**, Long P50 `27.4s` |
| **W6** 20×256K | 20 lanes: `261,302–261,369` (sum `5,227,056`) | Cold: EOS cap `768`; Hot: fixed `256` (`5,120` tok) | — | — | — | Hot **`548.36`** (`560.75` on B2_K6_INT4), Cold **`771.76s`** (`~6,773 in-tok/s`), `20/20` Needle, `100%` hit |

---

## 2. Three-Arm Quality Comparison (BF16 vs FP8 KV vs 7L INT4 KV)

| Metric | Stock BF16 (`Arm A`, no SD) | FP8 KV (`B2_K6_FP8_ref`) | INT4 Full KV (`B2/B3 INT4-G64+FWHT`) |
|---|---:|---:|---:|
| **480-Task Overall Accuracy** (`max=4096`) | `40.83%` (`196/480`) | **`42.29%`** (`203/480`) | `42.08%` (`202/480`) |
| — `agent_tool_calling` (100) | `55.0%` | `57.0%` | `56.0%` |
| — `code_generation` (100) | `22.0%` | `22.0%` | `23.0%` |
| — `general_qa` (100) | `39.0%` | `40.0%` | `41.0%` |
| — `math_reasoning` (100) | `66.0%` | `69.0%` | `71.0%` |
| — `long_context_qa` (EN LongBench-v2, 80) | `17.50%` (`14/80`) | `18.75%` (`15/80`) | `13.75%` (`11/80`) |
| **480-Task Mean Output / Truncation / Wall** | `2,363 tok` / `35.6%` / `3,637s` | `2,240 tok` / `33.5%` / `1,674s` | `2,256 tok` / `33.1%` / **`1,257s` (`2.89×`)** |
| **ZH Long-Context 60-Task Recall / Char-F1** (`8k–128k`) | `53.56%` / `0.6878` | `55.03%` / `0.7253` | **`58.75%`** / **`0.7266`** |
| **ZH 60-Task Mean Output / Wall** | `3,468 tok` / `1,330s` (`1.00×`) | `3,465 tok` / `511s` (`2.60×`) | `3,405 tok` / **`412s` (`3.23×`)** |
| **256K Needle Retrieval** (`20 × ~261K`) | `20/20` (`100%`) | `20/20` (`100%`) | `20/20` (`100%`) |

### Statistical Caveats
1. **Paired non-inferiority (`INT4 KV` vs `FP8 KV`, `N=480`)**: Observed delta is `-0.208 pp` (`31` wins vs `32` losses), with discordant rate `13.12%` under `T=0.7`, yielding two-sided 95% CI `[-3.45, +3.04] pp` and one-sided lower bound `-2.93 pp`. Under a strict `1.5 pp` margin, this is honestly classified as **`INCONCLUSIVE`** (not yet statistically proven lossless; ~3,609 items needed for 80% power).
2. **English LongBench-v2 (`N=80`)**: High stochastic variance at `T=0.7` (two runs of the same FP8 KV baseline varied by `5.0 pp` on this 80-item slice), while ZH 64K/128K (`0.79/0.50`), 256K Needle (`20/20`), and 131K-vocab `64k_hot TV=0.0` showed zero degradation.
3. **Default lossless tier**: When strict zero Target-KV modification is required, use **`b3-fp8-lossless`** (`12k_hot TV=3e-6`, `64k_hot TV=0.0`, 100% Target weight/KV/LM-Head untouched).
