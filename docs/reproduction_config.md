# 推理引擎完整复现配置清单（默认 vs 修改全量对照）

> **用途**：精确记录 `EvolveEngine-Spark`（v0.4.0，含最新 Phase B4 `OPT-011` 混合精度 KV 及全部已认证 B3 FP8 / 纯 INT4 预设，基于 `SGLang 0.5.20` + 单卡 `NVIDIA GB10 SM121`）的所有推理引擎配置，**逐项标明哪些保持原版默认、哪些被我们修改、哪些是我们新增的参数及其具体值**，保证任意一台同环境 GB10 节点可直接 100% 完整复现。  
> **机器可读全量清单**：[configs/repro_manifest.json](../configs/repro_manifest.json)  
> **一键启动脚本**：[deploy/](../deploy/)

---

## 一、快速一键复现（打包方案）

在装有 [requirements-pinned.txt](../requirements-pinned.txt)（`sglang==0.5.20`、`torch==2.13.0`、`triton==3.7.1`、`flashinfer-python==0.6.18`）的 GB10 节点上，直接运行对应预设脚本即可（脚本会自动生成匹配宽度的草稿桥接目录、构建 SGLang Overlay、注入全部 `EE_*` 环境变量与启动参数）：

```bash
git clone https://github.com/Nana1mi/EvolveEngine-Spark.git
cd EvolveEngine-Spark
pip install -e .

# [B4 推荐] 混合精度 Sink-128 BF16 + Recent-256 BF16 + Body-INT4 G64 动态宽冠军（W1-W5 + EN/ZH 长文修复）
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 \
DRAFT_MODEL_PATH=/path/to/dspark-draft-dir \
bash deploy/run_b4_mixed_int4_dynk.sh

# [B4 256K 纪录档] 20×256K 全热驻留（566.75 TPS 热波纪录、20/20 Needle、100% 热命中）
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 \
DRAFT_MODEL_PATH=/path/to/dspark-draft-dir \
bash deploy/run_b4_mixed_int4_k6_256k.sh

# [B3 保守精度档] 默认 100% Target KV 无修改冠军（28L FP8 KV）
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 \
DRAFT_MODEL_PATH=/path/to/dspark-draft-dir \
bash deploy/run_b3_fp8_lossless.sh

# [B3 保留纯 INT4 档] 定宽 K=6 / 动态宽 / 20×256K（Sink=0, Recent=0 位级保留）
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 DRAFT_MODEL_PATH=/path/to/dspark-draft-dir bash deploy/run_b3_int4_k6.sh
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 DRAFT_MODEL_PATH=/path/to/dspark-draft-dir bash deploy/run_b3_int4_dynk.sh
MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8 DRAFT_MODEL_PATH=/path/to/dspark-draft-dir bash deploy/run_b3_int4_k6_256k.sh
```

> **提示**：如服务 OpenAI 兼容 `/v1/chat/completions` 接口并需要服务端解析思考与工具调用，在脚本末尾追加：`-- --reasoning-parser qwen3 --tool-call-parser spark25`。追加 `--dry-run` 可只打印最终展开的完整命令和环境变量而不启动服务。

---

## 二、第 1 层：SGLang `launch_server` 启动参数对照（原生默认 vs 修改值）

下表列出**每一条**传递给 `python -m sglang.launch_server` 的启动参数：

| 参数名 | SGLang 0.5.20 原生默认 | `b4-mixed-int4-dynk` | `b4-mixed-int4-k6-256k` | `b3-fp8-lossless` | `b3-int4-k6` | `b3-int4-dynk` | `b3-int4-k6-256k` | 状态 | 改动说明 |
|---|---|---|---|---|---|---|---|---|---|
| `--context-length` | `None`（1,048,576） | **`262144`** | **`262144`** | **`262144`** | **`262144`** | **`262144`** | **`262144`** | **修改** | 限制在 256K，避免超大位置元数据开销 |
| `--kv-cache-dtype` | `auto`（BF16） | **`fp8_e4m3`**\* | **`fp8_e4m3`**\* | **`fp8_e4m3`** | **`fp8_e4m3`**\* | **`fp8_e4m3`**\* | **`fp8_e4m3`**\* | **修改** | \*即使开启 INT4 / 混合精度 Full KV 也**必须传 `fp8_e4m3`**，使 21 层 SWA 保持 FP8，7 层 Full 由 `ee_int4_full_patcher` 接管 |
| `--swa-full-tokens-ratio` | `0.8` | **`0.16`** | **`0.12`** | **`0.25`** | **`0.25`** | **`0.25`** | **`0.12`** | **修改** | `0.16` 为 B4 通用认证值；`0.12` 为 20×256K 全热驻留专档（约 12.3M Full 槽位）；B3 保留 `0.25` |
| `--mem-fraction-static` | `auto`（~`0.88`） | **`0.80`** | **`0.80`** | **`0.77`** | **`0.77`** | **`0.77`** | **`0.80`** | **修改** | B4 认证为 `0.80`（容纳 448 MiB 精确 BF16 侧池 + V2 预填充缓冲 + OS 余量）；B3 通用档保留 `0.77` |
| `--max-running-requests` | `None`（自动） | **`20`** | **`20`** | **`20`** | **`20`** | **`20`** | **`20`** | **修改** | 对齐 20 路并发目标并控制多宽度 CUDA Graph 捕获档位 |
| `--attention-backend` | `None`（自动） | **`flashinfer`** | **`flashinfer`** | **`flashinfer`** | **`flashinfer`** | **`flashinfer`** | **`flashinfer`** | **显式锁定** | 必选：Overlay 针对 `FlashInferAttnBackend` 打补丁 |
| `--sampling-backend` | `None`（自动） | **`flashinfer`** | **`flashinfer`** | **`flashinfer`** | **`flashinfer`** | **`flashinfer`** | **`flashinfer`** | **显式锁定** | 锁定以保证与认证结果一致 |
| `--page-size` | `1` | `1` | `1` | `1` | `1` | `1` | `1` | **保持默认（须锁定）** | 必须为 `1`：自研 Triton SWA、INT4 及混合精确侧池核均按 token 粒度索引 `req_to_token` |
| `--chunked-prefill-size` | `8192` | **`1024`** | **`1024`** | **`1024`** | **`1024`** | **`1024`** | **`1024`** | **修改** | 限制有活跃 Decode 时的长文分块防断流；全空/全长时由 `EE_IDLE_PREFILL_CHUNK_SIZE=8192` 自动放大（严禁使用已淘汰的 `16384`） |
| `--enable-mixed-chunk` | `False` | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **修改** | 开启 Prefill/Decode 混合分块，配合 `EE_SKIP_MIXED_MAX_TOKENS=384` 防小补位打断 DSpark |
| `--schedule-policy` | `fcfs` | **`lpm`** | **`lpm`** | **`lpm`** | **`lpm`** | **`lpm`** | **`lpm`** | **修改** | 最长前缀优先，最大化 RadixCache 命中 |
| `--stream-interval` | `1` | `1` | `1` | `1` | `1` | `1` | `1` | **保持默认（须锁定）** | 逐验证步流式输出，确保低 Chunk Gap |
| `--decode-log-interval` | `40` | **`20`** | **`20`** | **`20`** | **`20`** | **`20`** | **`20`** | **修改** | 更细粒度打印吞吐与接受长度日志 |
| `--enable-metrics` | `False` | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **修改** | 暴露 `/metrics` 监控 KV 占用、命中率与接受长度 |
| `--speculative-algorithm` | `None` | **`DSPARK`** | **`DSPARK`** | **`DSPARK`** | **`DSPARK`** | **`DSPARK`** | **`DSPARK`** | **修改** | 开启半自回归 DSpark 投机解码 |
| `--speculative-draft-model-path` | `None` | **K=7 桥接** | **K=7 桥接** | **K=7 桥接** | **K=6 桥接** | **K=7 桥接** | **K=6 桥接** | **修改（必填）** | `config.json` 的 `block_size`/`gamma` 须等于目标 `max_spec_width`（由 `prepare_draft_width_bridge.py` 自动生成） |
| `--speculative-num-draft-tokens` | `None` | **`8`** (`K=7`) | **`8`** (`K=6` 锁宽) | **`8`** (`K=7`) | **`7`** (`K=6`) | **`8`** (`K=7`) | **`7`** (`K=6`) | **修改** | SGLang 口径为 `1 anchor + K = K + 1`；`b4-mixed-int4-k6-256k` 捕获至 `K=7` 并通过 `EE_DYNK_POLICY=fixed_6` 锁 `K=6` 同时保留 `K=0` 安全回退 |
| `--min-free-slots-delay` | `0` | **`1`** | **`1`** | **`1`** | **`1`** | **`1`** | **`1`** | **修改** | DSpark 安全槽位延迟回收 |
| `--reasoning-parser` / `--tool-call-parser` | `None` | `qwen3` / `spark25`（可选） | 同左 | 同左 | 同左 | 同左 | 同左 | **可选生产项** | 使用 `/v1/chat/completions` 时追加 |

> 其余未列出的 SGLang 参数（如 `--tp-size 1`、`--dp-size 1`、`--disable-radix-cache=False`、`--disable-cuda-graph=False` 等）**全部保持 SGLang 0.5.20 原生默认**。

---

## 三、第 2 层：运行时环境变量对照（全部 19 个 `EE_*` 变量）

以下 19 个变量均是本引擎**新增**（原生 SGLang 不存在）。表中明确区分“**显式修改并生效**”与“**保留代码内默认值**”：

### 3.1 混合精度 KV、调度与动态宽度——已显式配置（必须导出）

| 环境变量 | 代码内置默认 | `b4-mixed-int4-dynk` | `b4-mixed-int4-k6-256k` | `b3-fp8-lossless` | `b3-int4-k6` | `b3-int4-dynk` | 状态 | 作用 |
|---|---|---|---|---|---|---|---|---|
| `PYTHONPATH` | *(无)* | **`<OV>:$PYTHONPATH`** | **`<OV>:$PYTHONPATH`** | **`<OV>:$PYTHONPATH`** | **`<OV>:$PYTHONPATH`** | **`<OV>:$PYTHONPATH`** | **新增必填** | 将补丁后的 SGLang 覆盖层挂载到导入路径首位 |
| `EE_INT4_SINK_TOKENS` | `0`（回落 builder 默认） | **`128`** | **`128`** | *(不生效)* | **`0`** | **`0`** | **B4 新增开启 / B3 锁 0** | `OPT-011`：7 层 Full Attention 前 128 个 Sink token 走精确 BF16 侧池（`0` 位级兼容纯 INT4） |
| `EE_INT4_RECENT_TOKENS` | `0`（回落 builder 默认） | **`256`** | **`256`** | *(不生效)* | **`0`** | **`0`** | **B4 新增开启 / B3 锁 0** | `OPT-011`：末尾 256 个 Recent token 走精确 BF16 侧池（总计 448 MiB，CUDA Graph & RadixCache 安全） |
| `EE_HOT_SHORT_MAX_TOKENS` | `0`（关） | **`256`** | **`256`** | **`256`** | **`256`** | **`256`** | **新增并修改** | 长文分块进行中，允许插队准入的热短请求最大未命中扩展 token 数 |
| `EE_HOT_SHORT_STEP_BUDGET` | `min(256, max(64, chunk//4))` | **`256`** | **`256`** | **`256`** | **`256`** | **`256`** | **新增并锁定** | 单步热短插队总 token 预算（W5 热短 TTFT 从 18.8s 降至 ~400ms） |
| `EE_HOT_SHORT_MIN_CHUNK_RATIO` | `0.75` | **`0.75`** | **`0.75`** | **`0.75`** | **`0.75`** | **`0.75`** | **新增并锁定** | 至少保留 75% 分块预算给长文，防长请求饥饿 |
| `EE_IDLE_PREFILL_CHUNK_SIZE` | `0`（关） | **`8192`** | **`8192`** | **`8192`** | **`8192`** | **`8192`** | **新增并修改** | 无短流活跃（`running_bs==0` 或全员 `>=65536`）时自动将分块从 1024 放大至 8192（**禁止改为 16384**） |
| `EE_SKIP_MIXED_MAX_TOKENS` | `0`（关） | **`384`** | **`384`** | **`384`** | **`384`** | **`384`** | **新增并修改** | `OPT-005`：当无进行中 chunked 长文、活跃请求 `>=4` 且新批 extend `<=384` 时，走独立短 Prefill，避免打断正在运行的 DSpark 批 |
| `EE_DYNK_POLICY` | `auto` | **`auto`** | **`fixed_6`** | **`auto`** | *(不生效)* | **`auto`** | **新增并锁定** | 动态宽度模式（可选 `auto` / `bs_len` / `fixed_4` / `fixed_6` / `fixed_7`） |
| `EE_DYNK_HIGH_BS_K` | `4` | **`6`** | **`6`** | **`4`** | *(不生效)* | **`6`** | **FP8 保持 4 / INT4 改为 6** | 高并发（`bs>12, L<24K`）默认宽度；INT4 / 混合精度 Full KV 下改为 `6` |

### 3.2 Dynamic K 控制器——保持代码内默认值（无需额外修改，复现时保持默认即可）

| 环境变量 | 代码内置默认值 | 状态 | 含义 |
|---|---|---|---|
| `EE_DYNK_EMA_ALPHA` | `0.15` | **保留代码默认** | `K` 无关几何接受率 $p_{\text{eff}} = (E[\text{commit}]-1)/E[\text{commit}]$ 的 EMA 系数 |
| `EE_DYNK_LOW_BS_MAX` | `4` | **保留代码默认** | `bs <= 4` 时切 `K=7` |
| `EE_DYNK_MID_BS_MAX` | `12` | **保留代码默认** | `5 <= bs <= 12` 时切 `K=6` |
| `EE_DYNK_LONG_KV_THRESH` | `24576` | **保留代码默认** | 批均 KV `>= 24K` 时切 `K=6` |
| `EE_DYNK_HIGH_ACC_THRESH` | `0.695` | **保留代码默认** | `bs > 12` 且 `max_kv < 40960` 时，若 EMA `>= 0.695` 升至 `K=6` |
| `EE_DYNK_LOW_ACC_THRESH` | `0.18` | **保留代码默认** | EMA `< 0.18` 时降至 `K=2` |
| `EE_DYNK_COLLAPSE_ACC_THRESH` | `0.08` | **保留代码默认** | EMA `< 0.08` 时瞬退 `K=0` 普通 Decode |
| `EE_DYNK_ENABLE_K0` | `1` | **保留代码默认** | 开启有状态惩罚 / 语法约束 / 塌陷时的 `K=0` 零开销回退 |
| `EE_DYNK_K0_PROBE_INT` | `12` | **保留代码默认** | 连续 `K=0` 每 12 步探测一次 `K=2` 尝试恢复 |
| `EE_SA_CFG` / `EE_STEP_PROF` | *(未设置)* | **生产关闭** | 仅用于离线 logits 探针与 CUDA-Event 单步剖析 |

---

## 四、第 3 层：Overlay 构建开关对照（`build_stage_a_engine_overlay` 全部 26 个参数）

构建 Overlay 时（[builder.py](../src/evolveengine_spark/builder.py)），每个开关的**函数默认值**与各冠军预设的**实际取值**如下：

| 开关参数 | 函数默认 | 原版 SGLang 等效 | `b4-mixed-int4-dynk` | `b4-mixed-int4-k6-256k` | `b3-fp8-lossless` | `b3-int4-k6` | `b3-int4-dynk` | `b2-k4-baseline` | 状态 |
|---|---|---|---|---|---|---|---|---|---|
| `enable_dspark` | `True` | `False` | `True` | `True` | `True` | `True` | `True` | `True` | 开启 |
| `swa_verify_mode` | `"hybrid_rw"` | `"stock_mq"` | **`"triton_gqa_mq"`** | **`"triton_gqa_mq"`** | **`"triton_gqa_mq"`** | **`"triton_gqa_mq"`** | **`"triton_gqa_mq"`** | **`"triton_gqa_mq"`** | **修改**（21L SWA 走 `BLOCK_M=32` Triton 核） |
| `enable_fast_plan` | `True` | `False` | `True` | `True` | `True` | `True` | `True` | `True` | 开启（无同步计划） |
| `enable_fast_accept` | `True` | `False` | `True` | `True` | `True` | `True` | `True` | `True` | 开启（精确快采，-93%~96%） |
| `enable_fused_markov` | `True` | `False` | `True` | `True` | `True` | `True` | `True` | `True` | 开启（原地写回 + Philox Gumbel） |
| `enable_fp8_draft` | `False` | `False` | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **改为 True** |
| `enable_sched_patch` | `False` | `False` | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **改为 True**（热短准入 + 动态分块 + 选择性混部） |
| `enable_draft_swa_kv` | `False` | `False` | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **改为 True**（Draft KV 25.46 → 4.94 GB） |
| `enable_swa_prompt_retain` | `False` | `False` | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **改为 True**（保 20×256K 100% 热命中） |
| `enable_sm121_fp8_gemm` | `False` | `False` | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **改为 True**（SM121 混合 GEMM `M<=160`） |
| `enable_sm121_bf16_lmhead` | `False` | `False` | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **改为 True**（位精确 BF16 LM Head） |
| `enable_fused_gproj` | `False` | `False` | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **改为 True**（28L Target + 5L Draft 7-op 融合） |
| `enable_fused_gelu_fp8` | `False` | `False` | `False` | `False` | `False` | `False` | `False` | `False` | **保持 False**（实测负优化已淘汰） |
| `enable_fused_kv_store` | `False` | `False` | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **改为 True**（33 层单趟 Scale+Cast+Store） |
| `enable_triton_full_attn` | `False` | `False` | `False` | `False` | `False` | `False` | `False` | `False` | **保持 False**（FP8 走 FlashInfer；INT4 走专用核） |
| `enable_triton_draft_swa` | `False` | `False` | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | **改为 True**（5L Draft SWA 专用核） |
| `full_attn_high_bs_splits` | `16` | — | `16` *(未用)* | `16` *(未用)* | `16` *(未用)* | `16` *(未用)* | `16` *(未用)* | `16` *(未用)* | 保持默认（仅 `enable_triton_full_attn=True` 时生效） |
| `enable_int4_full_kv` | `False` | `False` | **`True`** | **`True`** | `False` | **`True`** | **`True`** | `False` | **按档位开启**（仅 7 层 Full Attention） |
| `int4_full_group_size` | `64` | — | **`64`** | **`64`** | *(未用)* | **`64`** | **`64`** | *(未用)* | INT4 档锁定 `64`（576 B/tok/层） |
| `int4_full_fwht_k` | `True` | — | **`True`** | **`True`** | *(未用)* | **`True`** | **`True`** | *(未用)* | INT4 档锁定 `True`（256 维 FWHT 旋转消离群值） |
| `int4_full_sink_tokens` | `0` | — | **`128`** | **`128`** | *(未用)* | **`0`** | **`0`** | *(未用)* | **B4 新增开关**：构建期默认 Sink BF16 保护长度（可由 `EE_INT4_SINK_TOKENS` 覆盖） |
| `int4_full_recent_tokens` | `0` | — | **`256`** | **`256`** | *(未用)* | **`0`** | **`0`** | *(未用)* | **B4 新增开关**：构建期默认 Recent BF16 保护长度（可由 `EE_INT4_RECENT_TOKENS` 覆盖） |
| `enable_dynamic_k` | `False` | `False` | **`True`** | **`True`** | **`True`** | `False` | **`True`** | `False` | **按档位开启**（多宽 CUDA Graph 动态切换） |
| `enable_draft_int4_opt` | `False` | `False` | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | `False` | **B3/B4 改为 True**（`W4A8_FP8` lm_head + 融合 INT4 Markov） |
| `enable_draft_int4_markov` | `False` | `False` | `False` | `False` | `False` | `False` | `False` | `False` | 已被 `enable_draft_int4_opt` 超集涵盖 |
| `with_probe_hooks` | `True` | `False` | **`False`** | **`False`** | **`False`** | **`False`** | **`False`** | **`False`** | **生产改为 False**（仅离线正确性门禁开启） |
| `enable_step_profiler` | `False` | `False` | `False` | `False` | `False` | `False` | `False` | `False` | **生产保持 False** |

---

## 五、第 4 层：已固化的内部内核与调度阈值（含明确排除的 V3 淘汰参数）

以下阈值已固化在 `src/evolveengine_spark/` 源码中：

1. **Phase B4 混合精度 Exact BF16 侧池（`OPT-011`）**（[ee_gb10_mixed_full_kv.py](../src/evolveengine_spark/runtime/ee_gb10_mixed_full_kv.py)）：
   - `sink_cap = 8192`、`rec_cap = 24576`，总计 `32,768` 精确 BF16 槽位 × 7 层 Full = **`448 MiB`**（占 128 GiB GB10 仅 `0.35%`）。
   - Body 分段 `[sink_tokens, lv - recent_tokens)` 零分支复用原 `_gb10_int4_full_workplanned_v2_kernel`，精确 Sink+Recent 分段写入 `sp = n_body` 由 `_gb10_int4_full_merge_kernel` 免费归约；同时全量 token 仍落盘 INT4 池，淘汰时无缝回落 INT4，100% CUDA Graph 与 RadixCache 安全。
2. **7L INT4 Full KV 物理布局与验证核**（[ee_gb10_int4_full_attn.py](../src/evolveengine_spark/runtime/ee_gb10_int4_full_attn.py)）：
   - 仅作用于 Full 层 `[3, 7, 11, 15, 19, 23, 27]`；21 层 SWA-512 保持原版 FP8。
   - `GROUP_SIZE=64`、`FWHT_K=256`、`BLOCK_M=32`、`BLOCK_N=64`、`max_work=192`、`max_sp=32`、`min_chunk_kv=512`。
3. **干净 V2 三路混合 Prefill 派发阈值**（[ee_gb10_int4_full_attn.py](../src/evolveengine_spark/runtime/ee_gb10_int4_full_attn.py#L668-L690) & [ee_gb10_mixed_full_kv.py](../src/evolveengine_spark/runtime/ee_gb10_mixed_full_kv.py#L656-L690)）：
   - **重预填充块**：`el >= 256` 且 `plv >= 8192` → 批量解量化至复用 BF16 缓冲（混合精度模式下自动替换精确 Sink+Recent Tile）+ FlashInfer FA2；
   - **混部 Decode**：`el == 1`（且存在 `plv >= 8192`）→ 打包进单次 48-SM 均衡 Split-K + base-2 LSE 核；
   - **其余短块**：单次并行 Triton `varlen_extend`（`BLOCK_Q=8, BLOCK_N=64`）。
4. **已实机证伪并明确排除的激进 V3 参数（`OPT-013`）**：
   - 本仓库**未合入且严禁启用** `EE_INT4_EXTEND_V3=1`（`el>=49, plv>=4096` 串行解量化及 `2<=el<=48` `SplitK_Q16`）、`max_work=288` 及 `EE_IDLE_PREFILL_CHUNK_SIZE=16384`。该组参数在实机混部配对测试中导致 `W2 -3.9%`、`W3_fix -9.1%`、`W5 MaxGap 426.6 → 994.0 ms`（恶化 `2.33×`）、`W6 Cold 771.8 → 856.7 s`、`W6 Hot 548.4 → 538.3 TPS`。
5. **Dynamic K 多宽度 CUDA Graph 档位与异构保护**（[ee_dynamic_k.py](../src/evolveengine_spark/runtime/ee_dynamic_k.py)）：
   - Target 预捕获宽度：`{8, 7, 5, 3, 1}`；Draft 预捕获宽度：`{7, 6, 4, 2}`。
   - 异构长尾保护：当 `bs > 12`、`mean_kv < 24576` 且 `max_kv >= 32768` 时强制回落 `K=4` 保护流式 `Gap95 < 120 ms`。
6. **SM121 混合算子派发界限与调度补丁内置条件**：
   - FP8 GEMM 与 BF16 LM Head：`1 <= M <= 160` 走自研 L2-Swizzled Triton 核，`M > 160` 自动回落 CUTLASS / cuBLASLt。
   - 全长判定阈值：`seq_len >= 65536` 触发 `EE_IDLE_PREFILL_CHUNK_SIZE=8192`；选择性跳过 Mixed-Chunk 的最小运行并发：`len(running_batch.reqs) >= 4`。

---

## 六、请求侧冻结采样配置与资产校验（复现精度与吞吐必备）

要复现 [benchmarks_b3.md](benchmarks_b3.md) 中的实测吞吐与质量，客户端请求与模型资产须匹配：
- **Target 模型**：`XHToken/Spark-X2.6-1.7B-FP8`（rev `6370856b715710e3439b98f1fc74afc457c9c92f`），Target 权重与 Target LM Head **100% 未修改**。
- **Draft 模型**：认证成绩使用 `StageB_LoRA_3k_r8` DSpark 权重；如使用官方 `XHToken/Spark-X2.6-1.7B-DSpark-GGUF` 转换出的标准桥接权重，全部引擎脚本与内核完全兼容，仅 `tok/verify` 与端到端吞吐略低几个百分点。
- **显式 7 项采样参数**（[configs/sampling_prod_frozen.json](../configs/sampling_prod_frozen.json)）：
  `temperature=0.7, top_p=0.95, top_k=-1, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0`，且模板开启 `enable_thinking=true`。
