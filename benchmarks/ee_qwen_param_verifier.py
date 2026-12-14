"""
Parameterized Qwen2.5 (3B G=8, 7B G=7, arbitrary H_Q/H_KV/D/L) Batched Speculative
Sparse Verification Engine — Phase B11 Scientific Strengthening.

Key engineering features:
  1. Architecture-parameterized Triton kernels supporting non-power-of-2 GQA ratios
     (e.g., Qwen2.5-7B-Instruct: L=28, H_Q=28, H_KV=4, G=7 -> GQA_PAD=8 with exact
     g < GQA masking before max_g/mean_g reductions).
  2. Vocabulary alignment between target and draft models (e.g., Qwen2.5-7B V=152064
     vs Qwen2.5-0.5B V=151936 via zero-padding draft probabilities to V_align).
  3. Fair, fully optimized Stage-1 scoring baselines inside the EXACT same fused Triton
     pipeline (eliminating any PyTorch FP32 vs Triton BF16-TC implementation gap):
       - aggq_raw_anchor / aggq_raw_mean : Pre-aggregated query linear mean (1 dot/blk)
       - fused_raw_maxg_anchor / mean    : Same fused Triton BF16-TC max_g, uncalibrated
       - fused_cos_maxg_anchor / mean    : Same fused Triton BF16-TC max_g, L2 cosine norm
       - sampled_z_anchor / mean / a75   : Ours (post-FP8 u_mean + S=128 sampled-moment Z)
       - exact_z_anchor / mean           : Full-M exact Z-score oracle reference
       - ssv_merged_bf16tc               : Zero-truncation SSV-Merged with BF16-TC scoring
       - legacy_fp32_raw_mean            : Diagnostic reference reproducing pre-B11 FP32 bmm
  4. CUDA-Graphed all-accept (n_acc == K) Draft KV backfill via a single replay of the
     static 24-layer Draft CUDA Graph on draft_ids[:, K-1] at d_lens + K (paired A/B toggle
     against eager backfill and no-backfill).
  5. Both CUDA-Graphed fixed-length multi-step E2E benchmarking AND variable-length
     shared-prefill speculative decoding for unified task-level long-context quality suites.
"""
from __future__ import annotations

import gc
import gzip
import hashlib
import json
import math
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# ==============================================================================
# 0. Helpers: Power-of-2 padding, RoPE, Top-P, Split-K Merge, YaRN Loader
# ==============================================================================
@torch.no_grad()
def measure_stream_bw(dev: torch.device, gib: float = 1.0, iters: int = 30) -> dict[str, Any]:
    """Measure sustained GPU global memory copy bandwidth (STREAM copy, GB/s)."""
    n_bytes = int(gib * (1024 ** 3))
    n_el = max(1024, n_bytes // 4)
    a = torch.empty(n_el, dtype=torch.float32, device=dev)
    b = torch.empty(n_el, dtype=torch.float32, device=dev)
    a.fill_(1.0)
    for _ in range(5):
        b.copy_(a)
    torch.cuda.synchronize()
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(iters):
        b.copy_(a)
    t1.record()
    torch.cuda.synchronize()
    ms = t0.elapsed_time(t1) / max(1, iters)
    bw_gbs = (2.0 * n_el * 4.0) / (ms * 1e-3) / 1e9
    del a, b
    torch.cuda.empty_cache()
    return {"copy_gib": round(gib, 2), "ms_per_iter": round(ms, 3), "stream_copy_gbs": round(bw_gbs, 1)}


def query_gpu_telemetry() -> dict[str, Any]:
    """Query GPU clocks, power draw/limit, and driver via nvidia-smi (best-effort)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,clocks.current.sm,clocks.max.sm,clocks.current.memory,clocks.max.memory,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode("utf-8", errors="ignore").strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        keys = ["name", "driver", "sm_mhz", "sm_max_mhz", "mem_mhz", "mem_max_mhz", "power_w", "power_limit_w"]
        return {k: parts[i] if i < len(parts) else "N/A" for i, k in enumerate(keys)}
    except Exception as e:
        return {"error": str(e)}


def load_real_prompt_pool(prompt_path: str | Path, max_prompts: int = 40) -> tuple[list[str], dict[str, Any]]:
    """Unified loader for BOTH .jsonl(.gz) banks and .json(.gz) {'prompts': [...]} pools.
    Logs SHA-256 and raises RuntimeError if an explicit file exists but yields 0 prompts!
    """
    p = Path(prompt_path)
    if not p.exists():
        raise FileNotFoundError(f"Prompt file not found (refusing silent fallback): {p}")
    raw_bytes = p.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()[:16]
    opener = gzip.open if p.suffix == ".gz" else open
    txts: list[str] = []
    with opener(p, "rt", encoding="utf-8") as f:
        head = f.read(2)
        f.seek(0)
        if head.startswith("{"):
            first_line = f.readline()
            try:
                obj0 = json.loads(first_line)
                if isinstance(obj0, dict) and isinstance(obj0.get("prompts"), list):
                    txts = [str(x) for x in obj0["prompts"][:max_prompts] if str(x).strip()]
                else:
                    f.seek(0)
                    for line in f:
                        if not line.strip():
                            continue
                        obj = json.loads(line)
                        if "messages" in obj and isinstance(obj["messages"], list) and obj["messages"]:
                            txts.append(str(obj["messages"][-1].get("content", "")))
                        elif "prompt" in obj:
                            txts.append(str(obj["prompt"]))
                        elif "text" in obj:
                            txts.append(str(obj["text"]))
                        if len(txts) >= max_prompts:
                            break
            except json.JSONDecodeError:
                f.seek(0)
                obj = json.load(f)
                if isinstance(obj, dict) and isinstance(obj.get("prompts"), list):
                    txts = [str(x) for x in obj["prompts"][:max_prompts] if str(x).strip()]
                elif isinstance(obj, list):
                    txts = [str(x) for x in obj[:max_prompts] if str(x).strip()]
    if not txts:
        raise RuntimeError(f"Loaded 0 prompts from {p} — refusing silent synthetic fallback!")
    return txts, {"path_name": p.name, "sha256_16": sha256, "n_prompts_loaded": len(txts), "is_fallback": False}


def next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


@torch.no_grad()
def filter_top_p(logits: torch.Tensor, temp: float = 0.7, top_p: float = 0.95) -> torch.Tensor:
    x = logits.float() / max(1e-6, float(temp))
    probs = torch.softmax(x, dim=-1)
    if top_p >= 0.9999:
        return probs
    s_probs, s_idx = torch.sort(probs, dim=-1, descending=True)
    csum = torch.cumsum(s_probs, dim=-1)
    keep = (csum - s_probs) <= top_p
    keep[..., 0] = True
    s_probs = s_probs * keep.float()
    s_probs = s_probs / s_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    out = torch.zeros_like(probs)
    out.scatter_(-1, s_idx, s_probs)
    return out


def compute_skive_inspired_layer_budgets(
    layer_weights: list[float], total_k: int, k_min: int, k_max: int
) -> list[int]:
    n = len(layer_weights)
    w = [max(0.05, float(x)) for x in layer_weights]
    ks = [int(k_min)] * n
    rem = int(total_k) - sum(ks)
    while rem > 0:
        best_l = -1
        best_gain = -1.0
        for li in range(n):
            if ks[li] >= k_max:
                continue
            gain = w[li] * (math.log(1.0 + (ks[li] + 1) / 8.0) - math.log(1.0 + ks[li] / 8.0))
            if gain > best_gain:
                best_gain = gain
                best_l = li
        if best_l < 0:
            break
        ks[best_l] += 1
        rem -= 1
    return ks


@torch.no_grad()
def merge_splits(mid_o: torch.Tensor, mid_lse: torch.Tensor) -> torch.Tensor:
    m_max = mid_lse.amax(dim=2, keepdim=True)
    w = torch.exp2(mid_lse - m_max)
    w_sum = w.sum(dim=2, keepdim=True).clamp_min(1e-12)
    return (mid_o * (w / w_sum).unsqueeze(-1)).sum(dim=2).to(torch.bfloat16)


def choose_n_split(B: int, H_KV: int, n_sms: int, min_blks_per_split: int = 2, k_blocks: int = 128) -> int:
    target_ctas = max(128, n_sms * 2)
    ns = (target_ctas + B * H_KV - 1) // max(1, B * H_KV)
    max_s = max(1, min(64, max(1, k_blocks) // max(1, min_blks_per_split)))
    return int(min(64, max(4, min(max_s, ns))))


def load_qwen_pair(
    target_path: str | Path,
    draft_path: str | Path,
    device: torch.device,
    yarn_128k: bool = True,
):
    """Load target + draft Qwen2.5 models with clean transformers 4.x/5.x YaRN 128K support."""
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    t_path = str(target_path)
    d_path = str(draft_path)
    tok = AutoTokenizer.from_pretrained(t_path)
    t_cfg = AutoConfig.from_pretrained(t_path)
    if yarn_128k:
        orig_max = int(getattr(t_cfg, "max_position_embeddings", 32768))
        if orig_max < 131072:
            yarn_cfg = {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": orig_max,
            }
            if hasattr(t_cfg, "rope_parameters") and t_cfg.rope_parameters is not None:
                rp = dict(t_cfg.rope_parameters)
                rp.update(yarn_cfg)
                rp["rope_theta"] = float(rp.get("rope_theta") or getattr(t_cfg, "rope_theta", 1000000.0))
                t_cfg.rope_parameters = rp
            else:
                t_cfg.rope_scaling = yarn_cfg
            t_cfg.max_position_embeddings = 131072
    tf_major = int(transformers.__version__.split(".")[0])
    dtype_kw = {"dtype": torch.bfloat16} if tf_major >= 5 else {"torch_dtype": torch.bfloat16}
    target = AutoModelForCausalLM.from_pretrained(t_path, config=t_cfg, **dtype_kw).to(device).eval()
    draft = AutoModelForCausalLM.from_pretrained(d_path, **dtype_kw).to(device).eval()
    return tok, target, draft


@torch.no_grad()
def time_cudagraph(fn, warmup: int = 3, reps: int = 10, pool=None) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=pool):
        fn()
    torch.cuda.synchronize()

    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    vals = []
    for _ in range(reps):
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        vals.append(e0.elapsed_time(e1))
    g.reset()
    del g
    gc.collect()
    torch.cuda.empty_cache()
    return statistics.median(vals)


# ==============================================================================
# 1. Parameterized Triton Kernels (Supports Non-Power-of-2 GQA e.g. G=7!)
# ==============================================================================
@triton.jit
def _qwen_chunked_causal_flash_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    Q_START, Q_LEN, KV_LEN, SM_SCALE,
    stride_qh, stride_qq, stride_kh, stride_kl, stride_oh, stride_oq,
    GQA: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    h_kv = pid_h // GQA
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < Q_LEN
    q_abs = Q_START + offs_m
    offs_d = tl.arange(0, D)

    q = tl.load(
        Q_ptr + pid_h * stride_qh + offs_m[:, None] * stride_qq + offs_d[None, :],
        mask=mask_m[:, None], other=0.0,
    )
    scale_log2 = SM_SCALE * 1.4426950408889634
    m_i = tl.full((BLOCK_M,), -1e9, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

    max_kv = tl.minimum(KV_LEN, Q_START + (pid_m + 1) * BLOCK_M)
    kb_base = K_ptr + h_kv * stride_kh
    vb_base = V_ptr + h_kv * stride_kh
    offs_n_base = tl.arange(0, BLOCK_N)

    full_end = Q_START + pid_m * BLOCK_M
    n_pos = 0
    while n_pos + BLOCK_N <= full_end:
        offs_n = n_pos + offs_n_base
        k = tl.load(kb_base + offs_n[:, None] * stride_kl + offs_d[None, :])
        v = tl.load(vb_base + offs_n[:, None] * stride_kl + offs_d[None, :])
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
        m_i = m_ij
        n_pos += BLOCK_N

    while n_pos < max_kv:
        offs_n = n_pos + offs_n_base
        vm = offs_n < KV_LEN
        k = tl.load(kb_base + offs_n[:, None] * stride_kl + offs_d[None, :], mask=vm[:, None], other=0.0)
        v = tl.load(vb_base + offs_n[:, None] * stride_kl + offs_d[None, :], mask=vm[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
        causal = offs_n[None, :] <= q_abs[:, None]
        qk = tl.where(vm[None, :] & causal, qk, -1e9)
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
        m_i = m_ij
        n_pos += BLOCK_N

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out = (acc * inv_l[:, None]).to(tl.bfloat16)
    tl.store(O_ptr + pid_h * stride_oh + offs_m[:, None] * stride_oq + offs_d[None, :], out, mask=mask_m[:, None])


@torch.no_grad()
def triton_chunked_causal_gqa_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, q_start: int) -> torch.Tensor:
    _, h_q, sc, d = q.shape
    h_kv, kv_len = k.shape[1], k.shape[2]
    gqa = h_q // h_kv
    q2, k2, v2 = q[0].contiguous(), k[0].contiguous(), v[0].contiguous()
    out = torch.empty_like(q2)
    _qwen_chunked_causal_flash_kernel[(triton.cdiv(sc, 64), h_q)](
        q2, k2, v2, out, q_start, sc, kv_len, 1.0 / math.sqrt(d),
        q2.stride(0), q2.stride(1), k2.stride(0), k2.stride(1), out.stride(0), out.stride(1),
        GQA=gqa, D=d, BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=2,
    )
    return out.unsqueeze(0)


@triton.jit
def _qwen_stage1_aggq_raw_kernel(
    QA_VEC_ptr, QB_VEC_ptr, SA_ptr, SB_ptr, OUT_ptr,
    M,
    stride_qvb, stride_qvh,
    stride_sb, stride_sh, stride_sm,
    stride_ob, stride_oh,
    H_KV: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, HAS_B: tl.constexpr,
):
    """Fused single-pass pre-aggregated query linear mean scoring:
    s_bar(m) = q_bar^T mu_m + (alpha |q|_bar)^T r_m.
    Zero score-matrix materialization, single vector-matrix pass over summaries!
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H_KV
    h = pid_bh % H_KV
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_d = tl.arange(0, D)

    qa = tl.load(QA_VEC_ptr + b * stride_qvb + h * stride_qvh + offs_d).to(tl.float32)
    sa = tl.load(
        SA_ptr + b * stride_sb + h * stride_sh + offs_m[:, None] * stride_sm + offs_d[None, :],
        mask=mask_m[:, None], other=0.0,
    ).to(tl.float32)
    acc = tl.sum(sa * qa[None, :], axis=1)
    if HAS_B:
        qb = tl.load(QB_VEC_ptr + b * stride_qvb + h * stride_qvh + offs_d).to(tl.float32)
        sb = tl.load(
            SB_ptr + b * stride_sb + h * stride_sh + offs_m[:, None] * stride_sm + offs_d[None, :],
            mask=mask_m[:, None], other=0.0,
        ).to(tl.float32)
        acc += tl.sum(sb * qb[None, :], axis=1)
    acc = tl.where(mask_m, acc, -1e9)
    tl.store(OUT_ptr + b * stride_ob + h * stride_oh + offs_m, acc, mask=mask_m)


@triton.jit
def _qwen_stage1_score_pool_param_kernel(
    QA_ptr, QB_ptr, UMA_ptr, UMB_ptr, SA_ptr, SB_ptr, W_ptr, OUT_ptr,
    M,
    stride_qb, stride_qh, stride_qm,
    stride_sb, stride_sh, stride_sm,
    stride_ob, stride_oh,
    H_KV: tl.constexpr,
    Q_EFF: tl.constexpr,
    QL_PAD: tl.constexpr,
    GQA: tl.constexpr,
    GQA_PAD: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_B: tl.constexpr,
    USE_CENTER: tl.constexpr,
    POOL_G_MAX: tl.constexpr,
):
    """Unified parameterized BF16-TC Stage-1 kernel for Fused-Raw-MaxG, Fused-Cosine-MaxG,
    and Sampled-Z (both Anchor fast-tile QL_PAD=2 and Multi-Slot QL_PAD=8).
    Handles arbitrary non-power-of-2 GQA via exact g < GQA masking before max_g/mean_g!
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H_KV
    h = pid_bh % H_KV
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_d = tl.arange(0, D)

    sa_raw = tl.load(
        SA_ptr + b * stride_sb + h * stride_sh + offs_m[:, None] * stride_sm + offs_d[None, :],
        mask=mask_m[:, None], other=0.0,
    ).to(tl.float32)
    if USE_CENTER:
        um_a = tl.load(UMA_ptr + (b * H_KV + h) * D + offs_d).to(tl.float32)
        sa_bf = (sa_raw - um_a[None, :]).to(tl.bfloat16)
    else:
        sa_bf = sa_raw.to(tl.bfloat16)

    if HAS_B:
        sb_raw = tl.load(
            SB_ptr + b * stride_sb + h * stride_sh + offs_m[:, None] * stride_sm + offs_d[None, :],
            mask=mask_m[:, None], other=0.0,
        ).to(tl.float32)
        if USE_CENTER:
            um_b = tl.load(UMB_ptr + (b * H_KV + h) * D + offs_d).to(tl.float32)
            sb_bf = (sb_raw - um_b[None, :]).to(tl.bfloat16)
        else:
            sb_bf = sb_raw.to(tl.bfloat16)

    QG_PAD: tl.constexpr = QL_PAD * GQA_PAD
    offs_qg = tl.arange(0, QG_PAD)
    qa = tl.load(QA_ptr + b * stride_qb + h * stride_qh + offs_qg[:, None] * stride_qm + offs_d[None, :])
    scores = tl.dot(qa, tl.trans(sa_bf), out_dtype=tl.float32)
    if HAS_B:
        qb = tl.load(QB_ptr + b * stride_qb + h * stride_qh + offs_qg[:, None] * stride_qm + offs_d[None, :])
        scores += tl.dot(qb, tl.trans(sb_bf), out_dtype=tl.float32)

    sc_3d = tl.reshape(scores, (QL_PAD, GQA_PAD, BLOCK_M))
    offs_g = tl.arange(0, GQA_PAD)
    g_valid = offs_g < GQA
    if POOL_G_MAX:
        sc_3d = tl.where(g_valid[None, :, None], sc_3d, -1e9)
        sc_gqa = tl.max(sc_3d, axis=1)
    else:
        sc_3d = tl.where(g_valid[None, :, None], sc_3d, 0.0)
        sc_gqa = tl.sum(sc_3d, axis=1) * (1.0 / GQA)

    offs_q = tl.arange(0, QL_PAD)
    wq = tl.load(W_ptr + offs_q, mask=offs_q < Q_EFF, other=0.0)
    pooled = tl.sum(sc_gqa * wq[:, None], axis=0)
    pooled = tl.where(mask_m, pooled, -1e9)
    tl.store(OUT_ptr + b * stride_ob + h * stride_oh + offs_m, pooled, mask=mask_m)


@triton.jit
def _qwen_stage3_dynlen_gather_param_kernel(
    Q_ptr, K_ptr, V_ptr, SEL_ptr, LPREV_ptr, MID_O_ptr, MID_LSE_ptr,
    BODY_LO, BODY_HI, K_SEL, SM_SCALE,
    stride_qb, stride_qh, stride_qq, stride_qg,
    stride_kb, stride_kh, stride_kl,
    stride_sb, stride_sh,
    stride_ob, stride_oh, stride_os, stride_oq, stride_og,
    stride_lb, stride_lh, stride_ls, stride_lq,
    H_KV: tl.constexpr, N_SPLIT: tl.constexpr, Q_LEN: tl.constexpr,
    GQA: tl.constexpr, QG_PAD: tl.constexpr, D: tl.constexpr, B_BLK: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H_KV
    h = pid_bh % H_KV

    l_prev = tl.load(LPREV_ptr + b)
    blks_per_s = (K_SEL + N_SPLIT - 1) // N_SPLIT
    s_lo = pid_s * blks_per_s
    s_hi = tl.minimum(K_SEL, s_lo + blks_per_s)

    offs_qg = tl.arange(0, QG_PAD)
    mask_qg = offs_qg < (Q_LEN * GQA)
    offs_q_idx = offs_qg // GQA
    offs_g_idx = offs_qg % GQA
    offs_d = tl.arange(0, D)

    q = tl.load(
        Q_ptr + b * stride_qb + h * stride_qh + offs_q_idx[:, None] * stride_qq + offs_g_idx[:, None] * stride_qg + offs_d[None, :],
        mask=mask_qg[:, None], other=0.0,
    )
    scale_log2 = SM_SCALE * 1.4426950408889634
    m_i = tl.full((QG_PAD,), -1e9, dtype=tl.float32)
    l_i = tl.zeros((QG_PAD,), dtype=tl.float32)
    acc = tl.zeros((QG_PAD, D), dtype=tl.float32)

    offs_t = tl.arange(0, B_BLK).to(tl.int64)
    b64 = b.to(tl.int64)
    h64 = h.to(tl.int64)
    kb_base = K_ptr + b64 * stride_kb + h64 * stride_kh
    vb_base = V_ptr + b64 * stride_kb + h64 * stride_kh

    for bi in range(s_lo, s_hi):
        blk_id = tl.load(SEL_ptr + b64 * stride_sb + h64 * stride_sh + bi).to(tl.int64)
        t_pos = BODY_LO + blk_id * B_BLK + offs_t
        k = tl.load(kb_base + t_pos[:, None] * stride_kl + offs_d[None, :])
        v = tl.load(vb_base + t_pos[:, None] * stride_kl + offs_d[None, :])
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
        m_i = m_ij

    if pid_s == 0:
        n_sink_b = (BODY_LO + B_BLK - 1) // B_BLK
        for sb in range(0, n_sink_b):
            t_pos = sb * B_BLK + offs_t
            vm = t_pos < BODY_LO
            k = tl.load(kb_base + t_pos[:, None] * stride_kl + offs_d[None, :], mask=vm[:, None], other=0.0)
            v = tl.load(vb_base + t_pos[:, None] * stride_kl + offs_d[None, :], mask=vm[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
            qk = tl.where(vm[None, :], qk, -1e9)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
            m_i = m_ij

        total_end = l_prev + Q_LEN
        tail_len = total_end - BODY_HI
        n_tail_b = (tail_len + B_BLK - 1) // B_BLK
        q_abs_pos = l_prev + offs_q_idx
        for tb in range(0, n_tail_b):
            t_pos = BODY_HI + tb * B_BLK + offs_t
            vm = t_pos < total_end
            k = tl.load(kb_base + t_pos[:, None] * stride_kl + offs_d[None, :], mask=vm[:, None], other=0.0)
            v = tl.load(vb_base + t_pos[:, None] * stride_kl + offs_d[None, :], mask=vm[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
            causal = t_pos[None, :] <= q_abs_pos[:, None]
            qk = tl.where(vm[None, :] & causal, qk, -1e9)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
            m_i = m_ij

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    o_split = acc * inv_l[:, None]
    lse_split = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), -1e9)
    tl.store(
        MID_O_ptr + b * stride_ob + h * stride_oh + pid_s * stride_os + offs_q_idx[:, None] * stride_oq + offs_g_idx[:, None] * stride_og + offs_d[None, :],
        o_split, mask=mask_qg[:, None],
    )
    tl.store(
        MID_LSE_ptr + b * stride_lb + h * stride_lh + pid_s * stride_ls + offs_q_idx * stride_lq + offs_g_idx,
        lse_split, mask=mask_qg,
    )


@triton.jit
def _qwen_ssv_merged_masked_gather_param_kernel(
    Q_ptr, K_ptr, V_ptr, U_IDX_ptr, U_MASK_ptr, U_LEN_ptr, LPREV_ptr, MID_O_ptr, MID_LSE_ptr,
    BODY_LO, BODY_HI, U_CAP, SM_SCALE,
    stride_qb, stride_qh, stride_qq, stride_qg,
    stride_kb, stride_kh, stride_kl,
    stride_ub, stride_uh,
    stride_ob, stride_oh, stride_os, stride_oq, stride_og,
    stride_lb, stride_lh, stride_ls, stride_lq,
    H_KV: tl.constexpr, N_SPLIT: tl.constexpr, Q_LEN: tl.constexpr,
    GQA: tl.constexpr, QG_PAD: tl.constexpr, D: tl.constexpr, B_BLK: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H_KV
    h = pid_bh % H_KV

    l_prev = tl.load(LPREV_ptr + b)
    u_len = tl.minimum(U_CAP, tl.load(U_LEN_ptr + b * H_KV + h))
    blks_per_s = (u_len + N_SPLIT - 1) // N_SPLIT
    s_lo = pid_s * blks_per_s
    s_hi = tl.minimum(u_len, s_lo + blks_per_s)

    offs_qg = tl.arange(0, QG_PAD)
    mask_qg = offs_qg < (Q_LEN * GQA)
    offs_q_idx = offs_qg // GQA
    offs_g_idx = offs_qg % GQA
    offs_d = tl.arange(0, D)
    qg_bit = tl.full((QG_PAD,), 1, dtype=tl.int64) << offs_qg.to(tl.int64)

    q = tl.load(
        Q_ptr + b * stride_qb + h * stride_qh + offs_q_idx[:, None] * stride_qq + offs_g_idx[:, None] * stride_qg + offs_d[None, :],
        mask=mask_qg[:, None], other=0.0,
    )
    scale_log2 = SM_SCALE * 1.4426950408889634
    m_i = tl.full((QG_PAD,), -1e9, dtype=tl.float32)
    l_i = tl.zeros((QG_PAD,), dtype=tl.float32)
    acc = tl.zeros((QG_PAD, D), dtype=tl.float32)

    offs_t = tl.arange(0, B_BLK).to(tl.int64)
    b64 = b.to(tl.int64)
    h64 = h.to(tl.int64)
    kb_base = K_ptr + b64 * stride_kb + h64 * stride_kh
    vb_base = V_ptr + b64 * stride_kb + h64 * stride_kh

    for bi in range(s_lo, s_hi):
        blk_id = tl.load(U_IDX_ptr + b64 * stride_ub + h64 * stride_uh + bi).to(tl.int64)
        b_mask64 = tl.load(U_MASK_ptr + b64 * stride_ub + h64 * stride_uh + bi)
        row_active = (b_mask64 & qg_bit) != 0
        t_pos = BODY_LO + blk_id * B_BLK + offs_t
        k = tl.load(kb_base + t_pos[:, None] * stride_kl + offs_d[None, :])
        v = tl.load(vb_base + t_pos[:, None] * stride_kl + offs_d[None, :])
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
        qk = tl.where(row_active[:, None], qk, -1e9)
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(row_active[:, None], p, 0.0)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
        m_i = m_ij

    if pid_s == 0:
        n_sink_b = (BODY_LO + B_BLK - 1) // B_BLK
        for sb in range(0, n_sink_b):
            t_pos = sb * B_BLK + offs_t
            vm = t_pos < BODY_LO
            k = tl.load(kb_base + t_pos[:, None] * stride_kl + offs_d[None, :], mask=vm[:, None], other=0.0)
            v = tl.load(vb_base + t_pos[:, None] * stride_kl + offs_d[None, :], mask=vm[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
            qk = tl.where(vm[None, :], qk, -1e9)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
            m_i = m_ij

        total_end = l_prev + Q_LEN
        tail_len = total_end - BODY_HI
        n_tail_b = (tail_len + B_BLK - 1) // B_BLK
        q_abs_pos = l_prev + offs_q_idx
        for tb in range(0, n_tail_b):
            t_pos = BODY_HI + tb * B_BLK + offs_t
            vm = t_pos < total_end
            k = tl.load(kb_base + t_pos[:, None] * stride_kl + offs_d[None, :], mask=vm[:, None], other=0.0)
            v = tl.load(vb_base + t_pos[:, None] * stride_kl + offs_d[None, :], mask=vm[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
            causal = t_pos[None, :] <= q_abs_pos[:, None]
            qk = tl.where(vm[None, :] & causal, qk, -1e9)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
            m_i = m_ij

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    o_split = acc * inv_l[:, None]
    lse_split = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), -1e9)
    tl.store(
        MID_O_ptr + b * stride_ob + h * stride_oh + pid_s * stride_os + offs_q_idx[:, None] * stride_oq + offs_g_idx[:, None] * stride_og + offs_d[None, :],
        o_split, mask=mask_qg[:, None],
    )
    tl.store(
        MID_LSE_ptr + b * stride_lb + h * stride_lh + pid_s * stride_ls + offs_q_idx * stride_lq + offs_g_idx,
        lse_split, mask=mask_qg,
    )


# ==============================================================================
# 2. Fair Stage-1 Scoring Dispatch (Shared by Microbench, Online CG, & Quality)
# ==============================================================================
def build_cr64_summary(
    k_body: torch.Tensor,
    *,
    b_blk: int = 64,
    s_var: int = 128,
    use_fp8_sum: bool = True,
) -> dict[str, torch.Tensor]:
    """Compute CR64 block summaries and post-quantization centering/variance sketches."""
    B, H_KV, L_body, D = k_body.shape
    M = L_body // b_blk
    kb = k_body[:, :, : M * b_blk, :].view(B, H_KV, M, b_blk, D).float()
    km = kb.mean(dim=3)
    kmin = kb.amin(dim=3)
    kmax = kb.amax(dim=3)
    krad = torch.maximum((kmax - km).abs(), (km - kmin).abs())
    sum_dtype = torch.float8_e4m3fn if use_fp8_sum else torch.bfloat16
    sa_q = km.to(sum_dtype).contiguous()
    sb_q = krad.to(sum_dtype).contiguous()
    # Compute mean & sampled variance sketch strictly on the stored quantized summaries
    u_cr = torch.cat([sa_q.float(), sb_q.float()], dim=-1)
    um_cr = u_cr.mean(dim=2)
    idx_sub = torch.linspace(0, M - 1, min(s_var, M), device=k_body.device).long()
    u_sub = (u_cr[:, :, idx_sub, :] - um_cr.unsqueeze(2)).to(torch.bfloat16).contiguous()
    return {
        "sa": sa_q,
        "sb": sb_q,
        "sa_bf": sa_q.to(torch.bfloat16).contiguous(),
        "sb_bf": sb_q.to(torch.bfloat16).contiguous(),
        "uma": um_cr[:, :, :D].contiguous(),
        "umb": um_cr[:, :, D:].contiguous(),
        "u_sub": u_sub,
        "zero_um": torch.zeros((B, H_KV, D), dtype=torch.float32, device=k_body.device),
        "M": M,
        "S_eff": int(idx_sub.numel()),
    }


def _pad_q_for_stage1(q_in: torch.Tensor, ql_pad: int, gqa_pad: int) -> torch.Tensor:
    """Pad (B, H_KV, Q_EFF, GQA, D) -> (B, H_KV, ql_pad * gqa_pad, D) BF16 contiguous."""
    B, H_KV, q_eff, gqa, D = q_in.shape
    pad_g = gqa_pad - gqa
    pad_q = ql_pad - q_eff
    if pad_g > 0 or pad_q > 0:
        q_in = F.pad(q_in, (0, 0, 0, pad_g, 0, pad_q))
    return q_in.reshape(B, H_KV, ql_pad * gqa_pad, D).contiguous()


@torch.no_grad()
def score_stage1_fair(
    mode: str,
    q5: torch.Tensor,
    sinfo: dict[str, Any],
    scores_buf: torch.Tensor,
    *,
    w_mean: torch.Tensor,
    w_anchor: torch.Tensor,
    w_anchor75: torch.Tensor | None = None,
    alpha: float = 0.65,
) -> torch.Tensor:
    """Compute pooled block importance scores (B, H_KV, M) across ALL fair baselines."""
    B, H_KV, QL, GQA, D = q5.shape
    M = int(sinfo["M"])
    gqa_pad = next_pow2(GQA)

    if mode == "legacy_fp32_raw_mean":
        # Legacy pre-B11 diagnostic baseline ONLY (PyTorch FP32 bmm + explicit materialization)
        qf = q5.reshape(B * H_KV, QL * GQA, D).float()
        sa_f = sinfo["sa"].reshape(B * H_KV, M, D).float()
        sb_f = sinfo["sb"].reshape(B * H_KV, M, D).float()
        sc = torch.bmm(qf, sa_f.transpose(1, 2)) + alpha * torch.bmm(qf.abs(), sb_f.transpose(1, 2))
        return sc.view(B, H_KV, QL, GQA, M).mean(dim=(2, 3))

    if mode in ("aggq_raw_anchor", "aggq_raw_mean", "ssv_repq_raw_mean"):
        # Optimal linear-mean Raw baseline (or SSV Sec 4.3 longest-prefix representative-query slot K):
        # pre-aggregate queries -> single vector-matrix Triton pass!
        if mode == "aggq_raw_anchor":
            q_sel = q5[:, :, :1, :, :].float()
        elif mode == "ssv_repq_raw_mean":
            q_sel = q5[:, :, -1:, :, :].float()
        else:
            q_sel = q5.float()
        qa_vec = q_sel.mean(dim=(2, 3)).contiguous()
        qb_vec = (alpha * q_sel.abs()).mean(dim=(2, 3)).contiguous()
        _qwen_stage1_aggq_raw_kernel[(triton.cdiv(M, 64), B * H_KV)](
            qa_vec, qb_vec, sinfo["sa"], sinfo["sb"], scores_buf,
            M,
            qa_vec.stride(0), qa_vec.stride(1),
            sinfo["sa"].stride(0), sinfo["sa"].stride(1), sinfo["sa"].stride(2),
            scores_buf.stride(0), scores_buf.stride(1),
            H_KV=H_KV, D=D, BLOCK_M=64, HAS_B=True, num_warps=4,
        )
        return scores_buf

    if mode in ("calibrated_aggq_anchor", "calibrated_aggq_mean", "calibrated_aggq_anchor75"):
        # Calibrated AggQ (Sampled-Z + MeanG):
        # P(m) = sum_q w_q * (1/G) sum_g (v_{q,g}^T (u_m - u_bar) / sigma_{q,g})
        #      = (sum_q w_q * (1/G) sum_g v_{q,g} / sigma_{q,g})^T u_m - const(m)
        # Exact top-k equivalence with ZERO u_bar subtraction in Stage-1 and 1 single dot/block!
        is_anc = mode == "calibrated_aggq_anchor"
        q_sel = q5[:, :, :1, :, :] if is_anc else q5
        q_eff = q_sel.shape[2]
        qf = q_sel.reshape(B * H_KV, q_eff * GQA, D).float()
        v_q = torch.cat([qf, alpha * qf.abs()], dim=-1)
        us = sinfo["u_sub"].view(B * H_KV, sinfo["S_eff"], 2 * D)
        proj = torch.bmm(v_q.to(torch.bfloat16), us.transpose(1, 2)).float()
        inv_std = proj.square().mean(dim=-1).clamp_min(1e-10).rsqrt()
        v_norm = (v_q * inv_std.unsqueeze(-1)).view(B, H_KV, q_eff, GQA, 2 * D)
        v_gmean = v_norm.mean(dim=3)  # (B, H_KV, q_eff, 2*D)
        if is_anc:
            v_agg = v_gmean[:, :, 0, :]
        elif mode == "calibrated_aggq_anchor75" and w_anchor75 is not None:
            v_agg = (v_gmean * w_anchor75[:q_eff].view(1, 1, q_eff, 1)).sum(dim=2)
        else:
            v_agg = v_gmean.mean(dim=2)
        qa_vec = v_agg[:, :, :D].contiguous()
        qb_vec = v_agg[:, :, D:].contiguous()
        _qwen_stage1_aggq_raw_kernel[(triton.cdiv(M, 64), B * H_KV)](
            qa_vec, qb_vec, sinfo["sa"], sinfo["sb"], scores_buf,
            M,
            qa_vec.stride(0), qa_vec.stride(1),
            sinfo["sa"].stride(0), sinfo["sa"].stride(1), sinfo["sa"].stride(2),
            scores_buf.stride(0), scores_buf.stride(1),
            H_KV=H_KV, D=D, BLOCK_M=64, HAS_B=True, num_warps=4,
        )
        return scores_buf

    if mode in ("exact_z_meang_anchor", "exact_z_meang_mean"):
        # Full-M exact Z-score + MeanG reference (verifies Calibrated AggQ parity!)
        is_anc = mode.endswith("_anchor")
        q_sel = q5[:, :, :1, :, :].float() if is_anc else q5.float()
        q_eff = q_sel.shape[2]
        qf = q_sel.reshape(B * H_KV, q_eff * GQA, D)
        sa_f = sinfo["sa"].reshape(B * H_KV, M, D).float()
        sb_f = sinfo["sb"].reshape(B * H_KV, M, D).float()
        sc = torch.bmm(qf, sa_f.transpose(1, 2)) + alpha * torch.bmm(qf.abs(), sb_f.transpose(1, 2))
        mu = sc.mean(dim=-1, keepdim=True)
        sd = sc.std(dim=-1, unbiased=False, keepdim=True).clamp_min(1e-6)
        z = (sc - mu) / sd
        z_g = z.view(B, H_KV, q_eff, GQA, M).mean(dim=3)
        return z_g[:, :, 0, :] if is_anc else z_g.mean(dim=2)

    if mode in ("exact_z_anchor", "exact_z_mean"):
        # Full-M exact Z-score oracle (for white-box fidelity audits)
        is_anc = mode.endswith("_anchor")
        q_sel = q5[:, :, :1, :, :].float() if is_anc else q5.float()
        q_eff = q_sel.shape[2]
        qf = q_sel.reshape(B * H_KV, q_eff * GQA, D)
        sa_f = sinfo["sa"].reshape(B * H_KV, M, D).float()
        sb_f = sinfo["sb"].reshape(B * H_KV, M, D).float()
        sc = torch.bmm(qf, sa_f.transpose(1, 2)) + alpha * torch.bmm(qf.abs(), sb_f.transpose(1, 2))
        mu = sc.mean(dim=-1, keepdim=True)
        sd = sc.std(dim=-1, unbiased=False, keepdim=True).clamp_min(1e-6)
        z = (sc - mu) / sd
        z_g = z.view(B, H_KV, q_eff, GQA, M).amax(dim=3)
        return z_g[:, :, 0, :] if is_anc else z_g.mean(dim=2)

    # All remaining fair baselines share the EXACT SAME fused Triton BF16-TC Stage-1 kernel!
    is_anchor_only = mode.endswith("_anchor")
    is_repq_last = mode == "ssv_repq_raw_maxg"
    if is_anchor_only:
        q_sel = q5[:, :, :1, :, :]
    elif is_repq_last:
        q_sel = q5[:, :, -1:, :, :]
    else:
        q_sel = q5
    q_eff = q_sel.shape[2]
    # Ensure QL_PAD * GQA_PAD >= 16 for Triton tl.dot Tensor Core MMA requirement
    ql_pad = max(next_pow2(q_eff), max(1, 16 // gqa_pad))

    if mode.startswith("fused_raw_maxg_") or is_repq_last:
        qf = q_sel.float()
        qa_5 = qf.to(torch.bfloat16)
        qb_5 = (alpha * qf.abs()).to(torch.bfloat16)
        use_center = False
        uma, umb = sinfo["zero_um"], sinfo["zero_um"]
    elif mode.startswith("fused_cos_maxg_") or mode.startswith("skive_cos_"):
        qf = q_sel.float()
        inv_n = qf.norm(dim=-1, keepdim=True).clamp_min(1e-6).reciprocal()
        qa_5 = (qf * inv_n).to(torch.bfloat16)
        qb_5 = (alpha * qf.abs() * inv_n).to(torch.bfloat16)
        use_center = False
        uma, umb = sinfo["zero_um"], sinfo["zero_um"]
    elif mode.startswith("sampled_z_"):
        qf = q_sel.reshape(B * H_KV, q_eff * GQA, D).float()
        v_q = torch.cat([qf, alpha * qf.abs()], dim=-1)
        us = sinfo["u_sub"].view(B * H_KV, sinfo["S_eff"], 2 * D)
        proj = torch.bmm(v_q.to(torch.bfloat16), us.transpose(1, 2)).float()
        inv_std = proj.square().mean(dim=-1).clamp_min(1e-10).rsqrt()
        v_cal = (v_q * inv_std.unsqueeze(-1)).to(torch.bfloat16)
        qa_5 = v_cal[:, :, :D].view(B, H_KV, q_eff, GQA, D)
        qb_5 = v_cal[:, :, D:].view(B, H_KV, q_eff, GQA, D)
        use_center = True
        uma, umb = sinfo["uma"], sinfo["umb"]
    else:
        raise ValueError(f"Unsupported Stage-1 mode: {mode}")

    qa_pad = _pad_q_for_stage1(qa_5, ql_pad, gqa_pad)
    qb_pad = _pad_q_for_stage1(qb_5, ql_pad, gqa_pad)
    if is_anchor_only or is_repq_last:
        w_p = w_anchor
    elif mode.endswith("_anchor75") and w_anchor75 is not None:
        w_p = w_anchor75
    else:
        w_p = w_mean

    _qwen_stage1_score_pool_param_kernel[(triton.cdiv(M, 64), B * H_KV)](
        qa_pad, qb_pad, uma, umb, sinfo["sa"], sinfo["sb"], w_p, scores_buf,
        M,
        qa_pad.stride(0), qa_pad.stride(1), qa_pad.stride(2),
        sinfo["sa"].stride(0), sinfo["sa"].stride(1), sinfo["sa"].stride(2),
        scores_buf.stride(0), scores_buf.stride(1),
        H_KV=H_KV, Q_EFF=q_eff, QL_PAD=ql_pad, GQA=GQA, GQA_PAD=gqa_pad,
        D=D, BLOCK_M=64, HAS_B=True, USE_CENTER=use_center, POOL_G_MAX=True,
        num_warps=4,
    )
    return scores_buf


# ==============================================================================
# 3. Parameterized Online CUDA-Graphed Speculative Verifier (3B & 7B)
# ==============================================================================
class OnlineQwenParamEngine:
    """Architecture-parameterized Qwen2.5 (3B/7B) CUDA-Graphed Speculative Verification Engine."""

    def __init__(
        self,
        target,
        draft,
        B: int,
        L_init: int,
        max_gen: int,
        K: int,
        device: torch.device,
        n_sms: int,
        alpha: float = 0.65,
        d_win: int = 2048,
    ):
        self.target = target
        self.draft = draft
        self.B, self.L_init, self.max_gen, self.K, self.QL = B, L_init, max_gen, K, K + 1
        self.dev = device
        self.n_sms = n_sms
        self.alpha = float(alpha)

        # Target architecture parameters (auto-detected from config!)
        tc = target.config
        self.n_layers = int(tc.num_hidden_layers)
        self.H_Q = int(tc.num_attention_heads)
        self.H_KV = int(tc.num_key_value_heads)
        self.GQA = self.H_Q // self.H_KV
        self.GQA_PAD = next_pow2(self.GQA)
        self.D = int(tc.hidden_size) // self.H_Q
        self.hidden_size = int(tc.hidden_size)
        self.V_t = int(tc.vocab_size)
        self.QG_PAD = next_pow2(max(16, self.QL * self.GQA))
        assert self.QL * self.GQA <= 62, f"Q_LEN*GQA={self.QL * self.GQA} exceeds int64 bitmask limit (62)"

        # Draft architecture parameters (auto-detected from config!)
        dc = draft.config
        self.n_dlayers = int(dc.num_hidden_layers)
        self.D_HQ = int(dc.num_attention_heads)
        self.D_HKV = int(dc.num_key_value_heads)
        self.D_GQA = self.D_HQ // self.D_HKV
        self.D_D = int(dc.hidden_size) // self.D_HQ
        self.D_hidden = int(dc.hidden_size)
        self.V_d = int(dc.vocab_size)
        self.V_align = max(self.V_t, self.V_d)
        self.d_sm_scale = 1.0 / math.sqrt(self.D_D)

        self.b_blk, self.sink_tok, self.recent_tok = 64, 128, 256
        self.body_lo = self.sink_tok
        self.M = max(1, (L_init - self.sink_tok - self.recent_tok) // self.b_blk)
        self.body_hi = self.body_lo + self.M * self.b_blk
        self.sm_scale = 1.0 / math.sqrt(self.D)
        self.n_split_max = choose_n_split(B, self.H_KV, n_sms, min_blks_per_split=2, k_blocks=self.M)
        self.S_var = 128
        self.L_cap = L_init + max_gen + self.QL + 16
        self.D_win = min(int(d_win), L_init)
        self.D_cap = self.D_win + max_gen + self.QL + 16

        props = torch.cuda.get_device_properties(device)
        self.use_fp8_sum = (props.major > 8) or (props.major == 8 and props.minor >= 9)

        self.w_mean = torch.full((self.QL,), 1.0 / self.QL, dtype=torch.float32, device=device)
        self.w_anchor = torch.tensor([1.0] + [0.0] * (self.QL - 1), dtype=torch.float32, device=device)
        a75_tail = 0.25 / max(1, self.K)
        self.w_anchor75 = torch.tensor([0.75] + [a75_tail] * self.K, dtype=torch.float32, device=device)

        self.scores_buf = torch.empty((B, self.H_KV, self.M), dtype=torch.float32, device=device)
        self.mid_o = torch.empty((B, self.H_KV, self.n_split_max, self.QL, self.GQA, self.D), dtype=torch.float32, device=device)
        self.mid_lse = torch.empty((B, self.H_KV, self.n_split_max, self.QL, self.GQA), dtype=torch.float32, device=device)
        self.dense_idx = torch.arange(0, self.M, device=device, dtype=torch.int32).view(1, 1, -1).expand(B, self.H_KV, -1).contiguous()
        self.qg_bits = torch.ones(self.QL * self.GQA, dtype=torch.int64, device=device) << torch.arange(
            self.QL * self.GQA, dtype=torch.int64, device=device
        )

        # ZERO-INITIALIZED KV caches (eliminates 0.0 * NaN in masked multi-lane padding!)
        self.k_caches = [torch.zeros((B, self.H_KV, self.L_cap, self.D), dtype=torch.bfloat16, device=device) for _ in range(self.n_layers)]
        self.v_caches = [torch.zeros((B, self.H_KV, self.L_cap, self.D), dtype=torch.bfloat16, device=device) for _ in range(self.n_layers)]
        self.dk_caches = [torch.zeros((B, self.D_HKV, self.D_cap, self.D_D), dtype=torch.bfloat16, device=device) for _ in range(self.n_dlayers)]
        self.dv_caches = [torch.zeros((B, self.D_HKV, self.D_cap, self.D_D), dtype=torch.bfloat16, device=device) for _ in range(self.n_dlayers)]

        # Persistent index tensors for CUDA Graphs
        self.cg_b_idx_1d = torch.arange(B, device=device)
        self.cg_b_idx_2d = torch.arange(B, device=device).unsqueeze(1)
        self.cg_ql_arange = torch.arange(self.QL, device=device, dtype=torch.long).unsqueeze(0)
        self.cg_dcap_arange = torch.arange(0, self.D_cap, device=device).unsqueeze(0)

        # Static I/O buffers for CUDA-Graphed Draft & Target Verify
        self.cg_d_tok = torch.zeros((B, 1), dtype=torch.long, device=device)
        self.cg_d_pos = torch.zeros((B,), dtype=torch.int32, device=device)
        self.cg_d_logits = torch.zeros((B, self.V_d), dtype=torch.float32, device=device)
        self.cg_d_graph: torch.cuda.CUDAGraph | None = None
        self.cg_pool = torch.cuda.graph_pool_handle()

        self.cg_t_ids = torch.zeros((B, self.QL), dtype=torch.long, device=device)
        self.cg_t_lens = torch.zeros((B,), dtype=torch.int32, device=device)
        self.cg_t_logits = torch.zeros((B, self.QL, self.V_t), dtype=torch.bfloat16, device=device)
        self.cg_u_sum = torch.zeros((1,), dtype=torch.float32, device=device)
        self.cg_u_max = torch.zeros((1,), dtype=torch.int32, device=device)
        self.cg_u_trunc = torch.zeros((1,), dtype=torch.int64, device=device)
        self.non_attn_ms: float = 0.0

        self.sum_cr: list[dict[str, Any]] = []
        self.init_anchors: torch.Tensor | None = None

    def _align_draft_probs(self, dp: torch.Tensor) -> torch.Tensor:
        if self.V_d == self.V_align:
            return dp
        return F.pad(dp, (0, self.V_align - self.V_d))

    def _align_target_probs(self, tp: torch.Tensor) -> torch.Tensor:
        if self.V_t == self.V_align:
            return tp
        return F.pad(tp, (0, self.V_align - self.V_t))

    @torch.no_grad()
    def prefill_all(self, prompt_ids_list: list[list[int]], capture_graphs: bool = True):
        tail_w = min(2048, self.L_init)
        prefix_cache = {}
        chunk = 4096
        anchors = []
        for b in range(self.B):
            ids = prompt_ids_list[b][: self.L_init]
            if self.L_init > tail_w:
                p_key = tuple(ids[: self.L_init - tail_w : 64])
            else:
                p_key = None
            if p_key is not None and p_key in prefix_cache:
                src_b = prefix_cache[p_key]
                for li in range(self.n_layers):
                    self.k_caches[li][b, :, : self.L_init - tail_w, :].copy_(self.k_caches[li][src_b, :, : self.L_init - tail_w, :])
                    self.v_caches[li][b, :, : self.L_init - tail_w, :].copy_(self.v_caches[li][src_b, :, : self.L_init - tail_w, :])
                start_prefill = self.L_init - tail_w
            else:
                if p_key is not None:
                    prefix_cache[p_key] = b
                start_prefill = 0

            ids_t = torch.tensor([ids], dtype=torch.long, device=self.dev)
            last_h = None
            for s in range(start_prefill, self.L_init, chunk):
                e = min(self.L_init, s + chunk)
                cl = e - s
                pos = torch.arange(s, e, device=self.dev, dtype=torch.long).unsqueeze(0)
                h = self.target.model.embed_tokens(ids_t[:, s:e])
                cos, sin = self.target.model.rotary_emb(h, pos)
                cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
                for li, layer in enumerate(self.target.model.layers):
                    resid = h
                    hn = layer.input_layernorm(h)
                    sa = layer.self_attn
                    q = sa.q_proj(hn).view(1, cl, self.H_Q, self.D).transpose(1, 2)
                    k = sa.k_proj(hn).view(1, cl, self.H_KV, self.D).transpose(1, 2)
                    v = sa.v_proj(hn).view(1, cl, self.H_KV, self.D).transpose(1, 2)
                    q, k = apply_rope(q, k, cos, sin)
                    self.k_caches[li][b, :, s:e, :].copy_(k[0])
                    self.v_caches[li][b, :, s:e, :].copy_(v[0])
                    ao = triton_chunked_causal_gqa_attn(
                        q,
                        self.k_caches[li][b : b + 1, :, :e, :],
                        self.v_caches[li][b : b + 1, :, :e, :],
                        q_start=s,
                    )
                    h = resid + sa.o_proj(ao.transpose(1, 2).contiguous().view(1, cl, self.hidden_size))
                    h = h + layer.mlp(layer.post_attention_layernorm(h))
                if e == self.L_init:
                    last_h = self.target.model.norm(h[:, -1:, :])
            anchors.append(int(self.target.lm_head(last_h)[0, 0].argmax().item()))

            # Draft prefill over last D_win tokens
            d_ids = ids_t[:, -self.D_win :]
            d_pos = torch.arange(0, self.D_win, device=self.dev, dtype=torch.long).unsqueeze(0)
            dh = self.draft.model.embed_tokens(d_ids)
            dcos, dsin = self.draft.model.rotary_emb(dh, d_pos)
            dcos, dsin = dcos.unsqueeze(1), dsin.unsqueeze(1)
            for li, dl in enumerate(self.draft.model.layers):
                dres = dh
                dhn = dl.input_layernorm(dh)
                dsa = dl.self_attn
                dq = dsa.q_proj(dhn).view(1, self.D_win, self.D_HQ, self.D_D).transpose(1, 2)
                dk = dsa.k_proj(dhn).view(1, self.D_win, self.D_HKV, self.D_D).transpose(1, 2)
                dv = dsa.v_proj(dhn).view(1, self.D_win, self.D_HKV, self.D_D).transpose(1, 2)
                dq, dk = apply_rope(dq, dk, dcos, dsin)
                self.dk_caches[li][b, :, : self.D_win, :].copy_(dk[0])
                self.dv_caches[li][b, :, : self.D_win, :].copy_(dv[0])
                dao = F.scaled_dot_product_attention(dq, dk, dv, is_causal=True, enable_gqa=True)
                dh = dres + dsa.o_proj(dao.transpose(1, 2).contiguous().view(1, self.D_win, self.D_hidden))
                dh = dh + dl.mlp(dl.post_attention_layernorm(dh))

        self.init_anchors = torch.tensor(anchors, dtype=torch.long, device=self.dev)
        self.sum_cr = [
            build_cr64_summary(
                self.k_caches[li][:, :, self.body_lo : self.body_hi, :],
                b_blk=self.b_blk,
                s_var=self.S_var,
                use_fp8_sum=self.use_fp8_sum,
            )
            for li in range(self.n_layers)
        ]

        if capture_graphs:
            self._capture_draft_graph()
            self.non_attn_ms = self._measure_non_attn_cg()

    @torch.no_grad()
    def _draft_forward_1step_body(self):
        B = self.B
        b_idx = self.cg_b_idx_1d
        pos = self.cg_d_pos.unsqueeze(1).long()
        dh = self.draft.model.embed_tokens(self.cg_d_tok)
        dcos, dsin = self.draft.model.rotary_emb(dh, pos)
        dcos, dsin = dcos.unsqueeze(1), dsin.unsqueeze(1)
        valid_m_2d = (
            (self.cg_dcap_arange <= self.cg_d_pos[:, None])
            .unsqueeze(1)
            .expand(B, self.D_HKV, self.D_cap)
            .reshape(B * self.D_HKV, 1, self.D_cap)
        )
        for li, dl in enumerate(self.draft.model.layers):
            dres = dh
            dhn = dl.input_layernorm(dh)
            dsa = dl.self_attn
            dq = dsa.q_proj(dhn).view(B, 1, self.D_HQ, self.D_D).transpose(1, 2)
            dk = dsa.k_proj(dhn).view(B, 1, self.D_HKV, self.D_D).transpose(1, 2)
            dv = dsa.v_proj(dhn).view(B, 1, self.D_HKV, self.D_D).transpose(1, 2)
            dq, dk = apply_rope(dq, dk, dcos, dsin)
            self.dk_caches[li][b_idx, :, self.cg_d_pos, :] = dk[:, :, 0, :]
            self.dv_caches[li][b_idx, :, self.cg_d_pos, :] = dv[:, :, 0, :]
            dq_g = dq.view(B * self.D_HKV, self.D_GQA, self.D_D)
            dk_g = self.dk_caches[li].reshape(B * self.D_HKV, self.D_cap, self.D_D)
            dv_g = self.dv_caches[li].reshape(B * self.D_HKV, self.D_cap, self.D_D)
            sc_d = torch.bmm(dq_g, dk_g.transpose(1, 2)).float() * self.d_sm_scale
            sc_d.masked_fill_(~valid_m_2d, -1e9)
            p_d = torch.softmax(sc_d, dim=-1).to(torch.bfloat16)
            dao = torch.bmm(p_d, dv_g).view(B, self.D_HQ, 1, self.D_D)
            dh = dres + dsa.o_proj(dao.transpose(1, 2).contiguous().view(B, 1, self.D_hidden))
            dh = dh + dl.mlp(dl.post_attention_layernorm(dh))
        self.cg_d_logits.copy_(self.draft.lm_head(self.draft.model.norm(dh))[:, 0, :].float())

    @torch.no_grad()
    def _capture_draft_graph(self):
        self.cg_d_tok.copy_(self.init_anchors.unsqueeze(1))
        self.cg_d_pos.fill_(self.D_win)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._draft_forward_1step_body()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.cg_d_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.cg_d_graph, pool=self.cg_pool):
            self._draft_forward_1step_body()
        torch.cuda.synchronize()

    @torch.no_grad()
    def _measure_non_attn_cg(self) -> float:
        B, QL = self.B, self.QL
        self.cg_t_ids.fill_(100)
        self.cg_t_lens.fill_(self.L_init)
        b_idx = self.cg_b_idx_2d

        def _body():
            pos = self.cg_t_lens.unsqueeze(1).long() + self.cg_ql_arange
            h = self.target.model.embed_tokens(self.cg_t_ids)
            cos, sin = self.target.model.rotary_emb(h, pos)
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            for li, layer in enumerate(self.target.model.layers):
                resid = h
                hn = layer.input_layernorm(h)
                sa = layer.self_attn
                q = sa.q_proj(hn).view(B, QL, self.H_Q, self.D).transpose(1, 2)
                k = sa.k_proj(hn).view(B, QL, self.H_KV, self.D).transpose(1, 2)
                v = sa.v_proj(hn).view(B, QL, self.H_KV, self.D).transpose(1, 2)
                q, k = apply_rope(q, k, cos, sin)
                self.k_caches[li][b_idx, :, pos, :] = k.transpose(1, 2)
                self.v_caches[li][b_idx, :, pos, :] = v.transpose(1, 2)
                ao = q.transpose(1, 2).contiguous().view(B, QL, self.hidden_size)
                h = resid + sa.o_proj(ao)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            self.cg_t_logits.copy_(self.target.lm_head(self.target.model.norm(h)))

        return time_cudagraph(_body, warmup=2, reps=6, pool=self.cg_pool)

    @torch.no_grad()
    def _verify_layer_attn(
        self,
        li: int,
        q5: torch.Tensor,
        mode: str,
        k_sel: int,
        ns_use: int,
        u_cap: int,
    ) -> torch.Tensor:
        B, QL = self.B, self.QL
        sinfo = self.sum_cr[li]

        if mode == "dense" or k_sel >= self.M:
            _qwen_stage3_dynlen_gather_param_kernel[(ns_use, B * self.H_KV)](
                q5, self.k_caches[li], self.v_caches[li], self.dense_idx, self.cg_t_lens,
                self.mid_o, self.mid_lse, self.body_lo, self.body_hi, self.M, self.sm_scale,
                q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                self.k_caches[li].stride(0), self.k_caches[li].stride(1), self.k_caches[li].stride(2),
                self.dense_idx.stride(0), self.dense_idx.stride(1),
                self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3), self.mid_o.stride(4),
                self.mid_lse.stride(0), self.mid_lse.stride(1), self.mid_lse.stride(2), self.mid_lse.stride(3),
                H_KV=self.H_KV, N_SPLIT=ns_use, Q_LEN=QL, GQA=self.GQA, QG_PAD=self.QG_PAD, D=self.D, B_BLK=self.b_blk,
                num_warps=4,
            )
            return merge_splits(self.mid_o[:, :, :ns_use], self.mid_lse[:, :, :ns_use])

        if mode == "ssv_merged_bf16tc":
            # Fair BF16 Tensor Core scoring + exact bitmasked union gather
            q_bf = q5.reshape(B * self.H_KV, QL * self.GQA, self.D)
            sa_bf = sinfo["sa_bf"].reshape(B * self.H_KV, self.M, self.D)
            sb_bf = sinfo["sb_bf"].reshape(B * self.H_KV, self.M, self.D)
            sc = torch.bmm(q_bf, sa_bf.transpose(1, 2)).float() + self.alpha * torch.bmm(q_bf.abs(), sb_bf.transpose(1, 2)).float()
            top_qg = torch.topk(sc, k=k_sel, dim=-1).indices
            bit_grid = torch.zeros((B * self.H_KV, self.M), dtype=torch.int64, device=self.dev)
            bits_exp = self.qg_bits.view(1, QL * self.GQA, 1).expand(B * self.H_KV, QL * self.GQA, k_sel)
            bit_grid.scatter_add_(1, top_qg.reshape(B * self.H_KV, -1), bits_exp.reshape(B * self.H_KV, -1))
            in_union = bit_grid != 0
            u_lens = in_union.sum(dim=1).to(torch.int32)
            self.cg_u_sum.add_(u_lens.float().mean() / float(max(1, k_sel)))
            torch.maximum(self.cg_u_max, u_lens.amax(), out=self.cg_u_max)
            self.cg_u_trunc.add_((u_lens > u_cap).sum())
            order = (~in_union).to(torch.int8).argsort(dim=1, stable=True)[:, :u_cap]
            u_idx = order.to(torch.int32).view(B, self.H_KV, u_cap).contiguous()
            u_msk = bit_grid.gather(1, order).view(B, self.H_KV, u_cap).contiguous()
            u_len_2d = u_lens.view(B, self.H_KV).contiguous()
            _qwen_ssv_merged_masked_gather_param_kernel[(ns_use, B * self.H_KV)](
                q5, self.k_caches[li], self.v_caches[li], u_idx, u_msk, u_len_2d, self.cg_t_lens,
                self.mid_o, self.mid_lse, self.body_lo, self.body_hi, u_cap, self.sm_scale,
                q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                self.k_caches[li].stride(0), self.k_caches[li].stride(1), self.k_caches[li].stride(2),
                u_idx.stride(0), u_idx.stride(1),
                self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3), self.mid_o.stride(4),
                self.mid_lse.stride(0), self.mid_lse.stride(1), self.mid_lse.stride(2), self.mid_lse.stride(3),
                H_KV=self.H_KV, N_SPLIT=ns_use, Q_LEN=QL, GQA=self.GQA, QG_PAD=self.QG_PAD, D=self.D, B_BLK=self.b_blk,
                num_warps=4,
            )
            return merge_splits(self.mid_o[:, :, :ns_use], self.mid_lse[:, :, :ns_use])

        # Shared-budget sparse verification (ALL fair Stage-1 baselines + Ours!)
        sc_pooled = score_stage1_fair(
            mode, q5, sinfo, self.scores_buf,
            w_mean=self.w_mean, w_anchor=self.w_anchor, w_anchor75=self.w_anchor75, alpha=self.alpha,
        )
        sel_idx = torch.topk(sc_pooled, k=k_sel, dim=-1).indices.sort(dim=-1).values.to(torch.int32).contiguous()
        _qwen_stage3_dynlen_gather_param_kernel[(ns_use, B * self.H_KV)](
            q5, self.k_caches[li], self.v_caches[li], sel_idx, self.cg_t_lens,
            self.mid_o, self.mid_lse, self.body_lo, self.body_hi, k_sel, self.sm_scale,
            q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
            self.k_caches[li].stride(0), self.k_caches[li].stride(1), self.k_caches[li].stride(2),
            sel_idx.stride(0), sel_idx.stride(1),
            self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3), self.mid_o.stride(4),
            self.mid_lse.stride(0), self.mid_lse.stride(1), self.mid_lse.stride(2), self.mid_lse.stride(3),
            H_KV=self.H_KV, N_SPLIT=ns_use, Q_LEN=QL, GQA=self.GQA, QG_PAD=self.QG_PAD, D=self.D, B_BLK=self.b_blk,
            num_warps=4,
        )
        return merge_splits(self.mid_o[:, :, :ns_use], self.mid_lse[:, :, :ns_use])

    @torch.no_grad()
    def _make_verify_body(self, *, mode: str, k_per_layer: list[int]):
        B, QL = self.B, self.QL
        b_idx = self.cg_b_idx_2d
        ns_list = []
        ucap_list = []
        for li in range(self.n_layers):
            k_sel = min(int(k_per_layer[li]), self.M)
            if mode == "dense" or k_sel >= self.M:
                ns_list.append(min(self.n_split_max, choose_n_split(B, self.H_KV, self.n_sms, min_blks_per_split=2, k_blocks=self.M)))
                ucap_list.append(self.M)
            elif mode == "ssv_merged_bf16tc":
                u_cap = min(self.M, max(k_sel * 10, k_sel + 128))
                ns_list.append(min(self.n_split_max, choose_n_split(B, self.H_KV, self.n_sms, min_blks_per_split=2, k_blocks=min(self.M, int(k_sel * 3)))))
                ucap_list.append(u_cap)
            else:
                ns_list.append(min(self.n_split_max, choose_n_split(B, self.H_KV, self.n_sms, min_blks_per_split=2, k_blocks=k_sel)))
                ucap_list.append(k_sel)

        def _body():
            self.cg_u_sum.zero_()
            self.cg_u_max.zero_()
            self.cg_u_trunc.zero_()
            pos = self.cg_t_lens.unsqueeze(1).long() + self.cg_ql_arange
            h = self.target.model.embed_tokens(self.cg_t_ids)
            cos, sin = self.target.model.rotary_emb(h, pos)
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            for li, layer in enumerate(self.target.model.layers):
                resid = h
                hn = layer.input_layernorm(h)
                sa = layer.self_attn
                q = sa.q_proj(hn).view(B, QL, self.H_Q, self.D).transpose(1, 2)
                k = sa.k_proj(hn).view(B, QL, self.H_KV, self.D).transpose(1, 2)
                v = sa.v_proj(hn).view(B, QL, self.H_KV, self.D).transpose(1, 2)
                q, k = apply_rope(q, k, cos, sin)
                self.k_caches[li][b_idx, :, pos, :] = k.transpose(1, 2)
                self.v_caches[li][b_idx, :, pos, :] = v.transpose(1, 2)
                q5 = q.view(B, self.H_KV, self.GQA, QL, self.D).permute(0, 1, 3, 2, 4).contiguous()
                k_sel = min(int(k_per_layer[li]), self.M)
                ao5 = self._verify_layer_attn(li, q5, mode, k_sel, ns_list[li], ucap_list[li])
                ao = ao5.permute(0, 2, 1, 3, 4).contiguous().view(B, QL, self.hidden_size)
                h = resid + sa.o_proj(ao)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            self.cg_t_logits.copy_(self.target.lm_head(self.target.model.norm(h)))

        return _body, ucap_list

    @torch.no_grad()
    def _build_verify_graph(self, *, mode: str, k_per_layer: list[int]) -> tuple[torch.cuda.CUDAGraph, int]:
        self.cg_t_ids.fill_(100)
        self.cg_t_lens.fill_(self.L_init)
        _body, ucap_list = self._make_verify_body(mode=mode, k_per_layer=k_per_layer)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                _body()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.cg_pool):
            _body()
        torch.cuda.synchronize()
        return g, ucap_list[0]

    @torch.no_grad()
    def _reset_episode_kv_tail(self) -> None:
        for li in range(self.n_layers):
            self.k_caches[li][:, :, self.L_init :, :].zero_()
            self.v_caches[li][:, :, self.L_init :, :].zero_()
        for li in range(self.n_dlayers):
            self.dk_caches[li][:, :, self.D_win :, :].zero_()
            self.dv_caches[li][:, :, self.D_win :, :].zero_()

    @torch.no_grad()
    def _draft_backfill_all_accept_cg(self, last_toks: torch.Tensor, pos_vec: torch.Tensor) -> None:
        """P1-1: Zero-launch-tax CUDA-Graphed 1-token draft KV backfill.
        Writes d_K into Draft KV at d_lens + K for ALL lanes in one 24L CUDA-Graph replay.
        Exact for all-accept lanes (n_acc == K); invisible to partial-accept lanes (n_acc < K)
        because pos = d_lens[b] + K >= new_d_lens[b] = d_lens[b] + n_acc + 1 is strictly masked out
        by causal valid_m_2d (pos <= cur_d_pos) and cleanly overwritten on subsequent advances.
        """
        self.cg_d_tok.copy_(last_toks.unsqueeze(1))
        self.cg_d_pos.copy_(pos_vec)
        self.cg_d_graph.replay()

    @torch.no_grad()
    def _draft_backfill_all_accept_eager(self, lane_ids: list[int], last_toks: torch.Tensor, pos_vec: torch.Tensor) -> None:
        """Legacy eager 24L Python backfill (for paired before/after A/B verification ONLY)."""
        if not lane_ids:
            return
        b_sub = torch.tensor(lane_ids, dtype=torch.long, device=self.dev)
        B_s = len(lane_ids)
        tok_s = last_toks.index_select(0, b_sub).unsqueeze(1)
        pos_s = pos_vec.index_select(0, b_sub)
        pos_2d = pos_s.unsqueeze(1).long()
        max_len = int(pos_s.max().item()) + 1
        dh = self.draft.model.embed_tokens(tok_s)
        dcos, dsin = self.draft.model.rotary_emb(dh, pos_2d)
        dcos, dsin = dcos.unsqueeze(1), dsin.unsqueeze(1)
        arange_k = torch.arange(0, max_len, device=self.dev).unsqueeze(0)
        valid_m_2d = (arange_k <= pos_s[:, None]).unsqueeze(1).expand(B_s, self.D_HKV, max_len).reshape(B_s * self.D_HKV, 1, max_len)
        for li, dl in enumerate(self.draft.model.layers):
            dres = dh
            dhn = dl.input_layernorm(dh)
            dsa = dl.self_attn
            dq = dsa.q_proj(dhn).view(B_s, 1, self.D_HQ, self.D_D).transpose(1, 2)
            dk = dsa.k_proj(dhn).view(B_s, 1, self.D_HKV, self.D_D).transpose(1, 2)
            dv = dsa.v_proj(dhn).view(B_s, 1, self.D_HKV, self.D_D).transpose(1, 2)
            dq, dk = apply_rope(dq, dk, dcos, dsin)
            self.dk_caches[li][b_sub, :, pos_s, :] = dk[:, :, 0, :]
            self.dv_caches[li][b_sub, :, pos_s, :] = dv[:, :, 0, :]
            dq_g = dq.view(B_s * self.D_HKV, self.D_GQA, self.D_D)
            dk_g = self.dk_caches[li].index_select(0, b_sub)[:, :, :max_len, :].reshape(B_s * self.D_HKV, max_len, self.D_D)
            dv_g = self.dv_caches[li].index_select(0, b_sub)[:, :, :max_len, :].reshape(B_s * self.D_HKV, max_len, self.D_D)
            sc_d = torch.bmm(dq_g, dk_g.transpose(1, 2)).float() * self.d_sm_scale
            sc_d.masked_fill_(~valid_m_2d, -1e9)
            p_d = torch.softmax(sc_d, dim=-1).to(torch.bfloat16)
            dao = torch.bmm(p_d, dv_g).view(B_s, self.D_HQ, 1, self.D_D)
            dh = dres + dsa.o_proj(dao.transpose(1, 2).contiguous().view(B_s, 1, self.D_hidden))
            dh = dh + dl.mlp(dl.post_attention_layernorm(dh))

    @torch.no_grad()
    def _draft_step_k_cg(self, anchors: torch.Tensor, d_lens: torch.Tensor, temp: float, top_p: float, gen: torch.Generator):
        B = self.B
        draft_ids = torch.empty((B, self.K), dtype=torch.long, device=self.dev)
        draft_probs = torch.empty((B, self.K, self.V_align), dtype=torch.float32, device=self.dev) if temp > 0.0 else None
        self.cg_d_tok.copy_(anchors.unsqueeze(1))
        for j in range(self.K):
            self.cg_d_pos.copy_(d_lens + j)
            self.cg_d_graph.replay()
            if temp <= 0.0:
                nxt = self.cg_d_logits.argmax(dim=-1)
            else:
                dp = self._align_draft_probs(filter_top_p(self.cg_d_logits, temp=temp, top_p=top_p))
                nxt = torch.multinomial(dp, 1, generator=gen).squeeze(-1)
                draft_probs[:, j] = dp
            draft_ids[:, j] = nxt
            self.cg_d_tok.copy_(nxt.unsqueeze(1))
        return draft_ids, draft_probs

    @torch.no_grad()
    def run_online_spec_episode(
        self,
        *,
        mode: str,
        k_per_layer: list[int],
        n_steps: int = 16,
        warmup_steps: int = 2,
        temp: float = 0.7,
        top_p: float = 0.95,
        seed: int = 2026,
        backfill_mode: str = "cg",
    ) -> dict[str, Any]:
        """Run genuine continuous multi-step speculative decoding with full CUDA Graphs."""
        assert backfill_mode in ("cg", "eager", "none")
        B, K = self.B, self.K
        v_graph, u_cap_used = self._build_verify_graph(mode=mode, k_per_layer=k_per_layer)

        self._reset_episode_kv_tail()
        gen = torch.Generator(device=self.dev).manual_seed(seed)
        t_lens = torch.full((B,), self.L_init, dtype=torch.int32, device=self.dev)
        d_lens = torch.full((B,), self.D_win, dtype=torch.int32, device=self.dev)
        anchors = self.init_anchors.clone()

        tot_proposed = tot_accepted = tot_committed = tot_all_acc = tot_backfill_calls = 0
        u_max_obs = 0
        u_trunc_obs = 0
        draft_ms_l, verify_ms_l, backfill_ms_l, step_ms_l, ux_l = [], [], [], [], []
        e0, e1, e2, e_bf0, e_bf1, e3 = [torch.cuda.Event(enable_timing=True) for _ in range(6)]

        for st in range(warmup_steps + n_steps):
            if st == warmup_steps:
                self._reset_episode_kv_tail()
                t_lens.fill_(self.L_init)
                d_lens.fill_(self.D_win)
                anchors = self.init_anchors.clone()
                gen = torch.Generator(device=self.dev).manual_seed(seed)
                tot_proposed = tot_accepted = tot_committed = tot_all_acc = tot_backfill_calls = 0
                u_max_obs = 0
                u_trunc_obs = 0
                draft_ms_l.clear(); verify_ms_l.clear(); backfill_ms_l.clear(); step_ms_l.clear(); ux_l.clear()

            torch.cuda.synchronize()
            e0.record()
            draft_ids, draft_probs = self._draft_step_k_cg(anchors, d_lens, temp, top_p, gen)
            e1.record()

            self.cg_t_ids[:, 0].copy_(anchors)
            self.cg_t_ids[:, 1:].copy_(draft_ids)
            self.cg_t_lens.copy_(t_lens)
            v_graph.replay()
            e2.record()

            next_anchors = torch.empty((B,), dtype=torch.long, device=self.dev)
            step_acc = 0
            step_com = 0
            commits_host = []
            all_acc_lanes = []

            if temp <= 0.0:
                t_arg = self.cg_t_logits.argmax(dim=-1)
                d_eq = (t_arg[:, :K] == draft_ids).cpu().tolist()
                for b in range(B):
                    n_acc = 0
                    for j in range(K):
                        if d_eq[b][j]:
                            n_acc += 1
                        else:
                            break
                    if n_acc == K:
                        all_acc_lanes.append(b)
                    next_anchors[b] = t_arg[b, n_acc]
                    cn = n_acc + 1
                    commits_host.append(cn)
                    step_acc += n_acc
                    step_com += cn
            else:
                p_all = self._align_target_probs(filter_top_p(self.cg_t_logits, temp=temp, top_p=top_p))
                u_rand = torch.rand((B, K), generator=gen, device=self.dev)
                p_d = p_all[:, :K, :].gather(-1, draft_ids.unsqueeze(-1)).squeeze(-1)
                q_d = draft_probs.gather(-1, draft_ids.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
                acc_mask = (u_rand < (p_d / q_d).clamp_max(1.0)).cpu().tolist()
                for b in range(B):
                    n_acc = 0
                    for j in range(K):
                        if acc_mask[b][j]:
                            n_acc += 1
                        else:
                            break
                    if n_acc < K:
                        res = (p_all[b, n_acc] - draft_probs[b, n_acc]).clamp_min(0.0)
                        rs = float(res.sum().item())
                        res = res / rs if rs > 1e-12 else p_all[b, n_acc]
                        bonus = torch.multinomial(res, 1, generator=gen)[0]
                    else:
                        all_acc_lanes.append(b)
                        bonus = torch.multinomial(p_all[b, K], 1, generator=gen)[0]
                    next_anchors[b] = bonus
                    cn = n_acc + 1
                    commits_host.append(cn)
                    step_acc += n_acc
                    step_com += cn

            e_bf0.record()
            if all_acc_lanes:
                if backfill_mode == "cg":
                    self._draft_backfill_all_accept_cg(draft_ids[:, K - 1], d_lens + K)
                    if st >= warmup_steps:
                        tot_backfill_calls += 1
                elif backfill_mode == "eager":
                    self._draft_backfill_all_accept_eager(all_acc_lanes, draft_ids[:, K - 1], d_lens + K)
                    if st >= warmup_steps:
                        tot_backfill_calls += 1
            e_bf1.record()

            c_t = torch.tensor(commits_host, dtype=torch.int32, device=self.dev)
            t_lens.add_(c_t)
            d_lens.add_(c_t)
            anchors = next_anchors
            e3.record()
            torch.cuda.synchronize()

            if st >= warmup_steps:
                tot_proposed += B * K
                tot_accepted += step_acc
                tot_committed += step_com
                tot_all_acc += len(all_acc_lanes)
                draft_ms_l.append(e0.elapsed_time(e1))
                verify_ms_l.append(e1.elapsed_time(e2))
                backfill_ms_l.append(e_bf0.elapsed_time(e_bf1))
                step_ms_l.append(e0.elapsed_time(e3))
                ux_l.append(float(self.cg_u_sum.item()) / self.n_layers if mode == "ssv_merged_bf16tc" else 1.0)
                if mode == "ssv_merged_bf16tc":
                    u_max_obs = max(u_max_obs, int(self.cg_u_max.item()))
                    u_trunc_obs += int(self.cg_u_trunc.item())

        v_graph.reset()
        del v_graph
        gc.collect()
        torch.cuda.empty_cache()

        wall_s = sum(step_ms_l) / 1000.0
        mean_step_ms = statistics.mean(step_ms_l)
        mean_draft_ms = statistics.mean(draft_ms_l)
        mean_verify_ms = statistics.mean(verify_ms_l)
        mean_bf_ms = statistics.mean(backfill_ms_l)
        mean_attn_derived_ms = max(0.05, mean_verify_ms - self.non_attn_ms)
        mean_rej_ms = max(0.0, mean_step_ms - mean_draft_ms - mean_verify_ms - mean_bf_ms)
        real_tps = tot_committed / max(1e-9, wall_s)
        acc_rate = tot_accepted / max(1, tot_proposed)
        e_commit = tot_committed / float(n_steps * B)
        mean_ux = statistics.mean(ux_l) if ux_l else 1.0

        bytes_per_tok = self.n_layers * 2 * self.H_KV * self.D * 2
        sum_b = self.n_layers * B * self.H_KV * self.M * 2 * self.D * (1 if self.use_fp8_sum else 2)
        var_b = self.n_layers * B * self.H_KV * self.S_var * (2 * self.D) * 2
        avg_k = statistics.mean(k_per_layer)
        if mode == "dense":
            dram_gib = (B * (self.L_init + self.QL) * bytes_per_tok) / (1024 ** 3)
        elif mode == "ssv_merged_bf16tc":
            dram_gib = (B * (384 + avg_k * mean_ux * self.b_blk + self.QL) * bytes_per_tok + sum_b) / (1024 ** 3)
        else:
            uses_var = mode.startswith("sampled_z_") or mode.startswith("calibrated_aggq_")
            dram_gib = (B * (384 + avg_k * self.b_blk + self.QL) * bytes_per_tok + sum_b + (var_b if uses_var else 0)) / (1024 ** 3)

        return {
            "real_e2e_tps": round(real_tps, 1),
            "step_ms": round(mean_step_ms, 2),
            "verify_ms": round(mean_verify_ms, 2),
            "attn_derived_ms": round(mean_attn_derived_ms, 2),
            "non_attn_ms": round(self.non_attn_ms, 2),
            "draft_ms": round(mean_draft_ms, 2),
            "backfill_ms": round(mean_bf_ms, 3),
            "reject_ms": round(mean_rej_ms, 2),
            "backfill_mode": backfill_mode,
            "backfill_calls": tot_backfill_calls,
            "proposed_draft_tok": tot_proposed,
            "accepted_draft_tok": tot_accepted,
            "committed_tok": tot_committed,
            "draft_accept_rate_pct": round(100.0 * acc_rate, 2),
            "real_tok_per_verify": round(e_commit, 3),
            "empirical_union_x": round(mean_ux, 3),
            "u_max_actual": u_max_obs,
            "u_cap_used": u_cap_used if mode == "ssv_merged_bf16tc" else 0,
            "u_trunc_events": u_trunc_obs,
            "u_total_instances": (n_steps * self.n_layers * B * self.H_KV) if mode == "ssv_merged_bf16tc" else 0,
            "all_accept_lane_steps": tot_all_acc,
            "all_accept_rate_pct": round(100.0 * tot_all_acc / max(1, B * n_steps), 2),
            "dram_read_gib": round(dram_gib, 3),
            "attn_eff_bw_gbs": round((dram_gib * 1.07374) / max(1e-6, mean_attn_derived_ms / 1000.0), 1),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated(self.dev) / (1024 ** 3), 2),
        }

    @torch.no_grad()
    def run_single_verify_logits(
        self,
        *,
        mode: str,
        k_per_layer: list[int],
        verify_ids: torch.Tensor,
        t_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Single eager Target Verify step (returning exact (B, QL, V_t) logits) for
        white-box fidelity, numerical parity, and multi-slot causality audits.
        Restores KV tails at >= L_init afterward so calls are 100% pure & non-destructive.
        """
        self._reset_episode_kv_tail()
        self.cg_t_ids.copy_(verify_ids)
        self.cg_t_lens.copy_(t_lens)
        _body, _ = self._make_verify_body(mode=mode, k_per_layer=k_per_layer)
        _body()
        out = self.cg_t_logits.clone()
        self._reset_episode_kv_tail()
        return out


# ==============================================================================
# 4. Shared-Prefill Variable-Length Speculative Decoder (Unified 7B Quality Suite)
# ==============================================================================
class SharedPrefillSpecQualityRunner:
    """Prefills each variable-length long-context prompt ONCE (Target + Draft), then runs
    exact greedy/stochastic speculative decoding across ALL sparse & dense arms on the
    EXACT SAME prefilled KV cache (zero prefill drift, 5x faster multi-arm evaluation!).
    """

    def __init__(
        self,
        target,
        draft,
        max_prompt_len: int,
        max_gen: int,
        K: int,
        device: torch.device,
        n_sms: int,
        alpha: float = 0.65,
        d_win: int = 2048,
    ):
        self.target = target
        self.draft = draft
        self.max_prompt_len = int(max_prompt_len)
        self.max_gen = int(max_gen)
        self.K = int(K)
        self.QL = self.K + 1
        self.dev = device
        self.n_sms = n_sms
        self.alpha = float(alpha)

        tc = target.config
        self.n_layers = int(tc.num_hidden_layers)
        self.H_Q = int(tc.num_attention_heads)
        self.H_KV = int(tc.num_key_value_heads)
        self.GQA = self.H_Q // self.H_KV
        self.D = int(tc.hidden_size) // self.H_Q
        self.hidden_size = int(tc.hidden_size)
        self.V_t = int(tc.vocab_size)
        self.QG_PAD = next_pow2(max(16, self.QL * self.GQA))
        self.sm_scale = 1.0 / math.sqrt(self.D)

        dc = draft.config
        self.n_dlayers = int(dc.num_hidden_layers)
        self.D_HQ = int(dc.num_attention_heads)
        self.D_HKV = int(dc.num_key_value_heads)
        self.D_GQA = self.D_HQ // self.D_HKV
        self.D_D = int(dc.hidden_size) // self.D_HQ
        self.D_hidden = int(dc.hidden_size)
        self.V_d = int(dc.vocab_size)
        self.V_align = max(self.V_t, self.V_d)
        self.d_sm_scale = 1.0 / math.sqrt(self.D_D)

        self.b_blk, self.sink_tok, self.recent_tok = 64, 128, 256
        self.S_var = 128
        self.L_cap = self.max_prompt_len + self.max_gen + self.QL + 16
        self.D_win_max = int(d_win)
        self.D_cap = self.D_win_max + self.max_gen + self.QL + 16
        props = torch.cuda.get_device_properties(device)
        self.use_fp8_sum = (props.major > 8) or (props.major == 8 and props.minor >= 9)

        self.w_mean = torch.full((self.QL,), 1.0 / self.QL, dtype=torch.float32, device=device)
        self.w_anchor = torch.tensor([1.0] + [0.0] * (self.QL - 1), dtype=torch.float32, device=device)
        a75_tail = 0.25 / max(1, self.K)
        self.w_anchor75 = torch.tensor([0.75] + [a75_tail] * self.K, dtype=torch.float32, device=device)

        # Single-item reusable KV buffers (allocated ONCE!)
        self.k_caches = [torch.zeros((1, self.H_KV, self.L_cap, self.D), dtype=torch.bfloat16, device=device) for _ in range(self.n_layers)]
        self.v_caches = [torch.zeros((1, self.H_KV, self.L_cap, self.D), dtype=torch.bfloat16, device=device) for _ in range(self.n_layers)]
        self.dk_caches = [torch.zeros((1, self.D_HKV, self.D_cap, self.D_D), dtype=torch.bfloat16, device=device) for _ in range(self.n_dlayers)]
        self.dv_caches = [torch.zeros((1, self.D_HKV, self.D_cap, self.D_D), dtype=torch.bfloat16, device=device) for _ in range(self.n_dlayers)]

        self.n_split_max = 64
        self.mid_o = torch.empty((1, self.H_KV, self.n_split_max, self.QL, self.GQA, self.D), dtype=torch.float32, device=device)
        self.mid_lse = torch.empty((1, self.H_KV, self.n_split_max, self.QL, self.GQA), dtype=torch.float32, device=device)
        self.b_idx_2d = torch.zeros((1, 1), dtype=torch.long, device=device)
        self.ql_arange = torch.arange(self.QL, device=device, dtype=torch.long).unsqueeze(0)
        self.qg_bits = torch.ones(self.QL * self.GQA, dtype=torch.int64, device=device) << torch.arange(
            self.QL * self.GQA, dtype=torch.int64, device=device
        )

        # Per-prompt state
        self.cur_L = 0
        self.cur_M = 0
        self.cur_body_lo = self.sink_tok
        self.cur_body_hi = self.sink_tok
        self.cur_D_win = 0
        self.cur_anchor = 0
        self.cur_sums: list[dict[str, Any]] = []
        self.cur_scores_buf: torch.Tensor | None = None
        self.cur_dense_idx: torch.Tensor | None = None

    @torch.no_grad()
    def prefill_prompt(self, prompt_ids: list[int]) -> int:
        ids = prompt_ids[: self.max_prompt_len]
        L = len(ids)
        self.cur_L = L
        self.cur_M = max(1, (L - self.sink_tok - self.recent_tok) // self.b_blk)
        self.cur_body_lo = self.sink_tok
        self.cur_body_hi = self.cur_body_lo + self.cur_M * self.b_blk
        self.cur_D_win = min(self.D_win_max, L)

        ids_t = torch.tensor([ids], dtype=torch.long, device=self.dev)
        chunk = 4096
        last_h = None
        for s in range(0, L, chunk):
            e = min(L, s + chunk)
            cl = e - s
            pos = torch.arange(s, e, device=self.dev, dtype=torch.long).unsqueeze(0)
            h = self.target.model.embed_tokens(ids_t[:, s:e])
            cos, sin = self.target.model.rotary_emb(h, pos)
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            for li, layer in enumerate(self.target.model.layers):
                resid = h
                hn = layer.input_layernorm(h)
                sa = layer.self_attn
                q = sa.q_proj(hn).view(1, cl, self.H_Q, self.D).transpose(1, 2)
                k = sa.k_proj(hn).view(1, cl, self.H_KV, self.D).transpose(1, 2)
                v = sa.v_proj(hn).view(1, cl, self.H_KV, self.D).transpose(1, 2)
                q, k = apply_rope(q, k, cos, sin)
                self.k_caches[li][0, :, s:e, :].copy_(k[0])
                self.v_caches[li][0, :, s:e, :].copy_(v[0])
                ao = triton_chunked_causal_gqa_attn(
                    q, self.k_caches[li][:, :, :e, :], self.v_caches[li][:, :, :e, :], q_start=s
                )
                h = resid + sa.o_proj(ao.transpose(1, 2).contiguous().view(1, cl, self.hidden_size))
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            if e == L:
                last_h = self.target.model.norm(h[:, -1:, :])
        self.cur_anchor = int(self.target.lm_head(last_h)[0, 0].argmax().item())

        # Draft prefill over last cur_D_win tokens
        d_ids = ids_t[:, -self.cur_D_win :]
        d_pos = torch.arange(0, self.cur_D_win, device=self.dev, dtype=torch.long).unsqueeze(0)
        dh = self.draft.model.embed_tokens(d_ids)
        dcos, dsin = self.draft.model.rotary_emb(dh, d_pos)
        dcos, dsin = dcos.unsqueeze(1), dsin.unsqueeze(1)
        for li, dl in enumerate(self.draft.model.layers):
            dres = dh
            dhn = dl.input_layernorm(dh)
            dsa = dl.self_attn
            dq = dsa.q_proj(dhn).view(1, self.cur_D_win, self.D_HQ, self.D_D).transpose(1, 2)
            dk = dsa.k_proj(dhn).view(1, self.cur_D_win, self.D_HKV, self.D_D).transpose(1, 2)
            dv = dsa.v_proj(dhn).view(1, self.cur_D_win, self.D_HKV, self.D_D).transpose(1, 2)
            dq, dk = apply_rope(dq, dk, dcos, dsin)
            self.dk_caches[li][0, :, : self.cur_D_win, :].copy_(dk[0])
            self.dv_caches[li][0, :, : self.cur_D_win, :].copy_(dv[0])
            dao = F.scaled_dot_product_attention(dq, dk, dv, is_causal=True, enable_gqa=True)
            dh = dres + dsa.o_proj(dao.transpose(1, 2).contiguous().view(1, self.cur_D_win, self.D_hidden))
            dh = dh + dl.mlp(dl.post_attention_layernorm(dh))

        self.cur_sums = [
            build_cr64_summary(
                self.k_caches[li][:, :, self.cur_body_lo : self.cur_body_hi, :],
                b_blk=self.b_blk, s_var=self.S_var, use_fp8_sum=self.use_fp8_sum,
            )
            for li in range(self.n_layers)
        ]
        self.cur_scores_buf = torch.empty((1, self.H_KV, self.cur_M), dtype=torch.float32, device=self.dev)
        self.cur_dense_idx = torch.arange(0, self.cur_M, device=self.dev, dtype=torch.int32).view(1, 1, -1).expand(1, self.H_KV, -1).contiguous()
        return self.cur_anchor

    @torch.no_grad()
    def _draft_step_1(self, tok_id: int, pos_i: int) -> torch.Tensor:
        tok_t = torch.tensor([[tok_id]], dtype=torch.long, device=self.dev)
        pos_t = torch.tensor([[pos_i]], dtype=torch.long, device=self.dev)
        dh = self.draft.model.embed_tokens(tok_t)
        dcos, dsin = self.draft.model.rotary_emb(dh, pos_t)
        dcos, dsin = dcos.unsqueeze(1), dsin.unsqueeze(1)
        k_end = pos_i + 1
        for li, dl in enumerate(self.draft.model.layers):
            dres = dh
            dhn = dl.input_layernorm(dh)
            dsa = dl.self_attn
            dq = dsa.q_proj(dhn).view(1, 1, self.D_HQ, self.D_D).transpose(1, 2)
            dk = dsa.k_proj(dhn).view(1, 1, self.D_HKV, self.D_D).transpose(1, 2)
            dv = dsa.v_proj(dhn).view(1, 1, self.D_HKV, self.D_D).transpose(1, 2)
            dq, dk = apply_rope(dq, dk, dcos, dsin)
            self.dk_caches[li][0, :, pos_i, :].copy_(dk[0, :, 0, :])
            self.dv_caches[li][0, :, pos_i, :].copy_(dv[0, :, 0, :])
            dao = F.scaled_dot_product_attention(
                dq,
                self.dk_caches[li][:, :, :k_end, :],
                self.dv_caches[li][:, :, :k_end, :],
                is_causal=False,
                enable_gqa=True,
            )
            dh = dres + dsa.o_proj(dao.transpose(1, 2).contiguous().view(1, 1, self.D_hidden))
            dh = dh + dl.mlp(dl.post_attention_layernorm(dh))
        return self.draft.lm_head(self.draft.model.norm(dh))[0, 0].float()

    @torch.no_grad()
    def decode_arm_spec_greedy(
        self,
        *,
        mode: str,
        k_sel: int,
        max_new_tokens: int,
        eos_token_ids: set[int],
    ) -> dict[str, Any]:
        """Exact greedy speculative decoding (K=self.K) on the currently prefilled KV cache."""
        # Reset only tails beyond prompt/draft window
        for li in range(self.n_layers):
            self.k_caches[li][:, :, self.cur_L : self.cur_L + max_new_tokens + self.QL + 4, :].zero_()
            self.v_caches[li][:, :, self.cur_L : self.cur_L + max_new_tokens + self.QL + 4, :].zero_()
        for li in range(self.n_dlayers):
            self.dk_caches[li][:, :, self.cur_D_win : self.cur_D_win + max_new_tokens + self.QL + 4, :].zero_()
            self.dv_caches[li][:, :, self.cur_D_win : self.cur_D_win + max_new_tokens + self.QL + 4, :].zero_()

        k_eff = self.cur_M if (mode == "dense" or k_sel >= self.cur_M) else max(4, min(int(k_sel), self.cur_M))
        is_ssv = mode == "ssv_merged_bf16tc" and k_eff < self.cur_M
        u_cap = min(self.cur_M, max(k_eff * 10, k_eff + 128)) if is_ssv else k_eff
        ns_use = min(
            self.n_split_max,
            choose_n_split(1, self.H_KV, self.n_sms, min_blks_per_split=2, k_blocks=(min(self.cur_M, int(k_eff * 3)) if is_ssv else k_eff)),
        )

        out_tokens = [self.cur_anchor]
        if self.cur_anchor in eos_token_ids:
            return {
                "token_ids": out_tokens, "n_tokens": 1, "acc_rate_pct": 100.0, "steps": 0,
                "k_eff": k_eff, "M": self.cur_M, "active_sparse": False,
                "decode_wall_s": 0.0, "decode_tps": 0.0, "tok_per_verify": 0.0,
                "empirical_union_x": 1.0, "u_trunc_events": 0, "logical_kv_read_gib_step": 0.0,
            }

        anchor = self.cur_anchor
        t_len = self.cur_L
        d_len = self.cur_D_win
        tot_prop = tot_acc = n_steps = 0
        u_sum_total = 0.0
        u_trunc_total = 0
        lprev_t = torch.empty((1,), dtype=torch.int32, device=self.dev)
        torch.cuda.synchronize()
        t_dec0 = time.perf_counter()

        while len(out_tokens) < max_new_tokens:
            # 1. Draft K greedy tokens
            d_toks = []
            cur_in = anchor
            for j in range(self.K):
                d_logits = self._draft_step_1(cur_in, d_len + j)
                nxt = int(d_logits.argmax().item())
                d_toks.append(nxt)
                cur_in = nxt

            # 2. Target Verify [anchor, d_1, ..., d_K]
            v_ids = torch.tensor([[anchor] + d_toks], dtype=torch.long, device=self.dev)
            lprev_t[0] = t_len
            pos = torch.arange(t_len, t_len + self.QL, device=self.dev, dtype=torch.long).unsqueeze(0)
            h = self.target.model.embed_tokens(v_ids)
            cos, sin = self.target.model.rotary_emb(h, pos)
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)

            for li, layer in enumerate(self.target.model.layers):
                resid = h
                hn = layer.input_layernorm(h)
                sa = layer.self_attn
                q = sa.q_proj(hn).view(1, self.QL, self.H_Q, self.D).transpose(1, 2)
                k = sa.k_proj(hn).view(1, self.QL, self.H_KV, self.D).transpose(1, 2)
                v = sa.v_proj(hn).view(1, self.QL, self.H_KV, self.D).transpose(1, 2)
                q, k = apply_rope(q, k, cos, sin)
                self.k_caches[li][0, :, t_len : t_len + self.QL, :].copy_(k[0])
                self.v_caches[li][0, :, t_len : t_len + self.QL, :].copy_(v[0])
                q5 = q.view(1, self.H_KV, self.GQA, self.QL, self.D).permute(0, 1, 3, 2, 4).contiguous()

                if is_ssv:
                    sinfo = self.cur_sums[li]
                    q_bf = q5.reshape(self.H_KV, self.QL * self.GQA, self.D)
                    sa_bf = sinfo["sa_bf"].reshape(self.H_KV, self.cur_M, self.D)
                    sb_bf = sinfo["sb_bf"].reshape(self.H_KV, self.cur_M, self.D)
                    sc = torch.bmm(q_bf, sa_bf.transpose(1, 2)).float() + self.alpha * torch.bmm(q_bf.abs(), sb_bf.transpose(1, 2)).float()
                    top_qg = torch.topk(sc, k=k_eff, dim=-1).indices
                    bit_grid = torch.zeros((self.H_KV, self.cur_M), dtype=torch.int64, device=self.dev)
                    bits_exp = self.qg_bits.view(1, self.QL * self.GQA, 1).expand(self.H_KV, self.QL * self.GQA, k_eff)
                    bit_grid.scatter_add_(1, top_qg.reshape(self.H_KV, -1), bits_exp.reshape(self.H_KV, -1))
                    in_union = bit_grid != 0
                    u_lens = in_union.sum(dim=1).to(torch.int32)
                    u_sum_total += float(u_lens.float().mean().item()) / float(max(1, k_eff))
                    u_trunc_total += int((u_lens > u_cap).sum().item())
                    order = (~in_union).to(torch.int8).argsort(dim=1, stable=True)[:, :u_cap]
                    u_idx = order.to(torch.int32).view(1, self.H_KV, u_cap).contiguous()
                    u_msk = bit_grid.gather(1, order).view(1, self.H_KV, u_cap).contiguous()
                    u_len_2d = u_lens.view(1, self.H_KV).contiguous()
                    _qwen_ssv_merged_masked_gather_param_kernel[(ns_use, self.H_KV)](
                        q5, self.k_caches[li], self.v_caches[li], u_idx, u_msk, u_len_2d, lprev_t,
                        self.mid_o, self.mid_lse, self.cur_body_lo, self.cur_body_hi, u_cap, self.sm_scale,
                        q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                        self.k_caches[li].stride(0), self.k_caches[li].stride(1), self.k_caches[li].stride(2),
                        u_idx.stride(0), u_idx.stride(1),
                        self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3), self.mid_o.stride(4),
                        self.mid_lse.stride(0), self.mid_lse.stride(1), self.mid_lse.stride(2), self.mid_lse.stride(3),
                        H_KV=self.H_KV, N_SPLIT=ns_use, Q_LEN=self.QL, GQA=self.GQA, QG_PAD=self.QG_PAD, D=self.D, B_BLK=self.b_blk,
                        num_warps=4,
                    )
                else:
                    if mode == "dense" or k_eff >= self.cur_M:
                        sel_idx = self.cur_dense_idx
                    else:
                        sc_p = score_stage1_fair(
                            mode, q5, self.cur_sums[li], self.cur_scores_buf,
                            w_mean=self.w_mean, w_anchor=self.w_anchor, w_anchor75=self.w_anchor75, alpha=self.alpha,
                        )
                        sel_idx = torch.topk(sc_p, k=k_eff, dim=-1).indices.sort(dim=-1).values.to(torch.int32).contiguous()

                    _qwen_stage3_dynlen_gather_param_kernel[(ns_use, self.H_KV)](
                        q5, self.k_caches[li], self.v_caches[li], sel_idx, lprev_t,
                        self.mid_o, self.mid_lse, self.cur_body_lo, self.cur_body_hi, k_eff, self.sm_scale,
                        q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                        self.k_caches[li].stride(0), self.k_caches[li].stride(1), self.k_caches[li].stride(2),
                        sel_idx.stride(0), sel_idx.stride(1),
                        self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3), self.mid_o.stride(4),
                        self.mid_lse.stride(0), self.mid_lse.stride(1), self.mid_lse.stride(2), self.mid_lse.stride(3),
                        H_KV=self.H_KV, N_SPLIT=ns_use, Q_LEN=self.QL, GQA=self.GQA, QG_PAD=self.QG_PAD, D=self.D, B_BLK=self.b_blk,
                        num_warps=4,
                    )
                ao5 = merge_splits(self.mid_o[:, :, :ns_use], self.mid_lse[:, :, :ns_use])
                ao = ao5.permute(0, 2, 1, 3, 4).contiguous().view(1, self.QL, self.hidden_size)
                h = resid + sa.o_proj(ao)
                h = h + layer.mlp(layer.post_attention_layernorm(h))

            t_arg = self.target.lm_head(self.target.model.norm(h))[0].argmax(dim=-1).tolist()

            # 3. Exact greedy prefix acceptance + all-accept draft KV backfill
            n_acc = 0
            for j in range(self.K):
                if t_arg[j] == d_toks[j]:
                    n_acc += 1
                else:
                    break
            emitted = d_toks[:n_acc] + [t_arg[n_acc]]
            if n_acc == self.K:
                # Exact backfill of d_K at d_len + K before advancing d_len by K + 1!
                self._draft_step_1(d_toks[self.K - 1], d_len + self.K)

            tot_prop += self.K
            tot_acc += n_acc
            n_steps += 1

            hit_eos = False
            for tk in emitted:
                out_tokens.append(tk)
                if tk in eos_token_ids or len(out_tokens) >= max_new_tokens:
                    hit_eos = True
                    break
            if hit_eos:
                break

            t_len += n_acc + 1
            d_len += n_acc + 1
            anchor = t_arg[n_acc]

        torch.cuda.synchronize()
        dec_wall_s = max(1e-6, time.perf_counter() - t_dec0)
        mean_ux = (u_sum_total / max(1, n_steps * self.n_layers)) if is_ssv else 1.0
        bytes_per_tok = self.n_layers * 2 * self.H_KV * self.D * 2
        sum_b = self.n_layers * self.H_KV * self.cur_M * 2 * self.D * (1 if self.use_fp8_sum else 2)
        var_b = self.n_layers * self.H_KV * self.S_var * (2 * self.D) * 2
        if mode == "dense" or k_eff >= self.cur_M:
            kv_read_gib = ((self.cur_L + self.QL) * bytes_per_tok) / (1024 ** 3)
        elif is_ssv:
            kv_read_gib = ((384 + k_eff * mean_ux * self.b_blk + self.QL) * bytes_per_tok + sum_b) / (1024 ** 3)
        else:
            uses_var = mode.startswith("sampled_z_") or mode.startswith("calibrated_aggq_")
            kv_read_gib = ((384 + k_eff * self.b_blk + self.QL) * bytes_per_tok + sum_b + (var_b if uses_var else 0)) / (1024 ** 3)
        gen_tok_after_prefill = max(0, len(out_tokens) - 1)

        return {
            "token_ids": out_tokens,
            "n_tokens": len(out_tokens),
            "acc_rate_pct": round(100.0 * tot_acc / max(1, tot_prop), 2),
            "tok_per_verify": round(gen_tok_after_prefill / max(1, n_steps), 3),
            "steps": n_steps,
            "decode_wall_s": round(dec_wall_s, 4),
            "decode_tps": round(gen_tok_after_prefill / dec_wall_s, 2),
            "empirical_union_x": round(mean_ux, 3),
            "u_trunc_events": u_trunc_total,
            "logical_kv_read_gib_step": round(kv_read_gib, 4),
            "k_eff": k_eff,
            "M": self.cur_M,
            "active_sparse": bool(mode != "dense" and k_eff < self.cur_M),
        }
