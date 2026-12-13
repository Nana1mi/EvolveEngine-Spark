"""
Phase B10 Suite 5 (P1 Cross-Hardware Validation on Datacenter HBM / Workstation GDDR7 GPUs:
H100 / RTX PRO 6000 G4 / A100-SXM4):

Upgraded v2 with:
  - torch.zeros KV caches (eliminates 0.0 * NaN on multi-lane length divergence at B>=4!)
  - Automatic SM-aware summary dtype: FP8 E4M3 on SM>=8.9 (H100 SM90, PRO 6000 SM120, GB10 SM121)
    and BF16 on SM80 (A100 Ampere, which lacks native fp8e4nv hardware support).
  - Full torch.cuda.CUDAGraph capture & replay for BOTH Part 1 (36L Kernel Crossover up to 256K)
    AND Part 2 (Genuine Online Continuous Multi-Step Qwen2.5-3B + 0.5B Speculative Decoding,
    including CUDA-Graphed 24L Draft & 36L Target Verify across ALL 7 arms incl. authentic
    GPU-bitmasked SSV-Merged!) — eliminating Colab vCPU Python dispatch bottlenecks so timings
    reflect TRUE GPU HBM/GDDR7 hardware performance (just like SGLang CUDA Graphs on GB10!).

Supports `--smoke` for a 15-second end-to-end CUDA-Graph & multi-lane verification check.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# ==============================================================================
# 0. Helpers: RoPE, Vectorized Top-P, SKIVE-Inspired Budgets, Split-K Merge
# ==============================================================================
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


def compute_skive_inspired_layer_budgets(layer_weights: list[float], total_k: int, k_min: int, k_max: int) -> list[int]:
    """SKIVE-inspired non-uniform per-layer block budget allocation.

    Maximizes the separable concave surrogate utility ``sum_l w_l * log(1 + k_l / 8.0)``
    subject to ``sum_l k_l == total_k`` and ``k_min <= k_l <= k_max`` via exact greedy
    marginal-gain allocation (matching the B10-S1/S2 white-box & E2E baseline).

    Note: This is a SKIVE-inspired per-layer budget allocation baseline over measured
    per-layer attention-mass dispersion, NOT the full original SKIVE dynamic programming
    solver over empirical per-position acceptance probability curves.
    """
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


# Backward-compatible alias
compute_skive_dp_layer_budgets = compute_skive_inspired_layer_budgets


@torch.no_grad()
def merge_splits(mid_o: torch.Tensor, mid_lse: torch.Tensor) -> torch.Tensor:
    m_max = mid_lse.amax(dim=2, keepdim=True)
    w = torch.exp2(mid_lse - m_max)
    w_sum = w.sum(dim=2, keepdim=True).clamp_min(1e-12)
    return (mid_o * (w / w_sum).unsqueeze(-1)).sum(dim=2).to(torch.bfloat16)


def choose_n_split(B: int, H_KV: int, n_sms: int, min_blks_per_split: int = 2, k_blocks: int = 128) -> int:
    target_ctas = max(128, n_sms * 2)
    ns = (target_ctas + B * H_KV - 1) // max(1, B * H_KV)
    max_s = max(1, min(64, k_blocks // max(1, min_blks_per_split)))
    return int(min(64, max(4, min(max_s, ns))))


# ==============================================================================
# 1. Triton Kernels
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

    q = tl.load(Q_ptr + pid_h * stride_qh + offs_m[:, None] * stride_qq + offs_d[None, :], mask=mask_m[:, None], other=0.0)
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
def _qwen_stage1_score_pool_kernel(
    QA_ptr, QB_ptr, UMA_ptr, UMB_ptr, SA_ptr, SB_ptr, W_ptr, OUT_ptr,
    B, M,
    stride_qb, stride_qh, stride_qm,
    stride_sb, stride_sh, stride_sm,
    stride_ob, stride_oh,
    H_KV: tl.constexpr, Q_LEN: tl.constexpr, GQA: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, HAS_B: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H_KV
    h = pid_bh % H_KV
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_d = tl.arange(0, D)

    um_a = tl.load(UMA_ptr + (b * H_KV + h) * D + offs_d).to(tl.float32)
    sa_raw = tl.load(SA_ptr + b * stride_sb + h * stride_sh + offs_m[:, None] * stride_sm + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
    sa_bf = (sa_raw - um_a[None, :]).to(tl.bfloat16)

    if HAS_B:
        um_b = tl.load(UMB_ptr + (b * H_KV + h) * D + offs_d).to(tl.float32)
        sb_raw = tl.load(SB_ptr + b * stride_sb + h * stride_sh + offs_m[:, None] * stride_sm + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        sb_bf = (sb_raw - um_b[None, :]).to(tl.bfloat16)

    QG_PAD: tl.constexpr = 64
    offs_qg = tl.arange(0, QG_PAD)
    mask_qg = offs_qg < (Q_LEN * GQA)
    qa = tl.load(QA_ptr + b * stride_qb + h * stride_qh + offs_qg[:, None] * stride_qm + offs_d[None, :], mask=mask_qg[:, None], other=0.0)
    scores = tl.dot(qa, tl.trans(sa_bf), out_dtype=tl.float32)
    if HAS_B:
        qb = tl.load(QB_ptr + b * stride_qb + h * stride_qh + offs_qg[:, None] * stride_qm + offs_d[None, :], mask=mask_qg[:, None], other=0.0)
        scores += tl.dot(qb, tl.trans(sb_bf), out_dtype=tl.float32)

    sc_3d = tl.reshape(scores, (8, GQA, BLOCK_M))
    sc_gqa = tl.max(sc_3d, axis=1)
    offs_q = tl.arange(0, 8)
    wq = tl.load(W_ptr + offs_q, mask=offs_q < Q_LEN, other=0.0)
    pooled = tl.sum(sc_gqa * wq[:, None], axis=0)
    pooled = tl.where(mask_m, pooled, -1e9)
    tl.store(OUT_ptr + b * stride_ob + h * stride_oh + offs_m, pooled, mask=mask_m)


@triton.jit
def _qwen_stage3_dynlen_gather_kernel(
    Q_ptr, K_ptr, V_ptr, SEL_ptr, LPREV_ptr, MID_O_ptr, MID_LSE_ptr,
    BODY_LO, BODY_HI, K_SEL, SM_SCALE,
    stride_qb, stride_qh, stride_qq, stride_qg,
    stride_kb, stride_kh, stride_kl,
    stride_sb, stride_sh,
    stride_ob, stride_oh, stride_os, stride_oq, stride_og,
    stride_lb, stride_lh, stride_ls, stride_lq,
    H_KV: tl.constexpr, N_SPLIT: tl.constexpr, Q_LEN: tl.constexpr, GQA: tl.constexpr, D: tl.constexpr, B_BLK: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H_KV
    h = pid_bh % H_KV

    l_prev = tl.load(LPREV_ptr + b)
    blks_per_s = (K_SEL + N_SPLIT - 1) // N_SPLIT
    s_lo = pid_s * blks_per_s
    s_hi = tl.minimum(K_SEL, s_lo + blks_per_s)

    QG_PAD: tl.constexpr = 64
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
def _qwen_ssv_merged_masked_gather_kernel(
    Q_ptr, K_ptr, V_ptr, U_IDX_ptr, U_MASK_ptr, U_LEN_ptr, LPREV_ptr, MID_O_ptr, MID_LSE_ptr,
    BODY_LO, BODY_HI, U_CAP, SM_SCALE,
    stride_qb, stride_qh, stride_qq, stride_qg,
    stride_kb, stride_kh, stride_kl,
    stride_ub, stride_uh,
    stride_ob, stride_oh, stride_os, stride_oq, stride_og,
    stride_lb, stride_lh, stride_ls, stride_lq,
    H_KV: tl.constexpr, N_SPLIT: tl.constexpr, Q_LEN: tl.constexpr, GQA: tl.constexpr, D: tl.constexpr, B_BLK: tl.constexpr,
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

    QG_PAD: tl.constexpr = 64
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
# 2. Part 0 & Part 1: STREAM BW + CUDA-Graphed Isolated 36L Kernel Crossover Map
# ==============================================================================
@torch.no_grad()
def measure_stream_bw(dev: torch.device, gib: float = 2.0, iters: int = 40) -> dict:
    n_elems = int((gib * (1024 ** 3)) // 4)
    a = torch.empty(n_elems, dtype=torch.float32, device=dev)
    b = torch.empty(n_elems, dtype=torch.float32, device=dev)
    a.fill_(1.23)
    for _ in range(5):
        b.copy_(a)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        b.copy_(a)
    e1.record()
    torch.cuda.synchronize()
    ms = e0.elapsed_time(e1) / iters
    bw_gbs = (2.0 * n_elems * 4 / 1e9) / (ms / 1000.0)
    del a, b
    torch.cuda.empty_cache()
    return {"copy_gib": gib, "ms_per_iter": round(ms, 3), "stream_copy_gbs": round(bw_gbs, 1)}


@torch.no_grad()
def time_cudagraph(fn_36l, warmup: int = 3, reps: int = 10, pool=None) -> float:
    """Capture 36-layer kernel execution into a CUDA Graph (0 CPU launch overhead!) & time median replay ms."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn_36l()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=pool):
        fn_36l()
    torch.cuda.synchronize()

    # Warmup replay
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


@torch.no_grad()
def run_part1_isolated_36l_crossover(dev: torch.device, n_sms: int, vram_gib: float, smoke: bool = False) -> dict:
    QL = 7
    H_KV, GQA, D, B_BLK = 2, 8, 128, 64
    sm_scale = 1.0 / math.sqrt(D)
    w_mean = torch.full((QL,), 1.0 / QL, dtype=torch.float32, device=dev)
    props = torch.cuda.get_device_properties(dev)
    use_fp8_sum = (props.major > 8) or (props.major == 8 and props.minor >= 9)
    sum_dtype = torch.float8_e4m3fn if use_fp8_sum else torch.bfloat16

    if smoke:
        cfgs = [("B1_4K", 1, 4096), ("B4_4K", 4, 4096)]
    else:
        cfgs = [
            ("B1_64K",    1,  65536),
            ("B4_64K",    4,  65536),
            ("B8_64K",    8,  65536),
            ("B16_64K",  16,  65536),
            ("B24_64K",  24,  65536),
            ("B1_128K",   1, 131072),
            ("B8_128K",   8, 131072),
            ("B16_128K", 16, 131072),
            ("B4_256K",   4, 262144),
            ("B8_256K",   8, 262144),
        ]

    out = {}
    for tag, B, L in cfgs:
        bytes_1l = B * 2 * 2 * (L + QL) * D * 2
        # Cycle across enough distinct KV banks so total working set >= 512 MiB (>> H100 50MB L2) while staying < 45% VRAM!
        max_kv_bytes = int(min(24.0, vram_gib * 0.45) * (1024 ** 3))
        n_banks = max(1, min(36, int((512 * 1024 ** 2) // max(1, bytes_1l)) + 1))
        if n_banks * bytes_1l > max_kv_bytes:
            n_banks = max(1, max_kv_bytes // max(1, bytes_1l))

        M = (L - 384) // B_BLK
        body_lo = 128
        body_hi = body_lo + M * B_BLK
        k_125 = max(4, (L // 8 - 384) // B_BLK)
        k_062 = max(4, (L // 16 - 384) // B_BLK)

        ks = [torch.randn((B, H_KV, L + QL, D), dtype=torch.bfloat16, device=dev) * 0.2 for _ in range(n_banks)]
        vs = [torch.randn((B, H_KV, L + QL, D), dtype=torch.bfloat16, device=dev) * 0.2 for _ in range(n_banks)]
        q5 = torch.randn((B, H_KV, QL, GQA, D), dtype=torch.bfloat16, device=dev) * 0.2
        q_sdpa = q5.permute(0, 1, 3, 2, 4).reshape(B, 16, QL, D).contiguous()
        lprev = torch.full((B,), L, dtype=torch.int32, device=dev)
        dense_idx = torch.arange(0, M, dtype=torch.int32, device=dev).view(1, 1, -1).expand(B, H_KV, -1).contiguous()

        idx_sub = torch.linspace(0, M - 1, 128, device=dev).long()
        sums = []
        for bi in range(n_banks):
            kb = ks[bi][:, :, body_lo:body_hi, :].view(B, H_KV, M, B_BLK, D).float()
            km = kb.mean(dim=3)
            krad = (kb - km.unsqueeze(3)).abs().amax(dim=3)
            u = torch.cat([km, krad], dim=-1)
            um = u.mean(dim=2)
            sums.append({
                "sa": km.to(sum_dtype).contiguous(),
                "sb": krad.to(sum_dtype).contiguous(),
                "uma": um[:, :, :D].contiguous(),
                "umb": um[:, :, D:].contiguous(),
                "u_sub": (u[:, :, idx_sub, :] - um.unsqueeze(2)).to(torch.bfloat16).contiguous(),
            })

        ns_dense = choose_n_split(B, H_KV, n_sms, min_blks_per_split=4, k_blocks=M)
        ns_sp125 = choose_n_split(B, H_KV, n_sms, min_blks_per_split=2, k_blocks=k_125)
        ns_sp062 = choose_n_split(B, H_KV, n_sms, min_blks_per_split=2, k_blocks=k_062)
        u_3x = min(M, int(round(k_125 * 3.01)))
        ns_ssvm = choose_n_split(B, H_KV, n_sms, min_blks_per_split=2, k_blocks=u_3x)
        ns_max = max(ns_dense, ns_sp125, ns_sp062, ns_ssvm)
        mid_o = torch.empty((B, H_KV, ns_max, QL, GQA, D), dtype=torch.float32, device=dev)
        mid_lse = torch.empty((B, H_KV, ns_max, QL, GQA), dtype=torch.float32, device=dev)
        scores_buf = torch.empty((B, H_KV, M), dtype=torch.float32, device=dev)

        u_idx_3x = torch.arange(0, u_3x, dtype=torch.int32, device=dev).view(1, 1, -1).expand(B, H_KV, -1).contiguous()
        u_msk_3x = torch.full((B, H_KV, u_3x), (1 << (QL * GQA)) - 1, dtype=torch.int64, device=dev)
        u_len_3x = torch.full((B, H_KV), u_3x, dtype=torch.int32, device=dev)

        def _dense_1l(bi):
            _qwen_stage3_dynlen_gather_kernel[(ns_dense, B * H_KV)](
                q5, ks[bi], vs[bi], dense_idx, lprev,
                mid_o, mid_lse, body_lo, body_hi, M, sm_scale,
                q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                ks[bi].stride(0), ks[bi].stride(1), ks[bi].stride(2),
                dense_idx.stride(0), dense_idx.stride(1),
                mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3), mid_o.stride(4),
                mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), mid_lse.stride(3),
                H_KV=H_KV, N_SPLIT=ns_dense, Q_LEN=QL, GQA=GQA, D=D, B_BLK=B_BLK, num_warps=4,
            )
            return merge_splits(mid_o[:, :, :ns_dense], mid_lse[:, :, :ns_dense])

        parity_rel_l2 = None
        if tag == cfgs[0][0]:
            o_tri = _dense_1l(0).permute(0, 1, 3, 2, 4).reshape(B, 16, QL, D)
            cm = torch.ones((QL, L + QL), dtype=torch.bool, device=dev)
            cm[:, L:] = torch.tril(torch.ones((QL, QL), dtype=torch.bool, device=dev))
            o_ref = F.scaled_dot_product_attention(q_sdpa, ks[0], vs[0], attn_mask=cm, enable_gqa=True)
            parity_rel_l2 = float((o_tri.float() - o_ref.float()).norm() / o_ref.float().norm().clamp_min(1e-6))
            print(f"  [PARITY {tag}] Triton Dense vs PyTorch SDPA rel_l2 = {parity_rel_l2:.6f} (summary_dtype={sum_dtype})", flush=True)

        t_dense = time_cudagraph(lambda: [_dense_1l(li % n_banks) for li in range(36)])
        t_sdpa = time_cudagraph(lambda: [F.scaled_dot_product_attention(q_sdpa, ks[li % n_banks], vs[li % n_banks], is_causal=False, enable_gqa=True) for li in range(36)])

        def _ssvm_1l(bi):
            qf = q5.reshape(B * H_KV, QL * GQA, D).float()
            sa_f = sums[bi]["sa"].reshape(B * H_KV, M, D).float()
            sb_f = sums[bi]["sb"].reshape(B * H_KV, M, D).float()
            sc = torch.bmm(qf, sa_f.transpose(1, 2)) + 0.65 * torch.bmm(qf.abs(), sb_f.transpose(1, 2))
            _ = torch.topk(sc, k=k_125, dim=-1).indices
            _qwen_ssv_merged_masked_gather_kernel[(ns_ssvm, B * H_KV)](
                q5, ks[bi], vs[bi], u_idx_3x, u_msk_3x, u_len_3x, lprev,
                mid_o, mid_lse, body_lo, body_hi, u_3x, sm_scale,
                q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                ks[bi].stride(0), ks[bi].stride(1), ks[bi].stride(2),
                u_idx_3x.stride(0), u_idx_3x.stride(1),
                mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3), mid_o.stride(4),
                mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), mid_lse.stride(3),
                H_KV=H_KV, N_SPLIT=ns_ssvm, Q_LEN=QL, GQA=GQA, D=D, B_BLK=B_BLK, num_warps=4,
            )
            return merge_splits(mid_o[:, :, :ns_ssvm], mid_lse[:, :, :ns_ssvm])

        t_ssvm = time_cudagraph(lambda: [_ssvm_1l(li % n_banks) for li in range(36)])

        def _stage1_1l(bi):
            qf = q5.reshape(B * H_KV, QL * GQA, D).float()
            v_q = torch.cat([qf, 0.65 * qf.abs()], dim=-1)
            us = sums[bi]["u_sub"].view(B * H_KV, 128, 2 * D)
            proj = torch.bmm(v_q.to(torch.bfloat16), us.transpose(1, 2)).float()
            inv_std = proj.square().mean(dim=-1).clamp_min(1e-10).rsqrt()
            v_cal = (v_q * inv_std.unsqueeze(-1)).to(torch.bfloat16)
            qa = v_cal[:, :, :D].view(B, H_KV, QL * GQA, D).contiguous()
            qb = v_cal[:, :, D:].view(B, H_KV, QL * GQA, D).contiguous()
            _qwen_stage1_score_pool_kernel[(triton.cdiv(M, 64), B * H_KV)](
                qa, qb, sums[bi]["uma"], sums[bi]["umb"], sums[bi]["sa"], sums[bi]["sb"], w_mean, scores_buf,
                B, M, qa.stride(0), qa.stride(1), qa.stride(2),
                sums[bi]["sa"].stride(0), sums[bi]["sa"].stride(1), sums[bi]["sa"].stride(2),
                scores_buf.stride(0), scores_buf.stride(1),
                H_KV=H_KV, Q_LEN=QL, GQA=GQA, D=D, BLOCK_M=64, HAS_B=True, num_warps=4,
            )

        t_stage1 = time_cudagraph(lambda: [_stage1_1l(li % n_banks) for li in range(36)])

        def _ours_1l(bi, k_sel, ns_use):
            _stage1_1l(bi)
            sel_idx = torch.topk(scores_buf, k=k_sel, dim=-1).indices.sort(dim=-1).values.to(torch.int32).contiguous()
            _qwen_stage3_dynlen_gather_kernel[(ns_use, B * H_KV)](
                q5, ks[bi], vs[bi], sel_idx, lprev,
                mid_o, mid_lse, body_lo, body_hi, k_sel, sm_scale,
                q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                ks[bi].stride(0), ks[bi].stride(1), ks[bi].stride(2),
                sel_idx.stride(0), sel_idx.stride(1),
                mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3), mid_o.stride(4),
                mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), mid_lse.stride(3),
                H_KV=H_KV, N_SPLIT=ns_use, Q_LEN=QL, GQA=GQA, D=D, B_BLK=B_BLK, num_warps=4,
            )
            return merge_splits(mid_o[:, :, :ns_use], mid_lse[:, :, :ns_use])

        t_ours12 = time_cudagraph(lambda: [_ours_1l(li % n_banks, k_125, ns_sp125) for li in range(36)])
        t_ours06 = time_cudagraph(lambda: [_ours_1l(li % n_banks, k_062, ns_sp062) for li in range(36)])

        dense_gib = (36 * B * (L + QL) * 2 * H_KV * D * 2) / (1024 ** 3)
        dense_bw = (dense_gib * 1.07374) / (t_dense / 1000.0)
        sdpa_bw = (dense_gib * 1.07374) / (t_sdpa / 1000.0)

        out[tag] = {
            "B": B, "L": L, "n_banks": n_banks, "ns_dense": ns_dense, "summary_dtype": str(sum_dtype),
            "dense_dram_gib": round(dense_gib, 2),
            "dense_triton_36l_ms": round(t_dense, 2), "dense_triton_bw_gbs": round(dense_bw, 1),
            "dense_sdpa_36l_ms": round(t_sdpa, 2), "dense_sdpa_bw_gbs": round(sdpa_bw, 1),
            "ssv_merged_3x_36l_ms": round(t_ssvm, 2),
            "ours_stage1_zscore_36l_ms": round(t_stage1, 2),
            "ours_12.5%_36l_ms": round(t_ours12, 2),
            "ours_6.25%_36l_ms": round(t_ours06, 2),
            "speedup_12.5%_vs_dense": round(t_dense / max(0.01, t_ours12), 2),
            "speedup_6.25%_vs_dense": round(t_dense / max(0.01, t_ours06), 2),
            "speedup_12.5%_vs_sdpa": round(t_sdpa / max(0.01, t_ours12), 2),
            "speedup_12.5%_vs_ssvm": round(t_ssvm / max(0.01, t_ours12), 2),
            "speedup_6.25%_vs_ssvm": round(t_ssvm / max(0.01, t_ours06), 2),
        }
        if parity_rel_l2 is not None:
            out[tag]["dense_parity_rel_l2"] = round(parity_rel_l2, 6)
        print(
            f"  [P1 CG {tag:8s}] Dense={t_dense:6.2f}ms ({dense_bw:6.0f}GB/s) | SDPA={t_sdpa:6.2f}ms ({sdpa_bw:5.0f}GB/s) | "
            f"SSV-M={t_ssvm:5.2f}ms | Ours12.5={t_ours12:5.2f}ms ({t_dense/t_ours12:4.2f}x Dn, {t_ssvm/t_ours12:4.2f}x SSV) | "
            f"Ours6.25={t_ours06:5.2f}ms ({t_dense/t_ours06:4.2f}x Dn, {t_ssvm/t_ours06:4.2f}x SSV) | S1={t_stage1:4.2f}ms",
            flush=True,
        )
        del ks, vs, sums, mid_o, mid_lse, scores_buf
        gc.collect()
        torch.cuda.empty_cache()
    return out


# ==============================================================================
# 3. Part 2: CUDA-Graphed Real Online Multi-Step Qwen2.5-3B + 0.5B E2E
# ==============================================================================
class OnlineQwenCUDAGraphEngine:
    def __init__(self, target, draft, B: int, L_init: int, max_gen: int, K: int, device: torch.device, n_sms: int):
        self.target = target
        self.draft = draft
        self.B, self.L_init, self.max_gen, self.K, self.QL = B, L_init, max_gen, K, K + 1
        self.dev = device
        self.n_sms = n_sms
        self.n_layers = target.config.num_hidden_layers  # 36
        self.n_dlayers = draft.config.num_hidden_layers  # 24
        self.H_KV, self.GQA, self.D = 2, 8, 128
        self.b_blk, self.sink_tok, self.recent_tok = 64, 128, 256
        self.body_lo = self.sink_tok
        self.M = max(1, (L_init - self.sink_tok - self.recent_tok) // self.b_blk)
        self.body_hi = self.body_lo + self.M * self.b_blk
        self.sm_scale = 1.0 / math.sqrt(self.D)
        self.n_split_max = choose_n_split(B, self.H_KV, n_sms, min_blks_per_split=2, k_blocks=self.M)
        self.S_var = 128
        self.L_cap = L_init + max_gen + self.QL + 16
        self.D_win = 2048
        self.D_cap = self.D_win + max_gen + self.QL + 16
        props = torch.cuda.get_device_properties(device)
        self.use_fp8_sum = (props.major > 8) or (props.major == 8 and props.minor >= 9)

        self.w_mean = torch.full((self.QL,), 1.0 / self.QL, dtype=torch.float32, device=device)
        self.w_anchor = torch.tensor([1.0] + [0.0] * (self.QL - 1), dtype=torch.float32, device=device)
        self.scores_buf = torch.empty((B, self.H_KV, self.M), dtype=torch.float32, device=device)
        self.mid_o = torch.empty((B, self.H_KV, self.n_split_max, self.QL, self.GQA, self.D), dtype=torch.float32, device=device)
        self.mid_lse = torch.empty((B, self.H_KV, self.n_split_max, self.QL, self.GQA), dtype=torch.float32, device=device)
        self.dense_idx = torch.arange(0, self.M, device=device, dtype=torch.int32).view(1, 1, -1).expand(B, 2, -1).contiguous()
        self.qg_bits = torch.ones(self.QL * self.GQA, dtype=torch.int64, device=device) << torch.arange(self.QL * self.GQA, dtype=torch.int64, device=device)

        # ZERO-INITIALIZED KV caches (eliminates 0.0 * NaN in masked multi-lane padding!)
        self.k_caches = [torch.zeros((B, 2, self.L_cap, 128), dtype=torch.bfloat16, device=device) for _ in range(self.n_layers)]
        self.v_caches = [torch.zeros((B, 2, self.L_cap, 128), dtype=torch.bfloat16, device=device) for _ in range(self.n_layers)]
        self.dk_caches = [torch.zeros((B, 2, self.D_cap, 64), dtype=torch.bfloat16, device=device) for _ in range(self.n_dlayers)]
        self.dv_caches = [torch.zeros((B, 2, self.D_cap, 64), dtype=torch.bfloat16, device=device) for _ in range(self.n_dlayers)]

        # Persistent index tensors for CUDA Graphs (NEVER allow local index tensors to be GC'd after capture!)
        self.cg_b_idx_1d = torch.arange(B, device=device)
        self.cg_b_idx_2d = torch.arange(B, device=device).unsqueeze(1)
        self.cg_ql_arange = torch.arange(self.QL, device=device, dtype=torch.long).unsqueeze(0)
        self.cg_dcap_arange = torch.arange(0, self.D_cap, device=device).unsqueeze(0)

        # Static I/O buffers for CUDA-Graphed Draft (1-step 24L forward) & Target Verify (36L)
        self.cg_d_tok = torch.zeros((B, 1), dtype=torch.long, device=device)
        self.cg_d_pos = torch.zeros((B,), dtype=torch.int32, device=device)
        self.cg_d_logits = torch.zeros((B, draft.config.vocab_size), dtype=torch.float32, device=device)
        self.cg_d_graph: torch.cuda.CUDAGraph | None = None
        self.cg_pool = torch.cuda.graph_pool_handle()

        self.cg_t_ids = torch.zeros((B, self.QL), dtype=torch.long, device=device)
        self.cg_t_lens = torch.zeros((B,), dtype=torch.int32, device=device)
        self.cg_t_logits = torch.zeros((B, self.QL, target.config.vocab_size), dtype=torch.bfloat16, device=device)
        self.cg_u_sum = torch.zeros((1,), dtype=torch.float32, device=device)
        self.cg_u_max = torch.zeros((1,), dtype=torch.int32, device=device)
        self.cg_u_trunc = torch.zeros((1,), dtype=torch.int64, device=device)
        self.non_attn_36l_ms: float = 0.0

        self.sum_cr: list[dict] = []
        self.init_anchors: torch.Tensor | None = None

    @torch.no_grad()
    def prefill_all(self, prompt_ids_list: list[list[int]]):
        tail_w = 2048
        prefix_cache = {}
        chunk = 4096
        anchors = []
        for b in range(self.B):
            ids = prompt_ids_list[b][: self.L_init]
            p_key = tuple(ids[: self.L_init - tail_w : 64])
            if p_key in prefix_cache:
                src_b = prefix_cache[p_key]
                for li in range(self.n_layers):
                    self.k_caches[li][b, :, : self.L_init - tail_w, :].copy_(self.k_caches[li][src_b, :, : self.L_init - tail_w, :])
                    self.v_caches[li][b, :, : self.L_init - tail_w, :].copy_(self.v_caches[li][src_b, :, : self.L_init - tail_w, :])
                start_prefill = self.L_init - tail_w
            else:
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
                    q = sa.q_proj(hn).view(1, cl, 16, 128).transpose(1, 2)
                    k = sa.k_proj(hn).view(1, cl, 2, 128).transpose(1, 2)
                    v = sa.v_proj(hn).view(1, cl, 2, 128).transpose(1, 2)
                    q, k = apply_rope(q, k, cos, sin)
                    self.k_caches[li][b, :, s:e, :].copy_(k[0])
                    self.v_caches[li][b, :, s:e, :].copy_(v[0])
                    ao = triton_chunked_causal_gqa_attn(q, self.k_caches[li][b : b + 1, :, :e, :], self.v_caches[li][b : b + 1, :, :e, :], q_start=s)
                    h = resid + sa.o_proj(ao.transpose(1, 2).contiguous().view(1, cl, -1))
                    h = h + layer.mlp(layer.post_attention_layernorm(h))
                if e == self.L_init:
                    last_h = self.target.model.norm(h[:, -1:, :])
            anchors.append(int(self.target.lm_head(last_h)[0, 0].argmax().item()))

            d_ids = ids_t[:, -self.D_win :]
            d_pos = torch.arange(0, self.D_win, device=self.dev, dtype=torch.long).unsqueeze(0)
            dh = self.draft.model.embed_tokens(d_ids)
            dcos, dsin = self.draft.model.rotary_emb(dh, d_pos)
            dcos, dsin = dcos.unsqueeze(1), dsin.unsqueeze(1)
            for li, dl in enumerate(self.draft.model.layers):
                dres = dh
                dhn = dl.input_layernorm(dh)
                dsa = dl.self_attn
                dq = dsa.q_proj(dhn).view(1, self.D_win, 14, 64).transpose(1, 2)
                dk = dsa.k_proj(dhn).view(1, self.D_win, 2, 64).transpose(1, 2)
                dv = dsa.v_proj(dhn).view(1, self.D_win, 2, 64).transpose(1, 2)
                dq, dk = apply_rope(dq, dk, dcos, dsin)
                self.dk_caches[li][b, :, : self.D_win, :].copy_(dk[0])
                self.dv_caches[li][b, :, : self.D_win, :].copy_(dv[0])
                dao = F.scaled_dot_product_attention(dq, dk, dv, is_causal=True, enable_gqa=True)
                dh = dres + dsa.o_proj(dao.transpose(1, 2).contiguous().view(1, self.D_win, -1))
                dh = dh + dl.mlp(dl.post_attention_layernorm(dh))

        self.init_anchors = torch.tensor(anchors, dtype=torch.long, device=self.dev)
        sum_dtype = torch.float8_e4m3fn if self.use_fp8_sum else torch.bfloat16
        self.sum_cr = []
        idx_sub = torch.linspace(0, self.M - 1, self.S_var, device=self.dev).long()
        for li in range(self.n_layers):
            kb = self.k_caches[li][:, :, self.body_lo : self.body_hi, :].view(self.B, 2, self.M, self.b_blk, 128).float()
            km = kb.mean(dim=3)
            kmin = kb.amin(dim=3)
            kmax = kb.amax(dim=3)
            krad = torch.maximum((kmax - km).abs(), (km - kmin).abs())
            sa_q = km.to(sum_dtype).contiguous()
            sb_q = krad.to(sum_dtype).contiguous()
            # Compute u_mean and U_sub on the stored quantized summaries (matching Spark SGLang runtime exactness!)
            u_cr = torch.cat([sa_q.float(), sb_q.float()], dim=-1)
            um_cr = u_cr.mean(dim=2)
            self.sum_cr.append({
                "sa": sa_q,
                "sb": sb_q,
                "uma": um_cr[:, :, :128].contiguous(),
                "umb": um_cr[:, :, 128:].contiguous(),
                "u_sub": (u_cr[:, :, idx_sub, :] - um_cr.unsqueeze(2)).to(torch.bfloat16).contiguous(),
                "zero_um": torch.zeros((self.B, 2, 128), dtype=torch.float32, device=self.dev),
            })

        # Capture CUDA Graph for 1-step 24L Draft forward & measure 36L Non-Attn FFN+Proj+LMHead baseline!
        self._capture_draft_graph()
        self.non_attn_36l_ms = self._measure_non_attn_36l_cg()

    @torch.no_grad()
    def _draft_forward_1step_body(self):
        B = self.B
        b_idx = self.cg_b_idx_1d
        pos = self.cg_d_pos.unsqueeze(1).long()
        dh = self.draft.model.embed_tokens(self.cg_d_tok)
        dcos, dsin = self.draft.model.rotary_emb(dh, pos)
        dcos, dsin = dcos.unsqueeze(1), dsin.unsqueeze(1)
        valid_m_2d = (self.cg_dcap_arange <= self.cg_d_pos[:, None]).unsqueeze(1).expand(B, 2, self.D_cap).reshape(B * 2, 1, self.D_cap)
        for li, dl in enumerate(self.draft.model.layers):
            dres = dh
            dhn = dl.input_layernorm(dh)
            dsa = dl.self_attn
            dq = dsa.q_proj(dhn).view(B, 1, 14, 64).transpose(1, 2)
            dk = dsa.k_proj(dhn).view(B, 1, 2, 64).transpose(1, 2)
            dv = dsa.v_proj(dhn).view(B, 1, 2, 64).transpose(1, 2)
            dq, dk = apply_rope(dq, dk, dcos, dsin)
            self.dk_caches[li][b_idx, :, self.cg_d_pos, :] = dk[:, :, 0, :]
            self.dv_caches[li][b_idx, :, self.cg_d_pos, :] = dv[:, :, 0, :]
            dq_g = dq.view(B * 2, 7, 64)
            dk_g = self.dk_caches[li].reshape(B * 2, self.D_cap, 64)
            dv_g = self.dv_caches[li].reshape(B * 2, self.D_cap, 64)
            sc_d = torch.bmm(dq_g, dk_g.transpose(1, 2)).float() * 0.125
            sc_d.masked_fill_(~valid_m_2d, -1e9)
            p_d = torch.softmax(sc_d, dim=-1).to(torch.bfloat16)
            dao = torch.bmm(p_d, dv_g).view(B, 14, 1, 64)
            dh = dres + dsa.o_proj(dao.transpose(1, 2).contiguous().view(B, 1, -1))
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
    def _measure_non_attn_36l_cg(self) -> float:
        """Measures exact 36L Non-Attention Target Verify cost (Embed+Norm+QKV+RoPE+O+MLP+LMHead) in CUDA Graph."""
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
                q = sa.q_proj(hn).view(B, QL, 16, 128).transpose(1, 2)
                k = sa.k_proj(hn).view(B, QL, 2, 128).transpose(1, 2)
                v = sa.v_proj(hn).view(B, QL, 2, 128).transpose(1, 2)
                q, k = apply_rope(q, k, cos, sin)
                self.k_caches[li][b_idx, :, pos, :] = k.transpose(1, 2)
                self.v_caches[li][b_idx, :, pos, :] = v.transpose(1, 2)
                ao = q.transpose(1, 2).contiguous().view(B, QL, 2048)
                h = resid + sa.o_proj(ao)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            self.cg_t_logits.copy_(self.target.lm_head(self.target.model.norm(h)))
        return time_cudagraph(_body, warmup=2, reps=6, pool=self.cg_pool)

    @torch.no_grad()
    def _build_verify_graph(self, *, mode: str, k_per_layer: list[int]) -> torch.cuda.CUDAGraph:
        """Captures full 36L Target Verify (Embed + 36L Attn + NonAttn + LMHead) into ONE static CUDA Graph!"""
        B, QL = self.B, self.QL
        b_idx = self.cg_b_idx_2d
        self.cg_t_ids.fill_(100)
        self.cg_t_lens.fill_(self.L_init)

        # Precompute static per-layer Split-K counts & SSV-Merged cap (ZERO .item() inside graph!)
        ns_list = []
        ucap_list = []
        for li in range(self.n_layers):
            k_sel = min(int(k_per_layer[li]), self.M)
            if mode == "dense" or k_sel >= self.M:
                ns_list.append(min(self.n_split_max, choose_n_split(B, 2, self.n_sms, min_blks_per_split=2, k_blocks=self.M)))
                ucap_list.append(self.M)
            elif "ssv_merged" in mode:
                u_cap = min(self.M, max(k_sel * 9, k_sel + 64))
                ns_list.append(min(self.n_split_max, choose_n_split(B, 2, self.n_sms, min_blks_per_split=2, k_blocks=min(self.M, int(k_sel * 3)))))
                ucap_list.append(u_cap)
            else:
                ns_list.append(min(self.n_split_max, choose_n_split(B, 2, self.n_sms, min_blks_per_split=2, k_blocks=k_sel)))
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
                q = sa.q_proj(hn).view(B, QL, 16, 128).transpose(1, 2)
                k = sa.k_proj(hn).view(B, QL, 2, 128).transpose(1, 2)
                v = sa.v_proj(hn).view(B, QL, 2, 128).transpose(1, 2)
                q, k = apply_rope(q, k, cos, sin)
                self.k_caches[li][b_idx, :, pos, :] = k.transpose(1, 2)
                self.v_caches[li][b_idx, :, pos, :] = v.transpose(1, 2)

                q5 = q.view(B, 2, 8, QL, 128).permute(0, 1, 3, 2, 4).contiguous()
                sinfo = self.sum_cr[li]
                k_sel = min(int(k_per_layer[li]), self.M)
                ns_use = ns_list[li]

                if mode == "dense" or k_sel >= self.M:
                    _qwen_stage3_dynlen_gather_kernel[(ns_use, B * 2)](
                        q5, self.k_caches[li], self.v_caches[li], self.dense_idx, self.cg_t_lens,
                        self.mid_o, self.mid_lse, self.body_lo, self.body_hi, self.M, self.sm_scale,
                        q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                        self.k_caches[li].stride(0), self.k_caches[li].stride(1), self.k_caches[li].stride(2),
                        self.dense_idx.stride(0), self.dense_idx.stride(1),
                        self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3), self.mid_o.stride(4),
                        self.mid_lse.stride(0), self.mid_lse.stride(1), self.mid_lse.stride(2), self.mid_lse.stride(3),
                        H_KV=2, N_SPLIT=ns_use, Q_LEN=QL, GQA=8, D=128, B_BLK=64, num_warps=4,
                    )
                    ao5 = merge_splits(self.mid_o[:, :, :ns_use], self.mid_lse[:, :, :ns_use])
                elif "ssv_merged" in mode:
                    u_cap = ucap_list[li]
                    qf = q5.reshape(B * 2, QL * 8, 128).float()
                    sa_f = sinfo["sa"].reshape(B * 2, self.M, 128).float()
                    sb_f = sinfo["sb"].reshape(B * 2, self.M, 128).float()
                    sc = torch.bmm(qf, sa_f.transpose(1, 2)) + 0.65 * torch.bmm(qf.abs(), sb_f.transpose(1, 2))
                    top_qg = torch.topk(sc, k=k_sel, dim=-1).indices
                    bit_grid = torch.zeros((B * 2, self.M), dtype=torch.int64, device=self.dev)
                    bits_exp = self.qg_bits.view(1, QL * 8, 1).expand(B * 2, QL * 8, k_sel)
                    bit_grid.scatter_add_(1, top_qg.reshape(B * 2, -1), bits_exp.reshape(B * 2, -1))
                    in_union = bit_grid != 0
                    u_lens = in_union.sum(dim=1).to(torch.int32)
                    self.cg_u_sum.add_(u_lens.float().mean() / float(max(1, k_sel)))
                    torch.maximum(self.cg_u_max, u_lens.amax(), out=self.cg_u_max)
                    self.cg_u_trunc.add_((u_lens > u_cap).sum())
                    order = (~in_union).to(torch.int8).argsort(dim=1, stable=True)[:, :u_cap]
                    u_idx = order.to(torch.int32).view(B, 2, u_cap).contiguous()
                    u_msk = bit_grid.gather(1, order).view(B, 2, u_cap).contiguous()
                    u_len_2d = u_lens.view(B, 2).contiguous()
                    _qwen_ssv_merged_masked_gather_kernel[(ns_use, B * 2)](
                        q5, self.k_caches[li], self.v_caches[li], u_idx, u_msk, u_len_2d, self.cg_t_lens,
                        self.mid_o, self.mid_lse, self.body_lo, self.body_hi, u_cap, self.sm_scale,
                        q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                        self.k_caches[li].stride(0), self.k_caches[li].stride(1), self.k_caches[li].stride(2),
                        u_idx.stride(0), u_idx.stride(1),
                        self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3), self.mid_o.stride(4),
                        self.mid_lse.stride(0), self.mid_lse.stride(1), self.mid_lse.stride(2), self.mid_lse.stride(3),
                        H_KV=2, N_SPLIT=ns_use, Q_LEN=QL, GQA=8, D=128, B_BLK=64, num_warps=4,
                    )
                    ao5 = merge_splits(self.mid_o[:, :, :ns_use], self.mid_lse[:, :, :ns_use])
                else:
                    qf = q5.reshape(B * 2, QL * 8, 128).float()
                    v_q = torch.cat([qf, 0.65 * qf.abs()], dim=-1)
                    if "ssv_shared_raw" in mode:
                        sa_f = sinfo["sa"].reshape(B * 2, self.M, 128).float()
                        sb_f = sinfo["sb"].reshape(B * 2, self.M, 128).float()
                        sc = torch.bmm(qf, sa_f.transpose(1, 2)) + 0.65 * torch.bmm(qf.abs(), sb_f.transpose(1, 2))
                        pooled = sc.view(B, 2, QL, 8, self.M).mean(dim=(2, 3))
                        sel_idx = torch.topk(pooled, k=k_sel, dim=-1).indices.sort(dim=-1).values.to(torch.int32).contiguous()
                    else:
                        use_z = "_z_" in mode
                        if use_z:
                            us = sinfo["u_sub"].view(B * 2, self.S_var, 256)
                            proj = torch.bmm(v_q.to(torch.bfloat16), us.transpose(1, 2)).float()
                            inv_std = proj.square().mean(dim=-1).clamp_min(1e-10).rsqrt()
                            uma, umb = sinfo["uma"], sinfo["umb"]
                        else:
                            inv_std = qf.norm(dim=-1).clamp_min(1e-6).reciprocal()
                            uma, umb = sinfo["zero_um"], sinfo["zero_um"]
                        v_cal = (v_q * inv_std.unsqueeze(-1)).to(torch.bfloat16)
                        qa = v_cal[:, :, :128].view(B, 2, QL * 8, 128).contiguous()
                        qb = v_cal[:, :, 128:].view(B, 2, QL * 8, 128).contiguous()
                        w_p = self.w_anchor if "anchor" in mode else self.w_mean
                        _qwen_stage1_score_pool_kernel[(triton.cdiv(self.M, 64), B * 2)](
                            qa, qb, uma, umb, sinfo["sa"], sinfo["sb"], w_p, self.scores_buf,
                            B, self.M, qa.stride(0), qa.stride(1), qa.stride(2),
                            sinfo["sa"].stride(0), sinfo["sa"].stride(1), sinfo["sa"].stride(2),
                            self.scores_buf.stride(0), self.scores_buf.stride(1),
                            H_KV=2, Q_LEN=QL, GQA=8, D=128, BLOCK_M=64, HAS_B=True, num_warps=4,
                        )
                        sel_idx = torch.topk(self.scores_buf, k=k_sel, dim=-1).indices.sort(dim=-1).values.to(torch.int32).contiguous()

                    _qwen_stage3_dynlen_gather_kernel[(ns_use, B * 2)](
                        q5, self.k_caches[li], self.v_caches[li], sel_idx, self.cg_t_lens,
                        self.mid_o, self.mid_lse, self.body_lo, self.body_hi, k_sel, self.sm_scale,
                        q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                        self.k_caches[li].stride(0), self.k_caches[li].stride(1), self.k_caches[li].stride(2),
                        sel_idx.stride(0), sel_idx.stride(1),
                        self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3), self.mid_o.stride(4),
                        self.mid_lse.stride(0), self.mid_lse.stride(1), self.mid_lse.stride(2), self.mid_lse.stride(3),
                        H_KV=2, N_SPLIT=ns_use, Q_LEN=QL, GQA=8, D=128, B_BLK=64, num_warps=4,
                    )
                    ao5 = merge_splits(self.mid_o[:, :, :ns_use], self.mid_lse[:, :, :ns_use])

                ao = ao5.permute(0, 2, 1, 3, 4).contiguous().view(B, QL, 2048)
                h = resid + sa.o_proj(ao)
                h = h + layer.mlp(layer.post_attention_layernorm(h))

            self.cg_t_logits.copy_(self.target.lm_head(self.target.model.norm(h)))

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
        return g

    @torch.no_grad()
    def _reset_episode_kv_tail(self) -> None:
        """Zero KV tails beyond initial prompt/draft windows to prevent warmup or cross-seed leakage."""
        for li in range(self.n_layers):
            self.k_caches[li][:, :, self.L_init :, :].zero_()
            self.v_caches[li][:, :, self.L_init :, :].zero_()
        for li in range(self.n_dlayers):
            self.dk_caches[li][:, :, self.D_win :, :].zero_()
            self.dv_caches[li][:, :, self.D_win :, :].zero_()

    @torch.no_grad()
    def _draft_backfill_all_accept(self, lane_ids: list[int], last_toks: torch.Tensor, pos_vec: torch.Tensor) -> None:
        """Exact 1-token draft KV backfill for lanes where all K drafted tokens were accepted (n_acc == K)."""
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
        valid_m_2d = (arange_k <= pos_s[:, None]).unsqueeze(1).expand(B_s, 2, max_len).reshape(B_s * 2, 1, max_len)
        for li, dl in enumerate(self.draft.model.layers):
            dres = dh
            dhn = dl.input_layernorm(dh)
            dsa = dl.self_attn
            dq = dsa.q_proj(dhn).view(B_s, 1, 14, 64).transpose(1, 2)
            dk = dsa.k_proj(dhn).view(B_s, 1, 2, 64).transpose(1, 2)
            dv = dsa.v_proj(dhn).view(B_s, 1, 2, 64).transpose(1, 2)
            dq, dk = apply_rope(dq, dk, dcos, dsin)
            self.dk_caches[li][b_sub, :, pos_s, :] = dk[:, :, 0, :]
            self.dv_caches[li][b_sub, :, pos_s, :] = dv[:, :, 0, :]
            dq_g = dq.view(B_s * 2, 7, 64)
            dk_g = self.dk_caches[li].index_select(0, b_sub)[:, :, :max_len, :].reshape(B_s * 2, max_len, 64)
            dv_g = self.dv_caches[li].index_select(0, b_sub)[:, :, :max_len, :].reshape(B_s * 2, max_len, 64)
            sc_d = torch.bmm(dq_g, dk_g.transpose(1, 2)).float() * 0.125
            sc_d.masked_fill_(~valid_m_2d, -1e9)
            p_d = torch.softmax(sc_d, dim=-1).to(torch.bfloat16)
            dao = torch.bmm(p_d, dv_g).view(B_s, 14, 1, 64)
            dh = dres + dsa.o_proj(dao.transpose(1, 2).contiguous().view(B_s, 1, -1))
            dh = dh + dl.mlp(dl.post_attention_layernorm(dh))

    @torch.no_grad()
    def _draft_step_k_cg(self, anchors: torch.Tensor, d_lens: torch.Tensor, temp: float, top_p: float, gen: torch.Generator):
        B = self.B
        draft_ids = torch.empty((B, self.K), dtype=torch.long, device=self.dev)
        draft_probs = torch.empty((B, self.K, self.draft.config.vocab_size), dtype=torch.float32, device=self.dev)
        self.cg_d_tok.copy_(anchors.unsqueeze(1))
        for j in range(self.K):
            self.cg_d_pos.copy_(d_lens + j)
            self.cg_d_graph.replay()
            dp = filter_top_p(self.cg_d_logits, temp=temp, top_p=top_p)
            nxt = torch.multinomial(dp, 1, generator=gen).squeeze(-1)
            draft_ids[:, j] = nxt
            draft_probs[:, j] = dp
            self.cg_d_tok.copy_(nxt.unsqueeze(1))
        return draft_ids, draft_probs

    @torch.no_grad()
    def run_online_spec_episode(self, *, mode: str, k_per_layer: list[int], n_steps: int = 16, warmup_steps: int = 2, temp: float = 0.7, top_p: float = 0.95, seed: int = 2026, backfill_all_accept: bool = True) -> dict:
        B, K = self.B, self.K
        v_graph = self._build_verify_graph(mode=mode, k_per_layer=k_per_layer)
        u_cap_used = min(self.M, max(int(k_per_layer[0]) * 9, int(k_per_layer[0]) + 64))

        self._reset_episode_kv_tail()
        gen = torch.Generator(device=self.dev).manual_seed(seed)
        t_lens = torch.full((B,), self.L_init, dtype=torch.int32, device=self.dev)
        d_lens = torch.full((B,), self.D_win, dtype=torch.int32, device=self.dev)
        anchors = self.init_anchors.clone()

        tot_proposed = tot_accepted = tot_committed = tot_all_acc = 0
        u_max_obs = 0
        u_trunc_obs = 0
        draft_ms_l, verify_ms_l, step_ms_l, ux_l = [], [], [], []
        e0, e1, e2, e3 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

        for st in range(warmup_steps + n_steps):
            if st == warmup_steps:
                self._reset_episode_kv_tail()
                t_lens.fill_(self.L_init)
                d_lens.fill_(self.D_win)
                anchors = self.init_anchors.clone()
                gen = torch.Generator(device=self.dev).manual_seed(seed)
                tot_proposed = tot_accepted = tot_committed = tot_all_acc = 0
                u_max_obs = 0
                u_trunc_obs = 0
                draft_ms_l.clear(); verify_ms_l.clear(); step_ms_l.clear(); ux_l.clear()

            torch.cuda.synchronize()
            e0.record()
            draft_ids, draft_probs = self._draft_step_k_cg(anchors, d_lens, temp, top_p, gen)
            e1.record()

            self.cg_t_ids[:, 0].copy_(anchors)
            self.cg_t_ids[:, 1:].copy_(draft_ids)
            self.cg_t_lens.copy_(t_lens)
            v_graph.replay()
            e2.record()

            p_all = filter_top_p(self.cg_t_logits, temp=temp, top_p=top_p)
            u_rand = torch.rand((B, K), generator=gen, device=self.dev)
            p_d = p_all[:, :K, :].gather(-1, draft_ids.unsqueeze(-1)).squeeze(-1)
            q_d = draft_probs.gather(-1, draft_ids.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
            acc_mask = (u_rand < (p_d / q_d).clamp_max(1.0)).cpu().tolist()

            next_anchors = torch.empty((B,), dtype=torch.long, device=self.dev)
            step_acc = 0
            step_com = 0
            commits_host = []
            all_acc_lanes = []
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
            if backfill_all_accept and all_acc_lanes:
                # Write d_K into Draft KV at d_lens[b] + K before advancing d_lens by K + 1
                self._draft_backfill_all_accept(all_acc_lanes, draft_ids[:, K - 1], d_lens + K)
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
                step_ms_l.append(e0.elapsed_time(e3))
                ux_l.append(float(self.cg_u_sum.item()) / self.n_layers if "ssv_merged" in mode else 1.0)
                if "ssv_merged" in mode:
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
        mean_attn_ms = max(0.05, mean_verify_ms - self.non_attn_36l_ms)
        mean_rej_ms = max(0.0, mean_step_ms - mean_draft_ms - mean_verify_ms)
        real_tps = tot_committed / max(1e-9, wall_s)
        acc_rate = tot_accepted / max(1, tot_proposed)
        e_commit = tot_committed / float(n_steps * B)
        mean_ux = statistics.mean(ux_l) if ux_l else 1.0

        bytes_per_tok_36l = 36 * 2 * 2 * 128 * 2
        sum_b = 36 * B * 2 * self.M * 2 * 128 * (1 if self.use_fp8_sum else 2)
        var_b = 36 * B * 2 * self.S_var * 256 * 2
        avg_k = statistics.mean(k_per_layer)
        if mode == "dense":
            dram_gib = (B * (self.L_init + self.QL) * bytes_per_tok_36l) / (1024 ** 3)
        elif "ssv_merged" in mode:
            dram_gib = (B * (384 + avg_k * mean_ux * 64 + self.QL) * bytes_per_tok_36l + sum_b) / (1024 ** 3)
        else:
            dram_gib = (B * (384 + avg_k * 64 + self.QL) * bytes_per_tok_36l + sum_b + (var_b if "_z_" in mode else 0)) / (1024 ** 3)

        return {
            "real_e2e_tps": round(real_tps, 1),
            "step_ms": round(mean_step_ms, 2),
            "verify_36l_ms": round(mean_verify_ms, 2),
            "attn_36l_ms": round(mean_attn_ms, 2),
            "non_attn_36l_ms": round(self.non_attn_36l_ms, 2),
            "draft_k6_ms": round(mean_draft_ms, 2),
            "reject_ms": round(mean_rej_ms, 2),
            "proposed_draft_tok": tot_proposed,
            "accepted_draft_tok": tot_accepted,
            "committed_tok": tot_committed,
            "draft_accept_rate_pct": round(100.0 * acc_rate, 2),
            "real_tok_per_verify": round(e_commit, 3),
            "empirical_union_x": round(mean_ux, 3),
            "u_max_actual": u_max_obs,
            "u_cap_used": u_cap_used if "ssv_merged" in mode else 0,
            "u_trunc_events": u_trunc_obs,
            "u_total_instances": (n_steps * self.n_layers * B * 2) if "ssv_merged" in mode else 0,
            "all_accept_lane_steps": tot_all_acc,
            "all_accept_rate_pct": round(100.0 * tot_all_acc / max(1, B * n_steps), 2),
            "backfill_all_accept": bool(backfill_all_accept),
            "dram_read_gib": round(dram_gib, 3),
            "attn_eff_bw_gbs": round((dram_gib * 1.07374) / max(1e-6, mean_attn_ms / 1000.0), 1),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="/content/cross_hw_result.json")
    ap.add_argument("--prompts", type=str, default="/content/h100_dev_prompts.json.gz")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-part1", action="store_true")
    ap.add_argument("--part2-configs", type=str, default="")
    args = ap.parse_args()

    t0 = time.monotonic()
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    n_sms = props.multi_processor_count
    vram_gib = round(props.total_memory / (1024 ** 3), 2)

    print(f"=== [CROSS-HARDWARE VALIDATION v2 CUDA-GRAPH] {props.name} | SM {props.major}.{props.minor} | {n_sms} SMs | {vram_gib} GiB VRAM ===", flush=True)
    summary = {
        "entry_id": "B10_S5_CROSS_HARDWARE_QWEN25_3B_E2E_V2_CUDAGRAPH",
        "hardware": {
            "gpu_name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "sm_count": n_sms,
            "vram_gib": vram_gib,
            "torch_version": torch.__version__,
            "triton_version": triton.__version__,
            "cuda_version": torch.version.cuda,
        },
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    out_fp = Path(args.out)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    def save():
        out_fp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    stream_res = measure_stream_bw(dev, gib=(0.5 if args.smoke else 2.0), iters=(10 if args.smoke else 40))
    summary["part0_stream_bw"] = stream_res
    print(f"  [STREAM COPY] {stream_res['stream_copy_gbs']} GB/s ({stream_res['ms_per_iter']} ms / {stream_res['copy_gib']} GiB)", flush=True)
    save()

    if not args.skip_part1:
        print("\n=== [PART 1] CUDA-Graphed 36-Layer Attention Crossover Map (Dense Triton vs Native SDPA vs SSV-Merged vs Ours) ===", flush=True)
        summary["part1_isolated_36l_crossover"] = run_part1_isolated_36l_crossover(dev, n_sms=n_sms, vram_gib=vram_gib, smoke=args.smoke)
        save()

    if args.smoke:
        # Optional local weights smoke check via EE_WORKSPACE_ROOT (falls back cleanly if absent)
        ws_root = Path(os.environ.get("EE_WORKSPACE_ROOT", "."))
        q_t = ws_root / "assets" / "qwen25_3b_instruct"
        q_d = ws_root / "assets" / "qwen25_05b_instruct"
        if q_t.exists() and q_d.exists():
            from transformers import AutoModelForCausalLM
            print("\n=== [SMOKE PART 2] Verifying B=4 CUDA-Graph Online Multi-Step (Dense + SSV-Merged + Ours) ===", flush=True)
            t_m = AutoModelForCausalLM.from_pretrained(str(q_t), dtype=torch.bfloat16).to(dev).eval()
            d_m = AutoModelForCausalLM.from_pretrained(str(q_d), dtype=torch.bfloat16).to(dev).eval()
            eng_s = OnlineQwenCUDAGraphEngine(t_m, d_m, B=4, L_init=4096, max_gen=40, K=6, device=dev, n_sms=n_sms)
            eng_s.prefill_all([[100 + ((b * 17 + i) % 5000) for i in range(4096)] for b in range(4)])
            for smode, sk in [("dense", eng_s.M), ("ssv_merged_cr64", 12), ("cr64_z_mean", 12)]:
                sr = eng_s.run_online_spec_episode(mode=smode, k_per_layer=[sk] * 36, n_steps=3, warmup_steps=1)
                print(f"  [SMOKE P2 {smode:16s}] TPS={sr['real_e2e_tps']} step={sr['step_ms']}ms NonA={sr['non_attn_36l_ms']}ms Dr={sr['draft_k6_ms']}ms U={sr['empirical_union_x']}x", flush=True)
            del eng_s, t_m, d_m
            gc.collect(); torch.cuda.empty_cache()
        summary["smoke_ok"] = True
        summary["wall_sec"] = round(time.monotonic() - t0, 1)
        save()
        print(f"\n[SMOKE TEST v2 PASSED in {summary['wall_sec']}s] -> {out_fp}", flush=True)
        return

    print("\n=== [PART 2] Loading Qwen/Qwen2.5-3B-Instruct + Qwen/Qwen2.5-0.5B-Instruct (BF16, YaRN 128K) ===", flush=True)
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    t_name = "Qwen/Qwen2.5-3B-Instruct"
    d_name = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(t_name)
    t_cfg = AutoConfig.from_pretrained(t_name)
    yarn_cfg = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}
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
    target = AutoModelForCausalLM.from_pretrained(t_name, config=t_cfg, **dtype_kw).to(dev).eval()
    draft = AutoModelForCausalLM.from_pretrained(d_name, **dtype_kw).to(dev).eval()
    n_layers = t_cfg.num_hidden_layers  # 36
    layer_disp = [1.0 + 0.35 * math.cos(math.pi * i / n_layers) for i in range(n_layers)]

    p_fp = Path(args.prompts)
    if p_fp.exists():
        with gzip.open(p_fp, "rt", encoding="utf-8") as f:
            pool_txts = json.load(f)["prompts"]
        print(f"  Loaded {len(pool_txts)} real W4 dev prompts from {p_fp}", flush=True)
    else:
        pool_txts = ["In distributed systems and GPU kernel engineering, overlapping memory transfers reduces latency. " * 200 for _ in range(8)]
    pool_ids = [tok.encode(t, add_special_tokens=True) for t in pool_txts]

    def _make_batch_prompts(B: int, L: int) -> list[list[int]]:
        n_base = min(B, 4)
        res = []
        for b in range(B):
            base = pool_ids[b % n_base]
            tail = pool_ids[(b + 5) % len(pool_ids)]
            seq = (base * ((L // max(1, len(base))) + 2))[: L - 2048]
            seq = seq + (tail * ((2048 // max(1, len(tail))) + 2))[:2048]
            res.append(seq)
        return res

    if vram_gib >= 88.0:
        configs = [
            ("B1_64K",    1,  65536, 16),
            ("B4_64K",    4,  65536, 16),
            ("B8_64K",    8,  65536, 16),
            ("B16_64K",  16,  65536, 16),
            ("B8_128K",   8, 131072, 16),
            ("B12_128K", 12, 131072, 12),
            ("B16_128K", 16, 131072, 12),
            ("B24_64K",  24,  65536, 12),
        ]
    elif vram_gib >= 70.0:
        configs = [
            ("B1_64K",    1,  65536, 16),
            ("B4_64K",    4,  65536, 16),
            ("B8_64K",    8,  65536, 16),
            ("B16_64K",  16,  65536, 16),
            ("B8_128K",   8, 131072, 16),
            ("B12_128K", 12, 131072, 12),
            ("B20_64K",  20,  65536, 12),
        ]
    elif vram_gib >= 35.0:
        configs = [
            ("B1_64K",    1,  65536, 16),
            ("B4_64K",    4,  65536, 16),
            ("B8_64K",    8,  65536, 16),
            ("B12_64K",  12,  65536, 12),
            ("B6_128K",   6, 131072, 12),
        ]
    else:
        configs = [("B1_64K", 1, 65536, 12), ("B4_64K", 4, 65536, 12)]

    if args.part2_configs:
        wanted = [x.strip() for x in args.part2_configs.split(",") if x.strip()]
        cfg_map = {t: (t, b, l, ns) for (t, b, l, ns) in [
            ("B1_64K", 1, 65536, 16), ("B4_64K", 4, 65536, 16), ("B8_64K", 8, 65536, 16),
            ("B12_64K", 12, 65536, 12), ("B16_64K", 16, 65536, 16), ("B20_64K", 20, 65536, 12), ("B24_64K", 24, 65536, 12),
            ("B6_128K", 6, 131072, 12), ("B8_128K", 8, 131072, 16), ("B12_128K", 12, 131072, 12), ("B16_128K", 16, 131072, 12),
        ]}
        configs = [cfg_map[w] for w in wanted if w in cfg_map]

    part2 = {}
    for tag, B, L, n_steps in configs:
        print(f"\n  --- Online Multi-Step CG Config {tag} (B={B}, L={L}, steps={n_steps}) ---", flush=True)
        eng = None
        try:
            eng = OnlineQwenCUDAGraphEngine(target, draft, B=B, L_init=L, max_gen=(n_steps + 3) * 7, K=6, device=dev, n_sms=n_sms)
            t_pf = time.monotonic()
            eng.prefill_all(_make_batch_prompts(B, L))
            print(f"    Prefill + CG setup done in {time.monotonic() - t_pf:.1f}s (M={eng.M}, NonAttn36L={eng.non_attn_36l_ms:.2f}ms)", flush=True)

            k_125 = max(4, (L // 8 - 384) // 64)
            k_062 = max(4, (L // 16 - 384) // 64)
            ks_dense = [eng.M] * n_layers
            ks_125 = [k_125] * n_layers
            ks_062 = [k_062] * n_layers
            ks_skive = compute_skive_inspired_layer_budgets(layer_disp, total_k=n_layers * k_125, k_min=max(2, k_125 // 2), k_max=min(eng.M, k_125 * 2))

            arms = [
                ("Dense_BF16",              "dense",               ks_dense),
                ("SSV_Merged_Adapt_12.5%",  "ssv_merged_cr64",     ks_125),
                ("SSV_Shared_Raw_12.5%",    "ssv_shared_raw_cr64", ks_125),
                ("SKIVE_Inspired_12.5%",    "skive_dp_cos_anchor", ks_skive),
                ("Ours_Z_Anchor_12.5%",     "cr64_z_anchor",       ks_125),
                ("Ours_Z_Mean_12.5%",       "cr64_z_mean",         ks_125),
                ("Ours_Z_Mean_6.25%",       "cr64_z_mean",         ks_062),
            ]
            res_cfg = {"B": B, "L": L, "n_steps": n_steps, "k_125_blks": k_125, "k_062_blks": k_062}
            for lbl, m, kl in arms:
                r = eng.run_online_spec_episode(mode=m, k_per_layer=kl, n_steps=n_steps, warmup_steps=2, temp=0.7, top_p=0.95, seed=2026)
                res_cfg[lbl] = r
                ux_s = f" U={r['empirical_union_x']}x" if "SSV_Merged" in lbl else ""
                print(
                    f"    {lbl:22s}: REAL_TPS={r['real_e2e_tps']:7.1f} | step={r['step_ms']:6.2f}ms "
                    f"(Attn={r['attn_36l_ms']:5.2f}, NonA={r['non_attn_36l_ms']:5.2f}, Dr={r['draft_k6_ms']:5.2f}, Rej={r['reject_ms']:4.2f}) | "
                    f"acc={r['draft_accept_rate_pct']:5.1f}% ({r['real_tok_per_verify']:.2f} tok/v) | "
                    f"DRAM={r['dram_read_gib']:5.2f}GiB ({r['attn_eff_bw_gbs']:6.1f}GB/s){ux_s}",
                    flush=True,
                )

            d_tps = res_cfg["Dense_BF16"]["real_e2e_tps"]
            d_att = res_cfg["Dense_BF16"]["attn_36l_ms"]
            s_tps = res_cfg["SSV_Merged_12.5%"]["real_e2e_tps"]
            res_cfg["speedups_vs_dense"] = {
                lbl: {
                    "real_e2e_tps_x": round(res_cfg[lbl]["real_e2e_tps"] / max(0.1, d_tps), 2),
                    "real_e2e_vs_ssvm_x": round(res_cfg[lbl]["real_e2e_tps"] / max(0.1, s_tps), 2),
                    "attn_36l_x": round(d_att / max(0.01, res_cfg[lbl]["attn_36l_ms"]), 2),
                }
                for lbl, _, _ in arms if lbl != "Dense_BF16"
            }
            part2[tag] = res_cfg
            summary["part2_real_online_multistep_e2e"] = part2
            save()
        except Exception as exc:
            print(f"    [WARN] Config {tag} failed ({type(exc).__name__}: {exc}); preserving completed configs.", flush=True)
            part2[tag] = {"B": B, "L": L, "error": f"{type(exc).__name__}: {exc}"}
            summary["part2_real_online_multistep_e2e"] = part2
            save()
            if "illegal" in str(exc).lower() or "device-side" in str(exc).lower():
                break
        finally:
            if eng is not None:
                if eng.cg_d_graph is not None:
                    eng.cg_d_graph.reset()
                del eng
            gc.collect()
            torch.cuda.empty_cache()

    summary["wall_sec"] = round(time.monotonic() - t0, 1)
    save()
    print(f"\n[CROSS-HARDWARE SUITE v2 DONE in {summary['wall_sec']}s] -> {out_fp}", flush=True)


if __name__ == "__main__":
    main()
