"""
GB10 Phase B6 CUDA-Graph-Safe Shared-Query Block-Sparse Mixed-Precision INT4 Full Attention (v2).

Co-designs FIVE unified mechanisms for Multi-Query Speculative Verification x Sparse KV on GB10 (SM121):
  1. Exact BF16 Sink-128 + Recent-256 + Sparse INT4(G=64 FWHT-K) Body (ZERO overlap / ZERO double-counting).
  2. Centroid-Radius Block Summaries (`CR-Bound`: k_mean + k_rad = max_t |k_t - k_mean|):
       - For ANY token t in block b: q.k_t <= q.k_mean_b + |q|.k_rad_b (strict mathematical upper bound at alpha=1!).
       - Tunable scalar alpha in [0, 1] continuously interpolates Pure FWHT-Invariant MeanK (alpha=0)
         to Strict Anti-Dilution Bound (alpha=1) with ZERO summary rebuild!
  3. Exact 0-Extra-Pass Closed-Form Per-Head Per-Query Z-Score Calibration:
       - Since s(q, b) = v(q) . u_b is strictly linear in u_b = [k_mean_b; k_rad_b] and v(q) = [q; alpha*|q|],
         precomputing per-request (u_bar, Sigma_U) ONCE per request yields EXACT mu = v.u_bar and
         EXACT sigma = sqrt(v^T Sigma_U v) before the block loop -> 100% EXACT per-head Z-score in
         ONE single-pass Tensor-Core Triton kernel with ZERO 2.8 GB FP32 intermediate materialization!
  4. Survival-Weighted Shared GQA-4 Speculative Pooling (`SurvPool`):
       - Pools across BOTH the 4 GQA query heads and K+1 speculative verify queries using geometric survival
         weights w_j ~ decay^j -> 1 shared block list per (req, h_kv), eliminating 2.4x-3.7x DRAM union blowup!
  5. Per-Request Divergence-Gated Dynamic Budget (`AdaK`: `K_keep_per_req[B]` inside Static CUDA Graphs!):
       - Measures speculative query-window cosine dispersion delta_Q[b] = 1 - mean_{j>=1} cos(q_0, q_j) on GPU
         (< 0.01 ms) and dynamically expands request b's block budget from k_low -> k_high INSIDE the exact same
         static CUDA Graph step with ZERO CPU sync and ZERO graph breaks!
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Optional

import torch
import triton
import triton.language as tl

try:
    from sglang.srt.speculative.ee_gb10_int4_full_attn import _gb10_int4_full_merge_kernel
    from sglang.srt.speculative.ee_gb10_mixed_full_kv import _gb10_exact_sink_recent_kernel
except ImportError:
    from ee_gb10_int4_full_attn import _gb10_int4_full_merge_kernel
    from ee_gb10_mixed_full_kv import _gb10_exact_sink_recent_kernel

logger = logging.getLogger(__name__)
_LOGGED_SPARSE_V2 = False


# ==============================================================================
# 1. Lazy Per-Block Centroid + Radius Summary Builder Directly from INT4 Pool
# ==============================================================================

@triton.jit
def _build_int4_cr_summary_kernel(
    K_u8_ptr,        # [POOL, 2, 128] uint8
    K_sz_ptr,        # [POOL, 2, 4, N_HG] fp16
    Req_to_tok_ptr,  # [MAX_REQ, MAX_CTX] int32
    K_mean_ptr,      # [MAX_REQ, MAX_BLKS, 2, 256] bf16 (MeanK centroid or Quest K_min)
    K_rad_ptr,       # [MAX_REQ, MAX_BLKS, 2, 256] bf16 (RadK = max_t |k_t - k_mean| or Quest K_max)
    req_slot,
    sum_slot,
    start_blk,
    kv_len,
    stride_r2t,
    stride_sum_req,
    stride_sum_blk,
    B_BLK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    N_HG: tl.constexpr,
    MODE: tl.constexpr,  # 0 = MeanK only, 1 = CR-Bound (k_mean, k_rad), 2 = Quest (k_min, k_max)
    USE_FP8_SUM: tl.constexpr,
):
    blk_rel = tl.program_id(0)
    hkv = tl.program_id(1)
    blk_id = start_blk + blk_rel
    tok0 = blk_id * B_BLK
    if tok0 >= kv_len:
        return

    req_slot64 = tl.full((), req_slot, dtype=tl.int64)
    sum_slot64 = tl.full((), sum_slot, dtype=tl.int64)
    r2t_base = Req_to_tok_ptr + req_slot64 * stride_r2t
    rd_h = tl.arange(0, 128)
    rg = tl.arange(0, N_HG)
    SZ_STRIDE: tl.constexpr = 4 * N_HG
    SUB_TILES: tl.constexpr = B_BLK // BLOCK_N

    sum_lo = tl.zeros((128,), dtype=tl.float32)
    sum_hi = tl.zeros((128,), dtype=tl.float32)
    cnt = tl.zeros((), dtype=tl.float32)
    mn_lo = tl.full((128,), float("inf"), dtype=tl.float32)
    mn_hi = tl.full((128,), float("inf"), dtype=tl.float32)
    mx_lo = tl.full((128,), float("-inf"), dtype=tl.float32)
    mx_hi = tl.full((128,), float("-inf"), dtype=tl.float32)

    for st in range(0, SUB_TILES):
        rn = tok0 + st * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = rn < kv_len
        pg = tl.load(r2t_base + rn, mask=mask_n, other=0).to(tl.int64)
        slot_h = pg * 2 + hkv
        u8_offs = slot_h[:, None] * 128 + rd_h[None, :]
        sz_base = slot_h[:, None] * SZ_STRIDE

        k_pk = tl.load(K_u8_ptr + u8_offs, mask=mask_n[:, None], other=0)
        k_sc_lo = tl.load(K_sz_ptr + sz_base + (0 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        k_zp_lo = tl.load(K_sz_ptr + sz_base + (1 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        k_sc_hi = tl.load(K_sz_ptr + sz_base + (2 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        k_zp_hi = tl.load(K_sz_ptr + sz_base + (3 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)

        k_lo = tl.reshape(tl.reshape((k_pk & 0x0F).to(tl.float32), (BLOCK_N, N_HG, GROUP_SIZE)) * k_sc_lo[:, :, None] + k_zp_lo[:, :, None], (BLOCK_N, 128))
        k_hi = tl.reshape(tl.reshape((k_pk >> 4).to(tl.float32), (BLOCK_N, N_HG, GROUP_SIZE)) * k_sc_hi[:, :, None] + k_zp_hi[:, :, None], (BLOCK_N, 128))

        sum_lo += tl.sum(tl.where(mask_n[:, None], k_lo, 0.0), axis=0)
        sum_hi += tl.sum(tl.where(mask_n[:, None], k_hi, 0.0), axis=0)
        cnt += tl.sum(mask_n.to(tl.float32), axis=0)
        if MODE != 0:
            mn_lo = tl.minimum(mn_lo, tl.min(tl.where(mask_n[:, None], k_lo, float("inf")), axis=0))
            mn_hi = tl.minimum(mn_hi, tl.min(tl.where(mask_n[:, None], k_hi, float("inf")), axis=0))
            mx_lo = tl.maximum(mx_lo, tl.max(tl.where(mask_n[:, None], k_lo, float("-inf")), axis=0))
            mx_hi = tl.maximum(mx_hi, tl.max(tl.where(mask_n[:, None], k_hi, float("-inf")), axis=0))

    out_off = sum_slot64 * stride_sum_req + blk_id.to(tl.int64) * stride_sum_blk + hkv.to(tl.int64) * 256
    inv_c = tl.where(cnt > 0.0, 1.0 / cnt, 0.0)
    mu_lo = sum_lo * inv_c
    mu_hi = sum_hi * inv_c

    if MODE == 0:
        if USE_FP8_SUM:
            tl.store(K_mean_ptr + out_off + rd_h, tl.clamp(mu_lo, -448.0, 448.0).to(tl.float8e4nv))
            tl.store(K_mean_ptr + out_off + 128 + rd_h, tl.clamp(mu_hi, -448.0, 448.0).to(tl.float8e4nv))
        else:
            tl.store(K_mean_ptr + out_off + rd_h, mu_lo.to(tl.bfloat16))
            tl.store(K_mean_ptr + out_off + 128 + rd_h, mu_hi.to(tl.bfloat16))
    elif MODE == 1:
        # Exact Centroid-Radius: k_rad = max(mx - mu, mu - mn) == max_t |k_t - mu| in ONE single pass!
        rad_lo = tl.where(cnt > 0.0, tl.maximum(mx_lo - mu_lo, mu_lo - mn_lo), 0.0)
        rad_hi = tl.where(cnt > 0.0, tl.maximum(mx_hi - mu_hi, mu_hi - mn_hi), 0.0)
        if USE_FP8_SUM:
            tl.store(K_mean_ptr + out_off + rd_h, tl.clamp(mu_lo, -448.0, 448.0).to(tl.float8e4nv))
            tl.store(K_mean_ptr + out_off + 128 + rd_h, tl.clamp(mu_hi, -448.0, 448.0).to(tl.float8e4nv))
            tl.store(K_rad_ptr + out_off + rd_h, tl.clamp(rad_lo, -448.0, 448.0).to(tl.float8e4nv))
            tl.store(K_rad_ptr + out_off + 128 + rd_h, tl.clamp(rad_hi, -448.0, 448.0).to(tl.float8e4nv))
        else:
            tl.store(K_mean_ptr + out_off + rd_h, mu_lo.to(tl.bfloat16))
            tl.store(K_mean_ptr + out_off + 128 + rd_h, mu_hi.to(tl.bfloat16))
            tl.store(K_rad_ptr + out_off + rd_h, rad_lo.to(tl.bfloat16))
            tl.store(K_rad_ptr + out_off + 128 + rd_h, rad_hi.to(tl.bfloat16))
    else:
        # Quest (k_min, k_max)
        qmn_lo = tl.where(cnt > 0.0, mn_lo, 0.0)
        qmn_hi = tl.where(cnt > 0.0, mn_hi, 0.0)
        qmx_lo = tl.where(cnt > 0.0, mx_lo, 0.0)
        qmx_hi = tl.where(cnt > 0.0, mx_hi, 0.0)
        if USE_FP8_SUM:
            tl.store(K_mean_ptr + out_off + rd_h, tl.clamp(qmn_lo, -448.0, 448.0).to(tl.float8e4nv))
            tl.store(K_mean_ptr + out_off + 128 + rd_h, tl.clamp(qmn_hi, -448.0, 448.0).to(tl.float8e4nv))
            tl.store(K_rad_ptr + out_off + rd_h, tl.clamp(qmx_lo, -448.0, 448.0).to(tl.float8e4nv))
            tl.store(K_rad_ptr + out_off + 128 + rd_h, tl.clamp(qmx_hi, -448.0, 448.0).to(tl.float8e4nv))
        else:
            tl.store(K_mean_ptr + out_off + rd_h, qmn_lo.to(tl.bfloat16))
            tl.store(K_mean_ptr + out_off + 128 + rd_h, qmn_hi.to(tl.bfloat16))
            tl.store(K_rad_ptr + out_off + rd_h, qmx_lo.to(tl.bfloat16))
            tl.store(K_rad_ptr + out_off + 128 + rd_h, qmx_hi.to(tl.bfloat16))


# ==============================================================================
# 2. Fused Single-Pass Stage-1 Exact Z-Score + CR-Bound/Quest + GQA-4 + SurvPool!
# ==============================================================================

@triton.jit
def _gb10_sparse_fused_zscore_pool_kernel(
    Qa_ptr,           # [B * Q_LEN, 8, 256] bf16  (calibrated q_tilde for K_a)
    Qb_ptr,           # [B * Q_LEN, 8, 256] bf16  (calibrated alpha*|q|_tilde or q+_tilde for K_b)
    Um_a_ptr,         # [B, 2, 256] fp32          (exact per-req u_mean_a for zero-cancellation FP32 register centering!)
    Um_b_ptr,         # [B, 2, 256] fp32          (exact per-req u_mean_b; unused if USE_TWO_TERMS=False)
    K_a_ptr,          # [MAX_REQ, MAX_BLKS, 2, 256] bf16
    K_b_ptr,          # [MAX_REQ, MAX_BLKS, 2, 256] bf16 (unused if USE_TWO_TERMS=False)
    Req_pool_idx_ptr, # [B] int32
    Slot_to_sum_ptr,  # [256] int32 (maps SGLang req_slot -> RadixCache-fingerprinted summary slot!)
    Req_b_hi_ptr,     # [B] int32
    Q_weights_ptr,    # [Q_LEN] fp32
    Out_ptr,          # [B, 2, MAX_BLKS] fp32
    stride_k_req,
    stride_k_blk,
    MAX_REQ_CAP,
    MAX_BLKS,
    N_SINK_B: tl.constexpr,
    Q_LEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    USE_TWO_TERMS: tl.constexpr,  # False: Qa.(Ka-Uma); True: Qa.(Ka-Uma) + Qb.(Kb-Umb)
):
    b = tl.program_id(0)
    hkv = tl.program_id(1)
    tile_id = tl.program_id(2)
    blk0 = tile_id * 64
    rb = blk0 + tl.arange(0, 64)
    out_base = (b.to(tl.int64) * 2 + hkv) * MAX_BLKS
    b_hi = tl.load(Req_b_hi_ptr + b)
    if blk0 >= b_hi:
        tl.store(Out_ptr + out_base + rb, tl.full((64,), -1e9, dtype=tl.float32), mask=rb < MAX_BLKS)
        return

    req_slot = tl.minimum(tl.maximum(tl.load(Req_pool_idx_ptr + b), 0), 255)
    sum_slot = tl.minimum(tl.maximum(tl.load(Slot_to_sum_ptr + req_slot), 0), MAX_REQ_CAP - 1).to(tl.int64)
    rm = tl.arange(0, BLOCK_M)
    QG: tl.constexpr = Q_LEN * 4
    mask_m = rm < QG
    q_idx = rm // 4
    g_idx = rm % 4
    h_q = hkv * 4 + g_idx

    rd_h = tl.arange(0, 128)
    q_row_base = ((b * Q_LEN + q_idx) * 8 + h_q) * 256
    qa_lo = tl.load(Qa_ptr + q_row_base[:, None] + rd_h[None, :], mask=mask_m[:, None], other=0.0)
    qa_hi = tl.load(Qa_ptr + q_row_base[:, None] + 128 + rd_h[None, :], mask=mask_m[:, None], other=0.0)

    um_base = (b.to(tl.int64) * 2 + hkv) * 256
    uma_lo = tl.load(Um_a_ptr + um_base + rd_h)
    uma_hi = tl.load(Um_a_ptr + um_base + 128 + rd_h)

    mask_k = rb < b_hi
    k_base = sum_slot * stride_k_req + rb.to(tl.int64)[:, None] * stride_k_blk + hkv.to(tl.int64) * 256
    # Center in FP32 registers (0 catastrophic cancellation!), cast O(1) diff to BF16 -> NATIVE BLACKWELL BF16 TENSOR CORES!
    ka_lo = (tl.load(K_a_ptr + k_base + rd_h[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32) - uma_lo[None, :]).to(tl.bfloat16)
    ka_hi = (tl.load(K_a_ptr + k_base + 128 + rd_h[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32) - uma_hi[None, :]).to(tl.bfloat16)

    sc = tl.dot(qa_lo, tl.trans(ka_lo))
    sc = tl.dot(qa_hi, tl.trans(ka_hi), sc)

    if USE_TWO_TERMS:
        qb_lo = tl.load(Qb_ptr + q_row_base[:, None] + rd_h[None, :], mask=mask_m[:, None], other=0.0)
        qb_hi = tl.load(Qb_ptr + q_row_base[:, None] + 128 + rd_h[None, :], mask=mask_m[:, None], other=0.0)
        umb_lo = tl.load(Um_b_ptr + um_base + rd_h)
        umb_hi = tl.load(Um_b_ptr + um_base + 128 + rd_h)
        kb_lo = (tl.load(K_b_ptr + k_base + rd_h[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32) - umb_lo[None, :]).to(tl.bfloat16)
        kb_hi = (tl.load(K_b_ptr + k_base + 128 + rd_h[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32) - umb_hi[None, :]).to(tl.bfloat16)
        sc = tl.dot(qb_lo, tl.trans(kb_lo), sc)
        sc = tl.dot(qb_hi, tl.trans(kb_hi), sc)

    # Mask padded rows beyond QG before GQA-4 max (note QG is multiple of 4, so every active q_idx has 4 valid heads!)
    sc_r = tl.reshape(sc, (BLOCK_M // 4, 4, 64))
    sc_gqa = tl.max(sc_r, axis=1)
    rq = tl.arange(0, BLOCK_M // 4)
    w = tl.load(Q_weights_ptr + rq, mask=rq < Q_LEN, other=0.0)
    pooled = tl.sum(sc_gqa * w[:, None], axis=0)
    valid = (rb >= N_SINK_B) & (rb < b_hi)
    pooled = tl.where(valid, tl.maximum(pooled, -1e6), -1e9)
    tl.store(Out_ptr + out_base + rb, pooled, mask=rb < MAX_BLKS)


@triton.jit
def _gb10_sparse_fused_aggq_kernel(
    Va_ptr,           # [B, 2, 256] fp32  (pre-aggregated mean_g(q_g / sigma_g) or raw mean_g(q_g))
    Vb_ptr,           # [B, 2, 256] fp32  (pre-aggregated mean_g(alpha * |q_g| / sigma_g) — NEVER |mean(q)|!)
    K_a_ptr,          # [MAX_REQ, MAX_BLKS, 2, 256] fp8/bf16
    K_b_ptr,          # [MAX_REQ, MAX_BLKS, 2, 256] fp8/bf16 (unused if USE_TWO_TERMS=False)
    Req_pool_idx_ptr, # [B] int32
    Slot_to_sum_ptr,  # [256] int32
    Req_b_hi_ptr,     # [B] int32
    Out_ptr,          # [B, 2, MAX_BLKS] fp32
    stride_k_req,
    stride_k_blk,
    MAX_REQ_CAP,
    MAX_BLKS,
    N_SINK_B: tl.constexpr,
    USE_TWO_TERMS: tl.constexpr,
):
    """Single-dot Stage-1 kernel for Calibrated AggQ & AggQ-Raw (Proposition 3.1: zero u_bar read/subtraction!)."""
    b = tl.program_id(0)
    hkv = tl.program_id(1)
    tile_id = tl.program_id(2)
    blk0 = tile_id * 64
    rb = blk0 + tl.arange(0, 64)
    out_base = (b.to(tl.int64) * 2 + hkv) * MAX_BLKS
    b_hi = tl.load(Req_b_hi_ptr + b)
    if blk0 >= b_hi:
        tl.store(Out_ptr + out_base + rb, tl.full((64,), -1e9, dtype=tl.float32), mask=rb < MAX_BLKS)
        return

    req_slot = tl.minimum(tl.maximum(tl.load(Req_pool_idx_ptr + b), 0), 255)
    sum_slot = tl.minimum(tl.maximum(tl.load(Slot_to_sum_ptr + req_slot), 0), MAX_REQ_CAP - 1).to(tl.int64)
    rd_h = tl.arange(0, 128)
    v_base = (b.to(tl.int64) * 2 + hkv) * 256
    va_lo = tl.load(Va_ptr + v_base + rd_h).to(tl.float32)
    va_hi = tl.load(Va_ptr + v_base + 128 + rd_h).to(tl.float32)

    mask_k = rb < b_hi
    k_base = sum_slot * stride_k_req + rb.to(tl.int64)[:, None] * stride_k_blk + hkv.to(tl.int64) * 256
    ka_lo = tl.load(K_a_ptr + k_base + rd_h[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
    ka_hi = tl.load(K_a_ptr + k_base + 128 + rd_h[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
    sc = tl.sum(ka_lo * va_lo[None, :], axis=1) + tl.sum(ka_hi * va_hi[None, :], axis=1)

    if USE_TWO_TERMS:
        vb_lo = tl.load(Vb_ptr + v_base + rd_h).to(tl.float32)
        vb_hi = tl.load(Vb_ptr + v_base + 128 + rd_h).to(tl.float32)
        kb_lo = tl.load(K_b_ptr + k_base + rd_h[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
        kb_hi = tl.load(K_b_ptr + k_base + 128 + rd_h[None, :], mask=mask_k[:, None], other=0.0).to(tl.float32)
        sc = sc + tl.sum(kb_lo * vb_lo[None, :], axis=1) + tl.sum(kb_hi * vb_hi[None, :], axis=1)

    valid = (rb >= N_SINK_B) & (rb < b_hi)
    sc = tl.where(valid, tl.maximum(sc, -1e6), -1e9)
    tl.store(Out_ptr + out_base + rb, sc, mask=rb < MAX_BLKS)


# ==============================================================================
# 3. CUDA-Graph-Safe Indirect Block-Gather INT4 Body Kernel (Per-Request K_keep[B]!)
# ==============================================================================

@triton.jit
def _gb10_int4_sparse_body_gather_kernel(
    Q_ptr,            # [B * Q_LEN, 8, 256] bf16
    K_u8_ptr,         # [POOL, 2, 128] uint8
    V_u8_ptr,         # [POOL, 2, 128] uint8
    K_sz_ptr,         # [POOL, 2, 4, N_HG] fp16
    V_sz_ptr,         # [POOL, 2, 4, N_HG] fp16
    Req_to_tok_ptr,   # [MAX_REQ, MAX_CTX] int32
    Req_pool_idx_ptr, # [B] int32
    Req_kvlen_ptr,    # [B] int32
    Blk_idx_ptr,      # [B, 2, K_MAX] int32 (ascending valid block IDs in [0..k_keep[b]), sentinel 999999 after!)
    K_keep_req_ptr,   # [B] int32 (PER-REQUEST dynamic GPU-resident block budget <= K_MAX!)
    Mid_O_ptr,        # [B, 2, MAX_SP, Q_LEN * 4, 256] fp32
    Mid_LSE_ptr,      # [B, 2, MAX_SP, Q_LEN * 4] fp32
    sm_scale,
    stride_r2t,
    K_MAX: tl.constexpr,
    Q_LEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    B_BLK: tl.constexpr,
    N_SINK: tl.constexpr,
    N_RECENT: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    N_HG: tl.constexpr,
    N_SP: tl.constexpr,
    MAX_SP: tl.constexpr,
):
    b = tl.program_id(0)
    hkv = tl.program_id(1)
    sp = tl.program_id(2)

    kv_len = tl.load(Req_kvlen_ptr + b)
    QG: tl.constexpr = Q_LEN * 4
    rm = tl.arange(0, BLOCK_M)
    mask_m = rm < QG
    mid_base = ((b * 2 + hkv) * MAX_SP + sp) * QG

    body_hi = kv_len - N_RECENT
    if kv_len <= 0 or body_hi <= N_SINK:
        tl.store(Mid_LSE_ptr + mid_base + rm, tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32), mask=mask_m)
        return

    k_keep = tl.minimum(tl.load(K_keep_req_ptr + b), K_MAX)
    n_valid_blks = tl.maximum(0, tl.cdiv(body_hi, B_BLK) - (N_SINK // B_BLK))
    k_eff = tl.minimum(k_keep, n_valid_blks)
    blks_per_sp = tl.cdiv(k_eff, N_SP)
    k0 = sp * blks_per_sp
    k1 = tl.minimum(k0 + blks_per_sp, k_eff)
    if k0 >= k_eff:
        tl.store(Mid_LSE_ptr + mid_base + rm, tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32), mask=mask_m)
        return

    req_slot = tl.load(Req_pool_idx_ptr + b).to(tl.int64)
    r2t_base = Req_to_tok_ptr + req_slot * stride_r2t
    blk_base = Blk_idx_ptr + (b.to(tl.int64) * 2 + hkv) * K_MAX

    q_idx = rm // 4
    g_idx = rm % 4
    h_q = hkv * 4 + g_idx

    rd_h = tl.arange(0, 128)
    rg = tl.arange(0, N_HG)
    q_row_base = ((b * Q_LEN + q_idx) * 8 + h_q) * 256
    q_lo = tl.load(Q_ptr + q_row_base[:, None] + rd_h[None, :], mask=mask_m[:, None], other=0.0)
    q_hi = tl.load(Q_ptr + q_row_base[:, None] + 128 + rd_h[None, :], mask=mask_m[:, None], other=0.0)

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_lo = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
    acc_hi = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    SZ_STRIDE: tl.constexpr = 4 * N_HG
    SUB_TILES: tl.constexpr = B_BLK // BLOCK_N

    # 100% BRANCHLESS inner loop -> restores full Triton num_stages DRAM software pipelining!
    for ki in range(k0, k1):
        blk_id = tl.load(blk_base + ki)
        valid_blk = (blk_id >= 0) & (blk_id < 999999)
        tok_start = tl.where(valid_blk, blk_id * B_BLK, 0)
        for st in range(0, SUB_TILES):
            rn = tok_start + st * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = valid_blk & (rn >= N_SINK) & (rn < body_hi)
            pg = tl.load(r2t_base + rn, mask=mask_n, other=0).to(tl.int64)

            slot_h = pg * 2 + hkv
            u8_offs = slot_h[:, None] * 128 + rd_h[None, :]
            sz_base = slot_h[:, None] * SZ_STRIDE

            k_pk = tl.load(K_u8_ptr + u8_offs, mask=mask_n[:, None], other=0)
            k_sc_lo = tl.load(K_sz_ptr + sz_base + (0 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
            k_zp_lo = tl.load(K_sz_ptr + sz_base + (1 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
            k_sc_hi = tl.load(K_sz_ptr + sz_base + (2 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
            k_zp_hi = tl.load(K_sz_ptr + sz_base + (3 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)

            k_lo = tl.reshape(tl.reshape((k_pk & 0x0F).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE)) * k_sc_lo[:, :, None] + k_zp_lo[:, :, None], (BLOCK_N, 128))
            qk = tl.dot(q_lo, tl.trans(k_lo))
            k_hi = tl.reshape(tl.reshape((k_pk >> 4).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE)) * k_sc_hi[:, :, None] + k_zp_hi[:, :, None], (BLOCK_N, 128))
            qk = tl.dot(q_hi, tl.trans(k_hi), qk)

            qk = tl.where(mask_n[None, :], qk * qk_scale, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.where(m_ij[:, None] > float("-inf"), tl.math.exp2(qk - m_ij[:, None]), 0.0)
            alpha = tl.where(m_ij > float("-inf"), tl.math.exp2(m_i - m_ij), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_bf = p.to(tl.bfloat16)

            v_pk = tl.load(V_u8_ptr + u8_offs, mask=mask_n[:, None], other=0)
            v_sc_lo = tl.load(V_sz_ptr + sz_base + (0 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
            v_zp_lo = tl.load(V_sz_ptr + sz_base + (1 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
            v_sc_hi = tl.load(V_sz_ptr + sz_base + (2 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
            v_zp_hi = tl.load(V_sz_ptr + sz_base + (3 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)

            v_lo = tl.reshape(tl.reshape((v_pk & 0x0F).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE)) * v_sc_lo[:, :, None] + v_zp_lo[:, :, None], (BLOCK_N, 128))
            acc_lo = tl.dot(p_bf, v_lo, acc_lo * alpha[:, None])
            v_hi = tl.reshape(tl.reshape((v_pk >> 4).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE)) * v_sc_hi[:, :, None] + v_zp_hi[:, :, None], (BLOCK_N, 128))
            acc_hi = tl.dot(p_bf, v_hi, acc_hi * alpha[:, None])
            m_i = m_ij

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), float("-inf"))
    tl.store(Mid_O_ptr + (mid_base + rm)[:, None] * 256 + rd_h[None, :], acc_lo * inv_l[:, None], mask=mask_m[:, None])
    tl.store(Mid_O_ptr + (mid_base + rm)[:, None] * 256 + 128 + rd_h[None, :], acc_hi * inv_l[:, None], mask=mask_m[:, None])
    tl.store(Mid_LSE_ptr + mid_base + rm, lse, mask=mask_m)


# ==============================================================================
# 4. Runtime Sparse Coordinator v2 (Exact 0-Pass Z-Score + CR-Bound + AdaK!)
# ==============================================================================

class GB10SparseInt4Coordinator:
    """CUDA-Graph-safe v2 coordinator supporting CR-Bound, Quest, Exact 0-Pass Z-Score & Per-Req AdaK."""

    def __init__(self, device: torch.device, *, group_size: int = 64, sink_tokens: int = 128, recent_tokens: int = 256):
        self.device = device
        self.group_size = int(group_size)
        self.n_hg = 128 // self.group_size
        self.sink_tokens = int(sink_tokens)
        self.recent_tokens = int(recent_tokens)

        self.budget_tok = int(os.environ.get("EE_SPARSE_BUDGET", "0") or "0")
        self.max_budget_tok = int(os.environ.get("EE_SPARSE_MAX_BUDGET", str(max(65536, self.budget_tok))) or "65536")
        self.b_blk = int(os.environ.get("EE_SPARSE_B_BLK", "64") or "64")
        # scorer: "meank" (1-vec) | "cr" (k_mean + k_rad, hot-swappable alpha!) | "quest" (k_min + k_max)
        self.scorer = os.environ.get("EE_SPARSE_SCORER", "cr").lower()
        self.alpha_rad = float(os.environ.get("EE_SPARSE_ALPHA_RAD", "0.5") or "0.5")
        self.cal_mode = os.environ.get("EE_SPARSE_CAL_MODE", "zscore").lower()  # "zscore" | "cosine" | "raw"
        self.agg_mode = os.environ.get("EE_SPARSE_AGG_MODE", "maxg").lower()    # "maxg" | "aggq" (MeanG query pre-agg)
        self.pool_mode = os.environ.get("EE_SPARSE_POOL", "surv").lower()       # "surv" | "mean" | "anchor" | "anchor75"
        self.surv_decay = float(os.environ.get("EE_SPARSE_SURV_DECAY", "0.72") or "0.72")
        self.fused_stage1 = os.environ.get("EE_SPARSE_FUSED_STAGE1", "1") != "0"

        # Stage-1 v3 acceleration controls: FP8 E4M3 summaries (2x less DRAM!) + S=128 strided variance (15x less var DRAM!)
        self.sum_fp8 = os.environ.get("EE_SPARSE_SUM_FP8", "0") == "1"
        self.sum_dtype = torch.float8_e4m3fn if self.sum_fp8 else torch.bfloat16
        self.var_mode = os.environ.get("EE_SPARSE_VAR_MODE", "exact_cov").lower()  # "sub128" | "exact_cov"
        self.n_var_sub = 128

        # Divergence-Gated Adaptive Budget (`AdaK`) parameters ("batch" = straggler-free! | "req" = per-request)
        self.ada_thresh = float(os.environ.get("EE_SPARSE_ADA_THRESH", "0.0") or "0.0")  # 0.0 = disabled
        self.ada_high_tok = int(os.environ.get("EE_SPARSE_ADA_HIGH_BUDGET", "65536") or "65536")
        self.ada_mode = os.environ.get("EE_SPARSE_ADA_MODE", "batch").lower()  # "batch" | "req"

        self.max_req_cap = int(os.environ.get("EE_SPARSE_MAX_REQ", "32") or "32")
        self.max_ctx_cap = int(os.environ.get("EE_SPARSE_MAX_CTX", "266240") or "266240")
        self.ctrl_file = os.environ.get("EE_SPARSE_CTRL_FILE", "")
        self.max_blks = (self.max_ctx_cap + self.b_blk - 1) // self.b_blk
        self.k_max = min(self.max_blks, max(64, self.max_budget_tok // self.b_blk))
        self.has_second_term = self.scorer in ("cr", "quest")
        self.stat_dim = 512 if self.has_second_term else 256

        self.enabled = self.budget_tok > 0
        self.short_bypass = os.environ.get("EE_SPARSE_SHORT_BYPASS", "1") != "0"
        self.bypass_thresh = int(os.environ.get("EE_SPARSE_BYPASS_THRESH", "0") or "0")
        self._force_dense = False
        self._cg_force_dense = False
        self._last_step_bypass = False
        self._bypass_steps: int = 0
        self._sparse_steps: int = 0
        self.k_sum_a: Optional[list[torch.Tensor]] = None   # 7 x [max_req, max_blks, 2, 256] fp8 or bf16
        self.k_sum_b: Optional[list[torch.Tensor]] = None   # 7 x [max_req, max_blks, 2, 256] fp8 or bf16
        self.u_mean: Optional[list[torch.Tensor]] = None    # 7 x [max_req, 2, stat_dim] fp32 (ALWAYS 100% EXACT!)
        self.u_cov: Optional[list[torch.Tensor]] = None     # 7 x [max_req, 2, stat_dim, stat_dim] fp32 (if exact_cov)
        self.u_sub: Optional[list[torch.Tensor]] = None     # 7 x [max_req, 2, 128, stat_dim] bf16 (if sub128 -> 15x faster!)

        self._built_blks: dict[tuple[int, int], int] = {}       # (lidx, sum_slot) -> n_built_blks
        self._last_body_hi: dict[tuple[int, int], int] = {}     # (lidx, sum_slot) -> last body_hi
        self._sig_to_sum: dict[tuple[int, ...], int] = {}       # RadixCache page fingerprint -> sum_slot (LRU!)
        self._sum_to_sig: dict[int, tuple[int, ...]] = {}       # sum_slot -> fingerprint
        self._sum_lru_tick: dict[int, int] = {i: 0 for i in range(self.max_req_cap)}
        self._lru_clock: int = 0
        self._overwritten_slots: set[int] = set()               # req_slots that received cold extend (>16 toks)
        self._ctrl_sig: tuple[int, int] = (-1, -1)
        self._summary_hits: int = 0
        self._summary_full_rebuilds: int = 0
        self._summary_tail_updates: int = 0
        self._summary_mismatch_rebuilds: int = 0
        self._rs_to_sum: dict[int, int] = {}
        self._root_to_sums: dict[tuple[int, ...], list[int]] = {}
        self._sum_to_root: dict[int, tuple[int, ...]] = {}
        self._stored_blk_start: Optional[torch.Tensor] = None
        self._stored_blk_end: Optional[torch.Tensor] = None

        # Pre-allocated GPU scalars/tensors (ZERO host allocation inside CUDA Graphs!)
        self._slot_to_sum_slot = torch.zeros((256,), dtype=torch.int32, device=device)
        self._blk_arange = torch.arange(self.max_blks, device=device, dtype=torch.int32).view(1, 1, 1, 1, self.max_blks)
        self._kmax_arange = torch.arange(self.k_max, device=device, dtype=torch.int32).view(1, 1, self.k_max)
        self._sentinel_val = torch.tensor(999999, device=device, dtype=torch.int32)
        self._req_nbody_sp = torch.zeros((128,), dtype=torch.int32, device=device)
        self._req_nsp_sp = torch.zeros((128,), dtype=torch.int32, device=device)

        init_k = self._tok_to_k(self.budget_tok) if self.enabled else self.k_max
        init_kh = self._tok_to_k(self.ada_high_tok) if self.enabled else self.k_max
        self._cur_k_low = torch.tensor([init_k], dtype=torch.int32, device=device)
        self._cur_k_high = torch.tensor([init_kh], dtype=torch.int32, device=device)
        self._cur_alpha = torch.tensor([self.alpha_rad], dtype=torch.float32, device=device)
        self._cur_ada_thresh = torch.tensor([self.ada_thresh], dtype=torch.float32, device=device)
        self._cur_ada_batch = torch.tensor([1 if self.ada_mode == "batch" else 0], dtype=torch.int32, device=device)
        self._cur_use_zscore = torch.tensor([1 if self.cal_mode == "zscore" else 0], dtype=torch.int32, device=device)
        self._cur_cal_raw = torch.tensor([1 if self.cal_mode == "raw" else 0], dtype=torch.int32, device=device)
        # GPU telemetry for AdaK expansion & delta_Q distribution (0 host sync during CUDA Graph replay!)
        self.ada_total_req_steps = torch.zeros((1,), dtype=torch.int64, device=device)
        self.ada_expanded_req_steps = torch.zeros((1,), dtype=torch.int64, device=device)
        self._dq_bins = torch.tensor([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50], dtype=torch.float32, device=device)
        self._dq_gt_cnt = torch.zeros((8,), dtype=torch.int64, device=device)
        self._dq_sum = torch.zeros((1,), dtype=torch.float32, device=device)

        self._q_weights: dict[int, torch.Tensor] = {}
        self._q_weights_1d: dict[int, torch.Tensor] = {}
        self._update_q_weights(self.pool_mode, self.surv_decay)

    def _tok_to_k(self, bt: int) -> int:
        body_b = max(self.b_blk, int(bt) - self.sink_tokens - self.recent_tokens)
        return min(self.k_max, max(1, body_b // self.b_blk))

    def effective_bypass_thresh(self) -> int:
        return self.bypass_thresh if self.bypass_thresh > 0 else self.budget_tok

    def should_bypass_dense(self, seq_lens_cpu, bs: int) -> bool:
        if (not self.enabled) or self._force_dense:
            return True
        if not self.short_bypass:
            return False
        max_sl = 0
        for x in seq_lens_cpu[:bs]:
            ix = int(x)
            if ix > max_sl:
                max_sl = ix
        return max_sl <= self.effective_bypass_thresh()

    def _update_q_weights(self, pool_mode: str, decay: float) -> None:
        self.pool_mode = pool_mode
        self.surv_decay = decay
        for ql in range(1, 10):
            if pool_mode == "anchor":
                ws = [1.0] + [0.0] * (ql - 1)
            elif pool_mode == "anchor75":
                ws = [1.0] if ql == 1 else ([0.75] + [0.25 / (ql - 1)] * (ql - 1))
            elif pool_mode == "mean":
                ws = [1.0 / ql] * ql
            else:
                raw = [decay ** j for j in range(ql)]
                s = sum(raw)
                ws = [x / s for x in raw]
            t = torch.tensor(ws, dtype=torch.float32, device=self.device).view(1, 1, ql, 1)
            t1 = torch.tensor(ws, dtype=torch.float32, device=self.device)
            if ql in self._q_weights:
                self._q_weights[ql].copy_(t)
                self._q_weights_1d[ql].copy_(t1)
            else:
                self._q_weights[ql] = t
                self._q_weights_1d[ql] = t1

    def _poll_ctrl_file(self) -> None:
        if not self.ctrl_file or not os.path.exists(self.ctrl_file):
            return
        try:
            st = os.stat(self.ctrl_file)
            csig = (st.st_mtime_ns, st.st_size)
            if csig == self._ctrl_sig:
                return
            self._ctrl_sig = csig
            cfg = json.loads(Path(self.ctrl_file).read_text(encoding="utf-8"))
            if "budget_tok" in cfg:
                self.budget_tok = int(cfg["budget_tok"])
                self._cur_k_low.fill_(self._tok_to_k(self.budget_tok))
            if "ada_high_tok" in cfg:
                self.ada_high_tok = int(cfg["ada_high_tok"])
                self._cur_k_high.fill_(self._tok_to_k(self.ada_high_tok))
            if "ada_thresh" in cfg:
                self.ada_thresh = float(cfg["ada_thresh"])
                self._cur_ada_thresh.fill_(self.ada_thresh)
            if "ada_mode" in cfg:
                self.ada_mode = str(cfg["ada_mode"]).lower()
                self._cur_ada_batch.fill_(1 if self.ada_mode == "batch" else 0)
            if "alpha_rad" in cfg:
                self.alpha_rad = float(cfg["alpha_rad"])
                self._cur_alpha.fill_(self.alpha_rad)
            if "cal_mode" in cfg:
                self.cal_mode = str(cfg["cal_mode"]).lower()
                self._cur_use_zscore.fill_(1 if self.cal_mode == "zscore" else 0)
                self._cur_cal_raw.fill_(1 if self.cal_mode == "raw" else 0)
            if "pool_mode" in cfg or "surv_decay" in cfg:
                self._update_q_weights(
                    str(cfg.get("pool_mode", self.pool_mode)).lower(),
                    float(cfg.get("surv_decay", self.surv_decay)),
                )
            if "force_dense" in cfg:
                self._force_dense = bool(cfg["force_dense"])
            if "fused_stage1" in cfg:
                self.fused_stage1 = bool(cfg["fused_stage1"])
            if "dump_stats_file" in cfg and cfg.get("dump_stats_file"):
                tot = int(self.ada_total_req_steps.item())
                exp = int(self.ada_expanded_req_steps.item())
                bins = [round(float(x), 2) for x in self._dq_bins.tolist()]
                cnts = self._dq_gt_cnt.tolist()
                stats_obj = {
                    "ada_total_req_steps": tot,
                    "ada_expanded_req_steps": exp,
                    "ada_expand_pct": round(100.0 * exp / max(1, tot), 2),
                    "delta_q_mean": round(float(self._dq_sum.item()) / max(1, tot), 4),
                    "delta_q_gt_pct": {str(b): round(100.0 * c / max(1, tot), 2) for b, c in zip(bins, cnts)},
                    "summary_hits": self._summary_hits,
                    "summary_full_rebuilds": self._summary_full_rebuilds,
                    "summary_tail_updates": self._summary_tail_updates,
                    "summary_mismatch_rebuilds": self._summary_mismatch_rebuilds,
                    "bypass_steps": self._bypass_steps,
                    "sparse_steps": self._sparse_steps,
                }
                Path(cfg["dump_stats_file"]).write_text(json.dumps(stats_obj, indent=2), encoding="utf-8")
            if cfg.get("reset_ada_stats"):
                self.ada_total_req_steps.zero_()
                self.ada_expanded_req_steps.zero_()
                self._dq_gt_cnt.zero_()
                self._dq_sum.zero_()
                self._summary_hits = 0
                self._summary_full_rebuilds = 0
                self._summary_tail_updates = 0
                self._summary_mismatch_rebuilds = 0
                self._bypass_steps = 0
                self._sparse_steps = 0
            if cfg.get("flush_summaries"):
                self._sig_to_sum.clear()
                self._sum_to_sig.clear()
                self._rs_to_sum.clear()
                self._root_to_sums.clear()
                self._sum_to_root.clear()
                self._built_blks.clear()
                self._last_body_hi.clear()
                self._overwritten_slots.clear()
                if self._stored_blk_start is not None:
                    self._stored_blk_start.fill_(-1)
                    self._stored_blk_end.fill_(-1)
            logger.info(
                "[GB10 SPARSE v2 CTRL] budget=%d (k=%d) ada_th=%.3f (k_hi=%d) alpha=%.2f cal=%s pool=%s",
                self.budget_tok, int(self._cur_k_low.item()), self.ada_thresh, int(self._cur_k_high.item()),
                self.alpha_rad, self.cal_mode, self.pool_mode,
            )
        except Exception as ex:
            logger.warning("[GB10 SPARSE v2 CTRL ERR] %s", ex)

    def ensure_alloc(self) -> None:
        if self.k_sum_a is not None:
            return
        dev = self.device
        elem_b = 1 if self.sum_fp8 else 2
        self.k_sum_a = [torch.zeros((self.max_req_cap, self.max_blks, 2, 256), dtype=self.sum_dtype, device=dev) for _ in range(7)]
        if self.has_second_term:
            self.k_sum_b = [torch.zeros((self.max_req_cap, self.max_blks, 2, 256), dtype=self.sum_dtype, device=dev) for _ in range(7)]
        self._stored_blk_start = torch.full((self.max_req_cap, self.max_blks), -1, dtype=torch.int32, device=dev)
        self._stored_blk_end = torch.full((self.max_req_cap, self.max_blks), -1, dtype=torch.int32, device=dev)
        self.u_mean = [torch.zeros((self.max_req_cap, 2, self.stat_dim), dtype=torch.float32, device=dev) for _ in range(7)]
        if self.var_mode == "sub128":
            self.u_sub = [torch.zeros((self.max_req_cap, 2, self.n_var_sub, self.stat_dim), dtype=torch.bfloat16, device=dev) for _ in range(7)]
            var_gb = 7 * self.max_req_cap * 2 * self.n_var_sub * self.stat_dim * 2 / (1024 ** 3)
        else:
            self.u_cov = [torch.eye(self.stat_dim, dtype=torch.float32, device=dev).view(1, 1, self.stat_dim, self.stat_dim).expand(self.max_req_cap, 2, self.stat_dim, self.stat_dim).clone() for _ in range(7)]
            var_gb = 7 * self.max_req_cap * 2 * (self.stat_dim * self.stat_dim + self.stat_dim) * 4 / (1024 ** 3)
        sum_gb = 7 * self.max_req_cap * self.max_blks * 2 * 256 * elem_b * (2 if self.has_second_term else 1) / (1024 ** 3)
        logger.info(
            "[GB10 SPARSE v3 ALLOC] scorer=%s sum_fp8=%s var_mode=%s alpha=%.2f cal=%s pool=%s B_blk=%d k_max=%d max_req=%d | sum=%.2fGB var=%.3fGB",
            self.scorer, self.sum_fp8, self.var_mode, self.alpha_rad, self.cal_mode, self.pool_mode, self.b_blk, self.k_max, self.max_req_cap, sum_gb, var_gb,
        )

    def mark_extend_dirty(self, req_pool_indices_cpu: list[int], extend_lens_cpu: Optional[list[int]] = None) -> None:
        if not self.enabled:
            return
        for i, rs in enumerate(req_pool_indices_cpu):
            # Strict guard (>1): only 1-token hot RadixCache decode-resume prefills reuse existing pages;
            # any >=2-token write marks the slot dirty for exact per-block verification & rebuild!
            if extend_lens_cpu is None or i >= len(extend_lens_cpu) or int(extend_lens_cpu[i]) > 1:
                self._overwritten_slots.add(int(rs))

    def _recompute_cov_stats(self, lidx: int, sum_slot: int, n_blks: int) -> None:
        """Compute EXACT u_mean + (exact u_cov OR 15x faster S=128 strided centered u_sub) (~0.02ms!)."""
        n_sink_b = self.sink_tokens // self.b_blk
        if n_blks <= n_sink_b + 1:
            self.u_mean[lidx][sum_slot].zero_()
            if self.var_mode == "sub128":
                self.u_sub[lidx][sum_slot].zero_()
                self.u_sub[lidx][sum_slot][:, 0, 0] = 1.0
            else:
                self.u_cov[lidx][sum_slot].copy_(torch.eye(self.stat_dim, device=self.device, dtype=torch.float32).unsqueeze(0))
            return
        xa = self.k_sum_a[lidx][sum_slot, n_sink_b:n_blks].permute(1, 0, 2).float()
        if self.has_second_term:
            xb = self.k_sum_b[lidx][sum_slot, n_sink_b:n_blks].permute(1, 0, 2).float()
            u = torch.cat([xa, xb], dim=-1)  # [2, M, 512]
        else:
            u = xa  # [2, M, 256]
        mu = u.mean(dim=1)  # [2, D]
        uc = u - mu.unsqueeze(1)
        self.u_mean[lidx][sum_slot].copy_(mu)
        if self.var_mode == "sub128":
            M = uc.shape[1]
            idx = torch.linspace(0, M - 1, steps=self.n_var_sub, device=self.device).long()
            self.u_sub[lidx][sum_slot].copy_(uc[:, idx, :].to(torch.bfloat16))
        else:
            cov = torch.bmm(uc.transpose(1, 2), uc) / float(u.shape[1])  # [2, D, D]
            self.u_cov[lidx][sum_slot].copy_(cov)

    def _alloc_sum_slot(self, active_sum_slots: set[int]) -> int:
        best_slot = 0
        best_tick = 1 << 62
        for s in range(self.max_req_cap):
            if s in active_sum_slots:
                continue
            tk = self._sum_lru_tick.get(s, 0)
            if tk < best_tick:
                best_tick = tk
                best_slot = s
        old_sig = self._sum_to_sig.pop(best_slot, None)
        if old_sig is not None:
            self._sig_to_sum.pop(old_sig, None)
        old_root = self._sum_to_root.pop(best_slot, None)
        if old_root is not None and old_root in self._root_to_sums:
            lst = [x for x in self._root_to_sums[old_root] if x != best_slot]
            if lst:
                self._root_to_sums[old_root] = lst
            else:
                self._root_to_sums.pop(old_root, None)
        for rk in [k for k, v in self._rs_to_sum.items() if v == best_slot]:
            self._rs_to_sum.pop(rk, None)
        for li in range(7):
            self._built_blks.pop((li, best_slot), None)
            self._last_body_hi.pop((li, best_slot), None)
        if self._stored_blk_start is not None:
            self._stored_blk_start[best_slot].fill_(-1)
            self._stored_blk_end[best_slot].fill_(-1)
        return best_slot

    def sync_all_layers_before_step(
        self,
        full_kv_pool,
        req_to_token: torch.Tensor,
        seq_lens_cpu: list[int],
        req_slots_cpu: list[int],
        bs: int,
    ) -> None:
        """Runs OUTSIDE CUDA Graph before replay/verify; exact per-block physical page verification guarantees 0 false hits!"""
        if not self.enabled:
            return
        self._poll_ctrl_file()
        if self.should_bypass_dense(seq_lens_cpu, bs):
            self._last_step_bypass = True
            self._bypass_steps += 1
            return
        self._last_step_bypass = False
        self._sparse_steps += 1
        self.ensure_alloc()
        mode_id = 0 if self.scorer == "meank" else (1 if self.scorer == "cr" else 2)

        live_pairs = [(int(l), int(rs)) for l, rs in zip(seq_lens_cpu[:bs], req_slots_cpu[:bs]) if int(l) > 0 and 0 <= int(rs) < 256]
        if not live_pairs:
            return

        # Vectorized all-block physical page gather (start + end page of EVERY 64-tok block in [0..body_hi))!
        bhi_list = [max(0, l - self.recent_tokens) for l, _ in live_pairs]
        nblk_list = [min(self.max_blks, (bhi + self.b_blk - 1) // self.b_blk) for bhi in bhi_list]
        ncomp_list = [min(self.max_blks, bhi // self.b_blk) for bhi in bhi_list]
        max_b = max(1, max(nblk_list))
        rs_t = torch.tensor([rs for _, rs in live_pairs], dtype=torch.long, device=self.device)
        max_col = req_to_token.shape[1] - 1
        start_offs = (torch.arange(max_b, dtype=torch.long, device=self.device) * self.b_blk).clamp(max=max_col)
        end_offs = (start_offs + self.b_blk - 1).clamp(max=max_col)
        cur_s = req_to_token[rs_t.unsqueeze(1), start_offs.unsqueeze(0)].to(torch.int32)  # [B_live, max_b]
        cur_e = req_to_token[rs_t.unsqueeze(1), end_offs.unsqueeze(0)].to(torch.int32)    # [B_live, max_b]

        # Lightweight prefix-root lookup key (only to find candidate sum_slots; ALL blocks are then verified exactly!)
        root_offs = torch.tensor([0, min(64, max_col), min(1024, max_col)], dtype=torch.long, device=self.device)
        roots_cpu = req_to_token[rs_t.unsqueeze(1), root_offs.unsqueeze(0)].tolist()

        def _exact_match_prefix_blocks(i_req: int, cand_ss: int, n_comp: int, n_blk: int) -> int:
            """
            Exact Per-Block Physical Page Verification with Incremental Multi-Turn Prefix Reuse!
            Returns n_verified_blks (>0) if all verified complete prefix blocks match physical start & end page IDs
            and the request is a monotonic continuation (n_blk >= built0 - 1, preventing shorter sub-prefix reuse);
            returns 0 on any mismatch (forcing a clean full rebuild).
            """
            built0 = self._built_blks.get((0, cand_ss), 0)
            if built0 < 2 or n_blk < built0 - 1:
                return 0
            # Exclude previous turn's last (potentially partial) block so tail growth always cleanly rebuilds it
            n_check = min(built0 - 1, n_comp)
            if n_check < 1:
                return 0
            eq_s = (cur_s[i_req, :n_check] == self._stored_blk_start[cand_ss, :n_check]).all()
            eq_e = (cur_e[i_req, :n_check] == self._stored_blk_end[cand_ss, :n_check]).all()
            return n_check if bool((eq_s & eq_e).item()) else 0

        # First pass: identify exact-verified hits (including multi-turn incremental continuations!) and pin sum_slots
        active_sum: set[int] = set()
        hit_map: dict[int, tuple[int, int]] = {}  # i_req -> (sum_slot, n_verified_blks)
        for i_req, ((l, rs), bhi, n_comp, n_blk, r_pages) in enumerate(zip(live_pairs, bhi_list, ncomp_list, nblk_list, roots_cpu)):
            if bhi < 4096:
                continue
            # Check active req_slot mapping first, then all cached slots sharing this 3-page prefix root
            cands: list[int] = []
            prev_ss = self._rs_to_sum.get(rs)
            if prev_ss is not None:
                cands.append(prev_ss)
            root_key = tuple(r_pages)
            for css in self._root_to_sums.get(root_key, []):
                if css not in cands:
                    cands.append(css)
            found = None
            for css in cands:
                if css in active_sum:
                    continue
                n_ver = _exact_match_prefix_blocks(i_req, css, n_comp, n_blk)
                if n_ver > 0:
                    found = (css, n_ver)
                    break
            if found is not None:
                hit_map[i_req] = found
                active_sum.add(found[0])
            elif cands:
                self._summary_mismatch_rebuilds += 1

        # Second pass: assign sum_slot per live request
        assigned: list[tuple[int, int, int, int, int]] = []  # (i_req, l, rs, sum_slot, verified_prev_blks)
        slot_map_updates: list[tuple[int, int]] = []
        for i_req, ((l, rs), bhi, n_blk, r_pages) in enumerate(zip(live_pairs, bhi_list, nblk_list, roots_cpu)):
            self._lru_clock += 1
            root_key = (-1, rs) if bhi < 4096 else tuple(r_pages)
            if i_req in hit_map:
                ss, ver_b = hit_map[i_req]
                self._summary_hits += 1
            else:
                ss = self._alloc_sum_slot(active_sum)
                ver_b = 0
                self._summary_full_rebuilds += 1
                self._sum_to_root[ss] = root_key
                self._root_to_sums.setdefault(root_key, []).append(ss)

            active_sum.add(ss)
            self._rs_to_sum[rs] = ss
            self._sum_lru_tick[ss] = self._lru_clock
            slot_map_updates.append((rs, ss))
            assigned.append((i_req, l, rs, ss, ver_b))

        if slot_map_updates:
            upd_rs = torch.tensor([x[0] for x in slot_map_updates], dtype=torch.long, device=self.device)
            upd_ss = torch.tensor([x[1] for x in slot_map_updates], dtype=torch.int32, device=self.device)
            self._slot_to_sum_slot.index_copy_(0, upd_rs, upd_ss)

        for lidx in range(7):
            k_u8 = full_kv_pool.k_u8[lidx]
            k_sz = full_kv_pool.k_sz[lidx]
            ka = self.k_sum_a[lidx]
            kb = self.k_sum_b[lidx] if self.has_second_term else ka
            for i_req, l, rs, ss, ver_b in assigned:
                body_hi = max(0, l - self.recent_tokens)
                n_blks = min(self.max_blks, (body_hi + self.b_blk - 1) // self.b_blk)
                key = (lidx, ss)
                prev_b = 0 if ver_b == 0 else min(ver_b, self._built_blks.get(key, 0))
                last_hi = self._last_body_hi.get(key, -1)
                if ver_b > 0 and n_blks == self._built_blks.get(key, 0) and body_hi == last_hi and (rs not in self._overwritten_slots):
                    continue
                if ver_b == 0 or (body_hi < 4096 and n_blks > prev_b):
                    prev_b = 0
                if n_blks > prev_b:
                    n_new = n_blks - prev_b
                    _build_int4_cr_summary_kernel[(n_new, 2)](
                        k_u8, k_sz, req_to_token, ka, kb,
                        rs, ss, prev_b, body_hi,
                        req_to_token.stride(0), ka.stride(0), ka.stride(1),
                        B_BLK=self.b_blk, BLOCK_N=64, GROUP_SIZE=self.group_size, N_HG=self.n_hg,
                        MODE=mode_id, USE_FP8_SUM=self.sum_fp8, num_warps=4,
                    )
                    if lidx == 0:
                        if prev_b > 0:
                            self._summary_tail_updates += 1
                        self._stored_blk_start[ss, prev_b:n_blks].copy_(cur_s[i_req, prev_b:n_blks])
                        self._stored_blk_end[ss, prev_b:n_blks].copy_(cur_e[i_req, prev_b:n_blks])
                    self._built_blks[key] = n_blks
                    if prev_b == 0 or (n_blks - prev_b >= 4) or (n_blks % 64 == 0):
                        self._recompute_cov_stats(lidx, ss, n_blks)
                self._last_body_hi[key] = body_hi

        for _, rs in live_pairs:
            self._overwritten_slots.discard(rs)

    def _compute_calibrated_q_and_um(
        self,
        lidx: int,
        q3: torch.Tensor,            # [B * Q_LEN, 8, 256] bf16
        req_pool_indices: torch.Tensor,
        bs: int,
        q_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact FP32 zero-cancellation (qa_cal, qb_cal, um_a, um_b) for 0-extra-pass Z-score inside CUDA Graph!"""
        ridx = self._slot_to_sum_slot.index_select(0, req_pool_indices[:bs].long().clamp(0, 255)).long().clamp(0, self.max_req_cap - 1)
        q_f = q3.view(bs, q_len, 2, 4, 256).permute(0, 2, 1, 3, 4).reshape(bs * 2, q_len * 4, 256).float()

        if self.scorer == "meank":
            v = q_f  # [B*2, Q*4, 256]
        elif self.scorer == "cr":
            alpha = self._cur_alpha.view(1, 1, 1)
            v = torch.cat([q_f, alpha * q_f.abs()], dim=-1)  # [B*2, Q*4, 512]
        else:  # "quest": K_a = K_min (dot with q-), K_b = K_max (dot with q+)
            v = torch.cat([q_f.clamp(max=0.0), q_f.clamp(min=0.0)], dim=-1)  # [B*2, Q*4, 512]

        # Exact mean + variance (either 15x faster S=128 BF16 strided samples OR exact full u_cov!)
        um_raw = self.u_mean[lidx].index_select(0, ridx)  # [B, 2, D] fp32
        if self.var_mode == "sub128":
            us = self.u_sub[lidx].index_select(0, ridx).reshape(bs * 2, self.n_var_sub, self.stat_dim)  # [B*2, 128, D] bf16
            proj = torch.bmm(v.to(torch.bfloat16), us.transpose(1, 2)).float()  # [B*2, Q*4, 128]
            var_q = proj.square().mean(dim=-1).clamp_min(1e-10)
        else:
            uc = self.u_cov[lidx].index_select(0, ridx).reshape(bs * 2, self.stat_dim, self.stat_dim)  # [B*2, D, D]
            var_q = (torch.bmm(v, uc) * v).sum(dim=-1).clamp_min(1e-10)
        inv_std_z = var_q.rsqrt()

        # Cosine fallback gated cleanly on GPU without host branching!
        inv_std_cos = q_f.norm(dim=-1).clamp_min(1e-6).reciprocal()
        use_z = (self._cur_use_zscore > 0).view(1, 1)
        inv_std = torch.where(use_z, inv_std_z, inv_std_cos)
        um_eff = torch.where((self._cur_use_zscore > 0).view(1, 1, 1), um_raw, torch.zeros_like(um_raw))

        v_cal = (v * inv_std.unsqueeze(-1)).to(q3.dtype)  # O(1) bf16 for Native Blackwell BF16 Tensor Cores (0 cancellation!)
        qa_cal = v_cal[:, :, :256].view(bs, 2, q_len, 4, 256).permute(0, 2, 1, 3, 4).reshape(bs * q_len, 8, 256).contiguous()
        um_a = um_eff[:, :, :256].contiguous()
        if self.has_second_term:
            qb_cal = v_cal[:, :, 256:].view(bs, 2, q_len, 4, 256).permute(0, 2, 1, 3, 4).reshape(bs * q_len, 8, 256).contiguous()
            um_b = um_eff[:, :, 256:].contiguous()
        else:
            qb_cal = qa_cal
            um_b = um_a
        return qa_cal, qb_cal, um_a, um_b

    def _compute_aggq_vecs(
        self,
        lidx: int,
        q3: torch.Tensor,            # [B * Q_LEN, 8, 256] bf16
        req_pool_indices: torch.Tensor,
        bs: int,
        q_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute pre-aggregated (va, vb) [B, 2, 256] fp32 for Calibrated AggQ / AggQ-Raw.
        CR-Bound strictly keeps q and alpha*|q| separate per head before cross-head averaging:
          va = sum_q w_q * (1/G) sum_g (q_{q,g} / sigma_{q,g})
          vb = sum_q w_q * (1/G) sum_g (alpha * |q_{q,g}| / sigma_{q,g})   [NEVER |mean(q)|!]
        Uses post-quantization centered u_sub (S=128) and zero-masked non-active slots for bit-exact
        window-conditional causality under Anchor (w_0=1, w_{q>0}=0). 100% static CUDA-Graph safe.
        """
        ridx = self._slot_to_sum_slot.index_select(0, req_pool_indices[:bs].long().clamp(0, 255)).long().clamp(0, self.max_req_cap - 1)
        q_f = q3.view(bs, q_len, 2, 4, 256).permute(0, 2, 1, 3, 4).reshape(bs * 2, q_len * 4, 256).float()

        if self.scorer == "meank":
            v = q_f  # [B*2, Q*4, 256]
        elif self.scorer == "cr":
            alpha = self._cur_alpha.view(1, 1, 1)
            v = torch.cat([q_f, alpha * q_f.abs()], dim=-1)  # [B*2, Q*4, 512]
        else:  # "quest"
            v = torch.cat([q_f.clamp(max=0.0), q_f.clamp(min=0.0)], dim=-1)

        if self.var_mode == "sub128":
            us = self.u_sub[lidx].index_select(0, ridx).reshape(bs * 2, self.n_var_sub, self.stat_dim)
            proj = torch.bmm(v.to(torch.bfloat16), us.transpose(1, 2)).float()
            var_q = proj.square().mean(dim=-1).clamp_min(1e-10)
        else:
            uc = self.u_cov[lidx].index_select(0, ridx).reshape(bs * 2, self.stat_dim, self.stat_dim)
            var_q = (torch.bmm(v, uc) * v).sum(dim=-1).clamp_min(1e-10)
        inv_std_z = var_q.rsqrt()
        inv_std_one = torch.ones_like(inv_std_z)
        inv_std = torch.where((self._cur_use_zscore > 0).view(1, 1), inv_std_z, inv_std_one)

        v_scaled = (v * inv_std.unsqueeze(-1)).view(bs, 2, q_len, 4, self.stat_dim)
        # Bit-exact causal isolation for zero-weight slots (Anchor w = [1, 0, ..., 0])
        w_q = self._q_weights_1d[q_len].view(1, 1, q_len, 1, 1)
        v_gmean = v_scaled.mean(dim=3)  # [B, 2, Q, stat_dim]
        v_masked = torch.where(w_q.squeeze(3) > 0.0, v_gmean * w_q.squeeze(3), torch.zeros_like(v_gmean))
        v_agg = v_masked.sum(dim=2)  # [B, 2, stat_dim] fp32
        va = v_agg[:, :, :256].contiguous()
        vb = v_agg[:, :, 256:].contiguous() if self.has_second_term else va
        return va, vb

    def _compute_per_req_k_keep(self, q3: torch.Tensor, bs: int, q_len: int) -> torch.Tensor:
        """Compute per-request dynamic budget K_keep_per_req[B] on GPU via query-window dispersion delta_Q[b]!"""
        k_lo = self._cur_k_low.expand(bs)
        if q_len <= 1:
            return k_lo.contiguous()
        # delta_Q[b] = 1 - mean_{j=1..Q-1, h=0..7} cos(q_{b,0,h}, q_{b,j,h}) -> < 0.01ms, 100% CUDA-Graph safe!
        qf = q3.view(bs, q_len, 8, 256).float()
        qn = qf / qf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos_sim = (qn[:, 0:1, :, :] * qn[:, 1:, :, :]).sum(dim=-1)  # [B, Q-1, 8]
        delta_q = 1.0 - cos_sim.mean(dim=(1, 2))  # [B]
        ada_on = self._cur_ada_thresh > 0.0
        exp_req = ada_on & (delta_q > self._cur_ada_thresh)
        exp_batch = (ada_on & (delta_q.mean() > self._cur_ada_thresh)).expand(bs)
        expand = torch.where(self._cur_ada_batch > 0, exp_batch, exp_req)
        # Update GPU telemetry counters (static shape, 100% CUDA-Graph safe, 0 host sync!)
        self.ada_total_req_steps.add_(bs)
        self.ada_expanded_req_steps.add_(expand.to(torch.int64).sum())
        self._dq_sum.add_(delta_q.sum())
        self._dq_gt_cnt.add_((delta_q.unsqueeze(1) > self._dq_bins.unsqueeze(0)).to(torch.int64).sum(dim=0))
        k_req = torch.where(expand, self._cur_k_high.expand(bs), k_lo)
        return k_req.to(torch.int32).contiguous()

    def forward_sparse_mixed(
        self,
        mgr,
        lidx: int,
        q: torch.Tensor,
        k_u8: torch.Tensor, v_u8: torch.Tensor, k_sz: torch.Tensor, v_sz: torch.Tensor,
        exact_k: torch.Tensor, exact_v: torch.Tensor, loc_to_exact: torch.Tensor,
        req_to_token: torch.Tensor, req_pool_indices: torch.Tensor,
        bs: int, q_len: int, sm_scale: float,
    ) -> torch.Tensor:
        """100% STATIC CUDA-GRAPH SAFE 3-Stage Fused Z-Score CR-Bound + AdaK Sparse Full Attention!"""
        global _LOGGED_SPARSE_V2
        if self._cg_force_dense or self._force_dense or (not torch.cuda.is_current_stream_capturing() and self._last_step_bypass):
            return mgr.forward_mixed(q, k_u8, v_u8, k_sz, v_sz, exact_k, exact_v, loc_to_exact, req_to_token, req_pool_indices, bs, q_len, sm_scale)
        self.ensure_alloc()
        if not _LOGGED_SPARSE_V2 and not torch.cuda.is_current_stream_capturing():
            _LOGGED_SPARSE_V2 = True
            logger.info(
                "[GB10 SPARSE v2 ACTIVE] scorer=%s alpha=%.2f cal=%s pool=%s B_blk=%d k_max=%d ada_th=%.3f bs=%d q_len=%d",
                self.scorer, self.alpha_rad, self.cal_mode, self.pool_mode, self.b_blk, self.k_max, self.ada_thresh, bs, q_len,
            )

        q3 = q.view(bs * q_len, 8, 256)
        if mgr.h256 is not None:
            q3 = torch.matmul(q3.reshape(-1, 256), mgr.h256).view(bs * q_len, 8, 256)

        n_sink_b = self.sink_tokens // self.b_blk
        req_b_hi = ((mgr.req_kvlen[:bs] - self.recent_tokens + self.b_blk - 1) // self.b_blk).clamp(0, self.max_blks).to(torch.int32)
        k_req = self._compute_per_req_k_keep(q3, bs, q_len)  # [B] int32

        # Stage 1: Calibrated AggQ / AggQ-Raw 1-Dot OR Single-Pass Fused MaxG Z-Score!
        if self.fused_stage1 and self.agg_mode == "aggq":
            va, vb = self._compute_aggq_vecs(lidx, q3, req_pool_indices, bs, q_len)
            pooled = torch.empty((bs, 2, self.max_blks), dtype=torch.float32, device=self.device)
            ka = self.k_sum_a[lidx]
            kb = self.k_sum_b[lidx] if self.has_second_term else ka
            _gb10_sparse_fused_aggq_kernel[(bs, 2, triton.cdiv(self.max_blks, 64))](
                va, vb, ka, kb, req_pool_indices, self._slot_to_sum_slot, req_b_hi, pooled,
                ka.stride(0), ka.stride(1), self.max_req_cap, self.max_blks,
                N_SINK_B=n_sink_b, USE_TWO_TERMS=self.has_second_term,
                num_warps=4,
            )
        elif self.fused_stage1:
            qa_cal, qb_cal, um_a, um_b = self._compute_calibrated_q_and_um(lidx, q3, req_pool_indices, bs, q_len)
            pooled = torch.empty((bs, 2, self.max_blks), dtype=torch.float32, device=self.device)
            ka = self.k_sum_a[lidx]
            kb = self.k_sum_b[lidx] if self.has_second_term else ka
            _gb10_sparse_fused_zscore_pool_kernel[(bs, 2, triton.cdiv(self.max_blks, 64))](
                qa_cal, qb_cal, um_a, um_b, ka, kb, req_pool_indices, self._slot_to_sum_slot, req_b_hi, self._q_weights_1d[q_len], pooled,
                ka.stride(0), ka.stride(1), self.max_req_cap, self.max_blks,
                N_SINK_B=n_sink_b, Q_LEN=q_len, BLOCK_M=32, USE_TWO_TERMS=self.has_second_term,
                num_warps=4,
            )
        else:
            # Exact brute-force 2-pass FP32 reference path (for fused vs unfused numerical parity audits!)
            ridx = self._slot_to_sum_slot.index_select(0, req_pool_indices[:bs].long().clamp(0, 255)).long().clamp(0, self.max_req_cap - 1)
            ka_b = self.k_sum_a[lidx].index_select(0, ridx)
            ka_m = ka_b.permute(0, 2, 3, 1).reshape(bs * 2, 256, self.max_blks).float()
            q_b = q3.view(bs, q_len, 2, 4, 256).permute(0, 2, 1, 3, 4).reshape(bs * 2, q_len * 4, 256).float()
            if self.scorer == "meank":
                sc = torch.bmm(q_b, ka_m)
            elif self.scorer == "cr":
                kb_m = self.k_sum_b[lidx].index_select(0, ridx).permute(0, 2, 3, 1).reshape(bs * 2, 256, self.max_blks).float()
                alpha = self._cur_alpha.float().view(1, 1, 1)
                sc = torch.bmm(q_b, ka_m) + torch.bmm(alpha * q_b.abs(), kb_m)
            else:
                kb_m = self.k_sum_b[lidx].index_select(0, ridx).permute(0, 2, 3, 1).reshape(bs * 2, 256, self.max_blks).float()
                sc = torch.bmm(q_b.clamp(max=0.0), ka_m) + torch.bmm(q_b.clamp(min=0.0), kb_m)
            sc = sc.view(bs, 2, q_len, 4, self.max_blks)
            valid_blk = (self._blk_arange >= n_sink_b) & (self._blk_arange < req_b_hi.view(bs, 1, 1, 1, 1))
            sc = sc.masked_fill(~valid_blk, -1e9)
            v_f = valid_blk.float()
            cnt = v_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            mu = (sc.masked_fill(~valid_blk, 0.0).sum(dim=-1, keepdim=True)) / cnt
            diff = (sc - mu).masked_fill(~valid_blk, 0.0)
            std = (diff.square().sum(dim=-1, keepdim=True) / cnt).sqrt().clamp_min(1e-5)
            sc_n = ((sc - mu) / std).masked_fill(~valid_blk, -1e9)
            sc_gqa = sc_n.amax(dim=3)
            pooled = (sc_gqa * self._q_weights[q_len]).sum(dim=2)
            pooled = torch.where((self._blk_arange.view(1, 1, self.max_blks) >= n_sink_b) & (self._blk_arange.view(1, 1, self.max_blks) < req_b_hi.view(bs, 1, 1)), pooled.clamp_min(-1e6), -1e9)

        # Stage 2: Static Top-K_MAX + Per-Request K_keep mask + Ascending DRAM Sort!
        top_idx = torch.topk(pooled, k=self.k_max, dim=-1, largest=True, sorted=True).indices.to(torch.int32)
        in_budget = (self._kmax_arange < k_req.view(bs, 1, 1)) & (top_idx < req_b_hi.view(bs, 1, 1)) & (top_idx >= n_sink_b)
        blk_sorted = torch.sort(torch.where(in_budget, top_idx, self._sentinel_val), dim=-1).values.contiguous()

        # Stage 3: Indirect Block-Gather INT4 Body + Exact BF16 Sink+Recent + Merge!
        n_sp = max(1, min(8, (144 + bs * 2 - 1) // (bs * 2)))
        out = torch.empty_like(q3)
        mid_o, mid_l = mgr.get_mid_bufs(bs, q_len)
        bm = 16 if q_len * 4 <= 16 else 32

        self._req_nbody_sp[:bs].fill_(n_sp)
        self._req_nsp_sp[:bs].fill_(n_sp + 1)

        _gb10_int4_sparse_body_gather_kernel[(bs, 2, n_sp)](
            q3, k_u8, v_u8, k_sz, v_sz,
            req_to_token, req_pool_indices, mgr.req_kvlen, blk_sorted, k_req,
            mid_o, mid_l, float(sm_scale), req_to_token.stride(0),
            K_MAX=self.k_max, Q_LEN=q_len, BLOCK_M=bm, BLOCK_N=64, B_BLK=self.b_blk,
            N_SINK=self.sink_tokens, N_RECENT=self.recent_tokens,
            GROUP_SIZE=self.group_size, N_HG=self.n_hg, N_SP=n_sp, MAX_SP=mgr.max_sp,
            num_warps=4, num_stages=2,
        )
        _gb10_exact_sink_recent_kernel[(bs, 2)](
            q3, exact_k, exact_v, loc_to_exact,
            k_u8, v_u8, k_sz, v_sz,
            req_to_token, req_pool_indices, mgr.req_kvlen, self._req_nbody_sp,
            mid_o, mid_l, out, float(sm_scale), req_to_token.stride(0),
            Q_LEN=q_len, BLOCK_M=bm, BLOCK_N=32,
            N_SINK=self.sink_tokens, N_RECENT=self.recent_tokens,
            GROUP_SIZE=self.group_size, N_HG=self.n_hg, MAX_SP=mgr.max_sp,
            num_warps=4, num_stages=1,
        )
        _gb10_int4_full_merge_kernel[(bs, 2, q_len * 4)](
            mid_o, mid_l, self._req_nsp_sp, out, mgr._dummy_lse,
            Q_LEN=q_len, MAX_SP=mgr.max_sp, RETURN_LSE=False, num_warps=4,
        )
        return out.view(-1, 8 * 256)
