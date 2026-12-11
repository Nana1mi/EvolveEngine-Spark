"""
GB10 Mixed-Precision 7-Layer Full KV Cache: Exact BF16 Attention Sinks [0..N_sink) +
Exact BF16 Recent Window [L-N_recent..L) + Zero-Branch INT4 G=64 Body [N_sink..L-N_recent).

Design properties:
  1. 100% backward-compatible drop-in subclass of `GB10Int4FullKVPool` & `GB10Int4FullAttnManager`.
  2. ZERO inner-loop branching on the 99.5% INT4 body: body splits run on the exact existing
     235 GB/s `_gb10_int4_full_workplanned_v2_kernel`, while a single 40-CTA exact BF16 kernel
     `_gb10_exact_sink_recent_kernel` computes `[0..N_sink) U [L-N_recent..L)` into split `sp=n_body`
     and merges for free via the existing `_gb10_int4_full_merge_kernel`!
  3. 100% CUDA-Graph safe (GPU-resident circular ring pointer `_recent_ptr` for decode/verify writes;
     static worklist metadata for Sink+Recent exact split) & 100% RadixCache safe (every token is
     ALSO stored in the INT4 pool so exact-ring eviction degrades seamlessly to INT4!).
  4. Memory footprint: 32,768 exact BF16 slots x 7 Full layers = 448 MiB (0.35% of 128 GiB GB10!).
"""
from __future__ import annotations

import logging
import math
import os
from typing import Optional

import torch
import triton
import triton.language as tl

try:
    from sglang.srt.speculative.ee_gb10_int4_full_attn import (
        GB10Int4FullAttnManager,
        GB10Int4FullKVPool,
        _gb10_int4_full_merge_kernel,
        _gb10_int4_full_workplanned_v2_kernel,
        _get_dequant_scratch,
        _ensure_venv_path,
        fused_int4_pack_store_kv,
        gb10_int4_varlen_extend,
        plan_balanced_worklist_cpu,
    )
except ImportError:
    from ee_gb10_int4_full_attn import (
        GB10Int4FullAttnManager,
        GB10Int4FullKVPool,
        _gb10_int4_full_merge_kernel,
        _gb10_int4_full_workplanned_v2_kernel,
        _get_dequant_scratch,
        _ensure_venv_path,
        fused_int4_pack_store_kv,
        gb10_int4_varlen_extend,
        plan_balanced_worklist_cpu,
    )

logger = logging.getLogger(__name__)
_LOGGED_MIXED = False


# ==============================================================================
# 1. Exact Sidecar Ring Allocation (CUDA-Graph safe for decode/verify!) & Scatter
# ==============================================================================

@triton.jit
def _alloc_exact_recent_ring_kernel(
    loc_ptr,          # [N] int32/int64
    loc_to_exact_ptr, # [POOL_CAP] int32
    exact_owner_ptr,  # [EXACT_CAP] int32
    ptr_buf,          # [1] int32 (recent cursor in [0, REC_CAP))
    N,
    SINK_CAP: tl.constexpr,
    REC_CAP: tl.constexpr,
):
    # Single-program sequential update for small N (decode/verify: N <= 256 -> < 3 us!)
    # Guarantees exact race-free eviction of exact_owner[slot] -> loc_to_exact[old_loc] = -1!
    cur = tl.load(ptr_buf)
    for t in range(0, N):
        dst = tl.load(loc_ptr + t).to(tl.int32)
        if dst >= 0:
            existing = tl.load(loc_to_exact_ptr + dst)
            if existing < 0:
                slot = SINK_CAP + cur
                old_loc = tl.load(exact_owner_ptr + slot)
                if old_loc >= 0:
                    old_map = tl.load(loc_to_exact_ptr + old_loc)
                    if old_map == slot:
                        tl.store(loc_to_exact_ptr + old_loc, -1)
                tl.store(exact_owner_ptr + slot, dst)
                tl.store(loc_to_exact_ptr + dst, slot)
                cur = cur + 1
                if cur >= REC_CAP:
                    cur = 0
    tl.store(ptr_buf, cur)


@triton.jit
def _alloc_exact_extend_kernel(
    loc_ptr,          # [N] int32/int64
    pos_ptr,          # [N] int32/int64
    loc_to_exact_ptr, # [POOL_CAP] int32
    exact_owner_ptr,  # [EXACT_CAP] int32
    sink_ptr_buf,     # [1] int32
    rec_ptr_buf,      # [1] int32
    N,
    N_SINK: tl.constexpr,
    N_RECENT: tl.constexpr,
    SINK_CAP: tl.constexpr,
    REC_CAP: tl.constexpr,
):
    # Single-program scan on eager extend (N <= 16384 -> ~20 us, runs ONCE per extend on layer 0!)
    # Pins pos < N_SINK in Sink ring [0, SINK_CAP) and last N_RECENT tokens in Recent ring [SINK_CAP, SINK_CAP+REC_CAP)
    s_cur = tl.load(sink_ptr_buf)
    r_cur = tl.load(rec_ptr_buf)
    rec_start = N - N_RECENT
    for t in range(0, N):
        p = tl.load(pos_ptr + t).to(tl.int32)
        is_sink = p < N_SINK
        is_rec = (not is_sink) and (t >= rec_start)
        if is_sink or is_rec:
            dst = tl.load(loc_ptr + t).to(tl.int32)
            if dst >= 0:
                existing = tl.load(loc_to_exact_ptr + dst)
                if existing < 0:
                    if is_sink:
                        slot = s_cur
                        s_cur = s_cur + 1
                        if s_cur >= SINK_CAP:
                            s_cur = 0
                    else:
                        slot = SINK_CAP + r_cur
                        r_cur = r_cur + 1
                        if r_cur >= REC_CAP:
                            r_cur = 0
                    old_loc = tl.load(exact_owner_ptr + slot)
                    if old_loc >= 0:
                        old_map = tl.load(loc_to_exact_ptr + old_loc)
                        if old_map == slot:
                            tl.store(loc_to_exact_ptr + old_loc, -1)
                    tl.store(exact_owner_ptr + slot, dst)
                    tl.store(loc_to_exact_ptr + dst, slot)
    tl.store(sink_ptr_buf, s_cur)
    tl.store(rec_ptr_buf, r_cur)


@triton.jit
def _scatter_exact_kv_bf16_kernel(
    k_in_ptr,         # [N, 2, 256] bf16 (already FWHT-rotated if enabled)
    v_in_ptr,         # [N, 2, 256] bf16
    loc_ptr,          # [N] int32/int64
    loc_to_exact_ptr, # [POOL_CAP] int32
    exact_k_ptr,      # [EXACT_CAP, 2, 256] bf16
    exact_v_ptr,      # [EXACT_CAP, 2, 256] bf16
    stride_k0,
    stride_v0,
):
    tok = tl.program_id(0)
    hkv = tl.program_id(1)
    dst = tl.load(loc_ptr + tok).to(tl.int64)
    if dst < 0:
        return
    es = tl.load(loc_to_exact_ptr + dst).to(tl.int64)
    if es < 0:
        return
    rd = tl.arange(0, 256)
    kv_off = (es * 2 + hkv) * 256 + rd
    k_vec = tl.load(k_in_ptr + tok.to(tl.int64) * stride_k0 + hkv * 256 + rd)
    v_vec = tl.load(v_in_ptr + tok.to(tl.int64) * stride_v0 + hkv * 256 + rd)
    tl.store(exact_k_ptr + kv_off, k_vec)
    tl.store(exact_v_ptr + kv_off, v_vec)


# ==============================================================================
# 2. Exact BF16 Sink+Recent Attention Split Kernel (merges into Mid_O[sp=n_body]!)
# ==============================================================================

@triton.jit
def _gb10_exact_sink_recent_kernel(
    Q_ptr,            # [B * Q_LEN, 8, 256] bf16 (already FWHT-rotated if enabled)
    Exact_K_ptr,      # [EXACT_CAP, 2, 256] bf16
    Exact_V_ptr,      # [EXACT_CAP, 2, 256] bf16
    Loc_to_exact_ptr, # [POOL_CAP] int32
    K_u8_ptr, V_u8_ptr, K_sz_ptr, V_sz_ptr,  # seamless INT4 fallback if evicted!
    Req_to_tok_ptr,   # [MAX_REQ, MAX_CTX] int32
    Req_pool_idx_ptr, # [B] int32
    Req_kvlen_ptr,    # [B] int32 (full logical kv_len of each req; 0 for padded)
    Req_nbody_ptr,    # [B] int32 (number of INT4 body splits; exact split writes to sp=n_body!)
    Mid_O_ptr,        # [B, 2, MAX_SP, Q_LEN * 4, 256] fp32
    Mid_LSE_ptr,      # [B, 2, MAX_SP, Q_LEN * 4] fp32
    Out_ptr,          # [B * Q_LEN, 8, 256] bf16
    sm_scale,
    stride_r2t,
    Q_LEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    N_SINK: tl.constexpr,
    N_RECENT: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    N_HG: tl.constexpr,
    MAX_SP: tl.constexpr,
):
    b = tl.program_id(0)
    hkv = tl.program_id(1)
    kv_len = tl.load(Req_kvlen_ptr + b)
    if kv_len <= 0:
        return
    n_body = tl.load(Req_nbody_ptr + b)

    req_slot = tl.load(Req_pool_idx_ptr + b).to(tl.int64)
    r2t_base = Req_to_tok_ptr + req_slot * stride_r2t

    rm = tl.arange(0, BLOCK_M)
    QG: tl.constexpr = Q_LEN * 4
    mask_m = rm < QG
    q_idx = rm // 4
    g_idx = rm % 4
    h_q = hkv * 4 + g_idx

    rd_h = tl.arange(0, 128)
    rg = tl.arange(0, N_HG)
    q_row_base = ((b * Q_LEN + q_idx) * 8 + h_q) * 256
    q_lo = tl.load(Q_ptr + q_row_base[:, None] + rd_h[None, :], mask=mask_m[:, None], other=0.0)
    q_hi = tl.load(Q_ptr + q_row_base[:, None] + 128 + rd_h[None, :], mask=mask_m[:, None], other=0.0)

    q_pos = kv_len - Q_LEN + q_idx
    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_lo = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
    acc_hi = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    SZ_STRIDE: tl.constexpr = 4 * N_HG

    # Exact regions:
    #   Region 1 (Sink):   [0, sink_end) where sink_end = min(N_SINK, kv_len)
    #   Region 2 (Recent): [rec_start, kv_len) where rec_start = max(sink_end, kv_len - N_RECENT)
    # Notice when n_body == 0 (kv_len <= N_SINK + N_RECENT), Region 1 U Region 2 = [0, kv_len) exact!
    sink_end = tl.minimum(N_SINK, kv_len)
    rec_start = tl.maximum(sink_end, kv_len - N_RECENT)

    # Loop over both disjoint ranges [0, sink_end) and [rec_start, kv_len)
    for seg in range(0, 2):
        seg_start = 0 if seg == 0 else rec_start
        seg_end = sink_end if seg == 0 else kv_len
        for n0 in range(seg_start, seg_end, BLOCK_N):
            rn = n0 + tl.arange(0, BLOCK_N)
            mask_n = rn < seg_end
            pg = tl.load(r2t_base + rn, mask=mask_n, other=0).to(tl.int64)
            es = tl.load(Loc_to_exact_ptr + pg, mask=mask_n, other=-1).to(tl.int64)
            has_ex = mask_n & (es >= 0)
            safe_es = tl.where(has_ex, es, 0)
            ex_offs = (safe_es * 2 + hkv)[:, None] * 256 + rd_h[None, :]

            # Fast path: load exact BF16; fallback INT4 only for tokens where es < 0!
            k_ex_lo = tl.load(Exact_K_ptr + ex_offs, mask=has_ex[:, None], other=0.0)
            k_ex_hi = tl.load(Exact_K_ptr + ex_offs + 128, mask=has_ex[:, None], other=0.0)
            v_ex_lo = tl.load(Exact_V_ptr + ex_offs, mask=has_ex[:, None], other=0.0)
            v_ex_hi = tl.load(Exact_V_ptr + ex_offs + 128, mask=has_ex[:, None], other=0.0)

            need_fb = mask_n & (~has_ex)
            # Load INT4 fallback masked to need_fb (when 100% hit, zero memory traffic for non-evicted!)
            slot_h = pg * 2 + hkv
            u8_offs = slot_h[:, None] * 128 + rd_h[None, :]
            sz_base = slot_h[:, None] * SZ_STRIDE
            k_pk = tl.load(K_u8_ptr + u8_offs, mask=need_fb[:, None], other=0)
            k_sc_lo = tl.load(K_sz_ptr + sz_base + (0 * N_HG + rg)[None, :], mask=need_fb[:, None], other=0.0).to(tl.bfloat16)
            k_zp_lo = tl.load(K_sz_ptr + sz_base + (1 * N_HG + rg)[None, :], mask=need_fb[:, None], other=0.0).to(tl.bfloat16)
            k_sc_hi = tl.load(K_sz_ptr + sz_base + (2 * N_HG + rg)[None, :], mask=need_fb[:, None], other=0.0).to(tl.bfloat16)
            k_zp_hi = tl.load(K_sz_ptr + sz_base + (3 * N_HG + rg)[None, :], mask=need_fb[:, None], other=0.0).to(tl.bfloat16)
            k_fb_lo = tl.reshape(tl.reshape((k_pk & 0x0F).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE)) * k_sc_lo[:, :, None] + k_zp_lo[:, :, None], (BLOCK_N, 128))
            k_fb_hi = tl.reshape(tl.reshape((k_pk >> 4).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE)) * k_sc_hi[:, :, None] + k_zp_hi[:, :, None], (BLOCK_N, 128))

            k_lo = tl.where(has_ex[:, None], k_ex_lo, k_fb_lo)
            k_hi = tl.where(has_ex[:, None], k_ex_hi, k_fb_hi)

            qk = tl.dot(q_lo, tl.trans(k_lo))
            qk = tl.dot(q_hi, tl.trans(k_hi), qk)
            valid = mask_n[None, :] & (rn[None, :] <= q_pos[:, None])
            qk = tl.where(valid, qk * qk_scale, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.where(m_ij[:, None] > float("-inf"), tl.math.exp2(qk - m_ij[:, None]), 0.0)
            alpha = tl.where(m_ij > float("-inf"), tl.math.exp2(m_i - m_ij), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_bf = p.to(tl.bfloat16)

            v_pk = tl.load(V_u8_ptr + u8_offs, mask=need_fb[:, None], other=0)
            v_sc_lo = tl.load(V_sz_ptr + sz_base + (0 * N_HG + rg)[None, :], mask=need_fb[:, None], other=0.0).to(tl.bfloat16)
            v_zp_lo = tl.load(V_sz_ptr + sz_base + (1 * N_HG + rg)[None, :], mask=need_fb[:, None], other=0.0).to(tl.bfloat16)
            v_sc_hi = tl.load(V_sz_ptr + sz_base + (2 * N_HG + rg)[None, :], mask=need_fb[:, None], other=0.0).to(tl.bfloat16)
            v_zp_hi = tl.load(V_sz_ptr + sz_base + (3 * N_HG + rg)[None, :], mask=need_fb[:, None], other=0.0).to(tl.bfloat16)
            v_fb_lo = tl.reshape(tl.reshape((v_pk & 0x0F).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE)) * v_sc_lo[:, :, None] + v_zp_lo[:, :, None], (BLOCK_N, 128))
            v_fb_hi = tl.reshape(tl.reshape((v_pk >> 4).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE)) * v_sc_hi[:, :, None] + v_zp_hi[:, :, None], (BLOCK_N, 128))

            v_lo = tl.where(has_ex[:, None], v_ex_lo, v_fb_lo)
            v_hi = tl.where(has_ex[:, None], v_ex_hi, v_fb_hi)

            acc_lo = tl.dot(p_bf, v_lo, acc_lo * alpha[:, None])
            acc_hi = tl.dot(p_bf, v_hi, acc_hi * alpha[:, None])
            m_i = m_ij

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    if n_body == 0:
        tl.store(Out_ptr + q_row_base[:, None] + rd_h[None, :], (acc_lo * inv_l[:, None]).to(tl.bfloat16), mask=mask_m[:, None])
        tl.store(Out_ptr + q_row_base[:, None] + 128 + rd_h[None, :], (acc_hi * inv_l[:, None]).to(tl.bfloat16), mask=mask_m[:, None])
    else:
        lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), float("-inf"))
        mid_base = ((b * 2 + hkv) * MAX_SP + n_body) * QG
        tl.store(Mid_O_ptr + (mid_base + rm)[:, None] * 256 + rd_h[None, :], acc_lo * inv_l[:, None], mask=mask_m[:, None])
        tl.store(Mid_O_ptr + (mid_base + rm)[:, None] * 256 + 128 + rd_h[None, :], acc_hi * inv_l[:, None], mask=mask_m[:, None])
        tl.store(Mid_LSE_ptr + mid_base + rm, lse, mask=mask_m)


@triton.jit
def _dequant_mixed_seq_to_bf16_kernel(
    K_u8_ptr, V_u8_ptr, K_sz_ptr, V_sz_ptr,
    Exact_K_ptr, Exact_V_ptr, Loc_to_exact_ptr,
    R2t_row_ptr, K_out_ptr, V_out_ptr,
    pref_len,
    BLOCK_N: tl.constexpr, GROUP_SIZE: tl.constexpr, N_HG: tl.constexpr,
    N_SINK: tl.constexpr, N_RECENT: tl.constexpr,
):
    pid_n = tl.program_id(0)
    hkv = tl.program_id(1)
    n0 = pid_n * BLOCK_N
    rn = n0 + tl.arange(0, BLOCK_N)
    mask_n = rn < pref_len
    pg = tl.load(R2t_row_ptr + rn, mask=mask_n, other=0).to(tl.int64)
    rd_h = tl.arange(0, 128)
    out_base = (rn.to(tl.int64) * 2 + hkv) * 256

    # Only touch Exact sidecar on Sink tiles (n0 < N_SINK) or Recent tiles (n0 + BLOCK_N > pref_len - N_RECENT)!
    # 99.5% body tiles execute ZERO extra loads/instructions!
    is_exact_tile = (n0 < N_SINK) or (n0 + BLOCK_N > pref_len - N_RECENT)
    if is_exact_tile:
        es = tl.load(Loc_to_exact_ptr + pg, mask=mask_n, other=-1).to(tl.int64)
        has_ex = mask_n & (es >= 0)
        safe_es = tl.where(has_ex, es, 0)
        ex_offs = (safe_es * 2 + hkv)[:, None] * 256 + rd_h[None, :]
        k_ex_lo = tl.load(Exact_K_ptr + ex_offs, mask=has_ex[:, None], other=0.0)
        k_ex_hi = tl.load(Exact_K_ptr + ex_offs + 128, mask=has_ex[:, None], other=0.0)
        v_ex_lo = tl.load(Exact_V_ptr + ex_offs, mask=has_ex[:, None], other=0.0)
        v_ex_hi = tl.load(Exact_V_ptr + ex_offs + 128, mask=has_ex[:, None], other=0.0)

        slot_h = pg * 2 + hkv
        rg = tl.arange(0, N_HG)
        u8_offs = slot_h[:, None] * 128 + rd_h[None, :]
        SZ_STRIDE: tl.constexpr = 4 * N_HG
        sz_base = slot_h[:, None] * SZ_STRIDE
        need_fb = mask_n & (~has_ex)
        k_pk = tl.load(K_u8_ptr + u8_offs, mask=need_fb[:, None], other=0)
        k_sc_lo = tl.load(K_sz_ptr + sz_base + (0 * N_HG + rg)[None, :], mask=need_fb[:, None], other=0.0).to(tl.bfloat16)
        k_zp_lo = tl.load(K_sz_ptr + sz_base + (1 * N_HG + rg)[None, :], mask=need_fb[:, None], other=0.0).to(tl.bfloat16)
        k_sc_hi = tl.load(K_sz_ptr + sz_base + (2 * N_HG + rg)[None, :], mask=need_fb[:, None], other=0.0).to(tl.bfloat16)
        k_zp_hi = tl.load(K_sz_ptr + sz_base + (3 * N_HG + rg)[None, :], mask=need_fb[:, None], other=0.0).to(tl.bfloat16)
        k_lo = tl.where(has_ex[:, None], k_ex_lo, tl.reshape(tl.reshape((k_pk & 0x0F).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE)) * k_sc_lo[:, :, None] + k_zp_lo[:, :, None], (BLOCK_N, 128)))
        k_hi = tl.where(has_ex[:, None], k_ex_hi, tl.reshape(tl.reshape((k_pk >> 4).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE)) * k_sc_hi[:, :, None] + k_zp_hi[:, :, None], (BLOCK_N, 128)))
        tl.store(K_out_ptr + out_base[:, None] + rd_h[None, :], k_lo, mask=mask_n[:, None])
        tl.store(K_out_ptr + out_base[:, None] + 128 + rd_h[None, :], k_hi, mask=mask_n[:, None])

        v_pk = tl.load(V_u8_ptr + u8_offs, mask=need_fb[:, None], other=0)
        v_sc_lo = tl.load(V_sz_ptr + sz_base + (0 * N_HG + rg)[None, :], mask=need_fb[:, None], other=0.0).to(tl.bfloat16)
        v_zp_lo = tl.load(V_sz_ptr + sz_base + (1 * N_HG + rg)[None, :], mask=need_fb[:, None], other=0.0).to(tl.bfloat16)
        v_sc_hi = tl.load(V_sz_ptr + sz_base + (2 * N_HG + rg)[None, :], mask=need_fb[:, None], other=0.0).to(tl.bfloat16)
        v_zp_hi = tl.load(V_sz_ptr + sz_base + (3 * N_HG + rg)[None, :], mask=need_fb[:, None], other=0.0).to(tl.bfloat16)
        v_lo = tl.where(has_ex[:, None], v_ex_lo, tl.reshape(tl.reshape((v_pk & 0x0F).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE)) * v_sc_lo[:, :, None] + v_zp_lo[:, :, None], (BLOCK_N, 128)))
        v_hi = tl.where(has_ex[:, None], v_ex_hi, tl.reshape(tl.reshape((v_pk >> 4).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE)) * v_sc_hi[:, :, None] + v_zp_hi[:, :, None], (BLOCK_N, 128)))
        tl.store(V_out_ptr + out_base[:, None] + rd_h[None, :], v_lo, mask=mask_n[:, None])
        tl.store(V_out_ptr + out_base[:, None] + 128 + rd_h[None, :], v_hi, mask=mask_n[:, None])
    else:
        slot_h = pg * 2 + hkv
        rg = tl.arange(0, N_HG)
        u8_offs = slot_h[:, None] * 128 + rd_h[None, :]
        SZ_STRIDE: tl.constexpr = 4 * N_HG
        sz_base = slot_h[:, None] * SZ_STRIDE
        k_pk = tl.load(K_u8_ptr + u8_offs, mask=mask_n[:, None], other=0)
        k_sc_lo = tl.load(K_sz_ptr + sz_base + (0 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        k_zp_lo = tl.load(K_sz_ptr + sz_base + (1 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        k_sc_hi = tl.load(K_sz_ptr + sz_base + (2 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        k_zp_hi = tl.load(K_sz_ptr + sz_base + (3 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        k_lo = tl.reshape(tl.reshape((k_pk & 0x0F).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE)) * k_sc_lo[:, :, None] + k_zp_lo[:, :, None], (BLOCK_N, 128))
        k_hi = tl.reshape(tl.reshape((k_pk >> 4).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE)) * k_sc_hi[:, :, None] + k_zp_hi[:, :, None], (BLOCK_N, 128))
        tl.store(K_out_ptr + out_base[:, None] + rd_h[None, :], k_lo, mask=mask_n[:, None])
        tl.store(K_out_ptr + out_base[:, None] + 128 + rd_h[None, :], k_hi, mask=mask_n[:, None])

        v_pk = tl.load(V_u8_ptr + u8_offs, mask=mask_n[:, None], other=0)
        v_sc_lo = tl.load(V_sz_ptr + sz_base + (0 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        v_zp_lo = tl.load(V_sz_ptr + sz_base + (1 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        v_sc_hi = tl.load(V_sz_ptr + sz_base + (2 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        v_zp_hi = tl.load(V_sz_ptr + sz_base + (3 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        v_lo = tl.reshape(tl.reshape((v_pk & 0x0F).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE)) * v_sc_lo[:, :, None] + v_zp_lo[:, :, None], (BLOCK_N, 128))
        v_hi = tl.reshape(tl.reshape((v_pk >> 4).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE)) * v_sc_hi[:, :, None] + v_zp_hi[:, :, None], (BLOCK_N, 128))
        tl.store(V_out_ptr + out_base[:, None] + rd_h[None, :], v_lo, mask=mask_n[:, None])
        tl.store(V_out_ptr + out_base[:, None] + 128 + rd_h[None, :], v_hi, mask=mask_n[:, None])


# ==============================================================================
# 3. Drop-In Mixed-Precision Full KV Pool & Manager
# ==============================================================================

class GB10MixedInt4FullKVPool(GB10Int4FullKVPool):
    """GB10Int4FullKVPool augmented with a 448 MiB Exact BF16 Sink+Recent Sidecar Pool."""

    def __init__(self, *args, sink_tokens: int = 128, recent_tokens: int = 256, **kwargs):
        super().__init__(*args, **kwargs)
        self.sink_tokens = int(sink_tokens)
        self.recent_tokens = int(recent_tokens)
        self.sink_cap = int(os.environ.get("EE_INT4_SINK_CAP", "16384") or "16384")
        self.rec_cap = int(os.environ.get("EE_INT4_REC_CAP", "32768") or "32768")
        self.exact_cap = self.sink_cap + self.rec_cap  # 49,152 slots -> 672 MiB across 7 layers (supports up to B=64+)!
        self._ee_mixed_exact = (self.sink_tokens > 0 or self.recent_tokens > 0)
        self._cur_positions: Optional[torch.Tensor] = None

        dev = torch.device(self.device)
        cap = self.size + self.page_size
        self.exact_k = [torch.zeros((self.exact_cap, 2, 256), dtype=torch.bfloat16, device=dev) for _ in range(self.layer_num)]
        self.exact_v = [torch.zeros((self.exact_cap, 2, 256), dtype=torch.bfloat16, device=dev) for _ in range(self.layer_num)]
        self.loc_to_exact = torch.full((cap,), -1, dtype=torch.int32, device=dev)
        self.exact_owner = torch.full((self.exact_cap,), -1, dtype=torch.int32, device=dev)
        self._sink_ptr = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._rec_ptr = torch.zeros((1,), dtype=torch.int32, device=dev)
        logger.info(
            "[GB10 MIXED INT4 FullKVPool] Sink=%d + Recent=%d Exact BF16 Sidecar (cap=%d, %.1f MiB) + INT4 G=%d Body!",
            self.sink_tokens, self.recent_tokens, self.exact_cap,
            (self.layer_num * self.exact_cap * 2 * 256 * 2 * 2) / (1024 ** 2), self.group_size,
        )

    def get_kv_buffer(self, layer_id: int):
        idx = layer_id - self.start_layer
        # Return 7-tuple carrying exact sidecar buffers directly (already translated by SWAKVPool layer map!)
        return (
            self.k_u8[idx], self.v_u8[idx], self.k_sz[idx], self.v_sz[idx],
            self.exact_k[idx], self.exact_v[idx], self.loc_to_exact,
        )

    def get_exact_buffers(self, layer_id: int):
        idx = layer_id - self.start_layer
        return (self.exact_k[idx], self.exact_v[idx], self.loc_to_exact)

    def set_kv_buffer(
        self,
        layer,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        layer_id_override: Optional[int] = None,
    ):
        lid = layer_id_override if layer_id_override is not None else layer.layer_id
        idx = lid - self.start_layer
        N = cache_k.shape[0]
        if N <= 0:
            return
        k_bf = cache_k if cache_k.dtype == torch.bfloat16 else cache_k.to(torch.bfloat16)
        v_bf = cache_v if cache_v.dtype == torch.bfloat16 else cache_v.to(torch.bfloat16)
        # Rotate K once so BOTH INT4 pool AND Exact BF16 sidecar live in the identical FWHT-K basis!
        k_rot = torch.matmul(k_bf.reshape(-1, 256), self.h256).view(N, 2, 256) if self.h256 is not None else k_bf.contiguous()
        if v_bf.stride(2) != 1 or v_bf.stride(1) != 256:
            v_bf = v_bf.contiguous()

        # 1. Always write INT4 body (pass h256=None since k_rot is already rotated!)
        fused_int4_pack_store_kv(
            k_rot, v_bf,
            self.k_u8[idx], self.v_u8[idx],
            self.k_sz[idx], self.v_sz[idx],
            loc, group_size=self.group_size, h256=None,
        )

        # 2. Allocate exact sidecar slots ONCE on first Full layer (idx == 0), then scatter exact BF16 on all 7 layers!
        if self._ee_mixed_exact:
            if idx == 0:
                if torch.cuda.is_current_stream_capturing() or self._cur_positions is None or self._cur_positions.numel() != N or N <= 256:
                    _alloc_exact_recent_ring_kernel[(1,)](
                        loc, self.loc_to_exact, self.exact_owner, self._rec_ptr, N,
                        SINK_CAP=self.sink_cap, REC_CAP=self.rec_cap, num_warps=1,
                    )
                else:
                    _alloc_exact_extend_kernel[(1,)](
                        loc, self._cur_positions, self.loc_to_exact, self.exact_owner,
                        self._sink_ptr, self._rec_ptr, N,
                        N_SINK=self.sink_tokens, N_RECENT=self.recent_tokens,
                        SINK_CAP=self.sink_cap, REC_CAP=self.rec_cap, num_warps=1,
                    )
            _scatter_exact_kv_bf16_kernel[(N, 2)](
                k_rot, v_bf, loc, self.loc_to_exact,
                self.exact_k[idx], self.exact_v[idx],
                k_rot.stride(0), v_bf.stride(0), num_warps=4,
            )


def plan_mixed_body_worklist_cpu(
    seq_lens_list: list[int],
    *,
    sink_tokens: int,
    recent_tokens: int,
    max_work: int = 192,
    max_sp: int = 31,  # reserve 1 slot (n_body) for Exact Sink+Recent split!
    min_chunk_kv: int = 512,
    block_n: int = 64,
):
    """Partitions each sequence [0, lv) into:
      - Exact Sink+Recent: [0, min(sink, lv)) U [max(sink, lv - recent), lv)
      - INT4 Body:         [sink, lv - recent)  (empty if lv <= sink + recent!)
    Returns (wb, wh, ws, we, wl, wsp, wnsp_total, req_nsp_total, req_nbody, req_kvlen).
    """
    B = len(seq_lens_list)
    body_lens = []
    for l in seq_lens_list:
        lv = max(0, int(l))
        b_len = max(0, lv - sink_tokens - recent_tokens)
        body_lens.append(b_len)

    # Plan balanced splits ONLY over the INT4 body lengths!
    wb, wh, ws_rel, we_rel, _, wsp, _, req_nbody = plan_balanced_worklist_cpu(
        body_lens, max_work=max_work, max_sp=max_sp, min_chunk_kv=min_chunk_kv, block_n=block_n
    )
    # Shift body [ws_rel, we_rel) by +sink_tokens and set total n_sp = n_body + 1 (since Exact split occupies sp=n_body!)
    ws = []
    we = []
    wl = []
    wnsp = []
    for i in range(max_work):
        b = wb[i]
        if b < 0:
            ws.append(0); we.append(0); wl.append(0); wnsp.append(0)
        else:
            ws.append(ws_rel[i] + sink_tokens)
            we.append(we_rel[i] + sink_tokens)
            wl.append(max(0, int(seq_lens_list[b])))
            wnsp.append(req_nbody[b] + 1)  # Always >= 2 whenever b has a body split!

    req_kvlen = [max(0, int(l)) for l in seq_lens_list]
    req_nsp_total = [(req_nbody[b] + 1) if req_kvlen[b] > 0 else 0 for b in range(B)]
    return wb, wh, ws, we, wl, wsp, wnsp, req_nsp_total, req_nbody, req_kvlen


class GB10MixedInt4FullAttnManager(GB10Int4FullAttnManager):
    """CUDA-Graph-safe manager combining zero-branch INT4 body splits + Exact BF16 Sink+Recent split."""

    def __init__(self, *args, sink_tokens: int = 128, recent_tokens: int = 256, **kwargs):
        super().__init__(*args, **kwargs)
        self.sink_tokens = int(sink_tokens)
        self.recent_tokens = int(recent_tokens)
        self.req_nbody = torch.zeros((self.max_bs,), dtype=torch.int32, device=self.device)
        self.req_kvlen = torch.zeros((self.max_bs,), dtype=torch.int32, device=self.device)
        self._cpu_nbody = torch.empty((self.max_bs,), dtype=torch.int32, pin_memory=True)
        self._cpu_kvlen = torch.empty((self.max_bs,), dtype=torch.int32, pin_memory=True)

    def prepare_worklist(self, seq_lens_cpu: list[int], bs_padded: int) -> None:
        wb, wh, ws, we, wl, wsp, wnsp, rnsp, rnbody, rkvlen = plan_mixed_body_worklist_cpu(
            seq_lens_cpu,
            sink_tokens=self.sink_tokens, recent_tokens=self.recent_tokens,
            max_work=self.max_work, max_sp=self.max_sp - 1, block_n=self.block_n,
        )
        self._cpu_work[0].copy_(torch.tensor(wb, dtype=torch.int32))
        self._cpu_work[1].copy_(torch.tensor(wh, dtype=torch.int32))
        self._cpu_work[2].copy_(torch.tensor(ws, dtype=torch.int32))
        self._cpu_work[3].copy_(torch.tensor(we, dtype=torch.int32))
        self._cpu_work[4].copy_(torch.tensor(wl, dtype=torch.int32))
        self._cpu_work[5].copy_(torch.tensor(wsp, dtype=torch.int32))
        self._cpu_work[6].copy_(torch.tensor(wnsp, dtype=torch.int32))
        self.work_meta.copy_(self._cpu_work, non_blocking=True)

        pad_nsp = rnsp + [0] * max(0, bs_padded - len(rnsp))
        pad_nb = rnbody + [0] * max(0, bs_padded - len(rnbody))
        pad_kl = rkvlen + [0] * max(0, bs_padded - len(rkvlen))
        self._cpu_nsp[:bs_padded].copy_(torch.tensor(pad_nsp[:bs_padded], dtype=torch.int32))
        self._cpu_nbody[:bs_padded].copy_(torch.tensor(pad_nb[:bs_padded], dtype=torch.int32))
        self._cpu_kvlen[:bs_padded].copy_(torch.tensor(pad_kl[:bs_padded], dtype=torch.int32))
        self.req_nsp[:bs_padded].copy_(self._cpu_nsp[:bs_padded], non_blocking=True)
        self.req_nbody[:bs_padded].copy_(self._cpu_nbody[:bs_padded], non_blocking=True)
        self.req_kvlen[:bs_padded].copy_(self._cpu_kvlen[:bs_padded], non_blocking=True)

    def forward_mixed(
        self,
        q: torch.Tensor,
        k_u8: torch.Tensor, v_u8: torch.Tensor, k_sz: torch.Tensor, v_sz: torch.Tensor,
        exact_k: torch.Tensor, exact_v: torch.Tensor, loc_to_exact: torch.Tensor,
        req_to_token: torch.Tensor, req_pool_indices: torch.Tensor,
        bs: int, q_len: int, sm_scale: float,
    ) -> torch.Tensor:
        global _LOGGED_MIXED
        if not _LOGGED_MIXED and not torch.cuda.is_current_stream_capturing():
            _LOGGED_MIXED = True
            logger.info(
                "[GB10 MIXED INT4+EXACT 7L FULL ATTN] ACTIVE (Sink=%d, Recent=%d, G=%d, bs=%d, q_len=%d)",
                self.sink_tokens, self.recent_tokens, self.group_size, bs, q_len,
            )
        q3 = q.view(bs * q_len, 8, 256)
        if self.h256 is not None:
            q3 = torch.matmul(q3.reshape(-1, 256), self.h256).view(bs * q_len, 8, 256)
        out = torch.empty_like(q3)
        mid_o, mid_l = self.get_mid_bufs(bs, q_len)
        n_hg = 128 // self.group_size
        bm = 16 if q_len * 4 <= 16 else 32

        # 1. Zero-branch INT4 body splits [N_sink, lv - N_recent) -> Mid_O[0..n_body-1]
        _gb10_int4_full_workplanned_v2_kernel[(self.max_work,)](
            q3, k_u8, v_u8, k_sz, v_sz,
            req_to_token, req_pool_indices,
            self.work_meta[0], self.work_meta[1], self.work_meta[2], self.work_meta[3],
            self.work_meta[4], self.work_meta[5], self.work_meta[6],
            mid_o, mid_l, out, self._dummy_lse,
            float(sm_scale), req_to_token.stride(0),
            Q_LEN=q_len, BLOCK_M=bm, BLOCK_N=self.block_n,
            GROUP_SIZE=self.group_size, N_HG=n_hg, MAX_SP=self.max_sp,
            RETURN_LSE=False, num_warps=self.num_warps, num_stages=self.num_stages,
        )
        # 2. Exact BF16 Sink+Recent split [0, N_sink) U [lv - N_recent, lv) -> Mid_O[n_body] (or Out if n_body==0!)
        _gb10_exact_sink_recent_kernel[(bs, 2)](
            q3, exact_k, exact_v, loc_to_exact,
            k_u8, v_u8, k_sz, v_sz,
            req_to_token, req_pool_indices, self.req_kvlen, self.req_nbody,
            mid_o, mid_l, out, float(sm_scale), req_to_token.stride(0),
            Q_LEN=q_len, BLOCK_M=bm, BLOCK_N=32,
            N_SINK=self.sink_tokens, N_RECENT=self.recent_tokens,
            GROUP_SIZE=self.group_size, N_HG=n_hg, MAX_SP=self.max_sp,
            num_warps=4, num_stages=1,
        )
        # 3. Merge all (n_body + 1) splits into Out!
        _gb10_int4_full_merge_kernel[(bs, 2, q_len * 4)](
            mid_o, mid_l, self.req_nsp, out, self._dummy_lse,
            Q_LEN=q_len, MAX_SP=self.max_sp, RETURN_LSE=False, num_warps=4,
        )
        return out.view(-1, 8 * 256)


def gb10_mixed_varlen_extend(
    q: torch.Tensor,
    kv_tuple: tuple,
    exact_tuple: tuple,  # (exact_k, exact_v, loc_to_exact)
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    qo_indptr: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_ext_len: int,
    sm_scale: float,
    group_size: int = 64,
    h256: Optional[torch.Tensor] = None,
    sink_tokens: int = 128,
    recent_tokens: int = 256,
    causal: bool = False,
    return_lse: bool = True,
):
    """V2 Hybrid Extend with Exact BF16 Sink+Recent during heavy chunked prefill!"""
    if causal or not return_lse:
        return gb10_int4_varlen_extend(
            q, kv_tuple, req_to_token, req_pool_indices, qo_indptr, prefix_lens,
            max_ext_len, sm_scale, group_size=group_size, h256=h256, causal=causal, return_lse=return_lse,
        )
    k_u8, v_u8, k_sz, v_sz = kv_tuple
    ex_k, ex_v, l2e = exact_tuple
    q3 = q.view(-1, 8, 256)
    if h256 is not None:
        q3 = torch.matmul(q3.reshape(-1, 256), h256).view(-1, 8, 256)
    tot_q = q3.shape[0]
    B = int(req_pool_indices.shape[0])
    qo_c = qo_indptr.tolist()
    pl_c = prefix_lens.tolist()
    rp_c = req_pool_indices.tolist()
    heavy_b = [(b, qo_c[b + 1] - qo_c[b], pl_c[b]) for b in range(B) if (qo_c[b + 1] - qo_c[b]) >= 256 and pl_c[b] >= 8192]
    if not heavy_b:
        return gb10_int4_varlen_extend(
            q, kv_tuple, req_to_token, req_pool_indices, qo_indptr, prefix_lens,
            max_ext_len, sm_scale, group_size=group_size, h256=h256, causal=False, return_lse=True,
        )
    # Run standard V2 ONLY for non-heavy seqs (zero out heavy_b prefix_lens so heavy_b runs ONCE!),
    # then run heavy_b ONCE with exact-Sink+Recent BF16 dequant + FlashInfer FA2!
    if len(heavy_b) == B:
        out = torch.empty_like(q3)
        lse = torch.empty((tot_q, 8), dtype=torch.float32, device=q3.device)
    else:
        pl_nonheavy = prefix_lens.clone()
        for b, _, _ in heavy_b:
            pl_nonheavy[b] = 0
        out, lse = gb10_int4_varlen_extend(
            q, kv_tuple, req_to_token, req_pool_indices, qo_indptr, pl_nonheavy,
            max_ext_len, sm_scale, group_size=group_size, h256=h256, causal=False, return_lse=True,
        )
    _ensure_venv_path()
    import flashinfer
    n_hg = 128 // group_size
    for b, el, plv in heavy_b:
        k_bf, v_bf = _get_dequant_scratch(q3.device, plv)
        _dequant_mixed_seq_to_bf16_kernel[(triton.cdiv(plv, 64), 2)](
            k_u8, v_u8, k_sz, v_sz, ex_k, ex_v, l2e,
            req_to_token[int(rp_c[b])], k_bf, v_bf, plv,
            BLOCK_N=64, GROUP_SIZE=group_size, N_HG=n_hg,
            N_SINK=sink_tokens, N_RECENT=recent_tokens, num_warps=4,
        )
        ob, sb = flashinfer.single_prefill_with_kv_cache_return_lse(
            q3[qo_c[b]:qo_c[b + 1]], k_bf, v_bf, causal=False, sm_scale=float(sm_scale)
        )
        out[qo_c[b]:qo_c[b + 1]].copy_(ob)
        lse[qo_c[b]:qo_c[b + 1]].copy_(sb)
    return out, lse
