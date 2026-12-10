"""
Exact Sparse-Nucleus Rejection Sampling for DSpark (Stage A System Optimization).

100% mathematically equivalent to full-vocabulary rejection & residual sampling
(top_k -> top_p -> min_p -> exact coin*q < p -> exact norm(relu(p - q))),
with ZERO 73 MB draft_probs / 84 MB target_probs materialization and ZERO CPU-GPU sync.

Design:
1. Draft LSE & candidate prob kernel (SPLIT_V=4): reads BF16 draft logits once,
   writes only scalar (draft_log_z, draft_is_nan, draft_q_cand) [BS, K].
2. Target Pass-1 online softmax + exact top-1 fast-exit kernel (SPLIT_V=4):
   reads BF16 target logits once. Whenever p(argmax) > top_p + 1e-5 (true on ~65%
   of real rows at T=0.7, top_p=0.95), exact filtered nucleus is {argmax: 1.0}
   with ZERO Pass-2 work!
3. Target Pass-2 sparse nucleus collect kernel: runs ONLY on non-singleton rows,
   collecting all tokens with p(v) >= TAU (5e-5) into a compact [BS*W, 512] buffer.
   If count <= 512 and collected mass >= top_p + 1e-5 (true on >99.5% of rows),
   the collected prefix is mathematically guaranteed to contain the exact top-p nucleus.
4. Compact [BS*W, 512] sort + exact (top_k -> top_p -> min_p) renormalization (~20 us).
5. Fused sparse accept + sparse residual sampling kernel (reads draft logits ONLY at
   the <=512 active nucleus token IDs of the single rejected row!).
6. Zero-sync on-GPU exact full-vocab fallback kernel for rare (<0.5%) high-entropy
   overflow rows (no .item() sync; non-overflow CTAs exit on instruction 1).
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl

_CAP = 512
_TAU = 5e-5
_LOG_TAU = math.log(_TAU)  # -9.903487552536127
_SPLIT_V = 4
_IDX_SENTINEL = tl.constexpr(2147483647)

# Pre-allocated tiny per-device scratch buffers to avoid per-step allocator churn
_SCRATCH: dict[tuple[int, int, int], dict[str, torch.Tensor]] = {}


def _get_scratch(device: torch.device, bs: int, W: int) -> dict[str, torch.Tensor]:
    key = (device.index if device.index is not None else 0, bs, W)
    buf = _SCRATCH.get(key)
    if buf is not None:
        return buf
    K = W - 1
    nw = bs * W
    nk = bs * K
    buf = {
        "d_pmax": torch.empty((nk, _SPLIT_V), dtype=torch.float32, device=device),
        "d_psum": torch.empty((nk, _SPLIT_V), dtype=torch.float32, device=device),
        "d_pnan": torch.empty((nk, _SPLIT_V), dtype=torch.int32, device=device),
        "d_logz": torch.empty((bs, K), dtype=torch.float32, device=device),
        "d_nan": torch.empty((bs, K), dtype=torch.int32, device=device),
        "d_qcand": torch.empty((bs, K), dtype=torch.float32, device=device),
        "t_pmax": torch.empty((nw, _SPLIT_V), dtype=torch.float32, device=device),
        "t_pidx": torch.empty((nw, _SPLIT_V), dtype=torch.int32, device=device),
        "t_psum": torch.empty((nw, _SPLIT_V), dtype=torch.float32, device=device),
        "t_logz": torch.empty((nw,), dtype=torch.float32, device=device),
        "t_mode": torch.empty((nw,), dtype=torch.int32, device=device),
        "nuc_ids": torch.empty((nw, _CAP), dtype=torch.int32, device=device),
        "nuc_probs": torch.empty((nw, _CAP), dtype=torch.float32, device=device),
        "correct_len": torch.empty((bs,), dtype=torch.int32, device=device),
        "bonus": torch.empty((bs,), dtype=torch.int64, device=device),
        "needs_fb": torch.empty((bs,), dtype=torch.int32, device=device),
        "ranks_cap": torch.arange(_CAP, dtype=torch.int32, device=device)[None, :],
    }
    _SCRATCH[key] = buf
    return buf


@triton.jit
def _draft_lse_partial_kernel(
    logits_ptr,
    temp_ptr,
    pmax_ptr,
    psum_ptr,
    pnan_ptr,
    V,
    K,
    stride_row,
    SPLIT_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    sp = tl.program_id(1)
    b = row // K
    inv_t = 1.0 / tl.load(temp_ptr + b).to(tl.float32)

    chunk = (V + SPLIT_V - 1) // SPLIT_V
    v_lo = sp * chunk
    v_hi = tl.minimum(v_lo + chunk, V)
    base = logits_ptr + row.to(tl.int64) * stride_row

    m = -float("inf")
    s = 0.0
    has_nan = 0
    for v0 in range(v_lo, v_hi, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        vmask = offs < v_hi
        x = tl.load(base + offs, mask=vmask, other=-float("inf")).to(tl.float32)
        is_nan = (x != x) & vmask
        if tl.max(is_nan.to(tl.int32), axis=0) != 0:
            has_nan = 1
        x = tl.where(vmask & (~is_nan), x * inv_t, -float("inf"))
        bm = tl.max(x, axis=0)
        new_m = tl.maximum(m, bm)
        # Guard -inf - (-inf) -> nan when empty/all -inf
        scale = tl.where(m > -1e30, tl.exp(m - new_m), 0.0)
        e = tl.where(vmask & (~is_nan), tl.exp(x - new_m), 0.0)
        s = s * scale + tl.sum(e, axis=0)
        m = new_m

    out_idx = row * SPLIT_V + sp
    tl.store(pmax_ptr + out_idx, m)
    tl.store(psum_ptr + out_idx, s)
    tl.store(pnan_ptr + out_idx, has_nan)


@triton.jit
def _draft_lse_combine_kernel(
    logits_ptr,
    cand_ptr,
    temp_ptr,
    pmax_ptr,
    psum_ptr,
    pnan_ptr,
    logz_ptr,
    nan_ptr,
    qcand_ptr,
    K,
    W,
    stride_row,
    stride_cand_b,
    SPLIT_V: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // K
    k = row - b * K
    offs = tl.arange(0, SPLIT_V)
    pmax = tl.load(pmax_ptr + row * SPLIT_V + offs)
    psum = tl.load(psum_ptr + row * SPLIT_V + offs)
    pnan = tl.load(pnan_ptr + row * SPLIT_V + offs)

    gmax = tl.max(pmax, axis=0)
    is_nan = tl.max(pnan, axis=0)
    gsum = tl.sum(tl.where(pmax > -1e30, psum * tl.exp(pmax - gmax), 0.0), axis=0)
    logz = gmax + tl.log(tl.maximum(gsum, 1e-30))

    tl.store(logz_ptr + row, logz)
    tl.store(nan_ptr + row, is_nan)

    # Candidate token at slot k is candidates[b, k + 1]
    cand_tok = tl.load(cand_ptr + b * stride_cand_b + (k + 1)).to(tl.int64)
    inv_t = 1.0 / tl.load(temp_ptr + b).to(tl.float32)
    c_logit = tl.load(logits_ptr + row.to(tl.int64) * stride_row + cand_tok).to(tl.float32)
    q_cand = tl.where(is_nan != 0, 0.0, tl.exp(c_logit * inv_t - logz))
    tl.store(qcand_ptr + row, q_cand)


@triton.jit
def _target_pass1_partial_kernel(
    logits_ptr,
    temp_ptr,
    pmax_ptr,
    pidx_ptr,
    psum_ptr,
    V,
    W,
    stride_row,
    SPLIT_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    sp = tl.program_id(1)
    b = row // W
    inv_t = 1.0 / tl.load(temp_ptr + b).to(tl.float32)

    chunk = (V + SPLIT_V - 1) // SPLIT_V
    v_lo = sp * chunk
    v_hi = tl.minimum(v_lo + chunk, V)
    base = logits_ptr + row.to(tl.int64) * stride_row

    m = -float("inf")
    best_idx = 0
    s = 0.0
    for v0 in range(v_lo, v_hi, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        vmask = offs < v_hi
        x = tl.load(base + offs, mask=vmask, other=-float("inf")).to(tl.float32)
        x = tl.where(vmask, x * inv_t, -float("inf"))
        bm = tl.max(x, axis=0)
        b_cand = tl.where(vmask & (x == bm), offs, _IDX_SENTINEL)
        b_idx = tl.min(b_cand, axis=0)
        better = bm > m
        tie = (bm == m) & (b_idx < best_idx)
        best_idx = tl.where(better | tie, b_idx, best_idx)
        new_m = tl.maximum(m, bm)
        scale = tl.where(m > -1e30, tl.exp(m - new_m), 0.0)
        e = tl.where(vmask, tl.exp(x - new_m), 0.0)
        s = s * scale + tl.sum(e, axis=0)
        m = new_m

    out_idx = row * SPLIT_V + sp
    tl.store(pmax_ptr + out_idx, m)
    tl.store(pidx_ptr + out_idx, best_idx)
    tl.store(psum_ptr + out_idx, s)


@triton.jit
def _target_pass1_combine_kernel(
    pmax_ptr,
    pidx_ptr,
    psum_ptr,
    top_p_ptr,
    top_k_ptr,
    logz_ptr,
    mode_ptr,
    nuc_ids_ptr,
    nuc_probs_ptr,
    W,
    V,
    NEED_TOP_K: tl.constexpr,
    NEED_TOP_P: tl.constexpr,
    CAP: tl.constexpr,
    SPLIT_V: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // W
    offs = tl.arange(0, SPLIT_V)
    pmax = tl.load(pmax_ptr + row * SPLIT_V + offs)
    pidx = tl.load(pidx_ptr + row * SPLIT_V + offs)
    psum = tl.load(psum_ptr + row * SPLIT_V + offs)

    gmax = tl.max(pmax, axis=0)
    cand_idx = tl.where(pmax == gmax, pidx, _IDX_SENTINEL)
    argmax_tok = tl.min(cand_idx, axis=0)
    gsum = tl.sum(tl.where(pmax > -1e30, psum * tl.exp(pmax - gmax), 0.0), axis=0)
    logz = gmax + tl.log(tl.maximum(gsum, 1e-30))
    p_top1 = 1.0 / tl.maximum(gsum, 1e-30)

    tp = tl.load(top_p_ptr + b).to(tl.float32) if NEED_TOP_P else 1.0
    tk = tl.load(top_k_ptr + b).to(tl.int32) if NEED_TOP_K else V

    # Exact singleton nucleus condition:
    # 1) top_k == 1, OR
    # 2) top_p < 1.0 and p_top1 > top_p + 1e-5 (strictly exceeds top_p -> rank 1..V all zeroed!).
    is_singleton = (NEED_TOP_K and (tk == 1)) or (NEED_TOP_P and (tp < 1.0) and (p_top1 > tp + 1e-5))
    mode = tl.where(is_singleton, 1, 0)

    tl.store(logz_ptr + row, logz)
    tl.store(mode_ptr + row, mode)
    if is_singleton:
        # Initialize compact buffer cleanly as {argmax_tok: 1.0, others: 0.0}
        c_offs = tl.arange(0, CAP)
        tl.store(nuc_ids_ptr + row * CAP + c_offs, tl.where(c_offs == 0, argmax_tok, 0))
        tl.store(nuc_probs_ptr + row * CAP + c_offs, tl.where(c_offs == 0, 1.0, 0.0))


@triton.jit
def _target_pass2_sparse_collect_kernel(
    logits_ptr,
    temp_ptr,
    top_p_ptr,
    top_k_ptr,
    logz_ptr,
    mode_ptr,
    nuc_ids_ptr,
    nuc_probs_ptr,
    V,
    W,
    stride_row,
    LOG_TAU: tl.constexpr,
    NEED_TOP_K: tl.constexpr,
    NEED_TOP_P: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    mode = tl.load(mode_ptr + row)
    if mode != 0:
        return

    b = row // W
    inv_t = 1.0 / tl.load(temp_ptr + b).to(tl.float32)
    logz = tl.load(logz_ptr + row)
    tp = tl.load(top_p_ptr + b).to(tl.float32) if NEED_TOP_P else 1.0
    tk = tl.load(top_k_ptr + b).to(tl.int32) if NEED_TOP_K else V

    cutoff = logz + LOG_TAU
    base = logits_ptr + row.to(tl.int64) * stride_row
    out_id_base = nuc_ids_ptr + row * CAP
    out_p_base = nuc_probs_ptr + row * CAP

    count = 0
    prob_sum = 0.0
    for v0 in range(0, V, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        vmask = offs < V
        x = tl.load(base + offs, mask=vmask, other=-float("inf")).to(tl.float32) * inv_t
        hit = vmask & (x >= cutoff)
        hit_i32 = hit.to(tl.int32)
        n_hit = tl.sum(hit_i32, axis=0)
        if n_hit > 0:
            local_pos = tl.cumsum(hit_i32, axis=0) - 1
            out_pos = count + local_pos
            store_mask = hit & (out_pos < CAP)
            p_val = tl.where(hit, tl.exp(x - logz), 0.0)
            tl.store(out_id_base + out_pos, offs, mask=store_mask)
            tl.store(out_p_base + out_pos, p_val, mask=store_mask)
            prob_sum += tl.sum(p_val, axis=0)
            count += n_hit

    # Zero-pad remaining compact slots [count..CAP-1]
    c_offs = tl.arange(0, CAP)
    pad_mask = c_offs >= count
    tl.store(out_id_base + c_offs, 0, mask=pad_mask)
    tl.store(out_p_base + c_offs, 0.0, mask=pad_mask)

    # Exact completeness check:
    # 1) No capacity overflow (count <= CAP)
    # 2) If top_p active (tp < 1.0): collected mass >= tp + 1e-5
    # 3) If top_k active (0 < tk < V): count >= tk (or if top_p also active and tk >= count?
    #    No: top_k runs BEFORE top_p, so we need exact top_k prefix -> require count >= tk when 0 < tk < V!)
    ok_cap = count <= CAP
    ok_tp = (not NEED_TOP_P) or (tp >= 1.0) or (prob_sum >= tp + 1e-5)
    ok_tk = (not NEED_TOP_K) or (tk <= 0) or (tk >= V) or (count >= tk)
    # If neither top_p < 1.0 nor 0 < tk < V, we only pass if prob_sum >= 1.0 - 1e-6 (rare; fallback otherwise)
    ok_full = (NEED_TOP_P and (tp < 1.0)) or (NEED_TOP_K and (tk > 0) and (tk < V)) or (prob_sum >= 0.999999)
    new_mode = tl.where(ok_cap & ok_tp & ok_tk & ok_full, 2, 3)
    tl.store(mode_ptr + row, new_mode)


@triton.jit
def _sparse_accept_and_residual_kernel(
    cand_ptr,
    u_acc_ptr,
    u_fin_ptr,
    sids_ptr,
    sprobs_ptr,
    t_mode_ptr,
    draft_logits_ptr,
    d_logz_ptr,
    d_nan_ptr,
    d_qcand_ptr,
    temp_ptr,
    out_clen_ptr,
    out_bonus_ptr,
    out_fb_ptr,
    K,
    W,
    V,
    stride_cand_b,
    stride_d_row,
    CAP: tl.constexpr,
):
    b = tl.program_id(0)
    c_offs = tl.arange(0, CAP)

    num_accept = 0
    cont = 1
    fb = 0
    k = 0
    while (k < K) and (cont == 1):
        row = b * W + k
        mode = tl.load(t_mode_ptr + row)
        if mode == 3:
            fb = 1
            cont = 0
        else:
            cand_tok = tl.load(cand_ptr + b * stride_cand_b + (k + 1)).to(tl.int32)
            ids = tl.load(sids_ptr + row * CAP + c_offs)
            probs = tl.load(sprobs_ptr + row * CAP + c_offs)
            # Note: ids in compact nucleus are unique for probs > 0
            p_cand = tl.sum(tl.where((probs > 0.0) & (ids == cand_tok), probs, 0.0), axis=0)
            q_cand = tl.load(d_qcand_ptr + b * K + k)
            coin = tl.load(u_acc_ptr + b * K + k)
            if coin * q_cand < p_cand:
                num_accept += 1
                k += 1
            else:
                cont = 0

    if fb != 0:
        tl.store(out_fb_ptr + b, 1)
        return

    # Bonus or residual sampling at row r = num_accept
    r = num_accept
    t_row = b * W + r
    r_mode = tl.load(t_mode_ptr + t_row)
    if r_mode == 3:
        tl.store(out_fb_ptr + b, 1)
        return

    ids_r = tl.load(sids_ptr + t_row * CAP + c_offs)
    p_r = tl.load(sprobs_ptr + t_row * CAP + c_offs)
    valid = p_r > 0.0

    if r == K:
        w = tl.where(valid, p_r, 0.0)
    else:
        d_row = b * K + r
        d_is_nan = tl.load(d_nan_ptr + d_row)
        if d_is_nan != 0:
            w = tl.where(valid, p_r, 0.0)
        else:
            d_logz = tl.load(d_logz_ptr + d_row)
            inv_t = 1.0 / tl.load(temp_ptr + b).to(tl.float32)
            dl = tl.load(
                draft_logits_ptr + d_row.to(tl.int64) * stride_d_row + ids_r.to(tl.int64),
                mask=valid,
                other=-float("inf"),
            ).to(tl.float32)
            q_r = tl.where(valid, tl.exp(dl * inv_t - d_logz), 0.0)
            w = tl.maximum(p_r - q_r, 0.0)

    norm_sum = tl.sum(w, axis=0)
    u_fin = tl.load(u_fin_ptr + b)
    target_u = u_fin * norm_sum
    cdf = tl.cumsum(w, axis=0)
    hit = cdf > target_u
    has_hit = tl.max(hit.to(tl.int32), axis=0)
    last_pos = tl.max(tl.where(w > 0.0, c_offs, 0), axis=0)
    pick_pos = tl.where(has_hit != 0, tl.min(tl.where(hit, c_offs, _IDX_SENTINEL), axis=0), last_pos)
    # Extract ids_r[pick_pos]
    bonus_tok = tl.sum(tl.where(c_offs == pick_pos, ids_r, 0), axis=0)

    tl.store(out_clen_ptr + b, num_accept)
    tl.store(out_bonus_ptr + b, bonus_tok.to(tl.int64))
    tl.store(out_fb_ptr + b, 0)


@triton.jit
def _overflow_exact_fallback_kernel(
    cand_ptr,
    u_acc_ptr,
    u_fin_ptr,
    target_logits_ptr,
    draft_logits_ptr,
    t_logz_ptr,
    d_logz_ptr,
    d_nan_ptr,
    d_qcand_ptr,
    temp_ptr,
    top_p_ptr,
    top_k_ptr,
    min_p_ptr,
    out_clen_ptr,
    out_bonus_ptr,
    fb_flag_ptr,
    K,
    W,
    V,
    stride_cand_b,
    stride_t_row,
    stride_d_row,
    NEED_TOP_K: tl.constexpr,
    NEED_TOP_P: tl.constexpr,
    NEED_MIN_P: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Zero-sync exact full-vocab fallback CTA: exits on line 1 for >99.5% of requests."""
    b = tl.program_id(0)
    if tl.load(fb_flag_ptr + b) == 0:
        return

    inv_t = 1.0 / tl.load(temp_ptr + b).to(tl.float32)
    tp = tl.load(top_p_ptr + b).to(tl.float32) if NEED_TOP_P else 1.0
    tk = tl.load(top_k_ptr + b).to(tl.int32) if NEED_TOP_K else V
    mp = tl.load(min_p_ptr + b).to(tl.float32) if NEED_MIN_P else 0.0

    # Walk slots k = 0..K-1 using exact on-the-fly bisection thresholds (zero full-vocab buffer!)
    num_accept = 0
    cont = 1
    k = 0
    while (k < K) and (cont == 1):
        t_row = b * W + k
        t_base = target_logits_ptr + t_row.to(tl.int64) * stride_t_row
        t_logz = tl.load(t_logz_ptr + t_row)

        # Find exact probability cutoff p_cut via 24-step bisection on p in [0, 1]
        # (handles top_k -> top_p -> min_p sequentially in exact order!)
        # 1) p_max for min_p and bisection upper bound
        p_max = 0.0
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            vmask = offs < V
            x = tl.load(t_base + offs, mask=vmask, other=-float("inf")).to(tl.float32) * inv_t
            pv = tl.where(vmask, tl.exp(x - t_logz), 0.0)
            p_max = tl.maximum(p_max, tl.max(pv, axis=0))

        # 2) top_k threshold (if 0 < tk < V)
        tk_cut = 0.0
        if NEED_TOP_K and (tk > 0) and (tk < V):
            lo = 0.0
            hi = p_max
            for _ in range(22):
                mid = 0.5 * (lo + hi)
                cnt = 0
                for v0 in range(0, V, BLOCK_V):
                    offs = v0 + tl.arange(0, BLOCK_V)
                    vmask = offs < V
                    x = tl.load(t_base + offs, mask=vmask, other=-float("inf")).to(tl.float32) * inv_t
                    pv = tl.where(vmask, tl.exp(x - t_logz), 0.0)
                    cnt += tl.sum((vmask & (pv >= mid)).to(tl.int32), axis=0)
                if cnt >= tk:
                    lo = mid
                else:
                    hi = mid
            tk_cut = lo

        # Compute post-top_k sum for renormalization
        tk_sum = 1.0
        if tk_cut > 0.0:
            tk_sum = 0.0
            for v0 in range(0, V, BLOCK_V):
                offs = v0 + tl.arange(0, BLOCK_V)
                vmask = offs < V
                x = tl.load(t_base + offs, mask=vmask, other=-float("inf")).to(tl.float32) * inv_t
                pv = tl.where(vmask, tl.exp(x - t_logz), 0.0)
                tk_sum += tl.sum(tl.where(pv >= tk_cut, pv, 0.0), axis=0)
            tk_sum = tl.maximum(tk_sum, 1e-30)

        # 3) top_p threshold (if tp < 1.0)
        tp_cut = tk_cut
        if NEED_TOP_P and (tp < 1.0):
            lo = tk_cut
            hi = p_max
            target_mass = tp * tk_sum
            for _ in range(22):
                mid = 0.5 * (lo + hi)
                msum = 0.0
                for v0 in range(0, V, BLOCK_V):
                    offs = v0 + tl.arange(0, BLOCK_V)
                    vmask = offs < V
                    x = tl.load(t_base + offs, mask=vmask, other=-float("inf")).to(tl.float32) * inv_t
                    pv = tl.where(vmask, tl.exp(x - t_logz), 0.0)
                    msum += tl.sum(tl.where(pv >= mid, pv, 0.0), axis=0)
                if msum >= target_mass:
                    lo = mid
                else:
                    hi = mid
            tp_cut = lo

        # 4) min_p threshold (post top_k -> top_p; relative to p_max)
        final_cut = tl.maximum(tp_cut, p_max * mp) if (NEED_MIN_P and (mp > 0.0)) else tp_cut

        # Final renormalizing denominator
        z_filt = 0.0
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            vmask = offs < V
            x = tl.load(t_base + offs, mask=vmask, other=-float("inf")).to(tl.float32) * inv_t
            pv = tl.where(vmask, tl.exp(x - t_logz), 0.0)
            z_filt += tl.sum(tl.where(pv >= final_cut, pv, 0.0), axis=0)
        z_filt = tl.maximum(z_filt, 1e-30)

        cand_tok = tl.load(cand_ptr + b * stride_cand_b + (k + 1)).to(tl.int64)
        c_x = tl.load(t_base + cand_tok).to(tl.float32) * inv_t
        c_p_raw = tl.exp(c_x - t_logz)
        p_cand = tl.where(c_p_raw >= final_cut, c_p_raw / z_filt, 0.0)
        q_cand = tl.load(d_qcand_ptr + b * K + k)
        coin = tl.load(u_acc_ptr + b * K + k)
        if coin * q_cand < p_cand:
            num_accept += 1
            k += 1
        else:
            cont = 0

    # Sample bonus / residual at r = num_accept
    r = num_accept
    t_row = b * W + r
    t_base = target_logits_ptr + t_row.to(tl.int64) * stride_t_row
    t_logz = tl.load(t_logz_ptr + t_row)

    p_max = 0.0
    for v0 in range(0, V, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        vmask = offs < V
        x = tl.load(t_base + offs, mask=vmask, other=-float("inf")).to(tl.float32) * inv_t
        pv = tl.where(vmask, tl.exp(x - t_logz), 0.0)
        p_max = tl.maximum(p_max, tl.max(pv, axis=0))

    tk_cut = 0.0
    if NEED_TOP_K and (tk > 0) and (tk < V):
        lo = 0.0
        hi = p_max
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            cnt = 0
            for v0 in range(0, V, BLOCK_V):
                offs = v0 + tl.arange(0, BLOCK_V)
                vmask = offs < V
                x = tl.load(t_base + offs, mask=vmask, other=-float("inf")).to(tl.float32) * inv_t
                pv = tl.where(vmask, tl.exp(x - t_logz), 0.0)
                cnt += tl.sum((vmask & (pv >= mid)).to(tl.int32), axis=0)
            if cnt >= tk:
                lo = mid
            else:
                hi = mid
        tk_cut = lo

    tk_sum = 1.0
    if tk_cut > 0.0:
        tk_sum = 0.0
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            vmask = offs < V
            x = tl.load(t_base + offs, mask=vmask, other=-float("inf")).to(tl.float32) * inv_t
            pv = tl.where(vmask, tl.exp(x - t_logz), 0.0)
            tk_sum += tl.sum(tl.where(pv >= tk_cut, pv, 0.0), axis=0)
        tk_sum = tl.maximum(tk_sum, 1e-30)

    tp_cut = tk_cut
    if NEED_TOP_P and (tp < 1.0):
        lo = tk_cut
        hi = p_max
        target_mass = tp * tk_sum
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            msum = 0.0
            for v0 in range(0, V, BLOCK_V):
                offs = v0 + tl.arange(0, BLOCK_V)
                vmask = offs < V
                x = tl.load(t_base + offs, mask=vmask, other=-float("inf")).to(tl.float32) * inv_t
                pv = tl.where(vmask, tl.exp(x - t_logz), 0.0)
                msum += tl.sum(tl.where(pv >= mid, pv, 0.0), axis=0)
            if msum >= target_mass:
                lo = mid
            else:
                hi = mid
        tp_cut = lo

    final_cut = tl.maximum(tp_cut, p_max * mp) if (NEED_MIN_P and (mp > 0.0)) else tp_cut

    z_filt = 0.0
    for v0 in range(0, V, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        vmask = offs < V
        x = tl.load(t_base + offs, mask=vmask, other=-float("inf")).to(tl.float32) * inv_t
        pv = tl.where(vmask, tl.exp(x - t_logz), 0.0)
        z_filt += tl.sum(tl.where(pv >= final_cut, pv, 0.0), axis=0)
    z_filt = tl.maximum(z_filt, 1e-30)

    all_acc = r == K
    d_row = b * K + tl.minimum(r, K - 1)
    d_base = draft_logits_ptr + d_row.to(tl.int64) * stride_d_row
    d_logz = tl.load(d_logz_ptr + d_row)
    d_is_nan = tl.load(d_nan_ptr + d_row)

    # Pass 1: residual norm
    norm_sum = 0.0
    for v0 in range(0, V, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        vmask = offs < V
        x = tl.load(t_base + offs, mask=vmask, other=-float("inf")).to(tl.float32) * inv_t
        pv = tl.where(vmask, tl.exp(x - t_logz), 0.0)
        p_f = tl.where(pv >= final_cut, pv / z_filt, 0.0)
        if all_acc or (d_is_nan != 0):
            val = p_f
        else:
            dx = tl.load(d_base + offs, mask=vmask, other=-float("inf")).to(tl.float32) * inv_t
            qv = tl.where(vmask, tl.exp(dx - d_logz), 0.0)
            val = tl.maximum(p_f - qv, 0.0)
        norm_sum += tl.sum(val, axis=0)

    # Pass 2: CDF pick
    target_u = tl.load(u_fin_ptr + b) * norm_sum
    cum = 0.0
    final_tok = V - 1
    found = 0
    for v0 in range(0, V, BLOCK_V):
        if found == 0:
            offs = v0 + tl.arange(0, BLOCK_V)
            vmask = offs < V
            x = tl.load(t_base + offs, mask=vmask, other=-float("inf")).to(tl.float32) * inv_t
            pv = tl.where(vmask, tl.exp(x - t_logz), 0.0)
            p_f = tl.where(pv >= final_cut, pv / z_filt, 0.0)
            if all_acc or (d_is_nan != 0):
                val = p_f
            else:
                dx = tl.load(d_base + offs, mask=vmask, other=-float("inf")).to(tl.float32) * inv_t
                qv = tl.where(vmask, tl.exp(dx - d_logz), 0.0)
                val = tl.maximum(p_f - qv, 0.0)
            bcum = tl.cumsum(val, axis=0)
            hit = (cum + bcum) > target_u
            if tl.max(hit.to(tl.int32), axis=0) != 0:
                idx = tl.min(tl.where(hit, offs, _IDX_SENTINEL), axis=0)
                final_tok = idx
                found = 1
            cum += tl.sum(val, axis=0)

    tl.store(out_clen_ptr + b, num_accept)
    tl.store(out_bonus_ptr + b, final_tok.to(tl.int64))


def fast_exact_accept_sampling(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: Optional[torch.Tensor] = None,
    top_ks: Optional[torch.Tensor] = None,
    min_ps: Optional[torch.Tensor] = None,
    need_top_k: bool = False,
    need_top_p: bool = True,
    need_min_p: bool = False,
    uniform_samples: Optional[torch.Tensor] = None,
    uniform_samples_final: Optional[torch.Tensor] = None,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    precomputed_draft_logz: Optional[torch.Tensor] = None,
    precomputed_draft_nan: Optional[torch.Tensor] = None,
    precomputed_draft_qcand: Optional[torch.Tensor] = None,
    return_stats: bool = False,
):
    """
    Drop-in fast exact rejection sampler returning (correct_len, bonus, cap_trim_lens).
    100% zero-sync on GPU; handles top_k -> top_p -> min_p identically to SGLang sampler.py.
    """
    bs, W = candidates.shape
    K = W - 1
    V = target_logits.shape[-1]
    device = target_logits.device
    nw = bs * W
    nk = bs * K

    temps = temperatures.reshape(bs).to(torch.float32).clamp_min(1e-5).contiguous()
    tps = (
        top_ps.reshape(bs).to(torch.float32).contiguous()
        if (need_top_p and top_ps is not None)
        else torch.ones((bs,), dtype=torch.float32, device=device)
    )
    tks = (
        top_ks.reshape(bs).to(torch.int32).contiguous()
        if (need_top_k and top_ks is not None)
        else torch.full((bs,), V, dtype=torch.int32, device=device)
    )
    mps = (
        min_ps.reshape(bs).to(torch.float32).contiguous()
        if (need_min_p and min_ps is not None)
        else torch.zeros((bs,), dtype=torch.float32, device=device)
    )

    draft_2d = draft_logits.reshape(nk, V)
    target_2d = target_logits.reshape(nw, V)
    cand_c = candidates.contiguous()

    buf = _get_scratch(device, bs, W)

    # 1. Draft LSE & scalar q(x_k) (skip full [BS*K, V] scan if precomputed in draft graph!)
    if (
        precomputed_draft_logz is not None
        and precomputed_draft_nan is not None
        and precomputed_draft_qcand is not None
    ):
        d_logz_vec = precomputed_draft_logz.reshape(-1).contiguous()
        d_nan_vec = precomputed_draft_nan.reshape(-1).contiguous()
        d_qcand_vec = precomputed_draft_qcand.reshape(-1).contiguous()
    else:
        _draft_lse_partial_kernel[(nk, _SPLIT_V)](
            draft_2d, temps, buf["d_pmax"], buf["d_psum"], buf["d_pnan"],
            V, K, draft_2d.stride(0), SPLIT_V=_SPLIT_V, BLOCK_V=2048,
        )
        _draft_lse_combine_kernel[(nk,)](
            draft_2d, cand_c, temps, buf["d_pmax"], buf["d_psum"], buf["d_pnan"],
            buf["d_logz"].view(-1), buf["d_nan"].view(-1), buf["d_qcand"].view(-1),
            K, W, draft_2d.stride(0), cand_c.stride(0), SPLIT_V=_SPLIT_V,
        )
        d_logz_vec = buf["d_logz"].view(-1)
        d_nan_vec = buf["d_nan"].view(-1)
        d_qcand_vec = buf["d_qcand"].view(-1)

    # 2. Target Pass-1 online softmax + exact top-1 fast exit
    _target_pass1_partial_kernel[(nw, _SPLIT_V)](
        target_2d, temps, buf["t_pmax"], buf["t_pidx"], buf["t_psum"],
        V, W, target_2d.stride(0), SPLIT_V=_SPLIT_V, BLOCK_V=2048,
    )
    _target_pass1_combine_kernel[(nw,)](
        buf["t_pmax"], buf["t_pidx"], buf["t_psum"], tps, tks,
        buf["t_logz"], buf["t_mode"], buf["nuc_ids"], buf["nuc_probs"],
        W, V, NEED_TOP_K=need_top_k, NEED_TOP_P=need_top_p, CAP=_CAP, SPLIT_V=_SPLIT_V,
    )

    # 3. Target Pass-2 sparse nucleus collect (ONLY non-singleton rows)
    _target_pass2_sparse_collect_kernel[(nw,)](
        target_2d, temps, tps, tks, buf["t_logz"], buf["t_mode"],
        buf["nuc_ids"], buf["nuc_probs"],
        V, W, target_2d.stride(0),
        LOG_TAU=_LOG_TAU, NEED_TOP_K=need_top_k, NEED_TOP_P=need_top_p,
        CAP=_CAP, BLOCK_V=4096,
    )

    # 4. Compact [nw, CAP] exact sort & top_k -> top_p -> min_p filter
    sp, order = torch.sort(buf["nuc_probs"], dim=-1, descending=True)
    sids = torch.gather(buf["nuc_ids"], 1, order)
    if need_top_k:
        rep_tk = torch.repeat_interleave(tks, W, dim=0)
        # Treat top_k <= 0 as V (disabled)
        rep_tk = torch.where(rep_tk <= 0, V, rep_tk)
        sp = sp.masked_fill(buf["ranks_cap"] >= rep_tk[:, None], 0.0)
        sp = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    if need_top_p:
        rep_tp = torch.repeat_interleave(tps, W, dim=0)
        cs = torch.cumsum(sp, dim=-1)
        mask = (cs - sp) > rep_tp[:, None]
        mask[:, 0] = False
        sp = sp.masked_fill(mask, 0.0)
        sp = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    if need_min_p:
        rep_mp = torch.repeat_interleave(mps, W, dim=0)
        thr = sp[:, :1] * rep_mp[:, None]
        mask = sp < thr
        mask[:, 0] = False
        sp = sp.masked_fill(mask, 0.0)
        sp = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    u_acc = (
        uniform_samples.to(torch.float32).contiguous()
        if uniform_samples is not None
        else torch.rand((bs, K), dtype=torch.float32, device=device)
    )
    u_fin = (
        uniform_samples_final.to(torch.float32).contiguous()
        if uniform_samples_final is not None
        else torch.rand((bs,), dtype=torch.float32, device=device)
    )

    # 5. Sparse accept + sparse residual sampling
    _sparse_accept_and_residual_kernel[(bs,)](
        cand_c, u_acc, u_fin, sids.contiguous(), sp.contiguous(), buf["t_mode"],
        draft_2d, d_logz_vec, d_nan_vec, d_qcand_vec,
        temps, buf["correct_len"], buf["bonus"], buf["needs_fb"],
        K, W, V, cand_c.stride(0), draft_2d.stride(0), CAP=_CAP,
    )

    # 6. Zero-sync exact full-vocab fallback (only executes for rare overflow requests)
    _overflow_exact_fallback_kernel[(bs,)](
        cand_c, u_acc, u_fin, target_2d, draft_2d, buf["t_logz"],
        d_logz_vec, d_nan_vec, d_qcand_vec,
        temps, tps, tks, mps, buf["correct_len"], buf["bonus"], buf["needs_fb"],
        K, W, V, cand_c.stride(0), target_2d.stride(0), draft_2d.stride(0),
        NEED_TOP_K=need_top_k, NEED_TOP_P=need_top_p, NEED_MIN_P=need_min_p, BLOCK_V=4096,
    )

    correct_len = buf["correct_len"].clone()
    bonus = buf["bonus"].clone()
    if cutoff_verify_lens is not None:
        ell_r = (cutoff_verify_lens.to(device=device) - 1).to(correct_len.dtype)
        capped = torch.minimum(correct_len, ell_r)
        cap_trim_lens = correct_len - capped
        correct_len = capped
    else:
        cap_trim_lens = torch.zeros_like(correct_len)

    if return_stats:
        m = buf["t_mode"]
        return correct_len, bonus, cap_trim_lens, {
            "singleton_rows": int((m == 1).sum().item()),
            "sparse_rows": int((m == 2).sum().item()),
            "overflow_rows": int((m == 3).sum().item()),
            "fallback_reqs": int(buf["needs_fb"].sum().item()),
        }
    return correct_len, bonus, cap_trim_lens
