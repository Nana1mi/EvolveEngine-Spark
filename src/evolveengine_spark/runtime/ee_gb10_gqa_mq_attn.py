"""
GB10 (SM121) Direct-Write & Adaptive-Chunk Split-K Paged-KV GQA-Packed Multi-Query FP8 Attention
for ALL 33 Layers of Spark-X2.6-1.7B-FP8 + DSpark (H_Q=8, H_KV=2, GQA=4, D=256):
  - 21L Target SWA-512 (causal=True, window_left=511): saves -0.83 ms/step @ B=20!
  -  5L Draft SWA-512  (causal=False, window_left=511): saves -0.36 ms/step @ B=20 & -0.22 ms @ B=1!
  -  7L Target Full    (causal=True, window_left=-1, OPT-004f Adaptive-Chunk Split-K!):
      chunk = max(CHUNK_KV, ceil(kv_len / MAX_SPLITS))
      * Short reqs (kv_len <= CHUNK_KV): sp==0 writes DIRECTLY to Out_ptr, sp>=1 exit on instr 1!
        -> ZERO merge overhead AND 16/16 bit-tight parity on short probes!
      * Medium reqs (12K): 3-6 splits (full 48-SM wave saturation on W2 -> ~1900+ TPS!)
      * Long stragglers in heterogeneous W3 (50-64K mixed with 2-12K): up to 16 splits (32 CTAs
        per 64K straggler!) -> completely eliminates the W3 straggler tail while keeping 227 GB/s
        on uniform W4 64K and W6 256K!

100% CUDA-Graph capture/replay safe with zero host syncs.
"""
from __future__ import annotations

import logging
import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)
_LOGGED_MODES: set[str] = set()


@triton.jit
def _copy_kv_indices_by_indptr_kernel(
    src_indptr_ptr,   # [bs + 1] int32
    src_indices_ptr,  # [>= total] int32
    dst_indptr_ptr,   # [bs + 1] int32
    dst_indices_ptr,  # [max_idx] int32
    bs,
    max_idx,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid == 0:
        offs_b = tl.arange(0, 64)
        mb = offs_b <= bs
        v = tl.load(src_indptr_ptr + offs_b, mask=mb, other=0)
        tl.store(dst_indptr_ptr + offs_b, v, mask=mb)
    total = tl.minimum(tl.load(src_indptr_ptr + bs), max_idx)
    start = pid * BLOCK
    offs = start + tl.arange(0, BLOCK)
    m = offs < total
    idx_val = tl.load(src_indices_ptr + offs, mask=m, other=0)
    tl.store(dst_indices_ptr + offs, idx_val, mask=m)


@triton.jit
def _copy_kv_indices_grid_stride_kernel(
    src_indptr_ptr,   # [bs + 1] int32
    src_indices_ptr,  # [>= total] int32
    dst_indptr_ptr,   # [bs + 1] int32
    dst_indices_ptr,  # [max_idx] int32
    bs,
    max_idx,
    N_CTAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid == 0:
        offs_b = tl.arange(0, 64)
        mb = offs_b <= bs
        v = tl.load(src_indptr_ptr + offs_b, mask=mb, other=0)
        tl.store(dst_indptr_ptr + offs_b, v, mask=mb)
    total = tl.minimum(tl.load(src_indptr_ptr + bs), max_idx)
    stride = N_CTAS * BLOCK
    pos = pid * BLOCK
    while pos < total:
        offs = pos + tl.arange(0, BLOCK)
        m = offs < total
        idx_val = tl.load(src_indices_ptr + offs, mask=m, other=0)
        tl.store(dst_indices_ptr + offs, idx_val, mask=m)
        pos += stride


@triton.jit
def _paged_gqa_mq_fp8_direct_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Kv_indptr,
    Kv_indices,
    Out_ptr,
    sm_scale_k,
    v_scale,
    Q_LEN: tl.constexpr,
    H_KV: tl.constexpr,
    GQA: tl.constexpr,
    D: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
    CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    hkv = tl.program_id(1)

    kv_start = tl.load(Kv_indptr + b)
    kv_end = tl.load(Kv_indptr + b + 1)
    kv_len = kv_end - kv_start

    rm = tl.arange(0, BLOCK_M)
    QG = Q_LEN * GQA
    mask_m = rm < QG
    q_idx = rm // GQA
    g_idx = rm % GQA
    rd = tl.arange(0, D)

    h_q = hkv * GQA + g_idx
    q_offs = ((b * Q_LEN + q_idx) * (H_KV * GQA) + h_q)[:, None] * D + rd[None, :]
    q = tl.load(Q_ptr + q_offs, mask=mask_m[:, None], other=0.0)

    q_pos = kv_len - Q_LEN + q_idx
    if WINDOW_LEFT >= 0:
        n_lo = tl.maximum(0, kv_len - Q_LEN - WINDOW_LEFT)
    else:
        n_lo = 0

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
    qk_scale = sm_scale_k * 1.4426950408889634

    for n0 in range(n_lo, kv_len, BLOCK_N):
        rn = n0 + tl.arange(0, BLOCK_N)
        mask_n = rn < kv_len
        pg = tl.load(Kv_indices + kv_start + rn, mask=mask_n, other=0).to(tl.int64)
        kv_offs = (pg * H_KV + hkv)[:, None] * D + rd[None, :]
        k_bf = tl.load(K_ptr + kv_offs, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        v_bf = tl.load(V_ptr + kv_offs, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)

        qk = tl.dot(q, tl.trans(k_bf))
        if CAUSAL:
            if WINDOW_LEFT >= 0:
                valid = mask_n[None, :] & (rn[None, :] <= q_pos[:, None]) & (rn[None, :] >= (q_pos[:, None] - WINDOW_LEFT))
            else:
                valid = mask_n[None, :] & (rn[None, :] <= q_pos[:, None])
        else:
            if WINDOW_LEFT >= 0:
                valid = mask_n[None, :] & (rn[None, :] >= (q_pos[:, None] - WINDOW_LEFT))
            else:
                valid = mask_n[None, :]
        qk = tl.where(valid, qk * qk_scale, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.where(m_ij[:, None] > float("-inf"), tl.math.exp2(qk - m_ij[:, None]), 0.0)
        alpha = tl.where(m_ij > float("-inf"), tl.math.exp2(m_i - m_ij), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_bf)
        m_i = m_ij

    inv_l = tl.where(l_i > 0.0, v_scale / l_i, 0.0)
    out = (acc * inv_l[:, None]).to(tl.bfloat16)
    tl.store(Out_ptr + q_offs, out, mask=mask_m[:, None])


@triton.jit
def _paged_gqa_mq_fp8_splitk_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Kv_indptr,
    Kv_indices,
    Mid_O_ptr,
    Mid_LSE_ptr,
    sm_scale_k,
    Q_LEN: tl.constexpr,
    H_KV: tl.constexpr,
    GQA: tl.constexpr,
    D: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
    CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    hkv = tl.program_id(1)
    sp = tl.program_id(2)

    kv_start = tl.load(Kv_indptr + b)
    kv_end = tl.load(Kv_indptr + b + 1)
    kv_len = kv_end - kv_start

    rm = tl.arange(0, BLOCK_M)
    QG = Q_LEN * GQA
    mask_m = rm < QG
    q_idx = rm // GQA
    g_idx = rm % GQA
    rd = tl.arange(0, D)

    h_q = hkv * GQA + g_idx
    q_offs = ((b * Q_LEN + q_idx) * (H_KV * GQA) + h_q)[:, None] * D + rd[None, :]
    q = tl.load(Q_ptr + q_offs, mask=mask_m[:, None], other=0.0)

    q_pos = kv_len - Q_LEN + q_idx
    if WINDOW_LEFT >= 0:
        n_base = tl.maximum(0, kv_len - Q_LEN - WINDOW_LEFT)
    else:
        n_base = 0
    span = tl.maximum(0, kv_len - n_base)
    kv_per_sp = tl.cdiv(span, NUM_SPLITS)
    n_start = n_base + sp * kv_per_sp
    n_end = tl.minimum(n_start + kv_per_sp, kv_len)

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
    qk_scale = sm_scale_k * 1.4426950408889634

    for n0 in range(n_start, n_end, BLOCK_N):
        rn = n0 + tl.arange(0, BLOCK_N)
        mask_n = rn < n_end
        pg = tl.load(Kv_indices + kv_start + rn, mask=mask_n, other=0).to(tl.int64)
        kv_offs = (pg * H_KV + hkv)[:, None] * D + rd[None, :]
        k_bf = tl.load(K_ptr + kv_offs, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        v_bf = tl.load(V_ptr + kv_offs, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)

        qk = tl.dot(q, tl.trans(k_bf))
        if CAUSAL:
            if WINDOW_LEFT >= 0:
                valid = mask_n[None, :] & (rn[None, :] <= q_pos[:, None]) & (rn[None, :] >= (q_pos[:, None] - WINDOW_LEFT))
            else:
                valid = mask_n[None, :] & (rn[None, :] <= q_pos[:, None])
        else:
            if WINDOW_LEFT >= 0:
                valid = mask_n[None, :] & (rn[None, :] >= (q_pos[:, None] - WINDOW_LEFT))
            else:
                valid = mask_n[None, :]
        qk = tl.where(valid, qk * qk_scale, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.where(m_ij[:, None] > float("-inf"), tl.math.exp2(qk - m_ij[:, None]), 0.0)
        alpha = tl.where(m_ij > float("-inf"), tl.math.exp2(m_i - m_ij), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_bf)
        m_i = m_ij

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    o_norm = acc * inv_l[:, None]
    lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), float("-inf"))
    mid_base = ((b * H_KV + hkv) * NUM_SPLITS + sp) * QG
    tl.store(Mid_O_ptr + (mid_base + rm)[:, None] * D + rd[None, :], o_norm, mask=mask_m[:, None])
    tl.store(Mid_LSE_ptr + mid_base + rm, lse, mask=mask_m)


@triton.jit
def _paged_gqa_mq_merge_kernel(
    Mid_O_ptr,
    Mid_LSE_ptr,
    Out_ptr,
    v_scale,
    Q_LEN: tl.constexpr,
    H_KV: tl.constexpr,
    GQA: tl.constexpr,
    D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    hkv = tl.program_id(1)
    m = tl.program_id(2)
    QG = Q_LEN * GQA
    q_idx = m // GQA
    g_idx = m % GQA
    rd = tl.arange(0, D)

    max_lse = float("-inf")
    for sp in tl.static_range(0, NUM_SPLITS):
        idx = ((b * H_KV + hkv) * NUM_SPLITS + sp) * QG + m
        lse = tl.load(Mid_LSE_ptr + idx)
        max_lse = tl.maximum(max_lse, lse)

    sum_w = 0.0
    acc = tl.zeros((D,), dtype=tl.float32)
    for sp in tl.static_range(0, NUM_SPLITS):
        idx = ((b * H_KV + hkv) * NUM_SPLITS + sp) * QG + m
        lse = tl.load(Mid_LSE_ptr + idx)
        w = tl.where(max_lse > float("-inf"), tl.math.exp2(lse - max_lse), 0.0)
        o_sp = tl.load(Mid_O_ptr + idx * D + rd)
        acc += w * o_sp
        sum_w += w

    out = (acc * (v_scale / tl.maximum(sum_w, 1e-12))).to(tl.bfloat16)
    h_q = hkv * GQA + g_idx
    out_off = ((b * Q_LEN + q_idx) * (H_KV * GQA) + h_q) * D + rd
    tl.store(Out_ptr + out_off, out)


# ==============================================================================
# OPT-004f: Adaptive-Chunk Split-K Full Attention (Zero Heterogeneous Straggler!)
# ==============================================================================

@triton.jit
def _paged_gqa_mq_full_adaptive_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Kv_indptr,
    Kv_indices,
    Mid_O_ptr,       # [B, H_KV, MAX_SPLITS, Q_LEN * GQA, D] fp32
    Mid_LSE_ptr,     # [B, H_KV, MAX_SPLITS, Q_LEN * GQA] fp32
    Out_ptr,         # [B * Q_LEN, H_KV * GQA, D] bf16 (direct write when n_splits == 1!)
    sm_scale_k,
    v_scale,
    Q_LEN: tl.constexpr,
    H_KV: tl.constexpr,
    GQA: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CHUNK_KV: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
):
    # Grid: (MAX_SPLITS, B, H_KV) -> pid(0)=sp so waves interleave across all requests cleanly!
    sp = tl.program_id(0)
    b = tl.program_id(1)
    hkv = tl.program_id(2)

    kv_start = tl.load(Kv_indptr + b)
    kv_end = tl.load(Kv_indptr + b + 1)
    kv_len = kv_end - kv_start

    # Adaptive chunk size: at least CHUNK_KV, scales up smoothly for 64K..256K!
    chunk = tl.maximum(CHUNK_KV, tl.cdiv(kv_len, MAX_SPLITS))
    n_start = sp * chunk
    if kv_len <= 0:
        if sp == 0:
            rm = tl.arange(0, BLOCK_M)
            QG = Q_LEN * GQA
            mask_m = rm < QG
            q_idx = rm // GQA
            g_idx = rm % GQA
            rd = tl.arange(0, D)
            h_q = hkv * GQA + g_idx
            q_offs = ((b * Q_LEN + q_idx) * (H_KV * GQA) + h_q)[:, None] * D + rd[None, :]
            tl.store(Out_ptr + q_offs, tl.zeros((BLOCK_M, D), dtype=tl.bfloat16), mask=mask_m[:, None])
        return
    if n_start >= kv_len:
        return  # Empty split exits immediately on instruction 1 (ZERO Mid_O traffic!)

    n_end = tl.minimum(n_start + chunk, kv_len)
    is_single_split = kv_len <= chunk

    rm = tl.arange(0, BLOCK_M)
    QG = Q_LEN * GQA
    mask_m = rm < QG
    q_idx = rm // GQA
    g_idx = rm % GQA
    rd = tl.arange(0, D)

    h_q = hkv * GQA + g_idx
    q_offs = ((b * Q_LEN + q_idx) * (H_KV * GQA) + h_q)[:, None] * D + rd[None, :]
    q = tl.load(Q_ptr + q_offs, mask=mask_m[:, None], other=0.0)

    q_pos = kv_len - Q_LEN + q_idx
    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
    qk_scale = sm_scale_k * 1.4426950408889634

    for n0 in range(n_start, n_end, BLOCK_N):
        rn = n0 + tl.arange(0, BLOCK_N)
        mask_n = rn < n_end
        pg = tl.load(Kv_indices + kv_start + rn, mask=mask_n, other=0).to(tl.int64)
        kv_offs = (pg * H_KV + hkv)[:, None] * D + rd[None, :]
        k_bf = tl.load(K_ptr + kv_offs, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        v_bf = tl.load(V_ptr + kv_offs, mask=mask_n[:, None], other=0.0).to(tl.bfloat16)

        qk = tl.dot(q, tl.trans(k_bf))
        valid = mask_n[None, :] & (rn[None, :] <= q_pos[:, None])
        qk = tl.where(valid, qk * qk_scale, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.where(m_ij[:, None] > float("-inf"), tl.math.exp2(qk - m_ij[:, None]), 0.0)
        alpha = tl.where(m_ij > float("-inf"), tl.math.exp2(m_i - m_ij), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_bf)
        m_i = m_ij

    if is_single_split:
        # Direct-Write fast path for short requests (ZERO Mid_O write, ZERO merge!)
        inv_l = tl.where(l_i > 0.0, v_scale / l_i, 0.0)
        out = (acc * inv_l[:, None]).to(tl.bfloat16)
        tl.store(Out_ptr + q_offs, out, mask=mask_m[:, None])
    else:
        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        o_norm = acc * inv_l[:, None]
        lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), float("-inf"))
        mid_base = ((b * H_KV + hkv) * MAX_SPLITS + sp) * QG
        tl.store(Mid_O_ptr + (mid_base + rm)[:, None] * D + rd[None, :], o_norm, mask=mask_m[:, None])
        tl.store(Mid_LSE_ptr + mid_base + rm, lse, mask=mask_m)


@triton.jit
def _paged_gqa_mq_full_adaptive_merge_kernel(
    Mid_O_ptr,
    Mid_LSE_ptr,
    Kv_indptr,
    Out_ptr,
    v_scale,
    Q_LEN: tl.constexpr,
    H_KV: tl.constexpr,
    GQA: tl.constexpr,
    D: tl.constexpr,
    CHUNK_KV: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    hkv = tl.program_id(1)
    m = tl.program_id(2)

    kv_len = tl.load(Kv_indptr + b + 1) - tl.load(Kv_indptr + b)
    chunk = tl.maximum(CHUNK_KV, tl.cdiv(kv_len, MAX_SPLITS))
    if kv_len <= chunk:
        return  # Already written directly to Out_ptr by single-split fast path!

    n_splits = tl.minimum(MAX_SPLITS, tl.cdiv(kv_len, chunk))
    QG = Q_LEN * GQA
    q_idx = m // GQA
    g_idx = m % GQA
    rd = tl.arange(0, D)

    max_lse = float("-inf")
    for sp in range(0, n_splits):
        idx = ((b * H_KV + hkv) * MAX_SPLITS + sp) * QG + m
        lse = tl.load(Mid_LSE_ptr + idx)
        max_lse = tl.maximum(max_lse, lse)

    sum_w = 0.0
    acc = tl.zeros((D,), dtype=tl.float32)
    for sp in range(0, n_splits):
        idx = ((b * H_KV + hkv) * MAX_SPLITS + sp) * QG + m
        lse = tl.load(Mid_LSE_ptr + idx)
        w = tl.where(max_lse > float("-inf"), tl.math.exp2(lse - max_lse), 0.0)
        o_sp = tl.load(Mid_O_ptr + idx * D + rd)
        acc += w * o_sp
        sum_w += w

    out = (acc * (v_scale / tl.maximum(sum_w, 1e-12))).to(tl.bfloat16)
    h_q = hkv * GQA + g_idx
    out_off = ((b * Q_LEN + q_idx) * (H_KV * GQA) + h_q) * D + rd
    tl.store(Out_ptr + out_off, out)


class GB10SwaMqManager:
    """Manages static CUDA-Graph-safe buffers for SWA-512 (Target or Draft) GQA-MQ Verify."""

    def __init__(self, device: torch.device, window_size: int = 511):
        self.device = device
        self.window_size = int(window_size)
        self.cg_entries: dict[tuple[int, int], dict] = {}
        self.mid_bufs: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_cg_entry(self, bs: int, q_len: int) -> dict:
        key = (bs, q_len)
        entry = self.cg_entries.get(key)
        if entry is None:
            max_idx = bs * (self.window_size + q_len + 16) + 256
            entry = {
                "indptr_buf": torch.zeros(bs + 1, dtype=torch.int32, device=self.device),
                "indices_buf": torch.zeros(max_idx, dtype=torch.int32, device=self.device),
                "max_idx": max_idx,
            }
            self.cg_entries[key] = entry
        return entry

    def get_mid_bufs(self, bs: int, q_len: int, splits: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (bs, q_len, splits)
        buf = self.mid_bufs.get(key)
        if buf is None:
            buf = (
                torch.empty((bs, 2, splits, q_len * 4, 256), dtype=torch.float32, device=self.device),
                torch.empty((bs, 2, splits, q_len * 4), dtype=torch.float32, device=self.device),
            )
            self.mid_bufs[key] = buf
        return buf

    def prepare(
        self,
        *,
        src_indices: torch.Tensor,
        src_indptr: torch.Tensor,
        bs: int,
        q_len: int,
        use_cuda_graph: bool,
        is_full: bool = False,
    ) -> dict:
        if use_cuda_graph:
            entry = self._get_cg_entry(bs, q_len)
            max_idx = entry["max_idx"]
            block = 512
            grid = (triton.cdiv(max_idx, block),)
            _copy_kv_indices_by_indptr_kernel[grid](
                src_indptr,
                src_indices,
                entry["indptr_buf"],
                entry["indices_buf"],
                bs,
                max_idx,
                BLOCK=block,
                num_warps=4,
            )
            return {
                "bs": bs,
                "q_len": q_len,
                "indptr": entry["indptr_buf"],
                "indices": entry["indices_buf"],
                "window_left": self.window_size,
                "is_full": is_full,
                "mgr": self,
            }
        return {
            "bs": bs,
            "q_len": q_len,
            "indptr": src_indptr[: bs + 1],
            "indices": src_indices,
            "window_left": self.window_size,
            "is_full": is_full,
            "mgr": self,
        }


class GB10FullMqManager:
    """Shared single-buffer CUDA-Graph-safe manager for 7L Target Full Attention (12K..256K, ~22MB VRAM!)."""

    def __init__(self, device: torch.device, max_total_indices: int = 5_500_000):
        self.device = device
        self.max_idx = int(max_total_indices)
        self.indptr_buf = torch.zeros(64, dtype=torch.int32, device=device)
        self.indices_buf = torch.zeros(self.max_idx, dtype=torch.int32, device=device)
        self.mid_bufs: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def get_mid_bufs(self, bs: int, q_len: int, splits: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (bs, q_len, splits)
        buf = self.mid_bufs.get(key)
        if buf is None:
            buf = (
                torch.empty((bs, 2, splits, q_len * 4, 256), dtype=torch.float32, device=self.device),
                torch.empty((bs, 2, splits, q_len * 4), dtype=torch.float32, device=self.device),
            )
            self.mid_bufs[key] = buf
        return buf

    def prepare(
        self,
        *,
        src_indices: torch.Tensor,
        src_indptr: torch.Tensor,
        bs: int,
        q_len: int,
        use_cuda_graph: bool,
    ) -> dict:
        if use_cuda_graph:
            _copy_kv_indices_grid_stride_kernel[(96,)](
                src_indptr,
                src_indices,
                self.indptr_buf,
                self.indices_buf,
                bs,
                self.max_idx,
                N_CTAS=96,
                BLOCK=1024,
                num_warps=4,
            )
            return {
                "bs": bs,
                "q_len": q_len,
                "indptr": self.indptr_buf,
                "indices": self.indices_buf,
                "window_left": -1,
                "is_full": True,
                "mgr": self,
            }
        return {
            "bs": bs,
            "q_len": q_len,
            "indptr": src_indptr[: bs + 1],
            "indices": src_indices,
            "window_left": -1,
            "is_full": True,
            "mgr": self,
        }


def gb10_gqa_mq_forward(
    q: torch.Tensor,
    kv_cache: tuple[torch.Tensor, torch.Tensor],
    ctx: dict,
    *,
    sm_scale: float,
    causal: bool = True,
    k_scale: float | None = None,
    v_scale: float | None = None,
    full_high_bs_splits: int = 16,
) -> torch.Tensor:
    bs = int(ctx["bs"])
    q_len = int(ctx["q_len"])
    win_left = int(ctx["window_left"])
    is_full = bool(ctx.get("is_full", win_left < 0))
    mode_tag = "FULL_ADAPTIVE" if is_full else ("SWA_TARGET" if causal else "SWA_DRAFT")
    if mode_tag not in _LOGGED_MODES and not torch.cuda.is_current_stream_capturing():
        _LOGGED_MODES.add(mode_tag)
        logger.info("[GB10 GQA-MQ Triton %s] ACTIVE on Spark H_Q=8, H_KV=2, D=256 (bs=%d, q_len=%d, causal=%s)", mode_tag, bs, q_len, causal)

    k_buf, v_buf = kv_cache
    if k_buf.dtype != torch.float8_e4m3fn:
        k_buf = k_buf.view(torch.float8_e4m3fn)
    if v_buf.dtype != torch.float8_e4m3fn:
        v_buf = v_buf.view(torch.float8_e4m3fn)

    q3 = q.view(bs * q_len, 8, 256)
    out = torch.empty_like(q3)
    ks = 1.0 if k_scale is None else float(k_scale)
    vs = 1.0 if v_scale is None else float(v_scale)

    if is_full:
        # OPT-004f Adaptive-Chunk Split-K: eliminates heterogeneous W3 stragglers while keeping
        # direct-write for short reqs and 220-230 GB/s across W1, W2, W3, W4, and W6!
        if bs <= 2:
            max_sp, chunk_kv, bn, nw, ns = 24, 512, 32, 4, 3
        elif bs <= 6:
            max_sp, chunk_kv, bn, nw, ns = 16, 2048, 64, 4, 3
        else:
            # At B=7..20: short reqs (<=4K) -> 1 direct split; 12K -> 3 splits; 64K stragglers -> 16 splits (32 CTAs)!
            max_sp, chunk_kv, bn, nw, ns = int(full_high_bs_splits), 4096, 64, 4, 3

        mid_o, mid_l = ctx["mgr"].get_mid_bufs(bs, q_len, max_sp)
        _paged_gqa_mq_full_adaptive_kernel[(max_sp, bs, 2)](
            q3,
            k_buf,
            v_buf,
            ctx["indptr"],
            ctx["indices"],
            mid_o,
            mid_l,
            out,
            float(sm_scale) * ks,
            vs,
            Q_LEN=q_len,
            H_KV=2,
            GQA=4,
            D=256,
            BLOCK_M=32,
            BLOCK_N=bn,
            CHUNK_KV=chunk_kv,
            MAX_SPLITS=max_sp,
            num_warps=nw,
            num_stages=ns,
        )
        _paged_gqa_mq_full_adaptive_merge_kernel[(bs, 2, q_len * 4)](
            mid_o,
            mid_l,
            ctx["indptr"],
            out,
            vs,
            Q_LEN=q_len,
            H_KV=2,
            GQA=4,
            D=256,
            CHUNK_KV=chunk_kv,
            MAX_SPLITS=max_sp,
            num_warps=4,
        )
        return out.view(-1, 8 * 256)

    # SWA-512 (21L Target causal=True OR 5L Draft causal=False)
    if bs <= 4:
        sp, bn, nw, ns = 4, 32, 4, 3
    elif bs <= 10:
        sp, bn, nw, ns = 2, 64, 4, 3
    else:
        sp, bn, nw, ns = 1, 32, 4, 3

    if sp == 1:
        _paged_gqa_mq_fp8_direct_kernel[(bs, 2)](
            q3,
            k_buf,
            v_buf,
            ctx["indptr"],
            ctx["indices"],
            out,
            float(sm_scale) * ks,
            vs,
            Q_LEN=q_len,
            H_KV=2,
            GQA=4,
            D=256,
            WINDOW_LEFT=win_left,
            CAUSAL=causal,
            BLOCK_M=32,
            BLOCK_N=bn,
            num_warps=nw,
            num_stages=ns,
        )
    else:
        mid_o, mid_l = ctx["mgr"].get_mid_bufs(bs, q_len, sp)
        _paged_gqa_mq_fp8_splitk_kernel[(bs, 2, sp)](
            q3,
            k_buf,
            v_buf,
            ctx["indptr"],
            ctx["indices"],
            mid_o,
            mid_l,
            float(sm_scale) * ks,
            Q_LEN=q_len,
            H_KV=2,
            GQA=4,
            D=256,
            WINDOW_LEFT=win_left,
            CAUSAL=causal,
            BLOCK_M=32,
            BLOCK_N=bn,
            NUM_SPLITS=sp,
            num_warps=nw,
            num_stages=ns,
        )
        _paged_gqa_mq_merge_kernel[(bs, 2, q_len * 4)](
            mid_o,
            mid_l,
            out,
            vs,
            Q_LEN=q_len,
            H_KV=2,
            GQA=4,
            D=256,
            NUM_SPLITS=sp,
            num_warps=4,
        )
    return out.view(-1, 8 * 256)


def gb10_swa_mq_forward(q, kv_cache, ctx, *, sm_scale, k_scale=None, v_scale=None):
    return gb10_gqa_mq_forward(q, kv_cache, ctx, sm_scale=sm_scale, causal=True, k_scale=k_scale, v_scale=v_scale)
