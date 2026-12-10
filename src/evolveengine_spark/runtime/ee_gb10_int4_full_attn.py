"""
GB10 (SM121) Dedicated 4-bit (Split-Half Asymmetric INT4 + FWHT-K) 7-Layer Full KV Pool & Attention Kernels (V3).

Covers 100% of SGLang 0.5.20 execution paths for the 7 Full Attention layers [3, 7, 11, 15, 19, 23, 27]
while keeping all 21 SWA-512 layers 100% untouched FP8:
  1. `GB10Int4FullKVPool`: Drop-in replacement for `SWAKVPool.full_kv_pool`.
     - Stores `k_u8, v_u8 [size+page_size, 2, 128] uint8` + `k_sz, v_sz [size+page_size, 2, 4, N_HG] fp16`.
     - G=64 -> 576 B/tok (-43.75% VRAM & DRAM traffic vs 1024 B/tok FP8 -> 1.78x effective BW!).
     - G=32 -> 640 B/tok (-37.50% VRAM & DRAM traffic vs FP8 -> 1.60x effective BW, tighter RelL2=0.050!).
     - `get_kv_buffer(layer_id)` returns 4-tuple `(k_u8, v_u8, k_sz, v_sz)`.
  2. `fused_int4_pack_store_kv`: Optional FWHT-256 on K + fused Split-Half INT4 pack & paged scatter store.
  3. `GB10Int4FullAttnManager` (V3, `max_work=144`):
     - Work-planned direct-`req_to_token` in-register INT4 GQA-MQ kernel for TARGET_VERIFY (K=0..7) & DECODE (Q=1).
     - ZERO kv_indices copy, ZERO empty split CTAs on heterogeneous W3, Direct-Write for single-split short reqs!
  4. `gb10_int4_full_prefix_lse`:
     - Non-causal prefix attention over `[0..extend_prefix_lens[b])` returning `(o2, lse2_base2)` that plugs
       directly into FlashInfer's `_safe_merge_state(o1, s1, o2, s2)` for chunked prefill (W5/W6), hot multi-turn
       prefill (W1-W4), and Mixed-Chunk (W3/W5)!
  5. `gb10_int4_full_causal_extend`:
     - General causal variable-length INT4 extend fallback when `use_ragged == False` and not TARGET_VERIFY.
"""
from __future__ import annotations

import logging
import math
from typing import Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)
_LOGGED_INT4 = False


def build_hadamard_256(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.shape[0] < 256:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return (H / math.sqrt(256.0)).to(dtype).contiguous()


# ==============================================================================
# 1. Fused Split-Half Asymmetric INT4 Pack + Paged Scatter Store (G=64 or G=32)
# ==============================================================================

@triton.jit
def _fused_int4_pack_store_kv_kernel(
    k_in_ptr,        # [N, 2, 256] bf16
    v_in_ptr,        # [N, 2, 256] bf16
    k_u8_ptr,        # [POOL, 2, 128] uint8
    v_u8_ptr,        # [POOL, 2, 128] uint8
    k_sz_ptr,        # [POOL, 2, 4, N_HG] fp16
    v_sz_ptr,        # [POOL, 2, 4, N_HG] fp16
    loc_ptr,         # [N] int32/int64
    stride_k0,
    stride_v0,
    GROUP_SIZE: tl.constexpr,
    N_HG: tl.constexpr,
):
    tok = tl.program_id(0)
    hkv = tl.program_id(1)
    dst = tl.load(loc_ptr + tok).to(tl.int64)
    if dst < 0:
        return

    rg = tl.arange(0, N_HG)
    rd = tl.arange(0, GROUP_SIZE)
    offs_lo = rg[:, None] * GROUP_SIZE + rd[None, :]
    offs_hi = 128 + offs_lo

    k_base = tok.to(tl.int64) * stride_k0 + hkv * 256
    k_lo = tl.load(k_in_ptr + k_base + offs_lo).to(tl.float32)
    k_hi = tl.load(k_in_ptr + k_base + offs_hi).to(tl.float32)

    k_lo_min = tl.min(k_lo, axis=1)
    k_lo_max = tl.max(k_lo, axis=1)
    k_lo_sc = tl.maximum((k_lo_max - k_lo_min) * (1.0 / 15.0), 1e-6).to(tl.float16).to(tl.float32)
    k_lo_zp = k_lo_min.to(tl.float16).to(tl.float32)
    q_k_lo = tl.clamp(tl.extra.cuda.libdevice.rint((k_lo - k_lo_zp[:, None]) / k_lo_sc[:, None]), 0.0, 15.0).to(tl.uint8)

    k_hi_min = tl.min(k_hi, axis=1)
    k_hi_max = tl.max(k_hi, axis=1)
    k_hi_sc = tl.maximum((k_hi_max - k_hi_min) * (1.0 / 15.0), 1e-6).to(tl.float16).to(tl.float32)
    k_hi_zp = k_hi_min.to(tl.float16).to(tl.float32)
    q_k_hi = tl.clamp(tl.extra.cuda.libdevice.rint((k_hi - k_hi_zp[:, None]) / k_hi_sc[:, None]), 0.0, 15.0).to(tl.uint8)

    dst_u8 = (dst * 2 + hkv) * 128
    tl.store(k_u8_ptr + dst_u8 + offs_lo, q_k_lo | (q_k_hi << 4))

    dst_sz = (dst * 2 + hkv) * (4 * N_HG)
    tl.store(k_sz_ptr + dst_sz + 0 * N_HG + rg, k_lo_sc.to(tl.float16))
    tl.store(k_sz_ptr + dst_sz + 1 * N_HG + rg, k_lo_zp.to(tl.float16))
    tl.store(k_sz_ptr + dst_sz + 2 * N_HG + rg, k_hi_sc.to(tl.float16))
    tl.store(k_sz_ptr + dst_sz + 3 * N_HG + rg, k_hi_zp.to(tl.float16))

    v_base = tok.to(tl.int64) * stride_v0 + hkv * 256
    v_lo = tl.load(v_in_ptr + v_base + offs_lo).to(tl.float32)
    v_hi = tl.load(v_in_ptr + v_base + offs_hi).to(tl.float32)

    v_lo_min = tl.min(v_lo, axis=1)
    v_lo_max = tl.max(v_lo, axis=1)
    v_lo_sc = tl.maximum((v_lo_max - v_lo_min) * (1.0 / 15.0), 1e-6).to(tl.float16).to(tl.float32)
    v_lo_zp = v_lo_min.to(tl.float16).to(tl.float32)
    q_v_lo = tl.clamp(tl.extra.cuda.libdevice.rint((v_lo - v_lo_zp[:, None]) / v_lo_sc[:, None]), 0.0, 15.0).to(tl.uint8)

    v_hi_min = tl.min(v_hi, axis=1)
    v_hi_max = tl.max(v_hi, axis=1)
    v_hi_sc = tl.maximum((v_hi_max - v_hi_min) * (1.0 / 15.0), 1e-6).to(tl.float16).to(tl.float32)
    v_hi_zp = v_hi_min.to(tl.float16).to(tl.float32)
    q_v_hi = tl.clamp(tl.extra.cuda.libdevice.rint((v_hi - v_hi_zp[:, None]) / v_hi_sc[:, None]), 0.0, 15.0).to(tl.uint8)

    tl.store(v_u8_ptr + dst_u8 + offs_lo, q_v_lo | (q_v_hi << 4))
    tl.store(v_sz_ptr + dst_sz + 0 * N_HG + rg, v_lo_sc.to(tl.float16))
    tl.store(v_sz_ptr + dst_sz + 1 * N_HG + rg, v_lo_zp.to(tl.float16))
    tl.store(v_sz_ptr + dst_sz + 2 * N_HG + rg, v_hi_sc.to(tl.float16))
    tl.store(v_sz_ptr + dst_sz + 3 * N_HG + rg, v_hi_zp.to(tl.float16))


def fused_int4_pack_store_kv(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    k_u8: torch.Tensor,
    v_u8: torch.Tensor,
    k_sz: torch.Tensor,
    v_sz: torch.Tensor,
    loc: torch.Tensor,
    group_size: int = 64,
    h256: Optional[torch.Tensor] = None,
) -> None:
    N = k_in.shape[0]
    if N <= 0:
        return
    if k_in.dtype != torch.bfloat16:
        k_in = k_in.to(torch.bfloat16)
    if v_in.dtype != torch.bfloat16:
        v_in = v_in.to(torch.bfloat16)
    if h256 is not None:
        k_in = torch.matmul(k_in.reshape(-1, 256), h256).view(N, 2, 256)
    elif k_in.stride(2) != 1 or k_in.stride(1) != 256:
        k_in = k_in.contiguous()
    if v_in.stride(2) != 1 or v_in.stride(1) != 256:
        v_in = v_in.contiguous()
    n_hg = 128 // group_size
    _fused_int4_pack_store_kv_kernel[(N, 2)](
        k_in, v_in, k_u8, v_u8, k_sz, v_sz, loc,
        k_in.stride(0), v_in.stride(0),
        GROUP_SIZE=group_size, N_HG=n_hg, num_warps=4,
    )


# ==============================================================================
# 2. Drop-in GB10Int4FullKVPool (replaces ONLY SWAKVPool.full_kv_pool for 7 layers!)
# ==============================================================================

class GB10Int4FullKVPool:
    """Drop-in full_kv_pool replacement storing 7 Full Attention layers in Split-Half INT4 + FWHT_K."""

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        head_num: int,
        head_dim: int,
        layer_num: int,
        device: str,
        group_size: int = 64,
        use_fwht_k: bool = True,
        start_layer: int = 0,
        **kwargs,
    ):
        assert head_num == 2 and head_dim == 256, f"GB10Int4FullKVPool expects H_KV=2, D=256; got {head_num}, {head_dim}"
        self.size = int(size)
        self.page_size = int(page_size)
        self.dtype = dtype
        self.store_dtype = torch.uint8
        self.head_num = int(head_num)
        self.head_dim = int(head_dim)
        self.v_head_dim = int(head_dim)
        self.layer_num = int(layer_num)
        self.start_layer = int(start_layer)
        self.device = device
        self.group_size = int(group_size)
        self.n_hg = 128 // self.group_size
        self.use_fwht_k = bool(use_fwht_k)
        self._ee_int4_mode = True
        self.post_capture_active = False
        self.layer_transfer_counter = None

        dev = torch.device(device)
        self.h256 = build_hadamard_256(dev, torch.bfloat16) if self.use_fwht_k else None
        cap = self.size + self.page_size

        self.k_u8 = [torch.zeros((cap, 2, 128), dtype=torch.uint8, device=dev) for _ in range(self.layer_num)]
        self.v_u8 = [torch.zeros((cap, 2, 128), dtype=torch.uint8, device=dev) for _ in range(self.layer_num)]
        self.k_sz = [torch.zeros((cap, 2, 4, self.n_hg), dtype=torch.float16, device=dev) for _ in range(self.layer_num)]
        self.v_sz = [torch.zeros((cap, 2, 4, self.n_hg), dtype=torch.float16, device=dev) for _ in range(self.layer_num)]

        # Compatibility aliases (used by introspection/size reporting)
        self.k_buffer = self.k_u8
        self.v_buffer = self.v_u8
        k_bytes, v_bytes = self.get_kv_size_bytes()
        self.mem_usage = (k_bytes + v_bytes) / (1024 ** 3)
        logger.info(
            "[GB10 INT4 FullKVPool] Allocated %d Full layers x %d slots (G=%d, FWHT_K=%s): %.2f GB (%.0f B/tok/layer vs 1024 FP8!)",
            self.layer_num, self.size, self.group_size, self.use_fwht_k,
            self.mem_usage, (512 + 32 * self.n_hg),
        )

    def register_layer_transfer_counter(self, layer_transfer_counter):
        self.layer_transfer_counter = layer_transfer_counter

    def get_kv_size_bytes(self) -> tuple[int, int]:
        kb = sum(t.numel() * t.element_size() for t in self.k_u8) + sum(t.numel() * t.element_size() for t in self.k_sz)
        vb = sum(t.numel() * t.element_size() for t in self.v_u8) + sum(t.numel() * t.element_size() for t in self.v_sz)
        return kb, vb

    def get_key_buffer(self, layer_id: int):
        return self.k_u8[layer_id - self.start_layer]

    def get_value_buffer(self, layer_id: int):
        return self.v_u8[layer_id - self.start_layer]

    def get_kv_buffer(self, layer_id: int):
        idx = layer_id - self.start_layer
        return (self.k_u8[idx], self.v_u8[idx], self.k_sz[idx], self.v_sz[idx])

    def get_kv_scale_buffer(self, layer_id: int):
        idx = layer_id - self.start_layer
        return (self.k_sz[idx], self.v_sz[idx])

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
        fused_int4_pack_store_kv(
            cache_k, cache_v,
            self.k_u8[idx], self.v_u8[idx],
            self.k_sz[idx], self.v_sz[idx],
            loc, group_size=self.group_size, h256=self.h256,
        )


# ==============================================================================
# 3. V3 High-Bandwidth Work-Planned In-Register INT4 Verify/Decode Attention
# ==============================================================================

@triton.jit
def _gb10_int4_full_workplanned_v2_kernel(
    Q_ptr,            # [B * Q_LEN, 8, 256] bf16
    K_u8_ptr,         # [POOL, 2, 128] uint8
    V_u8_ptr,         # [POOL, 2, 128] uint8
    K_sz_ptr,         # [POOL, 2, 4, N_HG] fp16
    V_sz_ptr,         # [POOL, 2, 4, N_HG] fp16
    Req_to_tok_ptr,   # [MAX_REQ, MAX_CTX] int32
    Req_pool_idx_ptr, # [B] int32
    Work_b_ptr,       # [MAX_WORK] int32
    Work_hkv_ptr,     # [MAX_WORK] int32
    Work_start_ptr,   # [MAX_WORK] int32
    Work_end_ptr,     # [MAX_WORK] int32
    Work_kvlen_ptr,   # [MAX_WORK] int32
    Work_sp_ptr,      # [MAX_WORK] int32
    Work_nsp_ptr,     # [MAX_WORK] int32
    Mid_O_ptr,        # [B, 2, MAX_SP, Q_LEN * 4, 256] fp32
    Mid_LSE_ptr,      # [B, 2, MAX_SP, Q_LEN * 4] fp32
    Out_ptr,          # [B * Q_LEN, 8, 256] bf16
    Out_LSE_ptr,      # [B * Q_LEN, 8] fp32 (only used when RETURN_LSE=True)
    sm_scale,
    stride_r2t,
    Q_LEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    N_HG: tl.constexpr,
    MAX_SP: tl.constexpr,
    RETURN_LSE: tl.constexpr = False,
):
    wid = tl.program_id(0)
    b = tl.load(Work_b_ptr + wid)
    if b < 0:
        return
    hkv = tl.load(Work_hkv_ptr + wid)
    n_start = tl.load(Work_start_ptr + wid)
    n_end = tl.load(Work_end_ptr + wid)
    kv_len = tl.load(Work_kvlen_ptr + wid)
    sp = tl.load(Work_sp_ptr + wid)
    n_sp = tl.load(Work_nsp_ptr + wid)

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

    for n0 in range(n_start, n_end, BLOCK_N):
        rn = n0 + tl.arange(0, BLOCK_N)
        mask_n = rn < n_end
        pg = tl.load(r2t_base + rn, mask=mask_n, other=0).to(tl.int64)

        slot_h = pg * 2 + hkv
        u8_offs = slot_h[:, None] * 128 + rd_h[None, :]
        sz_base = slot_h[:, None] * SZ_STRIDE

        k_pk = tl.load(K_u8_ptr + u8_offs, mask=mask_n[:, None], other=0)
        k_sc_lo = tl.load(K_sz_ptr + sz_base + (0 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        k_zp_lo = tl.load(K_sz_ptr + sz_base + (1 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        k_sc_hi = tl.load(K_sz_ptr + sz_base + (2 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        k_zp_hi = tl.load(K_sz_ptr + sz_base + (3 * N_HG + rg)[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)

        k_lo_3d = tl.reshape((k_pk & 0x0F).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE))
        k_lo = tl.reshape(k_lo_3d * k_sc_lo[:, :, None] + k_zp_lo[:, :, None], (BLOCK_N, 128))
        qk = tl.dot(q_lo, tl.trans(k_lo))

        k_hi_3d = tl.reshape((k_pk >> 4).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE))
        k_hi = tl.reshape(k_hi_3d * k_sc_hi[:, :, None] + k_zp_hi[:, :, None], (BLOCK_N, 128))
        qk = tl.dot(q_hi, tl.trans(k_hi), qk)

        valid = mask_n[None, :] & (rn[None, :] <= q_pos[:, None])
        qk = tl.where(valid, qk * qk_scale, float("-inf"))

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

        v_lo_3d = tl.reshape((v_pk & 0x0F).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE))
        v_lo = tl.reshape(v_lo_3d * v_sc_lo[:, :, None] + v_zp_lo[:, :, None], (BLOCK_N, 128))
        acc_lo = tl.dot(p_bf, v_lo, acc_lo * alpha[:, None])

        v_hi_3d = tl.reshape((v_pk >> 4).to(tl.bfloat16), (BLOCK_N, N_HG, GROUP_SIZE))
        v_hi = tl.reshape(v_hi_3d * v_sc_hi[:, :, None] + v_zp_hi[:, :, None], (BLOCK_N, 128))
        acc_hi = tl.dot(p_bf, v_hi, acc_hi * alpha[:, None])

        m_i = m_ij

    if n_sp == 1:
        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        tl.store(Out_ptr + q_row_base[:, None] + rd_h[None, :], (acc_lo * inv_l[:, None]).to(tl.bfloat16), mask=mask_m[:, None])
        tl.store(Out_ptr + q_row_base[:, None] + 128 + rd_h[None, :], (acc_hi * inv_l[:, None]).to(tl.bfloat16), mask=mask_m[:, None])
        if RETURN_LSE:
            lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), float("-inf"))
            tl.store(Out_LSE_ptr + (b * Q_LEN + q_idx) * 8 + h_q, lse, mask=mask_m)
    else:
        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), float("-inf"))
        mid_base = ((b * 2 + hkv) * MAX_SP + sp) * QG
        tl.store(Mid_O_ptr + (mid_base + rm)[:, None] * 256 + rd_h[None, :], acc_lo * inv_l[:, None], mask=mask_m[:, None])
        tl.store(Mid_O_ptr + (mid_base + rm)[:, None] * 256 + 128 + rd_h[None, :], acc_hi * inv_l[:, None], mask=mask_m[:, None])
        tl.store(Mid_LSE_ptr + mid_base + rm, lse, mask=mask_m)


@triton.jit
def _gb10_int4_full_merge_kernel(
    Mid_O_ptr,
    Mid_LSE_ptr,
    Req_nsp_ptr,
    Out_ptr,
    Out_LSE_ptr,
    Q_LEN: tl.constexpr,
    MAX_SP: tl.constexpr,
    RETURN_LSE: tl.constexpr = False,
):
    b = tl.program_id(0)
    hkv = tl.program_id(1)
    m = tl.program_id(2)
    n_sp = tl.load(Req_nsp_ptr + b)
    if n_sp <= 1:
        return

    QG: tl.constexpr = Q_LEN * 4
    q_idx = m // 4
    g_idx = m % 4
    h_q = hkv * 4 + g_idx
    rd = tl.arange(0, 256)

    max_lse = float("-inf")
    for sp in range(0, n_sp):
        idx = ((b * 2 + hkv) * MAX_SP + sp) * QG + m
        lse = tl.load(Mid_LSE_ptr + idx)
        max_lse = tl.maximum(max_lse, lse)

    sum_w = 0.0
    acc = tl.zeros((256,), dtype=tl.float32)
    for sp in range(0, n_sp):
        idx = ((b * 2 + hkv) * MAX_SP + sp) * QG + m
        lse = tl.load(Mid_LSE_ptr + idx)
        w = tl.where(max_lse > float("-inf"), tl.math.exp2(lse - max_lse), 0.0)
        o_sp = tl.load(Mid_O_ptr + idx * 256 + rd)
        acc += w * o_sp
        sum_w += w

    out = (acc * (1.0 / tl.maximum(sum_w, 1e-12))).to(tl.bfloat16)
    out_off = ((b * Q_LEN + q_idx) * 8 + h_q) * 256 + rd
    tl.store(Out_ptr + out_off, out)
    if RETURN_LSE:
        lse_out = tl.where(sum_w > 0.0, max_lse + tl.math.log2(sum_w), float("-inf"))
        tl.store(Out_LSE_ptr + (b * Q_LEN + q_idx) * 8 + h_q, lse_out)


# ==============================================================================
# 4. INT4 Prefix-LSE Kernel (plugs into FlashInfer _safe_merge_state for Prefill/Mixed!)
#    AND General Causal Variable-Length Extend Kernel (for non-ragged extend!)
# ==============================================================================

@triton.jit
def _gb10_int4_varlen_extend_kernel(
    Q_ptr,            # [TOT_Q, 8, 256] bf16 (already FWHT-rotated if enabled)
    K_u8_ptr,         # [POOL, 2, 128] uint8
    V_u8_ptr,         # [POOL, 2, 128] uint8
    K_sz_ptr,         # [POOL, 2, 4, N_HG] fp16
    V_sz_ptr,         # [POOL, 2, 4, N_HG] fp16
    Req_to_tok_ptr,   # [MAX_REQ, MAX_CTX] int32
    Req_pool_idx_ptr, # [B] int32
    Qo_indptr_ptr,    # [B + 1] int32
    Prefix_len_ptr,   # [B] int32 (for CAUSAL=False: attends [0..prefix_len); for CAUSAL=True: kv_len = prefix_len + ext_len)
    Out_ptr,          # [TOT_Q, 8, 256] bf16
    Lse_ptr,          # [TOT_Q, 8] fp32 (base-2 log2 LSE, written when RETURN_LSE=True!)
    sm_scale,
    stride_r2t,
    BLOCK_Q: tl.constexpr,     # 8 -> BLOCK_M = 8 * 4 = 32
    BLOCK_N: tl.constexpr,     # 64
    GROUP_SIZE: tl.constexpr,  # 64 or 32
    N_HG: tl.constexpr,        # 2 or 4
    CAUSAL: tl.constexpr,      # False for prefix-only (_safe_merge_state), True for full causal extend
    RETURN_LSE: tl.constexpr,
):
    q_blk = tl.program_id(0)
    b = tl.program_id(1)
    hkv = tl.program_id(2)

    q_start = tl.load(Qo_indptr_ptr + b)
    q_end = tl.load(Qo_indptr_ptr + b + 1)
    ext_len = q_end - q_start
    q_tok0 = q_blk * BLOCK_Q
    if q_tok0 >= ext_len:
        return

    pref_len = tl.load(Prefix_len_ptr + b)
    kv_limit = (pref_len + tl.minimum(ext_len, q_tok0 + BLOCK_Q)) if CAUSAL else pref_len

    rm = tl.arange(0, BLOCK_Q * 4)
    q_idx = rm // 4
    g_idx = rm % 4
    h_q = hkv * 4 + g_idx
    q_tok = q_tok0 + q_idx
    mask_m = q_tok < ext_len
    q_global = q_start + q_tok

    rd_h = tl.arange(0, 128)
    rg = tl.arange(0, N_HG)
    q_row_base = (q_global.to(tl.int64) * 8 + h_q) * 256

    if kv_limit <= 0:
        tl.store(Out_ptr + q_row_base[:, None] + rd_h[None, :], tl.zeros((BLOCK_Q * 4, 128), dtype=tl.bfloat16), mask=mask_m[:, None])
        tl.store(Out_ptr + q_row_base[:, None] + 128 + rd_h[None, :], tl.zeros((BLOCK_Q * 4, 128), dtype=tl.bfloat16), mask=mask_m[:, None])
        if RETURN_LSE:
            tl.store(Lse_ptr + q_global.to(tl.int64) * 8 + h_q, tl.full((BLOCK_Q * 4,), float("-inf"), dtype=tl.float32), mask=mask_m)
        return

    q_lo = tl.load(Q_ptr + q_row_base[:, None] + rd_h[None, :], mask=mask_m[:, None], other=0.0)
    q_hi = tl.load(Q_ptr + q_row_base[:, None] + 128 + rd_h[None, :], mask=mask_m[:, None], other=0.0)

    req_slot = tl.load(Req_pool_idx_ptr + b).to(tl.int64)
    r2t_base = Req_to_tok_ptr + req_slot * stride_r2t

    q_pos = pref_len + q_tok
    m_i = tl.full((BLOCK_Q * 4,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_Q * 4,), dtype=tl.float32)
    acc_lo = tl.zeros((BLOCK_Q * 4, 128), dtype=tl.float32)
    acc_hi = tl.zeros((BLOCK_Q * 4, 128), dtype=tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    SZ_STRIDE: tl.constexpr = 4 * N_HG

    for n0 in range(0, kv_limit, BLOCK_N):
        rn = n0 + tl.arange(0, BLOCK_N)
        mask_n = rn < kv_limit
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

        if CAUSAL:
            valid = mask_n[None, :] & (rn[None, :] <= q_pos[:, None])
        else:
            valid = mask_n[None, :]
        qk = tl.where(valid, qk * qk_scale, float("-inf"))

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
    tl.store(Out_ptr + q_row_base[:, None] + rd_h[None, :], (acc_lo * inv_l[:, None]).to(tl.bfloat16), mask=mask_m[:, None])
    tl.store(Out_ptr + q_row_base[:, None] + 128 + rd_h[None, :], (acc_hi * inv_l[:, None]).to(tl.bfloat16), mask=mask_m[:, None])
    if RETURN_LSE:
        lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), float("-inf"))
        tl.store(Lse_ptr + q_global.to(tl.int64) * 8 + h_q, lse, mask=mask_m)


@triton.jit
def _dequant_int4_seq_to_bf16_kernel(
    K_u8_ptr, V_u8_ptr, K_sz_ptr, V_sz_ptr,
    R2t_row_ptr,
    K_out_ptr, V_out_ptr,
    pref_len,
    BLOCK_N: tl.constexpr, GROUP_SIZE: tl.constexpr, N_HG: tl.constexpr,
):
    pid_n = tl.program_id(0)
    hkv = tl.program_id(1)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = rn < pref_len
    pg = tl.load(R2t_row_ptr + rn, mask=mask_n, other=0).to(tl.int64)
    slot_h = pg * 2 + hkv
    rd_h = tl.arange(0, 128)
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

    out_base = (rn.to(tl.int64) * 2 + hkv) * 256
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


_INT4_DEQUANT_SCRATCH: dict = {}
_INT4_EXT_MGR: dict = {}


def _get_dequant_scratch(device: torch.device, min_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    cur = _INT4_DEQUANT_SCRATCH.get(device)
    if cur is None or cur[0].shape[0] < min_len:
        alloc_len = max(min_len, 65536)
        # Round up to 16K multiple to avoid frequent reallocations
        alloc_len = ((alloc_len + 16383) // 16384) * 16384
        cur = (
            torch.empty((alloc_len, 2, 256), dtype=torch.bfloat16, device=device),
            torch.empty((alloc_len, 2, 256), dtype=torch.bfloat16, device=device),
        )
        _INT4_DEQUANT_SCRATCH[device] = cur
    return cur[0][:min_len], cur[1][:min_len]


def _get_ext_dec_mgr(device: torch.device, group_size: int) -> "GB10Int4FullAttnManager":
    key = (device, int(group_size))
    mgr = _INT4_EXT_MGR.get(key)
    if mgr is None:
        mgr = GB10Int4FullAttnManager(
            device, max_bs=64, max_work=192, max_sp=32, group_size=int(group_size), use_fwht_k=False
        )
        _INT4_EXT_MGR[key] = mgr
    return mgr


def _ensure_venv_path():
    import os, sys
    bindir = os.path.dirname(sys.executable)
    cur = os.environ.get("PATH", "")
    if bindir and bindir not in cur.split(os.pathsep):
        os.environ["PATH"] = bindir + os.pathsep + cur


def gb10_int4_varlen_extend(
    q: torch.Tensor,              # [TOT_Q, 8, 256] bf16
    kv_tuple: tuple,              # (k_u8, v_u8, k_sz, v_sz)
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    qo_indptr: torch.Tensor,      # [B + 1] int32
    prefix_lens: torch.Tensor,    # [B] int32
    max_ext_len: int,
    sm_scale: float,
    group_size: int = 64,
    h256: Optional[torch.Tensor] = None,
    causal: bool = False,
    return_lse: bool = True,
):
    k_u8, v_u8, k_sz, v_sz = kv_tuple
    q3 = q.view(-1, 8, 256)
    if h256 is not None:
        q3 = torch.matmul(q3.reshape(-1, 256), h256).view(-1, 8, 256)
    tot_q = q3.shape[0]
    B = int(req_pool_indices.shape[0])
    out = torch.empty_like(q3)
    lse = torch.empty((tot_q, 8), dtype=torch.float32, device=q3.device) if return_lse else torch.empty((1,), dtype=torch.float32, device=q3.device)
    n_hg = 128 // group_size

    # V2 High-Efficiency Hybrid Extend (NEVER used inside CUDA-Graph Verify/Decode):
    #   1) Heavy chunked prefill seqs (el >= 256, plv >= 8192): reusable scratch dequant + FlashInfer FA2 (2.42x faster!)
    #   2) Mixed-batch running decodes (el == 1, plv > 0): ONE balanced 48-SM Split-K launch (21x faster on 64K-131K decodes!)
    #   3) Remaining short/medium extend seqs: ONE parallel Triton varlen_extend launch (ZERO per-seq serial loops!)
    if not causal and return_lse and (max_ext_len >= 64 or B > 1):
        qo_c = qo_indptr.tolist()
        pl_c = prefix_lens.tolist()
        rp_c = req_pool_indices.tolist()
        heavy_b = []
        dec_b = []
        short_ext_b = []
        zero_b = []
        for b in range(B):
            el = qo_c[b + 1] - qo_c[b]
            plv = pl_c[b]
            if plv <= 0:
                zero_b.append(b)
            elif el >= 256 and plv >= 8192:
                heavy_b.append((b, el, plv))
            elif el == 1:
                dec_b.append((b, plv))
            else:
                short_ext_b.append((b, el, plv))

        # Only split-dispatch if there's an actual heavy prefill OR long mixed-batch decode straggler (>= 8192)!
        need_split = bool(heavy_b) or (bool(dec_b) and max(p for _, p in dec_b) >= 8192)
        if need_split:
            for b in zero_b:
                out[qo_c[b]:qo_c[b + 1]].zero_()
                lse[qo_c[b]:qo_c[b + 1]].fill_(float("-inf"))

            if heavy_b:
                _ensure_venv_path()
                import flashinfer
                for b, el, plv in heavy_b:
                    k_bf, v_bf = _get_dequant_scratch(q3.device, plv)
                    _dequant_int4_seq_to_bf16_kernel[(triton.cdiv(plv, 64), 2)](
                        k_u8, v_u8, k_sz, v_sz, req_to_token[int(rp_c[b])],
                        k_bf, v_bf, plv,
                        BLOCK_N=64, GROUP_SIZE=group_size, N_HG=n_hg, num_warps=4,
                    )
                    ob, sb = flashinfer.single_prefill_with_kv_cache_return_lse(
                        q3[qo_c[b]:qo_c[b + 1]], k_bf, v_bf, causal=False, sm_scale=float(sm_scale)
                    )
                    out[qo_c[b]:qo_c[b + 1]].copy_(ob)
                    lse[qo_c[b]:qo_c[b + 1]].copy_(sb)

            if dec_b:
                # Batch ALL el==1 running decodes in ONE balanced 48-SM Split-K launch (zero serial 2-CTA stragglers!)
                n_dec = len(dec_b)
                dec_q_pos = [qo_c[b] for b, _ in dec_b]
                dec_rp_list = [rp_c[b] for b, _ in dec_b]
                dec_pl_list = [plv for _, plv in dec_b]
                is_dec_contig = (n_dec == 1) or all(dec_q_pos[i + 1] == dec_q_pos[i] + 1 for i in range(n_dec - 1))
                if is_dec_contig:
                    dq0 = dec_q_pos[0]
                    q_dec = q3[dq0:dq0 + n_dec]
                    o_dec = out[dq0:dq0 + n_dec]
                    l_dec = lse[dq0:dq0 + n_dec]
                else:
                    idx_t = torch.tensor(dec_q_pos, dtype=torch.long, device=q3.device)
                    q_dec = q3.index_select(0, idx_t)
                    o_dec = torch.empty((n_dec, 8, 256), dtype=torch.bfloat16, device=q3.device)
                    l_dec = torch.empty((n_dec, 8), dtype=torch.float32, device=q3.device)
                rp_dec = torch.tensor(dec_rp_list, dtype=torch.int32, device=q3.device)
                mgr = _get_ext_dec_mgr(q3.device, group_size)
                mgr.prepare_worklist(dec_pl_list, n_dec)
                mid_o, mid_l = mgr.get_mid_bufs(n_dec, 1)
                _gb10_int4_full_workplanned_v2_kernel[(mgr.max_work,)](
                    q_dec, k_u8, v_u8, k_sz, v_sz,
                    req_to_token, rp_dec,
                    mgr.work_meta[0], mgr.work_meta[1], mgr.work_meta[2], mgr.work_meta[3],
                    mgr.work_meta[4], mgr.work_meta[5], mgr.work_meta[6],
                    mid_o, mid_l, o_dec, l_dec,
                    float(sm_scale), req_to_token.stride(0),
                    Q_LEN=1, BLOCK_M=16, BLOCK_N=mgr.block_n,
                    GROUP_SIZE=group_size, N_HG=n_hg, MAX_SP=mgr.max_sp,
                    RETURN_LSE=True,
                    num_warps=mgr.num_warps, num_stages=mgr.num_stages,
                )
                _gb10_int4_full_merge_kernel[(n_dec, 2, 4)](
                    mid_o, mid_l, mgr.req_nsp, o_dec, l_dec,
                    Q_LEN=1, MAX_SP=mgr.max_sp, RETURN_LSE=True, num_warps=4,
                )
                if not is_dec_contig:
                    out.index_copy_(0, idx_t, o_dec)
                    lse.index_copy_(0, idx_t, l_dec)

            if short_ext_b:
                # Batch ALL remaining short/medium extends in ONE parallel Triton launch!
                s_idx = [b for b, _, _ in short_ext_b]
                max_se = max(el for _, el, _ in short_ext_b)
                s_rp = torch.tensor([rp_c[b] for b in s_idx], dtype=torch.int32, device=q3.device)
                s_pl = torch.tensor([pl_c[b] for b in s_idx], dtype=torch.int32, device=q3.device)
                is_s_contig = (len(s_idx) == 1) or all(s_idx[i + 1] == s_idx[i] + 1 for i in range(len(s_idx) - 1))
                if is_s_contig:
                    sq0 = qo_c[s_idx[0]]
                    sq1 = qo_c[s_idx[-1] + 1]
                    s_qo = torch.tensor([qo_c[b] - sq0 for b in s_idx] + [sq1 - sq0], dtype=torch.int32, device=q3.device)
                    _gb10_int4_varlen_extend_kernel[(max(1, triton.cdiv(max_se, 8)), len(s_idx), 2)](
                        q3[sq0:sq1], k_u8, v_u8, k_sz, v_sz,
                        req_to_token, s_rp, s_qo, s_pl,
                        out[sq0:sq1], lse[sq0:sq1], float(sm_scale), req_to_token.stride(0),
                        BLOCK_Q=8, BLOCK_N=64, GROUP_SIZE=group_size, N_HG=n_hg,
                        CAUSAL=False, RETURN_LSE=True, num_warps=4, num_stages=2,
                    )
                else:
                    q_parts = [q3[qo_c[b]:qo_c[b + 1]] for b in s_idx]
                    q_cat = torch.cat(q_parts, dim=0)
                    s_qo_list = [0]
                    for _, el, _ in short_ext_b:
                        s_qo_list.append(s_qo_list[-1] + el)
                    s_qo = torch.tensor(s_qo_list, dtype=torch.int32, device=q3.device)
                    o_cat = torch.empty_like(q_cat)
                    l_cat = torch.empty((q_cat.shape[0], 8), dtype=torch.float32, device=q3.device)
                    _gb10_int4_varlen_extend_kernel[(max(1, triton.cdiv(max_se, 8)), len(s_idx), 2)](
                        q_cat, k_u8, v_u8, k_sz, v_sz,
                        req_to_token, s_rp, s_qo, s_pl,
                        o_cat, l_cat, float(sm_scale), req_to_token.stride(0),
                        BLOCK_Q=8, BLOCK_N=64, GROUP_SIZE=group_size, N_HG=n_hg,
                        CAUSAL=False, RETURN_LSE=True, num_warps=4, num_stages=2,
                    )
                    off = 0
                    for b, el, _ in short_ext_b:
                        out[qo_c[b]:qo_c[b + 1]].copy_(o_cat[off:off + el])
                        lse[qo_c[b]:qo_c[b + 1]].copy_(l_cat[off:off + el])
                        off += el

            return out, lse

    max_q_blks = max(1, triton.cdiv(max_ext_len, 8))
    _gb10_int4_varlen_extend_kernel[(max_q_blks, B, 2)](
        q3, k_u8, v_u8, k_sz, v_sz,
        req_to_token, req_pool_indices, qo_indptr, prefix_lens,
        out, lse, float(sm_scale), req_to_token.stride(0),
        BLOCK_Q=8, BLOCK_N=64, GROUP_SIZE=group_size, N_HG=n_hg,
        CAUSAL=causal, RETURN_LSE=return_lse, num_warps=4, num_stages=2,
    )
    if return_lse:
        return out, lse
    return out


# ==============================================================================
# 5. Balanced Worklist Planner & Manager (V3: max_work=144 for W3 Hetero Balance!)
# ==============================================================================

def plan_balanced_worklist_cpu(
    seq_lens_list: list[int],
    *,
    max_work: int = 144,
    max_sp: int = 32,
    min_chunk_kv: int = 512,
    block_n: int = 64,
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int], list[int], list[int]]:
    B = len(seq_lens_list)
    max_pairs = max_work // 2
    tot_kv = sum(max(0, int(l)) for l in seq_lens_list)
    if B == 0 or tot_kv == 0:
        return ([-1] * max_work, [0] * max_work, [0] * max_work, [0] * max_work, [0] * max_work, [0] * max_work, [0] * max_work, [0] * B)

    target_chunk = max(min_chunk_kv, (tot_kv + max_pairs - 1) // max(1, max_pairs))
    target_chunk = ((target_chunk + block_n - 1) // block_n) * block_n

    req_nsp = []
    for l in seq_lens_list:
        lv = max(0, int(l))
        req_nsp.append(0 if lv == 0 else min(max_sp, max(1, (lv + target_chunk - 1) // target_chunk)))

    while sum(req_nsp) > max_pairs:
        idx = max(range(B), key=lambda i: req_nsp[i])
        if req_nsp[idx] <= 1:
            break
        req_nsp[idx] -= 1

    wb, wh, ws, we, wl, wsp, wnsp = [], [], [], [], [], [], []
    order = sorted(range(B), key=lambda i: int(seq_lens_list[i]), reverse=True)
    for b in order:
        lv = max(0, int(seq_lens_list[b]))
        ns = req_nsp[b]
        if lv == 0 or ns == 0:
            continue
        chunk = max(block_n, (((lv + ns - 1) // ns) + block_n - 1) // block_n * block_n)
        actual_starts = []
        for s in range(ns):
            st = s * chunk
            if st >= lv:
                break
            actual_starts.append((st, min(st + chunk, lv)))
        real_ns = len(actual_starts)
        req_nsp[b] = real_ns
        for s_idx, (st, en) in enumerate(actual_starts):
            for hkv in (0, 1):
                wb.append(b); wh.append(hkv); ws.append(st); we.append(en)
                wl.append(lv); wsp.append(s_idx); wnsp.append(real_ns)

    pad = max_work - len(wb)
    if pad > 0:
        wb.extend([-1] * pad); wh.extend([0] * pad); ws.extend([0] * pad)
        we.extend([0] * pad); wl.extend([0] * pad); wsp.extend([0] * pad); wnsp.extend([0] * pad)
    return wb[:max_work], wh[:max_work], ws[:max_work], we[:max_work], wl[:max_work], wsp[:max_work], wnsp[:max_work], req_nsp


class GB10Int4FullAttnManager:
    """Static CUDA-Graph-safe worklist & scratch manager for 7L 4-bit Full Attention (V3)."""

    def __init__(self, device: torch.device, max_bs: int = 32, max_work: int = 192, max_sp: int = 32, group_size: int = 64, use_fwht_k: bool = True, block_n: int = 64, num_warps: int = 4, num_stages: int = 2):
        self.device = device
        self.max_bs = int(max_bs)
        self.max_work = int(max_work)
        self.max_sp = int(max_sp)
        self.group_size = int(group_size)
        self.use_fwht_k = bool(use_fwht_k)
        self.block_n = int(block_n)
        self.num_warps = int(num_warps)
        self.num_stages = int(num_stages)
        self.h256 = build_hadamard_256(device, torch.bfloat16) if use_fwht_k else None

        self.work_meta = torch.full((7, self.max_work), -1, dtype=torch.int32, device=device)
        self.req_nsp = torch.zeros((self.max_bs,), dtype=torch.int32, device=device)
        self._cpu_work = torch.empty((7, self.max_work), dtype=torch.int32, pin_memory=True)
        self._cpu_nsp = torch.empty((self.max_bs,), dtype=torch.int32, pin_memory=True)
        self._dummy_lse = torch.empty((1,), dtype=torch.float32, device=device)
        self.mid_bufs: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def get_mid_bufs(self, bs: int, q_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (bs, q_len)
        buf = self.mid_bufs.get(key)
        if buf is None:
            buf = (
                torch.empty((bs, 2, self.max_sp, q_len * 4, 256), dtype=torch.float32, device=self.device),
                torch.empty((bs, 2, self.max_sp, q_len * 4), dtype=torch.float32, device=self.device),
            )
            self.mid_bufs[key] = buf
        return buf

    def prepare_worklist(self, seq_lens_cpu: list[int], bs_padded: int) -> None:
        wb, wh, ws, we, wl, wsp, wnsp, rnsp = plan_balanced_worklist_cpu(
            seq_lens_cpu, max_work=self.max_work, max_sp=self.max_sp, block_n=self.block_n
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
        self._cpu_nsp[:bs_padded].copy_(torch.tensor(pad_nsp[:bs_padded], dtype=torch.int32))
        self.req_nsp[:bs_padded].copy_(self._cpu_nsp[:bs_padded], non_blocking=True)

    def forward(
        self,
        q: torch.Tensor,
        k_u8: torch.Tensor,
        v_u8: torch.Tensor,
        k_sz: torch.Tensor,
        v_sz: torch.Tensor,
        req_to_token: torch.Tensor,
        req_pool_indices: torch.Tensor,
        bs: int,
        q_len: int,
        sm_scale: float,
    ) -> torch.Tensor:
        global _LOGGED_INT4
        if not _LOGGED_INT4 and not torch.cuda.is_current_stream_capturing():
            _LOGGED_INT4 = True
            logger.info(
                "[GB10 INT4 7L FULL ATTN V3] ACTIVE (G=%d, FWHT_K=%s, MAX_WORK=%d, bs=%d, q_len=%d)",
                self.group_size, self.use_fwht_k, self.max_work, bs, q_len,
            )
        q3 = q.view(bs * q_len, 8, 256)
        if self.h256 is not None:
            q3 = torch.matmul(q3.reshape(-1, 256), self.h256).view(bs * q_len, 8, 256)
        out = torch.empty_like(q3)
        mid_o, mid_l = self.get_mid_bufs(bs, q_len)
        n_hg = 128 // self.group_size

        _gb10_int4_full_workplanned_v2_kernel[(self.max_work,)](
            q3, k_u8, v_u8, k_sz, v_sz,
            req_to_token, req_pool_indices,
            self.work_meta[0], self.work_meta[1], self.work_meta[2], self.work_meta[3],
            self.work_meta[4], self.work_meta[5], self.work_meta[6],
            mid_o, mid_l, out, self._dummy_lse,
            float(sm_scale), req_to_token.stride(0),
            Q_LEN=q_len, BLOCK_M=32, BLOCK_N=self.block_n,
            GROUP_SIZE=self.group_size, N_HG=n_hg, MAX_SP=self.max_sp,
            RETURN_LSE=False,
            num_warps=self.num_warps, num_stages=self.num_stages,
        )
        _gb10_int4_full_merge_kernel[(bs, 2, q_len * 4)](
            mid_o, mid_l, self.req_nsp, out, self._dummy_lse,
            Q_LEN=q_len, MAX_SP=self.max_sp, RETURN_LSE=False, num_warps=4,
        )
        return out.view(-1, 8 * 256)
