"""
GB10 (SM121) Custom Compute Kernels for Spark-X2.6-1.7B-FP8 + DSpark:
  1. `sm121_fp8_gemm`: L2-swizzled (M-inner) BN32/64 + BK256/512 Triton FP8 GEMM for M=1..128.
     Eliminates CUTLASS 128x128 SM under-utilization on 48-SM GB10 (hits 200-254 GB/s vs 176-192 GB/s,
     saving 0.76-1.08 ms/step on Target 28L + 0.25-0.45 ms/step on Draft 5L/LM-head/Markov!).
  2. `fused_gproj_gate_fp8_quant`: Single-pass 7-op Triton fusion of
     `g_proj (BF16) + fp32 sigmoid + bf16 headwise mul + per_token_quant_fp8`
     for both Target (H=16, D=128, HD=2048) and Draft (H=8, D=256, HD=2048).
     Eliminates 198 kernel launches/step and saves 0.57-0.64 ms/step on Target 28L + ~0.11 ms on Draft 5L!
  3. `fused_gelu_mul_fp8_quant`: Single-pass GeluAndMul(approximate='tanh') + per_token_quant_fp8
     using exact libdevice tanhf.
  4. `fused_add_rmsnorm_fp8_quant`: Single-pass Add + RMSNorm + per_token_quant_fp8 (for post_attention_layernorm).

All kernels are 100% CUDA-Graph capture/replay safe with zero host syncs.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra.cuda import libdevice as _libdevice
except Exception:
    try:
        from triton.language.extra import libdevice as _libdevice
    except Exception:
        _libdevice = None


# ==============================================================================
# 1. SM121 L2-Swizzled FP8 GEMM (M <= 128)
# ==============================================================================

@triton.jit
def _sm121_fp8_gemm_kernel(
    A_ptr,          # [M, K] float8_e4m3fn, row-major
    B_ptr,          # [N, K] float8_e4m3fn, row-major (view of SGLang [K, N] col-major .t())
    Sa_ptr,         # [M] float32
    Sb_ptr,         # [N] float32
    Bias_ptr,       # [N] bf16 (only used if HAS_BIAS)
    C_ptr,          # [M, N] bf16
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_bn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWIZZLE_M_INNER: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    # M-inner grid keeps each weight tile B[rn, :] resident in GB10's 24MB L2 across all M tiles!
    if SWIZZLE_M_INNER:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
    else:
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        a = tl.load(A_ptr + rm[:, None] * stride_am + rk[None, :], mask=mask_m[:, None], other=0.0)
        b = tl.load(B_ptr + rn[:, None] * stride_bn + rk[None, :], mask=mask_n[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)

    sa = tl.load(Sa_ptr + rm, mask=mask_m, other=0.0)
    sb = tl.load(Sb_ptr + rn, mask=mask_n, other=0.0)
    out = acc * (sa[:, None] * sb[None, :])
    if HAS_BIAS:
        bias = tl.load(Bias_ptr + rn, mask=mask_n, other=0.0).to(tl.float32)
        out = out + bias[None, :]
    tl.store(C_ptr + rm[:, None] * N + rn[None, :], out.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


def _pick_sm121_tile(M: int, N: int, K: int) -> Optional[Tuple[int, int, int, int, int, bool]]:
    """Return (BM, BN, BK, num_warps, num_stages, swizzle_m_inner) or None to fallback."""
    if M <= 0 or M > 160 or N % 32 != 0:
        return None
    if K == 256:
        # Draft markov_w2 [B, 256] x [131072, 256]
        if M <= 16:
            return (16, 128, 128, 8, 3, False)
        return (16, 64, 128, 8, 3, True)
    if K < 512 or K % 256 != 0:
        return None
    if M <= 16:
        bk = 512 if K % 512 == 0 else 256
        bn = 32 if N <= 3072 else 64
        nw = 4 if (N <= 3072 and K == 2048) else 8
        ns = 2 if (N == 2048) else 3
        return (16, bn, bk, nw, ns, False)
    if M <= 32:
        bk = 512 if K % 512 == 0 else 256
        bn = 32 if N == 2048 else 64
        nw = 4 if N == 2048 else 8
        ns = 2 if N <= 12288 else 3
        return (16, bn, bk, nw, ns, True)
    if M <= 64:
        bk = 512 if K % 512 == 0 else 256
        bn = 32 if N <= 3072 else 64
        nw = 8
        ns = 3 if N >= 12288 else 2
        return (32, bn, bk, nw, ns, True)
    if M <= 90:
        if N == 2048 and K == 6144:
            return (32, 64, 256, 8, 3, True)
        bk = 512 if K % 512 == 0 else 256
        bn = 32 if N == 3072 else 64
        nw = 4 if N == 12288 else 8
        ns = 3 if N >= 12288 else 2
        return (32, bn, bk, nw, ns, True)
    if M <= 108:
        if N == 3072 and K == 2048 and M >= 96:
            # OPT-002d Cold-DRAM 28L verified: CUTLASS beats SM121 Triton on qkv_proj at M>=96 (-0.05 to -0.08 ms)
            return None
        if N >= 65536:
            bk = 512 if K % 512 == 0 else 256
            return (32, 64, bk, 8, 3, True)
        if N == 12288:
            return (64, 64, 256, 4, 2, True)
        if N == 3072:
            return (64, 32, 256, 8, 3, True)
        if N == 2048 and K == 2048:
            return (32, 32, 256, 4, 3, True)
        return (32, 32, 256, 8, 3, True)
    # 108 < M <= 160 (OPT-002d Cold-DRAM 28L verified hybrid: CUTLASS wins qkv_proj & gate_up at M>=112,
    # SM121 Triton keeps massive win on down_proj, o_proj, Draft lm_head & markov_w2 -> saves -0.19 ms @ M=140!)
    if N >= 65536:
        return (32, 64, 256, 8, 3, True)
    if N == 12288 and K == 2048:
        return None
    if N == 3072 and K == 2048:
        return None
    if N == 2048 and K == 2048:
        if M <= 128:
            return (32, 32, 256, 4, 3, True)
        return (64, 32, 128, 4, 3, True)
    if N == 2048 and K == 6144:
        return (32, 64, 128, 4, 3, True)
    return (32, 64, 128, 4, 3, True)


def sm121_fp8_gemm(
    a_fp8: torch.Tensor,
    b_kn_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """
    Fast SM121 Triton FP8 GEMM matching sgl_kernel.fp8_scaled_mm signature.
    Returns None if shape/layout/dtype should fall back to CUTLASS sgl_kernel.fp8_scaled_mm.
    """
    if out_dtype != torch.bfloat16 or not a_fp8.is_cuda:
        return None
    if a_fp8.dtype != torch.float8_e4m3fn or b_kn_fp8.dtype != torch.float8_e4m3fn:
        return None
    if a_fp8.ndim != 2 or b_kn_fp8.ndim != 2:
        return None
    M, K = a_fp8.shape
    Kb, N = b_kn_fp8.shape
    if K != Kb:
        return None
    # SGLang stores FP8 weights as col-major [K, N], so b_kn_fp8.t() is contiguous [N, K]!
    b_nk = b_kn_fp8.t()
    if not a_fp8.is_contiguous() or not b_nk.is_contiguous():
        return None
    # Require per-token scale_a [M, 1] or [M] and per-channel scale_b [1, N] or [N]
    if scale_a.numel() != M or scale_b.numel() != N:
        return None

    tile = _pick_sm121_tile(M, N, K)
    if tile is None:
        return None
    bm, bn, bk, nw, ns, sw = tile

    out = torch.empty((M, N), dtype=torch.bfloat16, device=a_fp8.device)
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn)) if sw else (triton.cdiv(N, bn), triton.cdiv(M, bm))
    has_bias = bias is not None
    bias_ptr = bias if has_bias else out
    _sm121_fp8_gemm_kernel[grid](
        a_fp8,
        b_nk,
        scale_a.reshape(-1),
        scale_b.reshape(-1),
        bias_ptr,
        out,
        M,
        N,
        K,
        a_fp8.stride(0),
        b_nk.stride(0),
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        SWIZZLE_M_INNER=sw,
        HAS_BIAS=has_bias,
        num_warps=nw,
        num_stages=ns,
    )
    return out


# ==============================================================================
# 2. 7-op Fused `g_proj (BF16) + sigmoid + headwise_mul + per_token_quant_fp8`
# ==============================================================================

@triton.jit
def _fused_gproj_gate_fp8_kernel(
    hidden_ptr,      # [M, HD] bf16
    wg_ptr,          # [H, HD] bf16
    attn_ptr,        # [M, HD] bf16
    out_q_ptr,       # [M, HD] float8_e4m3fn
    out_s_ptr,       # [M, 1] float32
    stride_hm,
    stride_am,
    stride_qm,
    H: tl.constexpr,
    D: tl.constexpr,
    HD: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, HD)
    h_ids = tl.arange(0, H)

    # Exact FP32-accumulated BF16 dot product g = hidden[row] @ wg.T -> [H]
    g_acc = tl.zeros((H,), dtype=tl.float32)
    for k0 in tl.static_range(0, HD, 256):
        ks = k0 + tl.arange(0, 256)
        hk = tl.load(hidden_ptr + row * stride_hm + ks).to(tl.float32)
        wk = tl.load(wg_ptr + h_ids[:, None] * HD + ks[None, :]).to(tl.float32)
        g_acc += tl.sum(wk * hk[None, :], axis=1)

    # Match stock BF16 g_proj -> fp32 sigmoid -> bf16 broadcast multiply
    g_bf = g_acc.to(tl.bfloat16).to(tl.float32)
    sig = tl.sigmoid(g_bf).to(tl.bfloat16).to(tl.float32)

    a_vec = tl.load(attn_ptr + row * stride_am + cols).to(tl.float32)
    a_hd = tl.reshape(a_vec, (H, D))
    y_hd = (a_hd * sig[:, None]).to(tl.bfloat16).to(tl.float32)
    y = tl.reshape(y_hd, (HD,))

    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-10)
    q = tl.clamp(y / scale, -448.0, 448.0).to(tl.float8e4nv)

    tl.store(out_q_ptr + row * stride_qm + cols, q)
    tl.store(out_s_ptr + row, scale)


def fused_gproj_gate_fp8_quant(
    hidden_states: torch.Tensor,
    g_weight: torch.Tensor,
    attn_output: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Fuses g_proj(hidden_states) + sigmoid + headwise mul(attn_output) + per_token_quant_fp8.
    Returns (q_fp8, scale_fp32) for M <= 256, else None (fallback to stock path).
    """
    if hidden_states.ndim != 2 or attn_output.ndim != 2:
        return None
    M, HD = attn_output.shape
    H, Hw = g_weight.shape
    if (
        M <= 0
        or M > 256
        or HD != 2048
        or Hw != 2048
        or H not in (8, 16)
        or hidden_states.dtype != torch.bfloat16
        or g_weight.dtype != torch.bfloat16
        or attn_output.dtype != torch.bfloat16
        or not g_weight.is_contiguous()
    ):
        return None
    D = HD // H
    out_q = torch.empty((M, HD), dtype=torch.float8_e4m3fn, device=attn_output.device)
    out_s = torch.empty((M, 1), dtype=torch.float32, device=attn_output.device)
    _fused_gproj_gate_fp8_kernel[(M,)](
        hidden_states,
        g_weight,
        attn_output,
        out_q,
        out_s,
        hidden_states.stride(0),
        attn_output.stride(0),
        out_q.stride(0),
        H=H,
        D=D,
        HD=HD,
        num_warps=8,
    )
    return out_q, out_s


# ==============================================================================
# 3. Single-pass Fused GeluAndMul(tanh) + per_token_quant_fp8
# ==============================================================================

@triton.jit
def _fused_gelu_mul_fp8_1pass_kernel(
    inp_ptr,         # [M, 2 * D] bf16
    out_q_ptr,       # [M, D] float8_e4m3fn
    out_s_ptr,       # [M, 1] float32
    stride_im,
    stride_qm,
    D: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_P)
    mask = cols < D
    base_in = inp_ptr + row * stride_im
    gate = tl.load(base_in + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(base_in + D + cols, mask=mask, other=0.0).to(tl.float32)
    # Match sgl_kernel gelu_and_mul (tanh approx)
    inner = 0.7978845608028654 * (gate + 0.044715 * gate * gate * gate)
    th = _libdevice.tanh(inner)
    y = (0.5 * gate * (1.0 + th) * up).to(tl.bfloat16).to(tl.float32)
    y = tl.where(mask, y, 0.0)
    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-10)
    q = tl.clamp(y / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(out_q_ptr + row * stride_qm + cols, q, mask=mask)
    tl.store(out_s_ptr + row, scale)


def fused_gelu_mul_fp8_quant(gate_up: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if _libdevice is None or gate_up.ndim != 2 or gate_up.dtype != torch.bfloat16:
        return None
    M, two_d = gate_up.shape
    D = two_d // 2
    if M <= 0 or M > 256 or two_d % 2 != 0 or D > 8192:
        return None
    block_p = 1 << (D - 1).bit_length()
    out_q = torch.empty((M, D), dtype=torch.float8_e4m3fn, device=gate_up.device)
    out_s = torch.empty((M, 1), dtype=torch.float32, device=gate_up.device)
    _fused_gelu_mul_fp8_1pass_kernel[(M,)](
        gate_up,
        out_q,
        out_s,
        gate_up.stride(0),
        out_q.stride(0),
        D=D,
        BLOCK_P=block_p,
        num_warps=8,
    )
    return out_q, out_s


# ==============================================================================
# 4. SM121 L2-Swizzled BF16 LM Head [M, 2048] x [131072, 2048] (max_err=0.0!)
# ==============================================================================

@triton.jit
def _sm121_bf16_lmhead_kernel(
    A_ptr,          # [M, K] bf16
    B_ptr,          # [N, K] bf16 (row-major)
    C_ptr,          # [M, N] bf16
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_bn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWIZZLE_M_INNER: tl.constexpr,
):
    if SWIZZLE_M_INNER:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
    else:
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < M
    mask_n = rn < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        a = tl.load(A_ptr + rm[:, None] * stride_am + rk[None, :], mask=mask_m[:, None], other=0.0)
        b = tl.load(B_ptr + rn[:, None] * stride_bn + rk[None, :], mask=mask_n[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(C_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


def sm121_bf16_lm_head(x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    """
    SM121 Triton BF16 LM Head for M <= 160, N=131072, K=2048.
    Bit-exact match (max_err=0.0 vs cuBLASLt), saves 0.05-0.22 ms/step (211-235 GB/s!).
    """
    if (
        not x.is_cuda
        or x.ndim != 2
        or weight.ndim != 2
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not weight.is_contiguous()
    ):
        return None
    M, K = x.shape
    N, Kw = weight.shape
    if K != Kw or K != 2048 or N != 131072 or M <= 0 or M > 160:
        return None
    if M <= 16:
        bm, bn, bk, nw, sw = 16, 64, 256, 8, False
    elif M <= 64:
        bm, bn, bk, nw, sw = 16, 64, 128, 4, True
    elif M <= 128:
        bm, bn, bk, nw, sw = 32, 64, 256, 8, True
    else:
        bm, bn, bk, nw, sw = 64, 64, 128, 4, True
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn)) if sw else (triton.cdiv(N, bn), triton.cdiv(M, bm))
    _sm121_bf16_lmhead_kernel[grid](
        x,
        weight,
        out,
        M,
        N,
        K,
        x.stride(0),
        weight.stride(0),
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        SWIZZLE_M_INNER=sw,
        num_warps=nw,
        num_stages=3,
    )
    return out


# ==============================================================================
# 5. Single-pass Fused Add + RMSNorm + per_token_quant_fp8 (optional BF16 emit)
# ==============================================================================

@triton.jit
def _fused_add_rmsnorm_fp8_kernel(
    x_ptr,           # [M, HD] bf16
    res_ptr,         # [M, HD] bf16 (updated in-place if HAS_RES)
    w_ptr,           # [HD] bf16
    out_q_ptr,       # [M, HD] float8_e4m3fn
    out_s_ptr,       # [M, 1] float32
    out_bf_ptr,      # [M, HD] bf16 (only written if EMIT_BF16)
    stride_xm,
    stride_rm,
    stride_qm,
    stride_bm,
    eps,
    HD: tl.constexpr,
    HAS_RES: tl.constexpr,
    EMIT_BF16: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, HD)
    x = tl.load(x_ptr + row * stride_xm + cols).to(tl.float32)
    if HAS_RES:
        r = tl.load(res_ptr + row * stride_rm + cols).to(tl.float32)
        h_bf = (x + r).to(tl.bfloat16)
        tl.store(res_ptr + row * stride_rm + cols, h_bf)
        h = h_bf.to(tl.float32)
    else:
        h = x
    mean_sq = tl.sum(h * h, axis=0) * (1.0 / HD)
    inv_rms = tl.rsqrt(mean_sq + eps)
    w = tl.load(w_ptr + cols).to(tl.float32)
    y_bf = (h * inv_rms * w).to(tl.bfloat16)
    if EMIT_BF16:
        tl.store(out_bf_ptr + row * stride_bm + cols, y_bf)
    y = y_bf.to(tl.float32)
    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-10)
    q = tl.clamp(y / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(out_q_ptr + row * stride_qm + cols, q)
    tl.store(out_s_ptr + row, scale)


def fused_add_rmsnorm_fp8_quant(
    x: torch.Tensor,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float,
    emit_bf16: bool = False,
):
    """
    Single-pass Add (in-place to residual) + RMSNorm + per_token_quant_fp8 for HD=2048, M <= 256.
    Returns (q_fp8, scale, residual_out, bf16_out_or_None) or None on fallback.
    """
    if x.ndim != 2 or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    M, HD = x.shape
    if M <= 0 or M > 256 or HD != 2048:
        return None
    has_res = residual is not None
    if has_res:
        if residual.shape != x.shape or residual.dtype != torch.bfloat16:
            return None
        res_out = residual
    else:
        res_out = x
    out_q = torch.empty((M, HD), dtype=torch.float8_e4m3fn, device=x.device)
    out_s = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    out_bf = torch.empty((M, HD), dtype=torch.bfloat16, device=x.device) if emit_bf16 else x
    _fused_add_rmsnorm_fp8_kernel[(M,)](
        x,
        res_out,
        weight,
        out_q,
        out_s,
        out_bf,
        x.stride(0),
        res_out.stride(0),
        out_q.stride(0),
        out_bf.stride(0),
        float(eps),
        HD=HD,
        HAS_RES=has_res,
        EMIT_BF16=emit_bf16,
        num_warps=8,
    )
    return out_q, out_s, res_out, (out_bf if emit_bf16 else None)


# ==============================================================================
# 6. Single-pass Fused KV Scale + FP8 Cast + Paged Scatter Store (33 layers!)
# ==============================================================================

@triton.jit
def _fused_scale_cast_store_kv_fp8_kernel(
    k_in_ptr,        # [N, H_KV, D] bf16 (possibly strided along dim 0!)
    v_in_ptr,        # [N, H_KV, D] bf16 (possibly strided along dim 0!)
    k_buf_ptr,       # [POOL, H_KV, D] float8_e4m3fn (contiguous per token)
    v_buf_ptr,       # [POOL, H_KV, D] float8_e4m3fn
    loc_ptr,         # [N] int32 or int64
    inv_k_scale,     # float32
    inv_v_scale,     # float32
    stride_k0,       # elements between token rows in k_in
    stride_v0,       # elements between token rows in v_in
    stride_kb0,      # elements between slots in k_buf
    stride_vb0,      # elements between slots in v_buf
    HAS_K_SCALE: tl.constexpr,
    HAS_V_SCALE: tl.constexpr,
    HD_KV: tl.constexpr,  # H_KV * D (512 for Target, 512 or 1024 for Draft)
):
    tok = tl.program_id(0)
    dst = tl.load(loc_ptr + tok).to(tl.int64)
    if dst < 0:
        return
    cols = tl.arange(0, HD_KV)
    k = tl.load(k_in_ptr + tok.to(tl.int64) * stride_k0 + cols)
    v = tl.load(v_in_ptr + tok.to(tl.int64) * stride_v0 + cols)
    if HAS_K_SCALE:
        # Match exact PyTorch bf16 in-place cache_k.div_(k_scale).to(float8_e4m3fn)
        k_q = (k.to(tl.float32) * inv_k_scale).to(tl.bfloat16).to(tl.float8e4nv)
    else:
        k_q = k.to(tl.float8e4nv)
    if HAS_V_SCALE:
        v_q = (v.to(tl.float32) * inv_v_scale).to(tl.bfloat16).to(tl.float8e4nv)
    else:
        v_q = v.to(tl.float8e4nv)
    tl.store(k_buf_ptr + dst * stride_kb0 + cols, k_q)
    tl.store(v_buf_ptr + dst * stride_vb0 + cols, v_q)


def fused_scale_cast_store_kv_fp8(
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    loc: torch.Tensor,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
) -> bool:
    """
    Single-pass fused (div_scale + BF16->FP8e4m3fn cast + paged scatter store) for MHATokenToKVPool.
    Eliminates 4 kernel launches + 2 temp allocations per layer x 33 layers = 132 launches/step!
    Returns True if handled, False to fall back to stock SGLang path.
    """
    if (
        cache_k.ndim != 3
        or cache_v.ndim != 3
        or cache_k.dtype != torch.bfloat16
        or cache_v.dtype != torch.bfloat16
        or not cache_k.is_cuda
    ):
        return False
    N, H, D = cache_k.shape
    if N <= 0 or cache_v.shape != (N, H, D):
        return False
    hd_kv = H * D
    if hd_kv not in (256, 512, 1024, 2048):
        return False
    # Require contiguous [H, D] within each token row (dim-0 may be strided, e.g. qkv split!)
    if (
        cache_k.stride(2) != 1
        or cache_k.stride(1) != D
        or cache_v.stride(2) != 1
        or cache_v.stride(1) != D
    ):
        return False
    if k_buf.ndim != 3 or v_buf.ndim != 3 or k_buf.shape[1:] != (H, D) or v_buf.shape[1:] != (H, D):
        return False
    if k_buf.stride(2) != 1 or k_buf.stride(1) != D or v_buf.stride(2) != 1 or v_buf.stride(1) != D:
        return False
    if k_buf.dtype != torch.float8_e4m3fn:
        k_buf = k_buf.view(torch.float8_e4m3fn)
    if v_buf.dtype != torch.float8_e4m3fn:
        v_buf = v_buf.view(torch.float8_e4m3fn)

    has_ks = k_scale is not None and float(k_scale) != 1.0
    has_vs = v_scale is not None and float(v_scale) != 1.0
    inv_ks = (1.0 / float(k_scale)) if has_ks else 1.0
    inv_vs = (1.0 / float(v_scale)) if has_vs else 1.0

    _fused_scale_cast_store_kv_fp8_kernel[(N,)](
        cache_k,
        cache_v,
        k_buf,
        v_buf,
        loc,
        inv_ks,
        inv_vs,
        cache_k.stride(0),
        cache_v.stride(0),
        k_buf.stride(0),
        v_buf.stride(0),
        HAS_K_SCALE=has_ks,
        HAS_V_SCALE=has_vs,
        HD_KV=hd_kv,
        num_warps=4,
    )
    return True
