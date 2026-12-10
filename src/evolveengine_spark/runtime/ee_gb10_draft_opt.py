"""
GB10 (SM121) Track C Draft Acceleration Kernels (OPT-009):
  100% Target-Distribution-Preserving (Draft proposal network ONLY; exact Target rejection sampling unchanged!):
  1. `fused_fp8_markov_sample_block`:
       Fuses `markov_w1(prev)` FP8 quant + `markov_w2` FP8 GEMM (`[B, 256] @ [131072, 256]^T`) +
       `base_k` ADD + in-place `corrected_out` write + online softmax (`tile_max, tile_sum, has_nan`) +
       in-register Philox Gumbel-max sampling into ONE single Triton kernel per draft slot!
       Eliminates `[B, 131072]` BF16 `bias` DRAM write + read (63 MB/step at B=20, K=6) & K full-vocab launches.
  2. `sm121_int4_g64_gemm` (Symmetric Split-Half INT4-G64 W4A16_BF16):
       Half-bandwidth (`1.88x` smaller than FP8!) weight-only quantized linear for Draft's private `lm_head`
       (`142.6 MB` vs `268.4 MB` FP8 -> saves ~0.55 ms/step!) and `draft_fc` (`11.1 MB` vs `41.9 MB` BF16!).
       Split-half packing along each 128-element K-chunk (`lo=[0..63]` bits 0..3, `hi=[64..127]` bits 4..7)
       factors `sc_lo`/`sc_hi` outside the BF16 Tensor Core `tl.dot([BM, 64], [64, BN])`!
  3. `fused_int4_markov_sample_block`:
       Same single-pass fused Markov GEMM+Add+Softmax+Gumbel kernel using Symmetric INT4-G64 `markov_w2`
       (`17.83 MB` vs `33.55 MB` FP8 -> saves ~0.75 ms/step at B=20 K=6 and ~0.60 ms/step at B=1 K=7!).

All kernels are 100% CUDA-Graph capture/replay safe with zero host syncs.
"""
from __future__ import annotations

import torch
from torch import nn
import triton
import triton.language as tl

_IDX_SENTINEL = tl.constexpr(2147483647)


# ==============================================================================
# 1. Symmetric Split-Half INT4-G64 Quantizer & W4A16_BF16 GEMM (Draft lm_head / fc)
# ==============================================================================

def quantize_weight_int4_g64_sym(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize [N, K] BF16/FP32 weight (K % 128 == 0) into split-half symmetric INT4-G64:
      For each 128-element chunk `c` (`K = 128 * n_chunks`):
        - lo = w[:, c*128 : c*128+64]  -> q_lo in [-8..7] -> u4_lo = q_lo + 8 in [0..15]
        - hi = w[:, c*128+64 : c*128+128] -> q_hi in [-8..7] -> u4_hi = q_hi + 8 in [0..15]
        - packed[:, c*64 : (c+1)*64] = u4_lo | (u4_hi << 4)   [N, K // 2] uint8
      Scales: `scales` [N, K // 64] fp16 where group `2*c` is lo scale and `2*c+1` is hi scale.
    """
    N, K = w_bf16.shape
    assert K % 128 == 0, f"K={K} must be divisible by 128"
    wf = w_bf16.detach().float()
    n_groups = K // 64
    wg = wf.view(N, n_groups, 64)
    # Symmetric range [-7..7] avoids +8 clip bias while leaving u4 in [1..15] (centered at 8.0)
    amax = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7)
    sc = amax / 7.0  # [N, n_groups, 1]
    q = torch.round(wg / sc).clamp(-8.0, 7.0).to(torch.int32) + 8  # [N, n_groups, 64] in [0..15]
    q_pairs = q.view(N, K // 128, 2, 64)
    u4_lo = q_pairs[:, :, 0, :].to(torch.uint8)
    u4_hi = q_pairs[:, :, 1, :].to(torch.uint8)
    packed = (u4_lo | (u4_hi << 4)).reshape(N, K // 2).contiguous()
    scales = sc.squeeze(-1).to(torch.float16).contiguous()
    return packed, scales


@triton.jit
def _sm121_int4_g64_gemm_kernel(
    A_ptr,          # [M, K] bf16
    W_ptr,          # [N, K // 2] uint8 (split-half per 128 K-chunk)
    S_ptr,          # [N, K // 64] fp16
    Bias_ptr,       # [N] bf16 (optional)
    C_ptr,          # [M, N] bf16
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_wn,
    stride_sn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SWIZZLE_M_INNER: tl.constexpr,
    HAS_BIAS: tl.constexpr,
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

    rk64 = tl.arange(0, 64)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    n_chunks = K // 128
    for c in range(0, n_chunks):
        k_lo = c * 128 + rk64
        k_hi = k_lo + 64
        p_offs = c * 64 + rk64

        a_lo = tl.load(A_ptr + rm[:, None] * stride_am + k_lo[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        a_hi = tl.load(A_ptr + rm[:, None] * stride_am + k_hi[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)

        wb = tl.load(W_ptr + rn[:, None] * stride_wn + p_offs[None, :], mask=mask_n[:, None], other=0x88)
        sc_lo = tl.load(S_ptr + rn * stride_sn + (2 * c), mask=mask_n, other=0.0).to(tl.float32)
        sc_hi = tl.load(S_ptr + rn * stride_sn + (2 * c + 1), mask=mask_n, other=0.0).to(tl.float32)

        w_lo = ((wb & 0x0F).to(tl.float32) - 8.0).to(tl.bfloat16)
        w_hi = ((wb >> 4).to(tl.float32) - 8.0).to(tl.bfloat16)

        acc += tl.dot(a_lo, tl.trans(w_lo)) * sc_lo[None, :]
        acc += tl.dot(a_hi, tl.trans(w_hi)) * sc_hi[None, :]

    if HAS_BIAS:
        bias = tl.load(Bias_ptr + rn, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]

    tl.store(C_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


def sm121_int4_g64_gemm(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    orig_shape = x.shape
    K = orig_shape[-1]
    x_2d = x.reshape(-1, K)
    if x_2d.dtype != torch.bfloat16:
        x_2d = x_2d.to(torch.bfloat16)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]
    N = w_packed.shape[0]
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x_2d.device)

    if M <= 16:
        BM, BN, nw, ns, sw = 16, 64, 4, 3, False
    elif M <= 32:
        BM, BN, nw, ns, sw = 32, 64, 4, 3, True
    elif M <= 64:
        BM, BN, nw, ns, sw = 32, 64, 8, 3, True
    else:
        BM, BN, nw, ns, sw = 64, 64, 8, 3, True

    gm = triton.cdiv(M, BM)
    gn = triton.cdiv(N, BN)
    grid = (gm, gn) if sw else (gn, gm)
    _sm121_int4_g64_gemm_kernel[grid](
        x_2d, w_packed, w_scales,
        bias if bias is not None else out,
        out,
        M, N, K,
        x_2d.stride(0), w_packed.stride(0), w_scales.stride(0),
        BLOCK_M=BM, BLOCK_N=BN, SWIZZLE_M_INNER=sw, HAS_BIAS=(bias is not None),
        num_warps=nw, num_stages=ns,
    )
    if len(orig_shape) != 2:
        out = out.view(*orig_shape[:-1], N)
    return out


class EEInt4DraftLinear(nn.Module):
    """Drop-in Symmetric INT4-G64 W4A16_BF16 linear for Draft private lm_head / fc."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None, *, return_tuple: bool = False):
        super().__init__()
        wp, ws = quantize_weight_int4_g64_sym(weight)
        self.register_buffer("w_packed", wp)
        self.register_buffer("w_scales", ws)
        if bias is not None:
            self.register_buffer("bias_buf", bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias_buf = None
        self.return_tuple = bool(return_tuple)
        self.in_features = int(weight.shape[1])
        self.out_features = int(weight.shape[0])

    def forward(self, x):
        out = sm121_int4_g64_gemm(x, self.w_packed, self.w_scales, self.bias_buf)
        if self.return_tuple:
            return out, None
        return out


# ==============================================================================
# 2. Single-Pass Fused Markov GEMM + Base Add + Softmax + Philox Gumbel Sampling
#    (Both FP8 W2 and INT4-G64 W2 variants, ZERO [B, V] bias buffer!)
# ==============================================================================

@triton.jit
def _embed_fp8_quant_256_kernel(
    tok_ptr,         # [bs] int64 (possibly strided, e.g. anchor = input_ids.view(bs, K)[:, 0]!)
    w1_ptr,          # [V, 256] bf16
    aq_ptr,          # [bs, 256] fp8
    as_ptr,          # [bs] fp32
    stride_tok,
    stride_w1,
    K: tl.constexpr,
):
    b = tl.program_id(0)
    tid = tl.load(tok_ptr + b * stride_tok).to(tl.int64)
    rk = tl.arange(0, K)
    x = tl.load(w1_ptr + tid * stride_w1 + rk).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-6)
    sc = amax / 448.0
    q = tl.clamp(x / sc, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(aq_ptr + b * K + rk, q)
    tl.store(as_ptr + b, sc)


@triton.jit
def _embed_bf16_gather_256_kernel(
    tok_ptr,         # [bs] int64 (possibly strided!)
    w1_ptr,          # [V, 256] bf16
    a_ptr,           # [bs, 256] bf16
    stride_tok,
    stride_w1,
    K: tl.constexpr,
):
    b = tl.program_id(0)
    tid = tl.load(tok_ptr + b * stride_tok).to(tl.int64)
    rk = tl.arange(0, K)
    x = tl.load(w1_ptr + tid * stride_w1 + rk).to(tl.bfloat16)
    tl.store(a_ptr + b * K + rk, x)


@triton.jit
def _fused_fp8_markov_gemm_sample_kernel(
    Aq_ptr,          # [bs, 256] fp8
    As_ptr,          # [bs] fp32
    W2_ptr,          # [V, 256] fp8 row-major (view of w_q_t.t())
    Sb_ptr,          # [V] fp32
    base_ptr,        # [bs, V] bf16 (strided view base_logits[:, k, :])
    out_ptr,         # [bs, V] bf16 (strided view corrected_out[:, k, :], may alias base_ptr!)
    temps_ptr,       # [bs] fp32
    greedy_ptr,      # [bs] int32
    seed_ptr,        # [1] int64
    tile_max_ptr,    # [bs, n_tiles] fp32
    tile_sum_ptr,    # [bs, n_tiles] fp32
    tile_nan_ptr,    # [bs, n_tiles] int32
    partial_key_ptr, # [bs, n_tiles] fp32
    partial_idx_ptr, # [bs, n_tiles] int32
    step_salt,
    bs,
    V,
    stride_w2n,
    stride_base_row,
    stride_out_row,
    n_tiles,
    BLOCK_M: tl.constexpr,   # 16 or 32 (>= bs, processes ALL rows in 1 CTA!)
    BLOCK_N: tl.constexpr,   # 128 (or 256)
    K_DIM: tl.constexpr,     # 256
):
    tile = tl.program_id(0)
    rm = tl.arange(0, BLOCK_M)
    rn = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < bs
    mask_n = rn < V

    # Load A_fp8 [BM, 256] (L2-hot!) and W2_fp8 [BN, 256] (128B coalesced!)
    rk0 = tl.arange(0, 128)
    rk1 = rk0 + 128
    a0 = tl.load(Aq_ptr + rm[:, None] * K_DIM + rk0[None, :], mask=mask_m[:, None], other=0.0)
    b0 = tl.load(W2_ptr + rn[:, None] * stride_w2n + rk0[None, :], mask=mask_n[:, None], other=0.0)
    acc = tl.dot(a0, tl.trans(b0))
    a1 = tl.load(Aq_ptr + rm[:, None] * K_DIM + rk1[None, :], mask=mask_m[:, None], other=0.0)
    b1 = tl.load(W2_ptr + rn[:, None] * stride_w2n + rk1[None, :], mask=mask_n[:, None], other=0.0)
    acc = tl.dot(a1, tl.trans(b1), acc)

    sa = tl.load(As_ptr + rm, mask=mask_m, other=0.0)
    sb = tl.load(Sb_ptr + rn, mask=mask_n, other=0.0)
    bias_bf16 = (acc * (sa[:, None] * sb[None, :])).to(tl.bfloat16)

    # Load base_k [BM, BN], add bias in BF16 semantics, store corrected_out!
    base_raw = tl.load(base_ptr + rm[:, None] * stride_base_row + rn[None, :], mask=mask_m[:, None] & mask_n[None, :], other=0.0)
    sum_out = (base_raw + bias_bf16).to(tl.bfloat16)
    tl.store(out_ptr + rm[:, None] * stride_out_row + rn[None, :], sum_out, mask=mask_m[:, None] & mask_n[None, :])

    # Online softmax & Philox Gumbel-max across axis=1 (vocab tile) for all `bs` rows simultaneously!
    val = sum_out.to(tl.float32)
    has_nan = tl.sum(tl.where(mask_n[None, :] & (val != val), 1, 0), axis=1)

    temp = tl.load(temps_ptr + rm, mask=mask_m, other=1.0)
    s = tl.where(mask_n[None, :], val / temp[:, None], float("-inf"))
    tile_max = tl.max(s, axis=1)
    safe_max = tl.where(tile_max == float("-inf"), 0.0, tile_max)
    exp_s = tl.where(mask_n[None, :], tl.exp(s - safe_max[:, None]), 0.0)
    tile_sum = tl.sum(exp_s, axis=1)

    greedy = tl.load(greedy_ptr + rm, mask=mask_m, other=1) != 0
    base_seed = tl.load(seed_ptr).to(tl.int32) + step_salt
    # Distinct per-(row, vocab) Philox stream
    u = tl.rand(base_seed + rm[:, None] * 196613, rn[None, :])
    exp_noise = -tl.log(tl.maximum(1.0 - u, 1.1920929e-7))
    denom = tl.where(greedy[:, None], 1.0, exp_noise)

    key = tl.where(mask_n[None, :], exp_s / denom, -1.0)
    tile_best = tl.max(key, axis=1)
    idx = tl.where(key == tile_best[:, None], rn[None, :], _IDX_SENTINEL)
    best_idx = tl.min(idx, axis=1)

    t_offs = rm * n_tiles + tile
    tl.store(tile_max_ptr + t_offs, tile_max, mask=mask_m)
    tl.store(tile_sum_ptr + t_offs, tile_sum, mask=mask_m)
    tl.store(tile_nan_ptr + t_offs, has_nan.to(tl.int32), mask=mask_m)
    tl.store(partial_key_ptr + t_offs, tile_best, mask=mask_m)
    tl.store(partial_idx_ptr + t_offs, best_idx, mask=mask_m)


@triton.jit
def _fused_int4_markov_gemm_sample_kernel(
    A_ptr,           # [bs, 256] bf16
    W2p_ptr,         # [V, 128] uint8 (split-half INT4-G64)
    W2s_ptr,         # [V, 4] fp16
    base_ptr,        # [bs, V] bf16
    out_ptr,         # [bs, V] bf16
    temps_ptr,       # [bs] fp32
    greedy_ptr,      # [bs] int32
    seed_ptr,        # [1] int64
    tile_max_ptr,    # [bs, n_tiles] fp32
    tile_sum_ptr,    # [bs, n_tiles] fp32
    tile_nan_ptr,    # [bs, n_tiles] int32
    partial_key_ptr, # [bs, n_tiles] fp32
    partial_idx_ptr, # [bs, n_tiles] int32
    step_salt,
    bs,
    V,
    stride_w2n,
    stride_sn,
    stride_base_row,
    stride_out_row,
    n_tiles,
    BLOCK_M: tl.constexpr,   # 16 or 32
    BLOCK_N: tl.constexpr,   # 128
):
    tile = tl.program_id(0)
    rm = tl.arange(0, BLOCK_M)
    rn = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < bs
    mask_n = rn < V

    rk64 = tl.arange(0, 64)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # K = 256 = 2 chunks of 128 (4 groups of 64)
    for c in tl.static_range(0, 2):
        k_lo = c * 128 + rk64
        k_hi = k_lo + 64
        p_offs = c * 64 + rk64

        a_lo = tl.load(A_ptr + rm[:, None] * 256 + k_lo[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        a_hi = tl.load(A_ptr + rm[:, None] * 256 + k_hi[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)

        wb = tl.load(W2p_ptr + rn[:, None] * stride_w2n + p_offs[None, :], mask=mask_n[:, None], other=0x88)
        sc_lo = tl.load(W2s_ptr + rn * stride_sn + (2 * c), mask=mask_n, other=0.0).to(tl.float32)
        sc_hi = tl.load(W2s_ptr + rn * stride_sn + (2 * c + 1), mask=mask_n, other=0.0).to(tl.float32)

        w_lo = ((wb & 0x0F).to(tl.float32) - 8.0).to(tl.bfloat16)
        w_hi = ((wb >> 4).to(tl.float32) - 8.0).to(tl.bfloat16)

        acc += tl.dot(a_lo, tl.trans(w_lo)) * sc_lo[None, :]
        acc += tl.dot(a_hi, tl.trans(w_hi)) * sc_hi[None, :]

    bias_bf16 = acc.to(tl.bfloat16)
    base_raw = tl.load(base_ptr + rm[:, None] * stride_base_row + rn[None, :], mask=mask_m[:, None] & mask_n[None, :], other=0.0)
    sum_out = (base_raw + bias_bf16).to(tl.bfloat16)
    tl.store(out_ptr + rm[:, None] * stride_out_row + rn[None, :], sum_out, mask=mask_m[:, None] & mask_n[None, :])

    val = sum_out.to(tl.float32)
    has_nan = tl.sum(tl.where(mask_n[None, :] & (val != val), 1, 0), axis=1)

    temp = tl.load(temps_ptr + rm, mask=mask_m, other=1.0)
    s = tl.where(mask_n[None, :], val / temp[:, None], float("-inf"))
    tile_max = tl.max(s, axis=1)
    safe_max = tl.where(tile_max == float("-inf"), 0.0, tile_max)
    exp_s = tl.where(mask_n[None, :], tl.exp(s - safe_max[:, None]), 0.0)
    tile_sum = tl.sum(exp_s, axis=1)

    greedy = tl.load(greedy_ptr + rm, mask=mask_m, other=1) != 0
    base_seed = tl.load(seed_ptr).to(tl.int32) + step_salt
    u = tl.rand(base_seed + rm[:, None] * 196613, rn[None, :])
    exp_noise = -tl.log(tl.maximum(1.0 - u, 1.1920929e-7))
    denom = tl.where(greedy[:, None], 1.0, exp_noise)

    key = tl.where(mask_n[None, :], exp_s / denom, -1.0)
    tile_best = tl.max(key, axis=1)
    idx = tl.where(key == tile_best[:, None], rn[None, :], _IDX_SENTINEL)
    best_idx = tl.min(idx, axis=1)

    t_offs = rm * n_tiles + tile
    tl.store(tile_max_ptr + t_offs, tile_max, mask=mask_m)
    tl.store(tile_sum_ptr + t_offs, tile_sum, mask=mask_m)
    tl.store(tile_nan_ptr + t_offs, has_nan.to(tl.int32), mask=mask_m)
    tl.store(partial_key_ptr + t_offs, tile_best, mask=mask_m)
    tl.store(partial_idx_ptr + t_offs, best_idx, mask=mask_m)


class FusedMarkovGemmScratch:
    """Static scratch buffers for fused Markov GEMM+Add+Sample (BLOCK_N=128 -> n_tiles=1024)."""

    def __init__(self, max_bs: int, vocab: int, device: torch.device, block_n: int = 128):
        self.max_bs = int(max_bs)
        self.vocab = int(vocab)
        self.block_n = int(block_n)
        self.n_tiles = triton.cdiv(self.vocab, self.block_n)
        self.block_tiles = triton.next_power_of_2(self.n_tiles)
        self.tile_max = torch.empty((self.max_bs, self.n_tiles), dtype=torch.float32, device=device)
        self.tile_sum = torch.empty((self.max_bs, self.n_tiles), dtype=torch.float32, device=device)
        self.tile_nan = torch.empty((self.max_bs, self.n_tiles), dtype=torch.int32, device=device)
        self.partial_key = torch.empty((self.max_bs, self.n_tiles), dtype=torch.float32, device=device)
        self.partial_idx = torch.empty((self.max_bs, self.n_tiles), dtype=torch.int32, device=device)
        self.step_tokens = torch.empty((self.max_bs,), dtype=torch.int64, device=device)
        self.seed_buf = torch.tensor([1234567], dtype=torch.int64, device=device)
        self.greedy_i32 = torch.ones((self.max_bs,), dtype=torch.int32, device=device)
        self.aq_buf = torch.empty((self.max_bs, 256), dtype=torch.float8_e4m3fn, device=device)
        self.as_buf = torch.empty((self.max_bs,), dtype=torch.float32, device=device)
        self.a_bf16_buf = torch.empty((self.max_bs, 256), dtype=torch.bfloat16, device=device)


def fused_fp8_markov_sample_block(
    *,
    markov_head,
    base_logits: torch.Tensor,      # [bs, gamma, V] BF16
    first_prev_tokens: torch.Tensor,# [bs] int64
    temperatures: torch.Tensor,     # [bs] FP32
    greedy_i32: torch.Tensor,       # [bs] int32
    corrected_out: torch.Tensor,    # [bs, gamma, V] BF16 (may alias base_logits!)
    draft_logz_out: torch.Tensor,   # [bs, gamma] FP32
    draft_nan_out: torch.Tensor,    # [bs, gamma] int32
    draft_qcand_out: torch.Tensor,  # [bs, gamma] FP32
    out_tokens_2d: torch.Tensor,    # [bs, gamma] int64
    scratch: FusedMarkovGemmScratch,
) -> torch.Tensor:
    """Single-pass fused FP8 Markov GEMM + base add + softmax + Gumbel sampling (ZERO [bs, V] bias buffer)."""
    try:
        from sglang.srt.speculative.ee_fused_markov_sample import _fused_markov_combine_kernel
    except ImportError:
        from ee_fused_markov_sample import _fused_markov_combine_kernel

    bs, gamma, V = base_logits.shape
    w1_weight = markov_head.markov_w1.weight
    w2_mod = markov_head.markov_w2
    # w_q_t is [256, V] col-major -> .t() is [V, 256] row-major!
    w2_rm = w2_mod.w_q_t.t()
    sb = w2_mod.w_s.reshape(-1)

    prev = first_prev_tokens.long()
    n_tiles = scratch.n_tiles
    block_tiles = scratch.block_tiles
    tile_max = scratch.tile_max[:bs]
    tile_sum = scratch.tile_sum[:bs]
    tile_nan = scratch.tile_nan[:bs]
    partial_key = scratch.partial_key[:bs]
    partial_idx = scratch.partial_idx[:bs]
    step_tokens = scratch.step_tokens[:bs]
    seed_buf = scratch.seed_buf
    aq_buf = scratch.aq_buf[:bs]
    as_buf = scratch.as_buf[:bs]

    BM = 16 if bs <= 16 else 32
    nw = 4 if bs <= 16 else 8

    for k in range(gamma):
        _embed_fp8_quant_256_kernel[(bs,)](
            prev, w1_weight, aq_buf, as_buf, prev.stride(0), w1_weight.stride(0), K=256, num_warps=4
        )
        base_k = base_logits[:, k, :]
        out_k = corrected_out[:, k, :]
        _fused_fp8_markov_gemm_sample_kernel[(n_tiles,)](
            aq_buf, as_buf, w2_rm, sb,
            base_k, out_k,
            temperatures, greedy_i32, seed_buf,
            tile_max, tile_sum, tile_nan, partial_key, partial_idx,
            k * 1000003,
            bs, V,
            w2_rm.stride(0), base_k.stride(0), out_k.stride(0),
            n_tiles,
            BLOCK_M=BM, BLOCK_N=scratch.block_n, K_DIM=256,
            num_warps=nw, num_stages=3,
        )
        _fused_markov_combine_kernel[(bs,)](
            out_k,
            temperatures,
            tile_max, tile_sum, tile_nan, partial_key, partial_idx,
            step_tokens,
            out_tokens_2d[:, k],
            draft_logz_out[:, k],
            draft_nan_out[:, k],
            draft_qcand_out[:, k],
            out_k.stride(0),
            out_tokens_2d.stride(0),
            draft_logz_out.stride(0),
            n_tiles,
            BLOCK_TILES=block_tiles,
        )
        prev = step_tokens

    return out_tokens_2d


def fused_int4_markov_sample_block(
    *,
    markov_head,
    base_logits: torch.Tensor,      # [bs, gamma, V] BF16
    first_prev_tokens: torch.Tensor,# [bs] int64
    temperatures: torch.Tensor,     # [bs] FP32
    greedy_i32: torch.Tensor,       # [bs] int32
    corrected_out: torch.Tensor,    # [bs, gamma, V] BF16
    draft_logz_out: torch.Tensor,   # [bs, gamma] FP32
    draft_nan_out: torch.Tensor,    # [bs, gamma] int32
    draft_qcand_out: torch.Tensor,  # [bs, gamma] FP32
    out_tokens_2d: torch.Tensor,    # [bs, gamma] int64
    scratch: FusedMarkovGemmScratch,
) -> torch.Tensor:
    """Single-pass fused INT4-G64 Markov GEMM + base add + softmax + Gumbel sampling (17.8 MB W2, ZERO bias buffer)."""
    try:
        from sglang.srt.speculative.ee_fused_markov_sample import _fused_markov_combine_kernel
    except ImportError:
        from ee_fused_markov_sample import _fused_markov_combine_kernel

    bs, gamma, V = base_logits.shape
    w1_weight = markov_head.markov_w1.weight
    w2_mod = markov_head.markov_w2
    w2_p = w2_mod.w_packed
    w2_s = w2_mod.w_scales

    prev = first_prev_tokens.long()
    n_tiles = scratch.n_tiles
    block_tiles = scratch.block_tiles
    tile_max = scratch.tile_max[:bs]
    tile_sum = scratch.tile_sum[:bs]
    tile_nan = scratch.tile_nan[:bs]
    partial_key = scratch.partial_key[:bs]
    partial_idx = scratch.partial_idx[:bs]
    step_tokens = scratch.step_tokens[:bs]
    seed_buf = scratch.seed_buf
    a_buf = scratch.a_bf16_buf[:bs]

    BM = 16 if bs <= 16 else 32
    nw = 4 if bs <= 16 else 8

    for k in range(gamma):
        _embed_bf16_gather_256_kernel[(bs,)](
            prev, w1_weight, a_buf, prev.stride(0), w1_weight.stride(0), K=256, num_warps=4
        )
        base_k = base_logits[:, k, :]
        out_k = corrected_out[:, k, :]
        _fused_int4_markov_gemm_sample_kernel[(n_tiles,)](
            a_buf, w2_p, w2_s,
            base_k, out_k,
            temperatures, greedy_i32, seed_buf,
            tile_max, tile_sum, tile_nan, partial_key, partial_idx,
            k * 1000003,
            bs, V,
            w2_p.stride(0), w2_s.stride(0), base_k.stride(0), out_k.stride(0),
            n_tiles,
            BLOCK_M=BM, BLOCK_N=scratch.block_n,
            num_warps=nw, num_stages=3,
        )
        _fused_markov_combine_kernel[(bs,)](
            out_k,
            temperatures,
            tile_max, tile_sum, tile_nan, partial_key, partial_idx,
            step_tokens,
            out_tokens_2d[:, k],
            draft_logz_out[:, k],
            draft_nan_out[:, k],
            draft_qcand_out[:, k],
            out_k.stride(0),
            out_tokens_2d.stride(0),
            draft_logz_out.stride(0),
            n_tiles,
            BLOCK_TILES=block_tiles,
        )
        prev = step_tokens

    return out_tokens_2d


# ==============================================================================
# 3. SM121 W4A8_FP8 GEMM (INT4-G64 weight unpacked to bit-exact FP8 e4m3fn!)
#    Beats FP8 across ALL Draft lm_head shapes M=6..140 (-0.46ms @ B1/B20-K4, -0.39ms @ B20-K6!)
# ==============================================================================

@triton.jit
def _sm121_w4a8_g64_gemm_kernel(
    Aq_ptr,         # [M, K] float8_e4m3fn
    Sa_ptr,         # [M] fp32
    W_ptr,          # [N, K // 2] uint8 (split-half per 128 K-chunk, u4 in [0..15] -> q=u4-8 in [-8..7])
    S_ptr,          # [N, K // 64] fp16
    Bias_ptr,       # [N] bf16 (optional)
    C_ptr,          # [M, N] bf16
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_wn,
    stride_sn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SWIZZLE_M_INNER: tl.constexpr,
    HAS_BIAS: tl.constexpr,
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

    rk64 = tl.arange(0, 64)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    n_chunks = K // 128
    for c in range(0, n_chunks):
        k_lo = c * 128 + rk64
        k_hi = k_lo + 64
        p_offs = c * 64 + rk64

        a_lo = tl.load(Aq_ptr + rm[:, None] * stride_am + k_lo[None, :], mask=mask_m[:, None], other=0.0)
        a_hi = tl.load(Aq_ptr + rm[:, None] * stride_am + k_hi[None, :], mask=mask_m[:, None], other=0.0)

        wb = tl.load(W_ptr + rn[:, None] * stride_wn + p_offs[None, :], mask=mask_n[:, None], other=0x88)
        sc_lo = tl.load(S_ptr + rn * stride_sn + (2 * c), mask=mask_n, other=0.0).to(tl.float32)
        sc_hi = tl.load(S_ptr + rn * stride_sn + (2 * c + 1), mask=mask_n, other=0.0).to(tl.float32)

        w_lo = ((wb & 0x0F).to(tl.float32) - 8.0).to(tl.float8e4nv)
        w_hi = ((wb >> 4).to(tl.float32) - 8.0).to(tl.float8e4nv)

        acc += tl.dot(a_lo, tl.trans(w_lo)) * sc_lo[None, :]
        acc += tl.dot(a_hi, tl.trans(w_hi)) * sc_hi[None, :]

    sa = tl.load(Sa_ptr + rm, mask=mask_m, other=0.0)
    out = acc * sa[:, None]
    if HAS_BIAS:
        bias = tl.load(Bias_ptr + rn, mask=mask_n, other=0.0).to(tl.float32)
        out = out + bias[None, :]
    tl.store(C_ptr + rm[:, None] * N + rn[None, :], out.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


def sm121_w4a8_g64_gemm(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    try:
        from sglang.srt.speculative.ee_fp8_draft_quant import _quantize_act_fp8_per_token
    except ImportError:
        from ee_fp8_draft_quant import _quantize_act_fp8_per_token

    orig_shape = x.shape
    K = orig_shape[-1]
    x_2d = x.reshape(-1, K)
    if x_2d.dtype != torch.bfloat16:
        x_2d = x_2d.to(torch.bfloat16)
    aq, sa = _quantize_act_fp8_per_token(x_2d)
    M = aq.shape[0]
    N = w_packed.shape[0]
    out = torch.empty((M, N), dtype=torch.bfloat16, device=aq.device)

    if M <= 16:
        BM, BN, nw, ns, sw = 16, 64, 4, 3, False
    elif M <= 96:
        BM, BN, nw, ns, sw = 32, 64, 4, 3, True
    elif M <= 128:
        BM, BN, nw, ns, sw = 64, 128, 8, 3, True
    else:
        BM, BN, nw, ns, sw = 32, 64, 4, 3, True

    gm, gn = triton.cdiv(M, BM), triton.cdiv(N, BN)
    grid = (gm, gn) if sw else (gn, gm)
    _sm121_w4a8_g64_gemm_kernel[grid](
        aq, sa.reshape(-1), w_packed, w_scales,
        bias if bias is not None else out,
        out,
        M, N, K,
        aq.stride(0), w_packed.stride(0), w_scales.stride(0),
        BLOCK_M=BM, BLOCK_N=BN, SWIZZLE_M_INNER=sw, HAS_BIAS=(bias is not None),
        num_warps=nw, num_stages=ns,
    )
    if len(orig_shape) != 2:
        out = out.view(*orig_shape[:-1], N)
    return out


class EEW4A8DraftLinear(nn.Module):
    """Drop-in Symmetric W4A8_FP8 linear for Draft private lm_head (142.6 MB vs 268.4 MB FP8!)."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None, *, return_tuple: bool = False):
        super().__init__()
        wp, ws = quantize_weight_int4_g64_sym(weight)
        self.register_buffer("w_packed", wp)
        self.register_buffer("w_scales", ws)
        if bias is not None:
            self.register_buffer("bias_buf", bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias_buf = None
        self.return_tuple = bool(return_tuple)
        self.in_features = int(weight.shape[1])
        self.out_features = int(weight.shape[0])

    def forward(self, x):
        out = sm121_w4a8_g64_gemm(x, self.w_packed, self.w_scales, self.bias_buf)
        if self.return_tuple:
            return out, None
        return out
