"""
Fused Draft Markov Sampling Kernel for Stage A DSpark Optimization.

Eliminates per-step:
  1. [BS, V] FP32 exp_noise allocation/write/read (21 MB/step at B=20, V=131072) via in-register Philox tl.rand
  2. [BS, V] BF16 step_logits allocation + torch.cat + corrected_out.copy_() (31 MB/step) via in-place write to corrected_out
  3. Redundant [BS*K, V] draft_logz scan during accept sampling by computing exact FP32 draft_logz & draft_is_nan in the SAME single pass!

CUDA-Graph safe: takes a 1-element GPU int64 `seed_buf` incremented once per replay in `stage_sampling_params()`.
Exact sampling distribution: identical Gumbel-max / exponential race `exp(s - max) / Exp(1)` as stock `SampleStepTokens`,
matching `torch.softmax(logits / T)` exactly (greedy rows use `denom = 1.0`).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK_V = 1024
_IDX_SENTINEL = tl.constexpr(2147483647)


@triton.jit
def _fused_markov_add_sample_partial_kernel(
    base_ptr,          # [bs, V] BF16/FP16 (strided view of base_logits[:, k, :])
    bias_ptr,          # [bs, V] BF16/FP16 (contiguous output of markov_w2)
    out_ptr,           # [bs, V] BF16/FP16 (strided view of corrected_out[:, k, :])
    temps_ptr,         # [bs] FP32
    greedy_ptr,        # [bs] int32/bool
    seed_ptr,          # [1] int64 (mutable GPU counter for CUDA-graph safety)
    tile_max_ptr,      # [bs, n_tiles] FP32
    tile_sum_ptr,      # [bs, n_tiles] FP32
    tile_nan_ptr,      # [bs, n_tiles] int32
    partial_key_ptr,   # [bs, n_tiles] FP32
    partial_idx_ptr,   # [bs, n_tiles] int32
    step_salt,         # int32 (step_idx * 1000003)
    V,
    stride_base_row,
    stride_bias_row,
    stride_out_row,
    n_tiles,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    offs = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < V

    base_raw = tl.load(base_ptr + row * stride_base_row + offs, mask=mask, other=0.0)
    bias_raw = tl.load(bias_ptr + row * stride_bias_row + offs, mask=mask, other=0.0)
    # Match PyTorch BF16 add semantics before storing to corrected_out
    sum_out = (base_raw + bias_raw).to(base_raw.dtype)
    tl.store(out_ptr + row * stride_out_row + offs, sum_out, mask=mask)

    val = sum_out.to(tl.float32)
    has_nan = tl.sum(tl.where(mask & (val != val), 1, 0), axis=0)

    temp = tl.load(temps_ptr + row)
    s = tl.where(mask, val / temp, float("-inf"))
    tile_max = tl.max(s, axis=0)
    # Guard against all -inf tile
    safe_max = tl.where(tile_max == float("-inf"), 0.0, tile_max)
    exp_s = tl.where(mask, tl.exp(s - safe_max), 0.0)
    tile_sum = tl.sum(exp_s, axis=0)

    greedy = tl.load(greedy_ptr + row) != 0
    # In-register Philox uniform -> Exp(1) noise = -log(u), u in (0, 1]
    seed_val = (tl.load(seed_ptr).to(tl.int32) + step_salt + row * 196613)
    u = tl.rand(seed_val, offs)
    # Clamp u away from 0 to avoid log(0)=inf; tl.rand returns [0, 1)
    exp_noise = -tl.log(tl.maximum(1.0 - u, 1.1920929e-7))
    denom = tl.where(greedy, 1.0, exp_noise)

    key = tl.where(mask, exp_s / denom, -1.0)
    tile_best = tl.max(key, axis=0)
    idx = tl.where(key == tile_best, offs, _IDX_SENTINEL)

    tl.store(tile_max_ptr + row * n_tiles + tile, tile_max)
    tl.store(tile_sum_ptr + row * n_tiles + tile, tile_sum)
    tl.store(tile_nan_ptr + row * n_tiles + tile, has_nan.to(tl.int32))
    tl.store(partial_key_ptr + row * n_tiles + tile, tile_best)
    tl.store(partial_idx_ptr + row * n_tiles + tile, tl.min(idx, axis=0))


@triton.jit
def _fused_markov_combine_kernel(
    out_logits_ptr,    # [bs, V] BF16/FP16 (to read winning cand logit!)
    temps_ptr,         # [bs] FP32
    tile_max_ptr,
    tile_sum_ptr,
    tile_nan_ptr,
    partial_key_ptr,
    partial_idx_ptr,
    next_tokens_ptr,   # [bs] int64 (contiguous for next step embedding lookup)
    out_tok_2d_ptr,    # [bs, gamma] int64 slice at column k
    logz_out_ptr,      # [bs, gamma] FP32 slice at column k
    nan_out_ptr,       # [bs, gamma] int32 slice at column k
    qcand_out_ptr,     # [bs, gamma] FP32 slice at column k
    stride_logits_row,
    stride_tok_row,
    stride_logz_row,
    n_tiles,
    BLOCK_TILES: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_TILES)
    mask = offs < n_tiles

    tile_max = tl.load(tile_max_ptr + row * n_tiles + offs, mask=mask, other=float("-inf"))
    tile_sum = tl.load(tile_sum_ptr + row * n_tiles + offs, mask=mask, other=0.0)
    tile_nan = tl.load(tile_nan_ptr + row * n_tiles + offs, mask=mask, other=0)
    keys = tl.load(partial_key_ptr + row * n_tiles + offs, mask=mask, other=-1.0)
    idxs = tl.load(partial_idx_ptr + row * n_tiles + offs, mask=mask, other=_IDX_SENTINEL)

    global_max = tl.max(tile_max, axis=0)
    safe_gmax = tl.where(global_max == float("-inf"), 0.0, global_max)
    scale = tl.where(mask & (tile_max != float("-inf")), tl.exp(tile_max - safe_gmax), 0.0)

    total_sum = tl.sum(tile_sum * scale, axis=0)
    any_nan = tl.sum(tile_nan, axis=0) > 0
    is_bad = any_nan | (global_max == float("-inf")) | (total_sum <= 0.0) | (total_sum != total_sum)
    logz = tl.where(is_bad, 0.0, safe_gmax + tl.log(tl.maximum(total_sum, 1e-38)))

    rescaled = tl.where(mask, keys * scale, -1.0)
    best = tl.max(rescaled, axis=0)
    cand = tl.where(rescaled == best, idxs, _IDX_SENTINEL)
    next_token = tl.min(cand, axis=0)
    next_token = tl.where(next_token == _IDX_SENTINEL, 0, next_token)

    # Exact q(next_token) in 1 scalar load (avoids scanning [BS*K, V] in accept sampling!)
    temp = tl.load(temps_ptr + row)
    cand_logit = tl.load(out_logits_ptr + row * stride_logits_row + next_token).to(tl.float32)
    qcand = tl.where(is_bad, 0.0, tl.exp(cand_logit / temp - logz))

    nt64 = next_token.to(tl.int64)
    tl.store(next_tokens_ptr + row, nt64)
    tl.store(out_tok_2d_ptr + row * stride_tok_row, nt64)
    tl.store(logz_out_ptr + row * stride_logz_row, logz)
    tl.store(nan_out_ptr + row * stride_logz_row, tl.where(is_bad, 1, 0).to(tl.int32))
    tl.store(qcand_out_ptr + row * stride_logz_row, qcand)


class FusedMarkovScratch:
    """Pre-allocated static scratch buffers for zero-alloc CUDA-graph replay."""

    def __init__(self, max_bs: int, vocab: int, device: torch.device):
        self.max_bs = int(max_bs)
        self.vocab = int(vocab)
        self.n_tiles = triton.cdiv(self.vocab, _BLOCK_V)
        self.block_tiles = triton.next_power_of_2(self.n_tiles)
        self.tile_max = torch.empty((self.max_bs, self.n_tiles), dtype=torch.float32, device=device)
        self.tile_sum = torch.empty((self.max_bs, self.n_tiles), dtype=torch.float32, device=device)
        self.tile_nan = torch.empty((self.max_bs, self.n_tiles), dtype=torch.int32, device=device)
        self.partial_key = torch.empty((self.max_bs, self.n_tiles), dtype=torch.float32, device=device)
        self.partial_idx = torch.empty((self.max_bs, self.n_tiles), dtype=torch.int32, device=device)
        self.step_tokens = torch.empty((self.max_bs,), dtype=torch.int64, device=device)
        self.seed_buf = torch.tensor([1234567], dtype=torch.int64, device=device)
        self.greedy_i32 = torch.ones((self.max_bs,), dtype=torch.int32, device=device)
        self._gemm_scratch = None
        try:
            try:
                from sglang.srt.speculative.ee_gb10_draft_opt import FusedMarkovGemmScratch
            except ImportError:
                from ee_gb10_draft_opt import FusedMarkovGemmScratch
            self._gemm_scratch = FusedMarkovGemmScratch(self.max_bs, self.vocab, device, block_n=128)
            self._gemm_scratch.seed_buf = self.seed_buf
        except Exception:
            self._gemm_scratch = None


def fused_markov_sample_block(
    *,
    markov_head,
    base_logits: torch.Tensor,      # [bs, gamma, V] BF16/FP16
    first_prev_tokens: torch.Tensor,# [bs] int64
    temperatures: torch.Tensor,     # [bs] FP32
    greedy_i32: torch.Tensor,       # [bs] int32
    corrected_out: torch.Tensor,    # [bs, gamma, V] BF16/FP16 (in-place destination)
    draft_logz_out: torch.Tensor,   # [bs, gamma] FP32 (in-place destination)
    draft_nan_out: torch.Tensor,    # [bs, gamma] int32 (in-place destination)
    draft_qcand_out: torch.Tensor,  # [bs, gamma] FP32 (in-place destination)
    out_tokens_2d: torch.Tensor,    # [bs, gamma] int64 (in-place destination)
    scratch: FusedMarkovScratch,
) -> torch.Tensor:
    bs, gamma, V = base_logits.shape
    # Fast single-pass fused INT4-G64 Markov GEMM + Add + Softmax + Gumbel dispatch (OPT-009)!
    w2_mod = getattr(markov_head, "markov_w2", None)
    if (
        w2_mod is not None
        and hasattr(w2_mod, "w_packed")
        and getattr(scratch, "_gemm_scratch", None) is not None
        and bs <= 32
    ):
        try:
            from sglang.srt.speculative.ee_gb10_draft_opt import fused_int4_markov_sample_block
        except ImportError:
            from ee_gb10_draft_opt import fused_int4_markov_sample_block
        return fused_int4_markov_sample_block(
            markov_head=markov_head,
            base_logits=base_logits,
            first_prev_tokens=first_prev_tokens,
            temperatures=temperatures,
            greedy_i32=greedy_i32,
            corrected_out=corrected_out,
            draft_logz_out=draft_logz_out,
            draft_nan_out=draft_nan_out,
            draft_qcand_out=draft_qcand_out,
            out_tokens_2d=out_tokens_2d,
            scratch=scratch._gemm_scratch,
        )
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

    for k in range(gamma):
        bias = markov_head.compute_step_bias(prev, None)
        base_k = base_logits[:, k, :]
        out_k = corrected_out[:, k, :]
        _fused_markov_add_sample_partial_kernel[(bs, n_tiles)](
            base_k,
            bias,
            out_k,
            temperatures,
            greedy_i32,
            seed_buf,
            tile_max,
            tile_sum,
            tile_nan,
            partial_key,
            partial_idx,
            k * 1000003,
            V,
            base_k.stride(0),
            bias.stride(0),
            out_k.stride(0),
            n_tiles,
            BLOCK_V=_BLOCK_V,
        )
        _fused_markov_combine_kernel[(bs,)](
            out_k,
            temperatures,
            tile_max,
            tile_sum,
            tile_nan,
            partial_key,
            partial_idx,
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
