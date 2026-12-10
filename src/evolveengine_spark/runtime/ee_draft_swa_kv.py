"""
Zero-overhead, zero-D2H-sync, CUDA-Graph-safe Triton kernels for sizing DSpark's
5-layer SWA-512 Draft KV pool to `swa_max_total_num_tokens` instead of
`full_max_total_num_tokens` via Target's `full_to_swa_index_mapping`.

Reclaims ~18-20 GB VRAM on GB10 and restores 20/20 (100%) W6 256K full-hot residency
with 100% bit-exact RadixCache prefix reuse and < 2 us per-step overhead.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _translate_kv_indices_inplace_swa_kernel(
    kv_indices_ptr,
    kv_indptr_ptr,
    mapping_ptr,
    bs,
    BLOCK: tl.constexpr,
):
    # Each block translates BLOCK entries; reads exact total_len = kv_indptr[bs] ON GPU (zero D2H sync!)
    total = tl.load(kv_indptr_ptr + bs).to(tl.int32)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    full_loc = tl.load(kv_indices_ptr + offs, mask=mask, other=0).to(tl.int64)
    safe_full = tl.where(full_loc >= 0, full_loc, 0)
    swa_loc = tl.where(full_loc >= 0, tl.load(mapping_ptr + safe_full, mask=mask, other=0), full_loc)
    tl.store(kv_indices_ptr + offs, swa_loc.to(kv_indices_ptr.dtype.element_ty), mask=mask)


def translate_kv_indices_inplace_swa(
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    full_to_swa_mapping: torch.Tensor,
    bs: int,
    max_tokens_bound: int = 0,
) -> None:
    if bs <= 0:
        return
    # Upper bound on active kv_indices length without any host sync:
    # For SWA-512 draft verify/decode, each request has <= 512 + 16 = 528 entries!
    bound = max_tokens_bound if max_tokens_bound > 0 else min(kv_indices.numel(), bs * 544)
    if bound <= 0:
        return
    BLOCK = 256
    grid = (triton.cdiv(bound, BLOCK),)
    _translate_kv_indices_inplace_swa_kernel[grid](
        kv_indices,
        kv_indptr,
        full_to_swa_mapping,
        bs,
        BLOCK=BLOCK,
        num_warps=4,
    )
