"""
Zero-Sync CUDA-Graph-Compatible Row-Wise SWA-512 Verify Runtime for Stage A.

Slices directly from the already-translated SWA `kv_indices` buffer produced by
`DFlashVerifyInput.generate_attn_arg_prefill` + `translate_loc_from_full_to_swa`,
so it works identically with any KV pool / unified SWA allocator, zero `.tolist()` syncs,
and full CUDA-Graph capture & replay support!
"""
from __future__ import annotations

from functools import partial
import torch
import triton
import triton.language as tl
from flashinfer import BatchDecodeWithPagedKVCacheWrapper

try:
    from sglang.srt.layers.attention.flashinfer_backend import fast_decode_plan as _fast_decode_plan
except Exception:
    _fast_decode_plan = None


@triton.jit
def _slice_rw_swa_indices_kernel(
    src_indices_ptr,       # [total_src] int32 (already translated SWA pool locations!)
    src_indptr_ptr,        # [bs + 1] int32
    row_out_indptr_ptr,    # [bs * W + 1] int32
    out_indices_ptr,       # [max_out] int32
    W,
    WIN_CAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // W
    j = row - b * W
    src_start = tl.load(src_indptr_ptr + b)
    src_end = tl.load(src_indptr_ptr + b + 1)
    src_len = src_end - src_start
    # Query j attends to keys ending at src_len - (W - 1 - j), capped to WIN_CAP (512)
    q_end = src_len - (W - 1 - j)
    q_len = tl.minimum(q_end, WIN_CAP)
    q_start = q_end - q_len
    out_off = tl.load(row_out_indptr_ptr + row)

    offs = tl.arange(0, BLOCK)
    mask = offs < q_len
    val = tl.load(src_indices_ptr + src_start + q_start + offs, mask=mask, other=0)
    tl.store(out_indices_ptr + out_off + offs, val, mask=mask)


class RowWiseSwaVerifyManager:
    """Manages shared 128 MiB workspace + per-bs CUDA-graph wrappers + eager wrapper for SWA-512."""

    def __init__(self, device: torch.device, window_size: int = 511):
        self.device = device
        self.window_size = int(window_size)
        self.win_cap = self.window_size + 1  # 512 keys inclusive
        self.block_size = triton.next_power_of_2(self.win_cap)
        self.ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        self.eager_wrapper = BatchDecodeWithPagedKVCacheWrapper(
            self.ws, "NHD", use_tensor_cores=True, backend="fa2"
        )
        self.cg_entries: dict[tuple[int, int], dict] = {}
        self.active_wrapper = None

    def _get_cg_entry(self, bs: int, W: int) -> dict:
        key = (bs, W)
        entry = self.cg_entries.get(key)
        if entry is None:
            n_rows = bs * W
            max_idx = n_rows * self.win_cap + 256
            indptr_buf = torch.zeros(n_rows + 1, dtype=torch.int32, device=self.device)
            indices_buf = torch.zeros(max_idx, dtype=torch.int32, device=self.device)
            # Separate staging buffer so FlashInfer plan()'s copy into indices_buf never self-aliases
            stage_buf = torch.zeros(max_idx, dtype=torch.int32, device=self.device)
            last_buf = torch.ones(n_rows, dtype=torch.int32, device=self.device)
            wrapper = BatchDecodeWithPagedKVCacheWrapper(
                self.ws,
                "NHD",
                use_tensor_cores=True,
                backend="fa2",
                use_cuda_graph=True,
                paged_kv_indptr_buffer=indptr_buf,
                paged_kv_indices_buffer=indices_buf,
                paged_kv_last_page_len_buffer=last_buf,
            )
            entry = {
                "wrapper": wrapper,
                "indptr_buf": indptr_buf,
                "indices_buf": indices_buf,
                "stage_buf": stage_buf,
                "last_buf": last_buf,
                "last_cpu": torch.ones(n_rows, dtype=torch.int32),
                "fast_plan": None,
            }
            self.cg_entries[key] = entry
        return entry

    def plan_from_translated(
        self,
        *,
        src_indices: torch.Tensor,
        src_indptr: torch.Tensor,
        live_seq_lens_cpu: torch.Tensor | None,
        W: int,
        bs: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        q_dtype: torch.dtype,
        kv_dtype: torch.dtype,
        use_cuda_graph: bool,
    ):
        n_rows = bs * W
        if live_seq_lens_cpu is not None:
            pref = live_seq_lens_cpu[:bs].to(torch.int32)
            src_len_cpu = torch.clamp(pref, max=self.window_size) + W
        else:
            s_cpu = src_indptr[: bs + 1].to("cpu", dtype=torch.int32)
            src_len_cpu = s_cpu[1:] - s_cpu[:-1]

        j_off = torch.arange(W, dtype=torch.int32)
        q_end = (src_len_cpu[:, None] - (W - 1 - j_off[None, :])).reshape(n_rows)
        q_len_cpu = torch.clamp(q_end, min=1, max=self.win_cap)
        indptr_cpu = torch.zeros(n_rows + 1, dtype=torch.int32)
        indptr_cpu[1:] = torch.cumsum(q_len_cpu, dim=0)
        total = int(indptr_cpu[-1].item())

        if use_cuda_graph:
            entry = self._get_cg_entry(bs, W)
            entry["indptr_buf"].copy_(indptr_cpu, non_blocking=True)
            wrapper = entry["wrapper"]
            if entry["fast_plan"] is not None:
                # fast_decode_plan does NOT copy indices into _paged_kv_indices_buf in CG mode;
                # write directly into entry["indices_buf"] in-place!
                _slice_rw_swa_indices_kernel[(n_rows,)](
                    src_indices,
                    src_indptr,
                    entry["indptr_buf"],
                    entry["indices_buf"],
                    W,
                    WIN_CAP=self.win_cap,
                    BLOCK=self.block_size,
                )
                entry["fast_plan"](
                    entry["indptr_buf"],
                    entry["indices_buf"][:total],
                    entry["last_buf"],
                    num_qo_heads,
                    num_kv_heads,
                    head_dim,
                    1,
                    data_type=kv_dtype,
                    q_data_type=q_dtype,
                    non_blocking=True,
                    disable_split_kv=False,
                    global_override_indptr_cpu=indptr_cpu,
                )
            else:
                _slice_rw_swa_indices_kernel[(n_rows,)](
                    src_indices,
                    src_indptr,
                    entry["indptr_buf"],
                    entry["stage_buf"],
                    W,
                    WIN_CAP=self.win_cap,
                    BLOCK=self.block_size,
                )
                wrapper.plan(
                    indptr_cpu,
                    entry["stage_buf"][:total],
                    entry["last_cpu"],
                    num_qo_heads,
                    num_kv_heads,
                    head_dim,
                    1,
                    q_data_type=q_dtype,
                    kv_data_type=kv_dtype,
                    non_blocking=True,
                )
                if _fast_decode_plan is not None and getattr(wrapper, "_cached_module", None) is not None:
                    entry["fast_plan"] = partial(_fast_decode_plan, wrapper)
        else:
            indptr_gpu = indptr_cpu.to(self.device, non_blocking=True)
            out_indices = torch.empty(max(total, 1), dtype=torch.int32, device=self.device)
            _slice_rw_swa_indices_kernel[(n_rows,)](
                src_indices,
                src_indptr,
                indptr_gpu,
                out_indices,
                W,
                WIN_CAP=self.win_cap,
                BLOCK=self.block_size,
            )
            wrapper = self.eager_wrapper
            wrapper.plan(
                indptr_cpu,
                out_indices,
                torch.ones(n_rows, dtype=torch.int32),
                num_qo_heads,
                num_kv_heads,
                head_dim,
                1,
                q_data_type=q_dtype,
                kv_data_type=kv_dtype,
                non_blocking=True,
            )

        self.active_wrapper = wrapper
        return wrapper

    def run(self, q: torch.Tensor, kv_cache, layer) -> torch.Tensor:
        q3 = q.view(-1, layer.tp_q_head_num, layer.head_dim)
        o = self.active_wrapper.forward(
            q3,
            kv_cache,
            sm_scale=layer.scaling,
            logits_soft_cap=layer.logit_cap,
            k_scale=layer.k_scale_float,
            v_scale=layer.v_scale_float,
        )
        return o.view(-1, layer.tp_q_head_num * layer.head_dim)
