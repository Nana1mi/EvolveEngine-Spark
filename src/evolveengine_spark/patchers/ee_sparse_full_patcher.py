"""
Modular overlay patcher for GB10 Phase B5/B6/B7 Joint Block-Sparse Mixed-Precision INT4 Full Attention
with Zero-Overhead Dual-Variant CUDA-Graph Short-Context Dense Bypass (`seq_len <= budget_tok`).

Apply AFTER `apply_int4_full_kv_patch` (and `apply_dynamic_k_patch` when enabled).
When `EE_SPARSE_BUDGET > 0`:
  1. Attaches `GB10SparseInt4Coordinator` to `GB10MixedInt4FullAttnManager` (7 Full layers only; 21 SWA layers untouched).
  2. Hooks `mark_extend_dirty` (`extend_len > 16` guard), `sync_all_layers_before_step` (RadixCache LRU summary cache
     + instant `0.001 ms` short-context bypass), and `forward_sparse_mixed` (for both `TARGET_VERIFY` and `DECODE`).
  3. When `EE_SPARSE_SHORT_BYPASS=1` (default), extends `decode_cuda_graph_runner.py` on the Target worker to capture
     both sparse (`w{W}_s`) and exact-dense (`w{W}_d`) CUDA Graphs per width, dispatching purely on host `seq_lens_cpu`
     with 0.000 ms GPU overhead and bit-exact dense parity (`rel_l2 = 0.000000`) whenever `max_seq_len <= bypass_thresh`.
"""
from __future__ import annotations

import re
from pathlib import Path


def _replace_once(txt: str, old: str, new: str, label: str) -> str:
    c = txt.count(old)
    assert c == 1, f"[sparse_full:{label}] expected 1 match, got {c}"
    return txt.replace(old, new, 1)


def _write_checked(path: Path, txt: str) -> None:
    compile(txt, str(path), "exec")
    path.unlink()
    path.write_text(txt, encoding="utf-8")


def apply_sparse_full_kv_patch(pkg: Path) -> None:
    # ------------------------------------------------------------------
    # 1. flashinfer_backend.py: attach coordinator, extend guard, step sync, sparse dispatch
    # ------------------------------------------------------------------
    fb = pkg / "srt/layers/attention/flashinfer_backend.py"
    fbt = fb.read_text(encoding="utf-8")

    # 1a. Attach GB10SparseInt4Coordinator right after GB10MixedInt4FullAttnManager(...)
    m_mgr = re.search(
        r"(            if getattr\(fp, '_ee_mixed_exact', False\):\n"
        r"                from sglang\.srt\.speculative\.ee_gb10_mixed_full_kv import GB10MixedInt4FullAttnManager\n"
        r"                mgr = GB10MixedInt4FullAttnManager\([^\n]+\)\n)",
        fbt,
    )
    assert m_mgr is not None, "[sparse_full:fb.mgr] could not find GB10MixedInt4FullAttnManager anchor"
    old_mgr = m_mgr.group(1)
    new_mgr = old_mgr + (
        "                import os as _sp_os\n"
        "                if int(_sp_os.environ.get('EE_SPARSE_BUDGET', '0') or '0') > 0:\n"
        "                    from sglang.srt.speculative.ee_gb10_sparse_int4_attn import GB10SparseInt4Coordinator\n"
        "                    mgr._sparse_coord = GB10SparseInt4Coordinator(device, group_size=g, sink_tokens=fp.sink_tokens, recent_tokens=fp.recent_tokens)\n"
    )
    fbt = _replace_once(fbt, old_mgr, new_mgr, "fb.attach_coord")

    # 1b. Mark extend dirty (with >16-token RadixCache hot-hit guard)
    old_prep_ret = (
        "        fm = forward_batch.forward_mode\n"
        "        if not (fm.is_target_verify() or fm.is_decode_or_idle()):\n"
        "            return\n"
    )
    new_prep_ret = (
        "        fm = forward_batch.forward_mode\n"
        "        if not (fm.is_target_verify() or fm.is_decode_or_idle()):\n"
        "            if (not in_capture) and fm.is_extend():\n"
        "                _mgr_e = self._ee_get_int4_mgr(forward_batch.req_pool_indices.device)\n"
        "                _sc_e = getattr(_mgr_e, '_sparse_coord', None)\n"
        "                if _sc_e is not None and _sc_e.enabled:\n"
        "                    _el_cpu = getattr(forward_batch, 'extend_seq_lens_cpu', None)\n"
        "                    if _el_cpu is None and getattr(forward_batch, 'extend_seq_lens', None) is not None:\n"
        "                        _el_cpu = forward_batch.extend_seq_lens.tolist()\n"
        "                    _sc_e.mark_extend_dirty(forward_batch.req_pool_indices.tolist(), _el_cpu)\n"
        "            return\n"
    )
    fbt = _replace_once(fbt, old_prep_ret, new_prep_ret, "fb.mark_extend_dirty")

    # 1c. Sync summaries before step (short-circuits in 0.001ms when max_seq_len <= bypass_thresh!)
    old_prep_end = "        mgr.prepare_worklist(sl_list, bs)\n"
    new_prep_end = (
        "        mgr.prepare_worklist(sl_list, bs)\n"
        "        _sc_v = getattr(mgr, '_sparse_coord', None)\n"
        "        if _sc_v is not None and _sc_v.enabled:\n"
        "            if in_capture:\n"
        "                _sc_v.ensure_alloc()\n"
        "            elif fm.is_target_verify() or fm.is_decode():\n"
        "                _rslots = forward_batch.req_pool_indices[:bs].tolist()\n"
        "                _sc_v.sync_all_layers_before_step(fp, self.req_to_token_pool.req_to_token, sl_list, _rslots, bs)\n"
    )
    fbt = _replace_once(fbt, old_prep_end, new_prep_end, "fb.sync_before_step")

    # 1d. Dispatch TARGET_VERIFY 7-tuple Mixed INT4 -> forward_sparse_mixed
    old_fwd_v = (
        "                    if len(kv_cache) == 7:\n"
        "                        return _imgr.forward_mixed(\n"
        "                            q, *kv_cache,\n"
        "                            self.req_to_token_pool.req_to_token, forward_batch.req_pool_indices, _ibs, _iql, layer.scaling,\n"
        "                        )\n"
    )
    new_fwd_v = (
        "                    if len(kv_cache) == 7:\n"
        "                        _sc_f = getattr(_imgr, '_sparse_coord', None)\n"
        "                        if _sc_f is not None and _sc_f.enabled:\n"
        "                            _fl_idx = {3: 0, 7: 1, 11: 2, 15: 3, 19: 4, 23: 5, 27: 6}[int(layer.layer_id)]\n"
        "                            return _sc_f.forward_sparse_mixed(\n"
        "                                _imgr, _fl_idx, q, *kv_cache,\n"
        "                                self.req_to_token_pool.req_to_token, forward_batch.req_pool_indices, _ibs, _iql, layer.scaling,\n"
        "                            )\n"
        "                        return _imgr.forward_mixed(\n"
        "                            q, *kv_cache,\n"
        "                            self.req_to_token_pool.req_to_token, forward_batch.req_pool_indices, _ibs, _iql, layer.scaling,\n"
        "                        )\n"
    )
    fbt = _replace_once(fbt, old_fwd_v, new_fwd_v, "fb.forward_verify_sparse")

    # 1e. Dispatch DECODE (K=0 / non-spec) 7-tuple Mixed INT4 -> forward_sparse_mixed
    old_fwd_d = (
        "            if len(kv_cache) == 7:\n"
        "                return _imgr.forward_mixed(\n"
        "                    q, *kv_cache,\n"
        "                    self.req_to_token_pool.req_to_token, forward_batch.req_pool_indices, forward_batch.batch_size, 1, layer.scaling,\n"
        "                )\n"
    )
    new_fwd_d = (
        "            if len(kv_cache) == 7:\n"
        "                _sc_d = getattr(_imgr, '_sparse_coord', None)\n"
        "                if _sc_d is not None and _sc_d.enabled:\n"
        "                    _fl_idx = {3: 0, 7: 1, 11: 2, 15: 3, 19: 4, 23: 5, 27: 6}[int(layer.layer_id)]\n"
        "                    return _sc_d.forward_sparse_mixed(\n"
        "                        _imgr, _fl_idx, q, *kv_cache,\n"
        "                        self.req_to_token_pool.req_to_token, forward_batch.req_pool_indices, forward_batch.batch_size, 1, layer.scaling,\n"
        "                    )\n"
        "                return _imgr.forward_mixed(\n"
        "                    q, *kv_cache,\n"
        "                    self.req_to_token_pool.req_to_token, forward_batch.req_pool_indices, forward_batch.batch_size, 1, layer.scaling,\n"
        "                )\n"
    )
    fbt = _replace_once(fbt, old_fwd_d, new_fwd_d, "fb.forward_decode_sparse")
    _write_checked(fb, fbt)

    # ------------------------------------------------------------------
    # 2. decode_cuda_graph_runner.py: Zero-Overhead Dual-Variant (Sparse + Exact Dense) CUDA Graph Bypass!
    # ------------------------------------------------------------------
    cg = pkg / "srt/model_executor/runner/decode_cuda_graph_runner.py"
    if not cg.exists():
        return
    cgt = cg.read_text(encoding="utf-8")
    if "_ee_dynk_widths" not in cgt:
        # Non-Dynamic-K runner (not patched by ee_dynamic_k_patcher): skip dual-graph patch safely
        return

    cgt = _replace_once(
        cgt,
        "        self._ee_dynk_widths = None\n",
        (
            "        self._ee_dynk_widths = None\n"
            "        self._ee_sparse_dual_cg = False\n"
        ),
        "cg.init_sparse_dual",
    )
    cgt = _replace_once(
        cgt,
        "            self._ee_dynk_widths = _ws\n",
        (
            "            self._ee_dynk_widths = _ws\n"
            "            import os as _sp_cg_os\n"
            "            if (not model_runner.is_draft_worker) and int(_sp_cg_os.environ.get('EE_SPARSE_BUDGET', '0') or '0') > 0 and _sp_cg_os.environ.get('EE_SPARSE_SHORT_BYPASS', '1') != '0':\n"
            "                self._ee_sparse_dual_cg = True\n"
        ),
        "cg.enable_sparse_dual",
    )
    cgt = _replace_once(
        cgt,
        (
            "    def _resolve_lora_variant(self, forward_batch: ForwardBatch):\n"
            "        if getattr(self, '_ee_dynk_widths', None) is not None:\n"
            "            return f'w{self._ee_get_batch_width(forward_batch)}'\n"
        ),
        (
            "    def _ee_use_sparse_dense_bypass(self, forward_batch: ForwardBatch) -> bool:\n"
            "        _ab = getattr(self.model_runner, 'attn_backend', None)\n"
            "        _im = getattr(_ab, '_ee_int4_full_mgr', None) if _ab is not None else None\n"
            "        _sc = getattr(_im, '_sparse_coord', None) if _im is not None else None\n"
            "        if _sc is None or (not _sc.enabled):\n"
            "            return True\n"
            "        _sc._poll_ctrl_file()\n"
            "        if _sc._force_dense:\n"
            "            return True\n"
            "        if not _sc.short_bypass:\n"
            "            return False\n"
            "        if forward_batch.forward_mode.is_idle():\n"
            "            return True\n"
            "        _rbs = int(forward_batch.batch_size)\n"
            "        _si = forward_batch.spec_info\n"
            "        if _si is not None and getattr(_si, 'live_seq_lens_cpu', None) is not None:\n"
            "            _sl = _si.live_seq_lens_cpu[:_rbs]\n"
            "        elif forward_batch.seq_lens_cpu is not None:\n"
            "            _sl = forward_batch.seq_lens_cpu[:_rbs].tolist()\n"
            "        else:\n"
            "            _sl = forward_batch.seq_lens[:_rbs].cpu().tolist()\n"
            "        return _sc.should_bypass_dense(_sl, len(_sl))\n"
            "\n"
            "    def _resolve_lora_variant(self, forward_batch: ForwardBatch):\n"
            "        if getattr(self, '_ee_dynk_widths', None) is not None:\n"
            "            _w = self._ee_get_batch_width(forward_batch)\n"
            "            if getattr(self, '_ee_sparse_dual_cg', False):\n"
            "                return f\"w{_w}_{'d' if self._ee_use_sparse_dense_bypass(forward_batch) else 's'}\"\n"
            "            return f'w{_w}'\n"
        ),
        "cg.resolve_sparse_dual",
    )
    cgt = _replace_once(
        cgt,
        (
            "        if getattr(self, '_ee_dynk_widths', None) is not None:\n"
            "            lora_variants = [(f'w{_w}', int(_w)) for _w in self._ee_dynk_widths]\n"
        ),
        (
            "        if getattr(self, '_ee_dynk_widths', None) is not None:\n"
            "            if getattr(self, '_ee_sparse_dual_cg', False):\n"
            "                lora_variants = [(f'w{_w}_s', (int(_w), False)) for _w in self._ee_dynk_widths] + [(f'w{_w}_d', (int(_w), True)) for _w in self._ee_dynk_widths]\n"
            "            else:\n"
            "                lora_variants = [(f'w{_w}', int(_w)) for _w in self._ee_dynk_widths]\n"
        ),
        "cg.cap_sparse_dual_list",
    )
    cgt = _replace_once(
        cgt,
        (
            "                if getattr(self, '_ee_dynk_widths', None) is not None:\n"
            "                    self.captured_req_width = int(_variant_has_lora)\n"
        ),
        (
            "                if getattr(self, '_ee_dynk_widths', None) is not None:\n"
            "                    if isinstance(_variant_has_lora, tuple):\n"
            "                        self.captured_req_width = int(_variant_has_lora[0])\n"
            "                        _ab_c = getattr(self.model_runner, 'attn_backend', None)\n"
            "                        if _ab_c is not None and hasattr(_ab_c, '_ee_get_int4_mgr'):\n"
            "                            _sc_c = getattr(_ab_c._ee_get_int4_mgr(self.device), '_sparse_coord', None)\n"
            "                            if _sc_c is not None:\n"
            "                                _sc_c._cg_force_dense = bool(_variant_has_lora[1])\n"
            "                    else:\n"
            "                        self.captured_req_width = int(_variant_has_lora)\n"
        ),
        "cg.cap_sparse_dual_set",
    )
    cgt = _replace_once(
        cgt,
        (
            "        if getattr(self, '_ee_dynk_widths', None) is not None:\n"
            "            self.captured_req_width = int(self._ee_max_req_width)\n"
        ),
        (
            "        if getattr(self, '_ee_dynk_widths', None) is not None:\n"
            "            self.captured_req_width = int(self._ee_max_req_width)\n"
            "            if getattr(self, '_ee_sparse_dual_cg', False):\n"
            "                _ab_r = getattr(self.model_runner, 'attn_backend', None)\n"
            "                _im_r = getattr(_ab_r, '_ee_int4_full_mgr', None) if _ab_r is not None else None\n"
            "                _sc_r = getattr(_im_r, '_sparse_coord', None) if _im_r is not None else None\n"
            "                if _sc_r is not None:\n"
            "                    _sc_r._cg_force_dense = False\n"
        ),
        "cg.cap_sparse_dual_restore",
    )
    _write_checked(cg, cgt)
