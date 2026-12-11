"""
Modular overlay patcher for GB10 7-Layer 4-bit (Split-Half Asymmetric INT4 + FWHT-K) Full KV Cache,
with optional Mixed-Precision Exact BF16 Sink + Recent Sidecar (`OPT-011`: Sink-128 + Recent-256 + Body-INT4 G64).

ONLY converts the 7 Full Attention layers [3, 7, 11, 15, 19, 23, 27] inside SWAKVPool.full_kv_pool;
all 21 SWA-512 layers (and 5 Draft SWA layers) remain 100% untouched FP8!
Works for BOTH Stock C ordinary decode (enable_dspark=False) AND B2/B3/B4 DSpark (enable_dspark=True),
and composes cleanly with Dynamic K (q_len in 1..8)!
"""
from __future__ import annotations

from pathlib import Path


def _replace_once(txt: str, old: str, new: str, label: str) -> str:
    c = txt.count(old)
    assert c == 1, f"[int4_full:{label}] expected 1 match, got {c}"
    return txt.replace(old, new, 1)


def _write_checked(path: Path, txt: str) -> None:
    compile(txt, str(path), "exec")
    path.unlink()
    path.write_text(txt, encoding="utf-8")


def apply_int4_full_kv_patch(
    pkg: Path,
    *,
    group_size: int = 64,
    use_fwht_k: bool = True,
    max_work: int = 192,
    sink_tokens: int = 0,
    recent_tokens: int = 0,
) -> None:
    assert group_size in (32, 64), f"Unsupported group_size={group_size}"
    assert int(sink_tokens) >= 0 and int(recent_tokens) >= 0, (
        f"sink_tokens ({sink_tokens}) and recent_tokens ({recent_tokens}) must be >= 0"
    )
    bytes_per_tok_full = 512 + 32 * (128 // group_size)  # 576 (G=64) or 640 (G=32) vs 1024 FP8

    # 1. pool_configurator.py: reflect true INT4 Full KV per-token bytes (576 or 640 B/tok vs 1024 B/tok FP8!)
    pc = pkg / "srt/model_executor/pool_configurator.py"
    pct = pc.read_text(encoding="utf-8")
    pct = _replace_once(
        pct,
        (
            "            # Full layer per-token memory (bytes)\n"
            "            self._full_per_token = (\n"
            "                model_config.get_num_kv_heads(tp_size)\n"
            "                * (model_config.head_dim + model_config.v_head_dim)\n"
            "                * kv_size\n"
            "            )\n"
        ),
        (
            "            # Full layer per-token memory (bytes) — GB10 INT4 7L Full KV\n"
            "            self._full_per_token = (\n"
            "                model_config.get_num_kv_heads(tp_size)\n"
            "                * (model_config.head_dim + model_config.v_head_dim)\n"
            "                * kv_size\n"
            "            )\n"
            "            if (\n"
            "                model_config.get_num_kv_heads(tp_size) == 2\n"
            "                and model_config.head_dim == 256\n"
            "                and model_config.v_head_dim == 256\n"
            "            ):\n"
            f"                self._full_per_token = {int(bytes_per_tok_full)}\n"
        ),
        "pool_configurator.full_per_token",
    )
    _write_checked(pc, pct)

    # 2. swa_memory_pool.py: replace ONLY self.full_kv_pool with GB10Int4FullKVPool (21 SWA layers untouched!)
    smp = pkg / "srt/mem_cache/swa_memory_pool.py"
    smpt = smp.read_text(encoding="utf-8")
    smpt = _replace_once(
        smpt,
        (
            "        self.full_kv_pool = full_kv_pool_class(\n"
            "            size=size,\n"
            "            dtype=dtype,\n"
            "            layer_num=self.full_layer_nums,\n"
            "            **full_kv_pool_kwargs,\n"
            "        )\n"
        ),
        (
            "        if head_num == 2 and head_dim == 256:\n"
            "            import os as _ee_os\n"
            f"            _ee_sk = int(_ee_os.environ.get('EE_INT4_SINK_TOKENS') or '{int(sink_tokens)}')\n"
            f"            _ee_rc = int(_ee_os.environ.get('EE_INT4_RECENT_TOKENS') or '{int(recent_tokens)}')\n"
            "            if _ee_sk > 0 or _ee_rc > 0:\n"
            "                from sglang.srt.speculative.ee_gb10_mixed_full_kv import GB10MixedInt4FullKVPool\n"
            "                self.full_kv_pool = GB10MixedInt4FullKVPool(\n"
            "                    size=size,\n"
            "                    dtype=dtype,\n"
            "                    layer_num=self.full_layer_nums,\n"
            f"                    group_size={int(group_size)},\n"
            f"                    use_fwht_k={bool(use_fwht_k)},\n"
            "                    sink_tokens=_ee_sk,\n"
            "                    recent_tokens=_ee_rc,\n"
            "                    **full_kv_pool_kwargs,\n"
            "                )\n"
            "            else:\n"
            "                from sglang.srt.speculative.ee_gb10_int4_full_attn import GB10Int4FullKVPool\n"
            "                self.full_kv_pool = GB10Int4FullKVPool(\n"
            "                    size=size,\n"
            "                    dtype=dtype,\n"
            "                    layer_num=self.full_layer_nums,\n"
            f"                    group_size={int(group_size)},\n"
            f"                    use_fwht_k={bool(use_fwht_k)},\n"
            "                    **full_kv_pool_kwargs,\n"
            "                )\n"
            "        else:\n"
            "            self.full_kv_pool = full_kv_pool_class(\n"
            "                size=size,\n"
            "                dtype=dtype,\n"
            "                layer_num=self.full_layer_nums,\n"
            "                **full_kv_pool_kwargs,\n"
            "            )\n"
        ),
        "swa_memory_pool.full_kv_pool",
    )
    smpt = _replace_once(
        smpt,
        (
            "        return self.full_kv_pool.get_value_buffer(self.full_kv_pool.start_layer).shape[\n"
            "            -1\n"
            "        ]\n"
        ),
        (
            "        if getattr(self.full_kv_pool, '_ee_int4_mode', False):\n"
            "            return int(self.full_kv_pool.v_head_dim)\n"
            "        return self.full_kv_pool.get_value_buffer(self.full_kv_pool.start_layer).shape[\n"
            "            -1\n"
            "        ]\n"
        ),
        "swa_memory_pool.get_v_head_dim",
    )
    _write_checked(smp, smpt)

    # 3. flashinfer_backend.py: route ONLY Full layers (4-tuple kv_cache) to GB10 INT4 kernels
    #    across TARGET_VERIFY, DECODE, EXTEND (ragged+prefix merge_state), and EXTEND (non-ragged)!
    fb = pkg / "srt/layers/attention/flashinfer_backend.py"
    fbt = fb.read_text(encoding="utf-8")

    # 3a. Add _ee_prepare_int4_worklist helper method on FlashInferAttnBackend
    fbt = _replace_once(
        fbt,
        (
            "                dim=0,\n"
            "            ),\n"
            "        )\n"
            "\n"
            "    def init_forward_metadata_out_graph(\n"
        ),
        (
            "                dim=0,\n"
            "            ),\n"
            "        )\n"
            "\n"
            "    def _ee_get_int4_mgr(self, device):\n"
            "        mgr = getattr(self, '_ee_int4_full_mgr', None)\n"
            "        if mgr is None:\n"
            "            fp = getattr(self.token_to_kv_pool, 'full_kv_pool', None)\n"
            f"            g = int(getattr(fp, 'group_size', {int(group_size)}))\n"
            f"            fw = bool(getattr(fp, 'use_fwht_k', {bool(use_fwht_k)}))\n"
            "            if getattr(fp, '_ee_mixed_exact', False):\n"
            "                from sglang.srt.speculative.ee_gb10_mixed_full_kv import GB10MixedInt4FullAttnManager\n"
            f"                mgr = GB10MixedInt4FullAttnManager(device, max_bs=128, max_work={int(max_work)}, max_sp=32, group_size=g, use_fwht_k=fw, sink_tokens=fp.sink_tokens, recent_tokens=fp.recent_tokens)\n"
            "            else:\n"
            "                from sglang.srt.speculative.ee_gb10_int4_full_attn import GB10Int4FullAttnManager\n"
            f"                mgr = GB10Int4FullAttnManager(device, max_bs=128, max_work={int(max_work)}, max_sp=32, group_size=g, use_fwht_k=fw)\n"
            "            self._ee_int4_full_mgr = mgr\n"
            "        return mgr\n"
            "\n"
            "    def _ee_prepare_int4_worklist(self, forward_batch: ForwardBatch, in_capture: bool = False):\n"
            "        fp = getattr(self.token_to_kv_pool, 'full_kv_pool', None)\n"
            "        if not getattr(fp, '_ee_int4_mode', False):\n"
            "            return\n"
            "        if getattr(fp, '_ee_mixed_exact', False):\n"
            "            fp._cur_positions = forward_batch.positions\n"
            "        fm = forward_batch.forward_mode\n"
            "        if not (fm.is_target_verify() or fm.is_decode_or_idle()):\n"
            "            return\n"
            "        bs = int(forward_batch.batch_size)\n"
            "        mgr = self._ee_get_int4_mgr(forward_batch.req_pool_indices.device)\n"
            "        if in_capture or fm.is_idle():\n"
            "            sl_list = [1] * bs\n"
            "        else:\n"
            "            sl_cpu = forward_batch.seq_lens_cpu\n"
            "            if sl_cpu is None:\n"
            "                sl_cpu = forward_batch.seq_lens[:bs].cpu()\n"
            "            raw_bs = bs\n"
            "            si = forward_batch.spec_info\n"
            "            if si is not None and getattr(si, 'live_seq_lens_cpu', None) is not None:\n"
            "                raw_bs = min(bs, len(si.live_seq_lens_cpu))\n"
            "            sl_list = [int(x) for x in sl_cpu[:raw_bs].tolist()] + [0] * max(0, bs - raw_bs)\n"
            "        mgr.prepare_worklist(sl_list, bs)\n"
            "\n"
            "    def init_forward_metadata_out_graph(\n"
        ),
        "flashinfer.int4_helper",
    )

    # 3b. Call _ee_prepare_int4_worklist in init_forward_metadata_out_graph (capture & replay)
    fbt = _replace_once(
        fbt,
        "        if in_capture:\n            num_tokens = forward_batch.positions.numel()\n",
        (
            "        self._ee_prepare_int4_worklist(forward_batch, in_capture=in_capture)\n"
            "        if in_capture:\n"
            "            num_tokens = forward_batch.positions.numel()\n"
        ),
        "flashinfer.int4_prep_cg",
    )

    # 3c. Call _ee_prepare_int4_worklist in eager init_forward_metadata
    fbt = _replace_once(
        fbt,
        "        if forward_batch.forward_mode.is_decode_or_idle():\n",
        (
            "        self._ee_prepare_int4_worklist(forward_batch, in_capture=False)\n"
            "        if forward_batch.forward_mode.is_decode_or_idle():\n"
        ),
        "flashinfer.int4_prep_eager",
    )

    # 3d. Skip FlashInfer wrapper_paged.begin_forward on Full layers (wrapper_id==1) when INT4 Full is active
    #     (NOTE: wrapper_ragged.begin_forward already ran above this line so cold chunk-0 ragged still works!)
    fbt = _replace_once(
        fbt,
        "        wrapper_paged.begin_forward(\n",
        (
            "        if (\n"
            "            (not use_sliding_window_kv_pool)\n"
            "            and (not locals().get('use_draft_swa_mapping', False))\n"
            "            and getattr(getattr(getattr(self, '_swa_kv_pool', None), 'full_kv_pool', None), '_ee_int4_mode', False)\n"
            "        ):\n"
            "            wrapper_paged._ee_int4_verify_bs = int(bs)\n"
            "            wrapper_paged._ee_int4_verify_qlen = int(spec_info.draft_token_num) if (spec_info is not None and getattr(spec_info, 'draft_token_num', None)) else 0\n"
            "            return\n"
            "        wrapper_paged.begin_forward(\n"
        ),
        "flashinfer.int4_skip_prefill_plan",
    )

    # 3e. Skip FlashInfer decode wrapper.begin_forward on Full layers (wrapper_id==1) when INT4 Full is active
    old_dec_bf = "        if wrapper_uses_fast_decode_plan:\n"
    fbt = _replace_once(
        fbt,
        old_dec_bf,
        (
            "        if (\n"
            "            (not use_sliding_window_kv_pool)\n"
            "            and getattr(getattr(getattr(self, '_swa_kv_pool', None), 'full_kv_pool', None), '_ee_int4_mode', False)\n"
            "        ):\n"
            "            return\n"
            + old_dec_bf
        ),
        "flashinfer.int4_skip_decode_plan",
    )

    # 3f. In forward_extend (non-ragged branch): dispatch 4/7-tuple INT4 Full KV to Verify or Causal Extend!
    old_ext_nr = "            o = prefill_wrapper_paged.forward(\n"
    fbt = _replace_once(
        fbt,
        old_ext_nr,
        (
            "            if isinstance(kv_cache, tuple) and len(kv_cache) in (4, 7):\n"
            "                if forward_batch.forward_mode.is_target_verify():\n"
            "                    _imgr = self._ee_get_int4_mgr(q.device)\n"
            "                    _ibs = int(getattr(prefill_wrapper_paged, '_ee_int4_verify_bs', forward_batch.batch_size))\n"
            "                    _iql = int(getattr(prefill_wrapper_paged, '_ee_int4_verify_qlen', 0) or (forward_batch.spec_info.draft_token_num if forward_batch.spec_info is not None else 1))\n"
            "                    if len(kv_cache) == 7:\n"
            "                        return _imgr.forward_mixed(\n"
            "                            q, *kv_cache,\n"
            "                            self.req_to_token_pool.req_to_token, forward_batch.req_pool_indices, _ibs, _iql, layer.scaling,\n"
            "                        )\n"
            "                    return _imgr.forward(\n"
            "                        q, *kv_cache, self.req_to_token_pool.req_to_token,\n"
            "                        forward_batch.req_pool_indices, _ibs, _iql, layer.scaling,\n"
            "                    )\n"
            "                else:\n"
            "                    from sglang.srt.speculative.ee_gb10_int4_full_attn import gb10_int4_varlen_extend\n"
            "                    _fp = self.token_to_kv_pool.full_kv_pool\n"
            "                    _ext_l = forward_batch.extend_seq_lens.to(torch.int32)\n"
            "                    _qoi = torch.nn.functional.pad(_ext_l.cumsum(0, dtype=torch.int32), (1, 0))\n"
            "                    _pref_l = forward_batch.extend_prefix_lens.to(torch.int32) if forward_batch.extend_prefix_lens is not None else torch.zeros_like(_ext_l)\n"
            "                    _max_e = max(forward_batch.extend_seq_lens_cpu) if forward_batch.extend_seq_lens_cpu else int(_ext_l.max().item())\n"
            "                    _o4 = gb10_int4_varlen_extend(\n"
            "                        q, kv_cache[:4], self.req_to_token_pool.req_to_token, forward_batch.req_pool_indices,\n"
            "                        _qoi, _pref_l, int(_max_e), layer.scaling,\n"
            "                        group_size=_fp.group_size, h256=_fp.h256, causal=True, return_lse=False,\n"
            "                    )\n"
            "                    return _o4.view(-1, layer.tp_q_head_num * layer.head_dim)\n"
            + old_ext_nr
        ),
        "flashinfer.int4_forward_extend_nonragged",
    )

    # 3g. In forward_extend (ragged + prefix branch): compute (o2, s2) over INT4/Mixed prefix & merge with BF16 (o1, s1)!
    old_ext_lse = (
        "                o2, s2 = prefill_wrapper_paged.forward_return_lse(\n"
        "                    q.view(-1, layer.tp_q_head_num, layer.head_dim),\n"
        "                    kv_cache,\n"
        "                    causal=False,\n"
        "                    sm_scale=layer.scaling,\n"
        "                    window_left=swa_window_left,\n"
        "                    logits_soft_cap=logits_soft_cap,\n"
        "                    # Must use _float to avoid device-to-host copy that breaks cuda graph capture.\n"
        "                    k_scale=layer.k_scale_float,\n"
        "                    v_scale=layer.v_scale_float,\n"
        "                )\n"
    )
    new_ext_lse = (
        "                if isinstance(kv_cache, tuple) and len(kv_cache) in (4, 7):\n"
        "                    _fp = self.token_to_kv_pool.full_kv_pool\n"
        "                    _ext_l = forward_batch.extend_seq_lens.to(torch.int32)\n"
        "                    _qoi = torch.nn.functional.pad(_ext_l.cumsum(0, dtype=torch.int32), (1, 0))\n"
        "                    _pref_l = forward_batch.extend_prefix_lens.to(torch.int32)\n"
        "                    _max_e = max(forward_batch.extend_seq_lens_cpu) if forward_batch.extend_seq_lens_cpu else int(_ext_l.max().item())\n"
        "                    if len(kv_cache) == 7:\n"
        "                        from sglang.srt.speculative.ee_gb10_mixed_full_kv import gb10_mixed_varlen_extend\n"
        "                        o2, s2 = gb10_mixed_varlen_extend(\n"
        "                            q, kv_cache[:4], kv_cache[4:],\n"
        "                            self.req_to_token_pool.req_to_token, forward_batch.req_pool_indices,\n"
        "                            _qoi, _pref_l, int(_max_e), layer.scaling,\n"
        "                            group_size=_fp.group_size, h256=_fp.h256,\n"
        "                            sink_tokens=_fp.sink_tokens, recent_tokens=_fp.recent_tokens,\n"
        "                            causal=False, return_lse=True,\n"
        "                        )\n"
        "                    else:\n"
        "                        from sglang.srt.speculative.ee_gb10_int4_full_attn import gb10_int4_varlen_extend\n"
        "                        o2, s2 = gb10_int4_varlen_extend(\n"
        "                            q, kv_cache, self.req_to_token_pool.req_to_token, forward_batch.req_pool_indices,\n"
        "                            _qoi, _pref_l, int(_max_e), layer.scaling,\n"
        "                            group_size=_fp.group_size, h256=_fp.h256, causal=False, return_lse=True,\n"
        "                        )\n"
        "                else:\n"
        "                    o2, s2 = prefill_wrapper_paged.forward_return_lse(\n"
        "                        q.view(-1, layer.tp_q_head_num, layer.head_dim),\n"
        "                        kv_cache,\n"
        "                        causal=False,\n"
        "                        sm_scale=layer.scaling,\n"
        "                        window_left=swa_window_left,\n"
        "                        logits_soft_cap=logits_soft_cap,\n"
        "                        # Must use _float to avoid device-to-host copy that breaks cuda graph capture.\n"
        "                        k_scale=layer.k_scale_float,\n"
        "                        v_scale=layer.v_scale_float,\n"
        "                    )\n"
    )
    fbt = _replace_once(fbt, old_ext_lse, new_ext_lse, "flashinfer.int4_forward_extend_prefix_lse")

    # 3h. In forward_decode: dispatch 4/7-tuple INT4 Full KV to Work-Planned Q=1 kernel!
    old_dec_run = "        o = decode_wrapper.forward(\n"
    fbt = _replace_once(
        fbt,
        old_dec_run,
        (
            "        if isinstance(kv_cache, tuple) and len(kv_cache) in (4, 7):\n"
            "            _imgr = self._ee_get_int4_mgr(q.device)\n"
            "            if len(kv_cache) == 7:\n"
            "                return _imgr.forward_mixed(\n"
            "                    q, *kv_cache,\n"
            "                    self.req_to_token_pool.req_to_token, forward_batch.req_pool_indices, forward_batch.batch_size, 1, layer.scaling,\n"
            "                )\n"
            "            return _imgr.forward(\n"
            "                q, *kv_cache, self.req_to_token_pool.req_to_token,\n"
            "                forward_batch.req_pool_indices, forward_batch.batch_size, 1, layer.scaling,\n"
            "            )\n"
            + old_dec_run
        ),
        "flashinfer.int4_forward_decode",
    )

    _write_checked(fb, fbt)
