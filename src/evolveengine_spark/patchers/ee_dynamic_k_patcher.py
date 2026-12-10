"""
Modular overlay patcher for GB10 Multi-Width Zero-Overhead CUDA-Graph Dynamic K(B, L, ema_accept).

Enables a single server started with `--speculative-num-draft-tokens 8` (max_gamma=7) to dynamically
switch per decode step across pre-captured CUDA Graphs `K in {7, 6, 4, 2, 0}` with 0.000 ms GPU switch cost:
  - Draft captures `(bs, variant_label=f"w{w}")` for `w in (7, 6, 4, 2)`
  - Target captures `(bs, variant_label=f"w{w}")` for `w in (8, 7, 5, 3, 1)` (where `w=1` is exact K=0 ordinary decode!)
  - `batch_result_processor.py` feeds CPU `accept_lens` back with ZERO GPU sync to update K-independent `ema_rate`.
"""
from __future__ import annotations

from pathlib import Path


def _replace_once(txt: str, old: str, new: str, label: str) -> str:
    c = txt.count(old)
    assert c == 1, f"[dynk:{label}] expected 1 match, got {c}"
    return txt.replace(old, new, 1)


def _write_checked(path: Path, txt: str) -> None:
    compile(txt, str(path), "exec")
    path.unlink()
    path.write_text(txt, encoding="utf-8")


def apply_dynamic_k_patch(pkg: Path) -> None:
    # ------------------------------------------------------------------
    # 1. decode_cuda_graph_runner.py: Multi-width ShapeKey(bs, variant_label=f"w{w}") capture & replay!
    # ------------------------------------------------------------------
    cg = pkg / "srt/model_executor/runner/decode_cuda_graph_runner.py"
    cgt = cg.read_text(encoding="utf-8")

    # 1a. Initialize multi-width table on DSpark Target & Draft runners
    cgt = _replace_once(
        cgt,
        "        self.captured_req_width = model_runner.decode_num_tokens_per_req(\n",
        (
            "        self._ee_dynk_widths = None\n"
            "        self._ee_max_req_width = 1\n"
            "        self.captured_req_width = model_runner.decode_num_tokens_per_req(\n"
        ),
        "cg.init_attr",
    )
    cgt = _replace_once(
        cgt,
        "        self._captured_ragged_layouts: dict[int, object] = {}\n",
        (
            "        self._captured_ragged_layouts: dict[int, object] = {}\n"
            "        self._ee_max_req_width = int(self.captured_req_width)\n"
            "        if model_runner.spec_algorithm.is_dspark() and not self.ragged_verify_mode and not getattr(self, 'record_nolora_graph', False):\n"
            "            from sglang.srt.speculative.ee_dynamic_k import DYNK_DRAFT_WIDTHS, DYNK_TARGET_WIDTHS\n"
            "            _cand_w = DYNK_DRAFT_WIDTHS if model_runner.is_draft_worker else DYNK_TARGET_WIDTHS\n"
            "            _ws = tuple(w for w in _cand_w if w <= self._ee_max_req_width)\n"
            "            if self._ee_max_req_width not in _ws:\n"
            "                _ws = (self._ee_max_req_width,) + _ws\n"
            "            self._ee_dynk_widths = _ws\n"
        ),
        "cg.init_widths",
    )

    # 1b. _resolve_lora_variant -> return f"w{cur_w}" when Dynamic K is active!
    cgt = _replace_once(
        cgt,
        "    def _resolve_lora_variant(self, forward_batch: ForwardBatch):\n        if not self.record_nolora_graph:\n            return None\n",
        (
            "    def _ee_get_batch_width(self, forward_batch: ForwardBatch) -> int:\n"
            "        if forward_batch.batch_size > 0 and forward_batch.input_ids is not None and forward_batch.input_ids.numel() > 0:\n"
            "            _w = int(forward_batch.input_ids.numel()) // int(forward_batch.batch_size)\n"
            "            if _w > 0:\n"
            "                return _w\n"
            "        si = forward_batch.spec_info\n"
            "        if si is not None and getattr(si, 'draft_token_num', 0) > 0:\n"
            "            return int(si.draft_token_num)\n"
            "        if si is not None and getattr(si, 'num_tokens_per_req', 0) > 0:\n"
            "            return int(si.num_tokens_per_req)\n"
            "        return int(self._ee_max_req_width)\n"
            "\n"
            "    def _resolve_lora_variant(self, forward_batch: ForwardBatch):\n"
            "        if getattr(self, '_ee_dynk_widths', None) is not None:\n"
            "            return f'w{self._ee_get_batch_width(forward_batch)}'\n"
            "        if not self.record_nolora_graph:\n"
            "            return None\n"
        ),
        "cg.resolve_variant",
    )

    # 1c. can_run_graph -> allow any width in self._ee_dynk_widths!
    cgt = _replace_once(
        cgt,
        (
            "        if (\n"
            "            spec_info is not None\n"
            "            and spec_info.num_tokens_per_req > 0\n"
            "            and spec_info.num_tokens_per_req != self.captured_req_width\n"
            "        ):\n"
            "            return False\n"
        ),
        (
            "        if spec_info is not None and (getattr(spec_info, 'draft_token_num', 0) > 0 or getattr(spec_info, 'num_tokens_per_req', 0) > 0):\n"
            "            _dw = getattr(self, '_ee_dynk_widths', None)\n"
            "            if _dw is not None:\n"
            "                if self._ee_get_batch_width(forward_batch) not in _dw:\n"
            "                    return False\n"
            "            elif spec_info.num_tokens_per_req != self.captured_req_width:\n"
            "                return False\n"
        ),
        "cg.can_run_graph",
    )

    # 1d. _capture_one_stream -> iterate all widths in self._ee_dynk_widths (largest first for optimal memory sharing!)
    old_cap_loop = (
        "        lora_variants = (\n"
        "            [(\"lora\", True), (\"nolora\", False)]\n"
        "            if self.record_nolora_graph\n"
        "            else [(None, None)]\n"
        "        )\n"
    )
    new_cap_loop = (
        "        if getattr(self, '_ee_dynk_widths', None) is not None:\n"
        "            lora_variants = [(f'w{_w}', int(_w)) for _w in self._ee_dynk_widths]\n"
        "        else:\n"
        "            lora_variants = (\n"
        "                [('lora', True), ('nolora', False)]\n"
        "                if self.record_nolora_graph\n"
        "                else [(None, None)]\n"
        "            )\n"
    )
    cgt = _replace_once(cgt, old_cap_loop, new_cap_loop, "cg.cap_variants")
    cgt = _replace_once(
        cgt,
        "            for variant_label, _variant_has_lora in lora_variants:\n                _set_capture_lora_variant(variant_label)\n",
        (
            "            for variant_label, _variant_has_lora in lora_variants:\n"
            "                if getattr(self, '_ee_dynk_widths', None) is not None:\n"
            "                    self.captured_req_width = int(_variant_has_lora)\n"
            "                    if self.model_runner.is_draft_worker:\n"
            "                        for _hk in getattr(self.model_runner, 'capture_tail_hooks', []):\n"
            "                            _ds_obj = getattr(_hk, '__closure__', None)\n"
            "                            if _ds_obj:\n"
            "                                for _cell in _ds_obj:\n"
            "                                    _val = _cell.cell_contents\n"
            "                                    if hasattr(_val, 'gamma') and hasattr(_val, 'corrected_out'):\n"
            "                                        _val._ee_active_gamma = int(_variant_has_lora)\n"
            "                    _set_capture_lora_variant(None)\n"
            "                else:\n"
            "                    _set_capture_lora_variant(variant_label)\n"
        ),
        "cg.cap_set_width",
    )
    cgt = _replace_once(
        cgt,
        "        _set_capture_attention_variant(None)\n",
        (
            "        if getattr(self, '_ee_dynk_widths', None) is not None:\n"
            "            self.captured_req_width = int(self._ee_max_req_width)\n"
            "        _set_capture_attention_variant(None)\n"
        ),
        "cg.cap_restore_width",
    )

    # 1e. load_batch -> use per-batch cur_w instead of static self.captured_req_width!
    cgt = _replace_once(
        cgt,
        (
            "            raw_num_token = raw_bs * self.captured_req_width\n"
            "            if self.require_mlp_tp_gather:\n"
            "                max_batch_size = self._max_dp_batch_size(forward_batch)\n"
            "                bs = self._pad_to_bucket(max_batch_size, self.capture_bs)\n"
            "            else:\n"
            "                bs = self._pad_to_bucket(raw_bs, self.capture_bs)\n"
            "            padded_num_tokens = bs * self.captured_req_width\n"
        ),
        (
            "            _ee_cur_w = self._ee_get_batch_width(forward_batch) if getattr(self, '_ee_dynk_widths', None) is not None else self.captured_req_width\n"
            "            raw_num_token = raw_bs * _ee_cur_w\n"
            "            if self.require_mlp_tp_gather:\n"
            "                max_batch_size = self._max_dp_batch_size(forward_batch)\n"
            "                bs = self._pad_to_bucket(max_batch_size, self.capture_bs)\n"
            "            else:\n"
            "                bs = self._pad_to_bucket(raw_bs, self.capture_bs)\n"
            "            padded_num_tokens = bs * _ee_cur_w\n"
        ),
        "cg.load_batch_pad",
    )
    cgt = _replace_once(
        cgt,
        "                    bs=self.bs, num_tokens=self.bs * self.captured_req_width\n",
        "                    bs=self.bs, num_tokens=self.bs * (self._ee_get_batch_width(forward_batch) if getattr(self, '_ee_dynk_widths', None) is not None else self.captured_req_width)\n",
        "cg.load_batch_preplan",
    )
    # 1f. Include per-batch width in _metadata_glue key so multi-width graphs NEVER collide or fall off glue!
    cgt = _replace_once(
        cgt,
        (
            "                (\n"
            "                    bs,\n"
            "                    str(self.capture_forward_mode),\n"
            "                    str(fb_view.actual_forward_mode),\n"
            "                ),\n"
        ),
        (
            "                (\n"
            "                    bs,\n"
            "                    _ee_cur_w if not is_ragged else 0,\n"
            "                    str(self.capture_forward_mode),\n"
            "                    str(fb_view.actual_forward_mode),\n"
            "                ),\n"
        ),
        "cg.glue_key_width",
    )
    _write_checked(cg, cgt)

    # ------------------------------------------------------------------
    # 2. flashinfer_backend.py: key prefill_cuda_graph_metadata by (bs, q_len) for Multi-Width!
    # ------------------------------------------------------------------
    fb = pkg / "srt/layers/attention/flashinfer_backend.py"
    fbt = fb.read_text(encoding="utf-8")
    fbt = _replace_once(
        fbt,
        "            self.prefill_cuda_graph_metadata[bs] = prefill_wrappers\n",
        (
            "            _ee_pk = (bs, int(spec_info.draft_token_num)) if (forward_mode.is_target_verify() and spec_info is not None and getattr(spec_info, 'draft_token_num', 0) > 0) else bs\n"
            "            self.prefill_cuda_graph_metadata[_ee_pk] = prefill_wrappers\n"
        ),
        "fb.meta_store",
    )
    fbt = _replace_once(
        fbt,
        "                prefill_wrappers=self.prefill_cuda_graph_metadata[bs],\n                use_ragged=False,\n",
        (
            "                prefill_wrappers=self.prefill_cuda_graph_metadata[(bs, int(spec_info.draft_token_num)) if (spec_info is not None and getattr(spec_info, 'draft_token_num', 0) > 0) else bs],\n"
            "                use_ragged=False,\n"
        ),
        "fb.meta_replay",
    )
    # Also update fast_prefill_plan install site (already patched by Stage A enable_fast_plan!)
    if "_ws = self.prefill_cuda_graph_metadata[bs]" in fbt:
        fbt = _replace_once(
            fbt,
            "_ws = self.prefill_cuda_graph_metadata[bs]",
            "_ws = self.prefill_cuda_graph_metadata[(bs, int(spec_info.draft_token_num)) if (spec_info is not None and getattr(spec_info, 'draft_token_num', 0) > 0) else bs]",
            "fb.fast_plan_key_ws",
        )
    elif "for w in self.prefill_cuda_graph_metadata[bs]:" in fbt:
        fbt = _replace_once(
            fbt,
            "for w in self.prefill_cuda_graph_metadata[bs]:",
            "for w in self.prefill_cuda_graph_metadata[(bs, int(spec_info.draft_token_num)) if (spec_info is not None and getattr(spec_info, 'draft_token_num', 0) > 0) else bs]:",
            "fb.fast_plan_key_loop",
        )
    _write_checked(fb, fbt)

    # ------------------------------------------------------------------
    # 3. dspark_draft_sampler.py: respect per-graph `_ee_active_gamma`!
    # ------------------------------------------------------------------
    ds = pkg / "srt/speculative/dspark_components/dspark_draft_sampler.py"
    dst = ds.read_text(encoding="utf-8")
    dst = _replace_once(
        dst,
        (
            "    def __call__(self, hidden_states, input_ids):\n"
            "        bs = hidden_states.shape[0] // self.query_token_num\n"
            "        if self.sample_from_anchor:\n"
            "            model_hidden = hidden_states\n"
            "            sample_hidden = hidden_states.view(bs, self.gamma, -1)\n"
        ),
        (
            "    def __call__(self, hidden_states, input_ids):\n"
            "        _cg = int(getattr(self, '_ee_active_gamma', self.gamma))\n"
            "        _cq = _cg if self.sample_from_anchor else (_cg + 1)\n"
            "        bs = hidden_states.shape[0] // _cq\n"
            "        if self.sample_from_anchor:\n"
            "            model_hidden = hidden_states\n"
            "            sample_hidden = hidden_states.view(bs, _cg, -1)\n"
        ),
        "ds.call_head",
    )
    dst = _replace_once(
        dst,
        "        anchor = input_ids.view(bs, self.query_token_num)[:, 0]\n",
        "        anchor = input_ids.view(bs, _cq)[:, 0]\n",
        "ds.call_anchor",
    )
    dst = _replace_once(
        dst,
        "        base_logits = base_logits.view(bs, self.gamma, -1)\n",
        "        base_logits = base_logits.view(bs, _cg, -1)\n",
        "ds.call_base_logits",
    )
    dst = _replace_once(
        dst,
        (
            "                corrected_out=self.corrected_out[: bs * self.gamma].view(bs, self.gamma, -1),\n"
            "                draft_logz_out=self.draft_logz_out[:bs],\n"
            "                draft_nan_out=self.draft_nan_out[:bs],\n"
            "                draft_qcand_out=self.draft_qcand_out[:bs],\n"
            "                out_tokens_2d=self.out[: bs * self.gamma].view(bs, self.gamma),\n"
        ),
        (
            "                corrected_out=self.corrected_out[: bs * _cg].view(bs, _cg, -1),\n"
            "                draft_logz_out=self.draft_logz_out[:bs, :_cg],\n"
            "                draft_nan_out=self.draft_nan_out[:bs, :_cg],\n"
            "                draft_qcand_out=self.draft_qcand_out[:bs, :_cg],\n"
            "                out_tokens_2d=self.out[: bs * _cg].view(bs, _cg),\n"
        ),
        "ds.call_fused_slice",
    )
    _write_checked(ds, dst)

    # ------------------------------------------------------------------
    # 4. dspark_draft.py: allow per-step `gamma_override`!
    # ------------------------------------------------------------------
    dd = pkg / "srt/speculative/dspark_components/dspark_draft.py"
    ddt = dd.read_text(encoding="utf-8")
    ddt = _replace_once(
        ddt,
        "        self._draft_block_spec_info = draft_block_spec_info\n",
        (
            "        self._draft_block_spec_info = draft_block_spec_info\n"
            "        self._ee_spec_info_by_q = {}\n"
        ),
        "dd.init_spec_cache",
    )
    ddt = _replace_once(
        ddt,
        (
            "        target_model,\n"
            "        sampling_info,\n"
            "    ) -> DraftProposal:\n"
        ),
        (
            "        target_model,\n"
            "        sampling_info,\n"
            "        gamma_override: Optional[int] = None,\n"
            "    ) -> DraftProposal:\n"
            "        _cur_g = int(gamma_override) if gamma_override is not None else self.gamma\n"
        ),
        "dd.propose_sig",
    )
    ddt = _replace_once(
        ddt,
        (
            "            draft_sampler=draft_sampler,\n"
            "            sampling_info=sampling_info,\n"
            "        )\n"
        ),
        (
            "            draft_sampler=draft_sampler,\n"
            "            sampling_info=sampling_info,\n"
            "            gamma_override=_cur_g,\n"
            "        )\n"
        ),
        "dd.propose_pass_g",
    )
    ddt = _replace_once(
        ddt,
        (
            "                    else draft_sampler.corrected_out[: bs * self.gamma].view(\n"
            "                        bs, self.gamma, -1\n"
            "                    )\n"
        ),
        (
            "                    else draft_sampler.corrected_out[: bs * _cur_g].view(\n"
            "                        bs, _cur_g, -1\n"
            "                    )\n"
        ),
        "dd.propose_corr",
    )
    ddt = _replace_once(
        ddt,
        (
            "            _dlz = None if (all_greedy or getattr(draft_sampler, 'draft_logz_out', None) is None) else draft_sampler.draft_logz_out[:bs]\n"
            "            _dnn = None if (all_greedy or getattr(draft_sampler, 'draft_nan_out', None) is None) else draft_sampler.draft_nan_out[:bs]\n"
            "            _dqc = None if (all_greedy or getattr(draft_sampler, 'draft_qcand_out', None) is None) else draft_sampler.draft_qcand_out[:bs]\n"
            "            draft_block = DraftBlockResult(\n"
            "                draft_tokens=draft_sampler.out[: bs * self.gamma].view(bs, self.gamma),\n"
        ),
        (
            "            _dlz = None if (all_greedy or getattr(draft_sampler, 'draft_logz_out', None) is None) else draft_sampler.draft_logz_out[:bs, :_cur_g]\n"
            "            _dnn = None if (all_greedy or getattr(draft_sampler, 'draft_nan_out', None) is None) else draft_sampler.draft_nan_out[:bs, :_cur_g]\n"
            "            _dqc = None if (all_greedy or getattr(draft_sampler, 'draft_qcand_out', None) is None) else draft_sampler.draft_qcand_out[:bs, :_cur_g]\n"
            "            draft_block = DraftBlockResult(\n"
            "                draft_tokens=draft_sampler.out[: bs * _cur_g].view(bs, _cur_g),\n"
        ),
        "dd.propose_precomp",
    )
    ddt = _replace_once(
        ddt,
        "                base_logits = base_logits.view(bs, self.gamma, -1)\n",
        "                base_logits = base_logits.view(bs, _cur_g, -1)\n",
        "dd.propose_eager_bl",
    )
    ddt = _replace_once(
        ddt,
        "            else draft_block_ids[:, : self.gamma].contiguous()\n",
        "            else draft_block_ids[:, : _cur_g].contiguous()\n",
        "dd.propose_pids",
    )
    ddt = _replace_once(
        ddt,
        (
            "        draft_sampler=None,\n"
            "        sampling_info=None,\n"
            "    ) -> DraftForwardResult:\n"
            "        gamma = self.gamma\n"
            "        query_token_num = self.query_token_num\n"
        ),
        (
            "        draft_sampler=None,\n"
            "        sampling_info=None,\n"
            "        gamma_override: Optional[int] = None,\n"
            "    ) -> DraftForwardResult:\n"
            "        gamma = int(gamma_override) if gamma_override is not None else self.gamma\n"
            "        query_token_num = gamma if self.sample_from_anchor else (gamma + 1)\n"
            "        if draft_sampler is not None:\n"
            "            draft_sampler._ee_active_gamma = gamma\n"
        ),
        "dd.run_fwd_sig",
    )
    ddt = _replace_once(
        ddt,
        (
            "        buf = self._draft_block_ids_buf\n"
            "        if buf is None or buf.shape[0] < bs or buf.device != prefix_lens.device:\n"
            "            buf = torch.full(\n"
            "                (bs, query_token_num),\n"
            "                int(self._mask_token_id),\n"
            "                dtype=torch.long,\n"
            "                device=device,\n"
            "            )\n"
            "            self._draft_block_ids_buf = buf\n"
            "        draft_block_ids = buf[:bs]\n"
        ),
        (
            "        buf = self._draft_block_ids_buf\n"
            "        _max_q = max(self.query_token_num, query_token_num)\n"
            "        if buf is None or buf.shape[0] < bs or buf.shape[1] < _max_q or buf.device != prefix_lens.device:\n"
            "            buf = torch.full(\n"
            "                (max(bs, 32), _max_q),\n"
            "                int(self._mask_token_id),\n"
            "                dtype=torch.long,\n"
            "                device=device,\n"
            "            )\n"
            "            self._draft_block_ids_buf = buf\n"
            "        draft_block_ids = buf[:bs, :query_token_num].contiguous()\n"
        ),
        "dd.run_fwd_buf",
    )
    ddt = _replace_once(
        ddt,
        (
            "            input_embeds=draft_input_embeds,\n"
            "            spec_algorithm=SpeculativeAlgorithm.DSPARK,\n"
            "            spec_info=self._draft_block_spec_info,\n"
        ),
        (
            "            input_embeds=draft_input_embeds,\n"
            "            spec_algorithm=SpeculativeAlgorithm.DSPARK,\n"
            "            spec_info=self._ee_get_spec_info(query_token_num),\n"
        ),
        "dd.run_fwd_spec_info",
    )
    # Add _ee_get_spec_info helper right above _run_forward
    ddt = _replace_once(
        ddt,
        "    def _run_forward(\n",
        (
            "    def _ee_get_spec_info(self, q_num: int):\n"
            "        if q_num == self.query_token_num:\n"
            "            return self._draft_block_spec_info\n"
            "        si = self._ee_spec_info_by_q.get(q_num)\n"
            "        if si is None:\n"
            "            from copy import copy\n"
            "            si = copy(self._draft_block_spec_info)\n"
            "            si.draft_token_num = int(q_num)\n"
            "            try:\n"
            "                si.num_tokens_per_req = int(q_num)\n"
            "            except Exception:\n"
            "                pass\n"
            "            self._ee_spec_info_by_q[q_num] = si\n"
            "        return si\n"
            "\n"
            "    def _run_forward(\n"
        ),
        "dd.get_spec_info_helper",
    )
    _write_checked(dd, ddt)

    # ------------------------------------------------------------------
    # 5. dspark_verify.py: allow `verify_w_override` in run_non_compact & `gamma_override` in accept_and_finalize!
    # ------------------------------------------------------------------
    dv = pkg / "srt/speculative/dspark_components/dspark_verify.py"
    dvt = dv.read_text(encoding="utf-8")
    dvt = _replace_once(
        dvt,
        (
            "        prefix_lens: torch.Tensor,\n"
            "        draft_tokens: torch.Tensor,\n"
            "    ) -> AcceptOuts:\n"
        ),
        (
            "        prefix_lens: torch.Tensor,\n"
            "        draft_tokens: torch.Tensor,\n"
            "        gamma_override: Optional[int] = None,\n"
            "    ) -> AcceptOuts:\n"
            "        _eg = int(gamma_override) if gamma_override is not None else self.gamma\n"
            "        _evw = _eg + 1 if gamma_override is not None else self.verify_num_draft_tokens\n"
        ),
        "dv.accept_sig",
    )
    dvt = _replace_once(
        dvt,
        (
            "            gamma=self.gamma,\n"
            "            verify_num_draft_tokens=self.verify_num_draft_tokens,\n"
        ),
        (
            "            gamma=_eg,\n"
            "            verify_num_draft_tokens=_evw,\n"
        ),
        "dv.accept_call",
    )
    dvt = _replace_once(
        dvt,
        (
            "            verify_num_draft_tokens=self.verify_num_draft_tokens,\n"
            "            gamma=self.gamma,\n"
        ),
        (
            "            verify_num_draft_tokens=_evw,\n"
            "            gamma=_eg,\n"
        ),
        "dv.build_out_tokens",
    )
    dvt = _replace_once(
        dvt,
        (
            "        verify_window: VerifyWindow,\n"
            "        sampling_info,\n"
            "    ) -> TargetVerifyResult:\n"
            "        verify_w = self.verify_num_draft_tokens\n"
        ),
        (
            "        verify_window: VerifyWindow,\n"
            "        sampling_info,\n"
            "        verify_w_override: Optional[int] = None,\n"
            "    ) -> TargetVerifyResult:\n"
            "        verify_w = int(verify_w_override) if verify_w_override is not None else self.verify_num_draft_tokens\n"
        ),
        "dv.run_nc_sig",
    )
    dvt = _replace_once(
        dvt,
        "        hidden = hidden.view(bs, self.verify_num_draft_tokens, -1)\n",
        "        hidden = hidden.view(bs, verify_window.verify_cache_loc_2d.shape[1], -1)\n",
        "dv.commit_hidden_view",
    )
    _write_checked(dv, dvt)

    # ------------------------------------------------------------------
    # 6. batch_result_processor.py: zero-sync feed of CPU accept_lens -> DynamicKController!
    # ------------------------------------------------------------------
    brp = pkg / "srt/managers/scheduler_components/batch_result_processor.py"
    brpt = brp.read_text(encoding="utf-8")
    brpt = _replace_once(
        brpt,
        (
            "        next_token_ids = result.next_token_ids.tolist()\n"
            "        accept_lens = result.accept_lens.tolist()\n"
            "        stride = _get_speculative_output_stride(result)\n"
        ),
        (
            "        next_token_ids = result.next_token_ids.tolist()\n"
            "        accept_lens = result.accept_lens.tolist()\n"
            "        stride = _get_speculative_output_stride(result)\n"
            "        if stride > 1:\n"
            "            from sglang.srt.speculative.ee_dynamic_k import push_cpu_accept_lens\n"
            "            push_cpu_accept_lens(accept_lens, k_used=int(stride) - 1)\n"
        ),
        "brp.push_accept",
    )
    _write_checked(brp, brpt)

    # ------------------------------------------------------------------
    # 7. dspark_worker_v2.py: orchestrate Dynamic K(B, L, ema_accept) + K=0 ordinary decode bypass!
    # ------------------------------------------------------------------
    wk = pkg / "srt/speculative/dspark_components/dspark_worker_v2.py"
    wkt = wk.read_text(encoding="utf-8")
    wkt = _replace_once(
        wkt,
        "        self.speculative_num_draft_tokens = self.verify_num_draft_tokens\n",
        (
            "        self.speculative_num_draft_tokens = self.verify_num_draft_tokens\n"
            "        from sglang.srt.speculative.ee_dynamic_k import DynamicKController\n"
            "        self._ee_dynk = DynamicKController(max_gamma=self.gamma)\n"
            "        self._ee_prev_step_ctx = None\n"
        ),
        "wk.init_dynk",
    )
    wkt = _replace_once(
        wkt,
        (
            "        target_model = self.target_worker.model_runner.model\n"
            "        verify_window = alloc_verify_window(\n"
            "            batch=batch,\n"
            "            bs=bs,\n"
            "            device=device,\n"
            "            verify_num_draft_tokens=self.verify_num_draft_tokens,\n"
            "            block_pos_offsets=self._block_pos_offsets,\n"
            "            model_runner=self.model_runner,\n"
            "        )\n"
            "\n"
            "        sampling_info = batch.sampling_info\n"
        ),
        (
            "        target_model = self.target_worker.model_runner.model\n"
            "        sampling_info = batch.sampling_info\n"
            "        from sglang.srt.speculative.ee_dynamic_k import pop_cpu_accept_lens\n"
            "        _prev_acc_item = pop_cpu_accept_lens()\n"
            "        if _prev_acc_item is not None:\n"
            "            _pk_obs, _prev_acc = _prev_acc_item\n"
            "            if _pk_obs > 0 and len(_prev_acc) > 0:\n"
            "                _psl = self._ee_prev_step_ctx[2] if (self._ee_prev_step_ctx is not None and len(_prev_acc) == self._ee_prev_step_ctx[0]) else batch.seq_lens_cpu\n"
            "                self._ee_dynk.observe_commit(bs=len(_prev_acc), k_used=_pk_obs, commit_lens=sum(_prev_acc) / len(_prev_acc), seq_lens_cpu=_psl)\n"
            "        _k_eff = self._ee_dynk.select_k(\n"
            "            bs=bs, seq_lens_cpu=batch.seq_lens_cpu, sampling_info=sampling_info, has_grammar=batch.has_grammar,\n"
            "        )\n"
            "        _verify_w_eff = _k_eff + 1\n"
            "        self._ee_prev_step_ctx = (bs, _k_eff, batch.seq_lens_cpu.clone() if batch.seq_lens_cpu is not None else None)\n"
            "        if self._ee_dynk.total_steps % 500 == 0:\n"
            "            logger.info('[GB10 Dynamic K Stats] %s', self._ee_dynk.stats_dict())\n"
            "\n"
            "        verify_window = alloc_verify_window(\n"
            "            batch=batch,\n"
            "            bs=bs,\n"
            "            device=device,\n"
            "            verify_num_draft_tokens=_verify_w_eff,\n"
            "            block_pos_offsets=self._block_pos_offsets[:_verify_w_eff],\n"
            "            model_runner=self.model_runner,\n"
            "        )\n"
            "\n"
            "        # K=0 Fast Path: skip Draft completely and run exact 1-token CUDA-Graph Ordinary Decode!\n"
            "        if _k_eff == 0:\n"
            "            verify_ids_2d = draft_input.bonus_tokens.view(bs, 1).contiguous()\n"
            "            target_verify = self._verify_executor.run_non_compact(\n"
            "                batch=batch, draft_input=draft_input, verify_ids_2d=verify_ids_2d,\n"
            "                verify_window=verify_window, sampling_info=sampling_info, verify_w_override=1,\n"
            "            )\n"
            "            logits_output = target_verify.logits_output\n"
            "            if batch.has_grammar:\n"
            "                _gt = GrammarTree.from_linear_chain(verify_ids_2d)\n"
            "                _gm = build_grammar_vocab_mask(reqs=batch.reqs, tree=_gt, sampling_info=sampling_info, device=logits_output.next_token_logits.device, barrier=grammar_barrier)\n"
            "                if _gm is not None:\n"
            "                    _gm.apply(logits_output.next_token_logits)\n"
            "            _bonus = self.target_worker.model_runner.sampler(logits_output, sampling_info, return_logprob=False, top_logprobs_nums=None, token_ids_logprobs=None, positions=verify_window.positions_2d.reshape(-1))\n"
            "            _commit_lens = torch.ones((bs,), dtype=torch.int32, device=device)\n"
            "            _new_seq_lens = prefix_lens + 1\n"
            "            _out_tokens = _bonus.view(bs, 1)\n"
            "            if batch.return_logprob:\n"
            "                compute_spec_logprobs(batch, logits_output, _out_tokens.reshape(-1), chain_stride=1)\n"
            "            if on_publish is not None:\n"
            "                on_publish(_new_seq_lens)\n"
            "            self._commit_target_mamba_states_after_verify(batch=batch, seq_lens_pre_verify=prefix_lens, seq_lens_post_verify=_new_seq_lens, commit_lens=_commit_lens)\n"
            "            self._verify_executor.commit_hidden(batch=batch, layout=None, hidden_strided=None, verify_window=verify_window, logits_output=logits_output, commit_lens=_commit_lens, bs=bs, run_compact=False)\n"
            "            logits_output.hidden_states = None\n"
            "            next_draft_input = make_next_draft_input(bonus_tokens=_bonus, new_seq_lens=_new_seq_lens)\n"
            "            return GenerationBatchResult(\n"
            "                logits_output=logits_output,\n"
            "                next_token_ids=_out_tokens.reshape(-1),\n"
            "                accept_lens=_commit_lens,\n"
            "                block_accept_lens=_commit_lens,\n"
            "                cap_lens=None,\n"
            "                can_run_cuda_graph=target_verify.can_run_cuda_graph,\n"
            "                next_draft_input=next_draft_input,\n"
            "                speculative_num_draft_tokens=1,\n"
            "                new_seq_lens=_new_seq_lens,\n"
            "            )\n"
        ),
        "wk.select_k_and_k0",
    )
    wkt = _replace_once(
        wkt,
        (
            "                target_model=target_model,\n"
            "                sampling_info=sampling_info,\n"
            "            )\n"
        ),
        (
            "                target_model=target_model,\n"
            "                sampling_info=sampling_info,\n"
            "                gamma_override=_k_eff,\n"
            "            )\n"
        ),
        "wk.propose_k",
    )
    wkt = _replace_once(
        wkt,
        (
            "                    verify_window=verify_window,\n"
            "                    sampling_info=sampling_info,\n"
            "                )\n"
        ),
        (
            "                    verify_window=verify_window,\n"
            "                    sampling_info=sampling_info,\n"
            "                    verify_w_override=_verify_w_eff,\n"
            "                )\n"
        ),
        "wk.verify_k",
    )
    wkt = _replace_once(
        wkt,
        (
            "            prefix_lens=prefix_lens,\n"
            "            draft_tokens=draft_tokens,\n"
            "        )\n"
        ),
        (
            "            prefix_lens=prefix_lens,\n"
            "            draft_tokens=draft_tokens,\n"
            "            gamma_override=_k_eff,\n"
            "        )\n"
        ),
        "wk.accept_k",
    )
    wkt = _replace_once(
        wkt,
        "                chain_stride=self.verify_num_draft_tokens,\n",
        "                chain_stride=_verify_w_eff,\n",
        "wk.logprob_stride",
    )
    wkt = _replace_once(
        wkt,
        (
            "            speculative_num_draft_tokens=int(self.verify_num_draft_tokens),\n"
            "            new_seq_lens=accept.new_seq_lens,\n"
        ),
        (
            "            speculative_num_draft_tokens=int(_verify_w_eff),\n"
            "            new_seq_lens=accept.new_seq_lens,\n"
        ),
        "wk.ret_stride",
    )
    # Also update step profiler gamma if present
    if "_EE_PROF.finish(bs, self.gamma," in wkt:
        wkt = wkt.replace("_EE_PROF.finish(bs, self.gamma,", "_EE_PROF.finish(bs, _k_eff,")
    _write_checked(wk, wkt)
