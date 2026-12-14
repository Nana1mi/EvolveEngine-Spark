"""
EvolveEngine-Spark v5.1 — P1-1: MeanG Score-Scale Imbalance, Full Covariance Matrix C_gh,
Signed Variance Contributions c_g, and Multi-Step Block-Set Churn Mechanism Diagnostic.

Evaluates on the frozen 44-task diagnostic set (30 MK-NIAH + 14 VT-3Hop, Qwen2.5-7B-Instruct,
64K context, 28 layers x 4 KV heads, G=7):
  1. Independent EXACT centered score standard deviation sigma_g = sqrt(Var_m[v_g^T (u_m - u_bar)])
     (NEVER using the calibrator's own sampled sigma_hat_g to evaluate itself!):
       - Raw MeanG scale share:        p_g^raw = sigma_g / sum_j sigma_j
       - Calibrated MeanG scale share: p_g^cal = (sigma_g / sigma_hat_g) / sum_j (sigma_j / sigma_hat_g)
       - D_max = max_g p_g, H_scale = -sum_g p_g log(p_g) / log(G)
  2. Full G x G score covariance matrix C_gh = Cov_m(s_g(m), s_h(m)):
       - Total pooled score variance:  Var(P) = a^T C a
       - Signed head variance contributions: c_g = a_g (C a)_g
       - Normalized signed shares c_g / Var(P), fraction of negative c_g heads,
         and mean off-diagonal head correlation rho_gh (explicitly separated from MaxG argmax ownership!).
  3. Multi-step decode block-set churn (first 8 verify steps per task at 6.25% & 12.5%):
       - Step-to-step Jaccard J(S_t, S_{t+1}) across decode steps
       - Multi-step gold-block retention across steps t=0..7
       - Stratified by Passed vs Failed task outcomes from the frozen 60-task sweep!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))


def main() -> None:
    ws = os.environ.get("EE_WORKSPACE_ROOT", ".")
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--draft", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--banks", type=str, default=str(Path(ws) / "banks"))
    ap.add_argument("--ref-ret60", type=str, default="")
    ap.add_argument("--n-mk", type=int, default=30)
    ap.add_argument("--n-vt", type=int, default=14)
    ap.add_argument("--churn-steps", type=int, default=8)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    import torch
    from ee_qwen_param_verifier import (
        SharedPrefillSpecQualityRunner,
        apply_rope,
        load_qwen_pair,
        merge_splits,
        score_stage1_fair,
        _qwen_stage3_dynlen_gather_param_kernel,
        choose_n_split,
    )
    from run_b11_s4b_recall_hijack_and_cal_e2e import build_exact_60_tasks_offsets

    t0 = time.monotonic()
    dev = torch.device("cuda")
    n_sms = torch.cuda.get_device_properties(0).multi_processor_count
    tok, target, draft = load_qwen_pair(args.target, args.draft, dev, yarn_128k=True)
    all_60 = build_exact_60_tasks_offsets(tok, Path(args.banks), n_mk=30, n_vt=30, syn_len=65536)
    tasks = all_60[: args.n_mk] + all_60[30 : 30 + args.n_vt]  # Exact 44-task set!

    # Optional pass/fail outcome lookup from frozen 60-task sweep JSON
    pass_lookup: dict[str, dict[str, int]] = {}
    if args.ref_ret60 and Path(args.ref_ret60).exists():
        ref_d = json.loads(Path(args.ref_ret60).read_text(encoding="utf-8"))
        for item in ref_d.get("per_item", []):
            pass_lookup[item["id"]] = {
                arm: int(ad["grade"]["score_bin"]) for arm, ad in item.get("arms", {}).items()
            }

    runner = SharedPrefillSpecQualityRunner(target, draft, max_prompt_len=66560, max_gen=96, K=6, device=dev, n_sms=n_sms)
    n_l = runner.n_layers
    H_KV, G, D = runner.H_KV, runner.GQA, runner.D
    alpha = runner.alpha
    logG = math.log(G)

    # Accumulators for Part 1 (Score-Scale & Covariance across 44 tasks x 28L x 4 KV heads)
    dmax_raw_all, h_raw_all = [], []
    dmax_cal_all, h_cal_all = [], []
    dmax_raw_mid, h_raw_mid = [], []
    dmax_cal_mid, h_cal_mid = [], []
    sigma_ratio_cv_raw, sigma_ratio_cv_cal = [], []

    # Covariance & signed c_g metrics
    cov_max_pos_raw, cov_max_pos_cal = [], []
    cov_neg_frac_raw, cov_neg_frac_cal = [], []
    cov_min_share_raw, cov_min_share_cal = [], []
    cov_offdiag_corr_all = []
    cov_eff_var_ratio = []  # Var(P_cal) / sum_g a_g^2 C_gg (cancellation/reinforcement index)
    cov_eff_var_ratio_raw = []
    top1_jacc_raw_vs_cal = []
    per_layer_stats = {li: {"dmax_raw": [], "dmax_cal": [], "h_raw": [], "h_cal": [], "offdiag_corr": [], "neg_c_raw": [], "neg_c_cal": []} for li in range(n_l)}

    # Accumulators for Part 2 (Multi-step block-set churn across 8 decode steps at 6.25%!)
    churn_modes = [
        ("AggQ_Raw_Anchor",        "aggq_raw_anchor"),
        ("Fused_Raw_MaxG_Anchor",  "fused_raw_maxg_anchor"),
        ("SampledZ_MaxG_Anchor",   "sampled_z_anchor"),
        ("Calibrated_AggQ_Anchor", "calibrated_aggq_anchor"),
    ]
    churn_per_task: list[dict[str, Any]] = []

    eos_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()
    for sp in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    for ti, task in enumerate(tasks):
        runner.prefill_prompt(task["ids"])
        M = runner.cur_M
        L = runner.cur_L
        k_062 = max(4, int(round((L * 0.0625 - 384) / 64.0)))
        gold_set = set(task["gold_blocks"])

        # Step-0 forward pass to capture exact q_0 at all 28 layers for Scale + Covariance analysis
        v0_ids = torch.tensor([[runner.cur_anchor]], dtype=torch.long, device=dev)
        pos0 = torch.tensor([[L]], dtype=torch.long, device=dev)
        h = target.model.embed_tokens(v0_ids)
        cos, sin = target.model.rotary_emb(h, pos0)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)

        with torch.no_grad():
            for li, layer in enumerate(target.model.layers):
                resid = h
                hn = layer.input_layernorm(h)
                sa = layer.self_attn
                q = sa.q_proj(hn).view(1, 1, runner.H_Q, D).transpose(1, 2)
                k = sa.k_proj(hn).view(1, 1, H_KV, D).transpose(1, 2)
                v = sa.v_proj(hn).view(1, 1, H_KV, D).transpose(1, 2)
                q, k = apply_rope(q, k, cos, sin)

                # Extract exact centered scores s_g(m) = v_g^T (u_m - u_bar) for ALL G=7 heads x M blocks
                q_g = q.view(H_KV, G, D).float()  # (H_KV, G, D)
                v_q = torch.cat([q_g, alpha * q_g.abs()], dim=-1)  # (H_KV, G, 2D)
                sinfo = runner.cur_sums[li]
                u_all = torch.cat([sinfo["sa"][0].float(), sinfo["sb"][0].float()], dim=-1)  # (H_KV, M, 2D)
                u_bar = torch.cat([sinfo["uma"][0], sinfo["umb"][0]], dim=-1).unsqueeze(1)  # (H_KV, 1, 2D)
                u_cen = u_all - u_bar  # (H_KV, M, 2D)

                # Exact centered per-head block scores: S (H_KV, G, M)
                S = torch.bmm(v_q, u_cen.transpose(1, 2))  # (H_KV, G, M)
                S_mean = S.mean(dim=-1, keepdim=True)
                S_c = S - S_mean
                # Exact independent per-head std sigma_g
                sigma_exact = S_c.square().mean(dim=-1).clamp_min(1e-12).sqrt()  # (H_KV, G)

                # Calibrator's S=128 sampled std sigma_hat_g (independent estimator!)
                us = sinfo["u_sub"][0].float()  # (H_KV, S_eff, 2D)
                proj = torch.bmm(v_q, us.transpose(1, 2))  # (H_KV, G, S_eff)
                sigma_hat = proj.square().mean(dim=-1).clamp_min(1e-10).sqrt()  # (H_KV, G)

                # Scale shares p_g^raw and p_g^cal (evaluated using INDEPENDENT exact sigma_exact!)
                p_raw = sigma_exact / sigma_exact.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                eff_cal = sigma_exact / sigma_hat.clamp_min(1e-12)
                p_cal = eff_cal / eff_cal.sum(dim=-1, keepdim=True).clamp_min(1e-12)

                # Covariance matrix C_gh = (1/M) S_c S_c^T : (H_KV, G, G)
                C = torch.bmm(S_c, S_c.transpose(1, 2)) / float(M)

                # Top-k Jaccard between AggQ-Raw and Calibrated AggQ at 6.25%
                sc_raw_pool = S.mean(dim=1)  # (H_KV, M)
                sc_cal_pool = (S / sigma_hat.unsqueeze(-1)).mean(dim=1)  # (H_KV, M)
                top_r = torch.topk(sc_raw_pool, k=k_062, dim=-1).indices.cpu().tolist()
                top_c = torch.topk(sc_cal_pool, k=k_062, dim=-1).indices.cpu().tolist()

                for hkv in range(H_KV):
                    pr = p_raw[hkv].cpu().tolist()
                    pc = p_cal[hkv].cpu().tolist()
                    dm_r = max(pr)
                    dm_c = max(pc)
                    hr = -sum(x * math.log(max(x, 1e-15)) for x in pr) / logG
                    hc = -sum(x * math.log(max(x, 1e-15)) for x in pc) / logG
                    dmax_raw_all.append(dm_r); h_raw_all.append(hr)
                    dmax_cal_all.append(dm_c); h_cal_all.append(hc)
                    per_layer_stats[li]["dmax_raw"].append(dm_r)
                    per_layer_stats[li]["dmax_cal"].append(dm_c)
                    per_layer_stats[li]["h_raw"].append(hr)
                    per_layer_stats[li]["h_cal"].append(hc)
                    if 10 <= li <= 24:
                        dmax_raw_mid.append(dm_r); h_raw_mid.append(hr)
                        dmax_cal_mid.append(dm_c); h_cal_mid.append(hc)

                    # CV of effective head scales (0 = perfectly equalized)
                    se_l = sigma_exact[hkv].cpu().tolist()
                    ec_l = eff_cal[hkv].cpu().tolist()
                    sigma_ratio_cv_raw.append(statistics.stdev(se_l) / max(1e-12, statistics.mean(se_l)))
                    sigma_ratio_cv_cal.append(statistics.stdev(ec_l) / max(1e-12, statistics.mean(ec_l)))

                    # Covariance analysis: a_raw = 1/G, a_cal = (1/G)/sigma_hat_g
                    C_h = C[hkv]
                    a_raw = torch.full((G,), 1.0 / G, device=dev)
                    a_cal = (1.0 / G) / sigma_hat[hkv].clamp_min(1e-12)
                    ca_raw = C_h @ a_raw
                    ca_cal = C_h @ a_cal
                    var_raw = float((a_raw * ca_raw).sum().item())
                    var_cal = float((a_cal * ca_cal).sum().item())
                    diag_var_raw = float((a_raw.square() * torch.diag(C_h)).sum().item())
                    diag_var_cal = float((a_cal.square() * torch.diag(C_h)).sum().item())
                    if var_raw > 1e-12 and diag_var_raw > 1e-12:
                        c_raw_sh = ((a_raw * ca_raw) / var_raw).cpu().tolist()
                        cov_max_pos_raw.append(max(c_raw_sh))
                        cov_min_share_raw.append(min(c_raw_sh))
                        nf_r = sum(1 for x in c_raw_sh if x < 0.0) / float(G)
                        cov_neg_frac_raw.append(nf_r)
                        per_layer_stats[li]["neg_c_raw"].append(nf_r)
                        cov_eff_var_ratio_raw.append(var_raw / diag_var_raw)
                    if var_cal > 1e-12 and diag_var_cal > 1e-12:
                        c_cal_sh = ((a_cal * ca_cal) / var_cal).cpu().tolist()
                        cov_max_pos_cal.append(max(c_cal_sh))
                        cov_min_share_cal.append(min(c_cal_sh))
                        nf_c = sum(1 for x in c_cal_sh if x < 0.0) / float(G)
                        cov_neg_frac_cal.append(nf_c)
                        per_layer_stats[li]["neg_c_cal"].append(nf_c)
                        cov_eff_var_ratio.append(var_cal / diag_var_cal)

                    # Mean off-diagonal correlation rho_gh
                    inv_se = sigma_exact[hkv].clamp_min(1e-12).reciprocal()
                    corr = C_h * (inv_se.unsqueeze(1) * inv_se.unsqueeze(0))
                    off_sum = float(corr.sum().item() - torch.diag(corr).sum().item())
                    off_mean = off_sum / float(G * (G - 1))
                    cov_offdiag_corr_all.append(off_mean)
                    per_layer_stats[li]["offdiag_corr"].append(off_mean)

                    sr, sc = set(top_r[hkv]), set(top_c[hkv])
                    top1_jacc_raw_vs_cal.append(len(sr & sc) / max(1, len(sr | sc)))

                # Advance hidden state with dense attention for exact next-layer q_0
                ao = torch.nn.functional.scaled_dot_product_attention(
                    q,
                    torch.cat([runner.k_caches[li][:, :, :L, :], k], dim=2),
                    torch.cat([runner.v_caches[li][:, :, :L, :], v], dim=2),
                    is_causal=False,
                    enable_gqa=True,
                )
                h = resid + sa.o_proj(ao.transpose(1, 2).contiguous().view(1, 1, runner.hidden_size))
                h = h + layer.mlp(layer.post_attention_layernorm(h))

        # Part 2: Multi-step decode block-set churn across first `churn_steps` verify steps at 6.25%
        t_churn: dict[str, Any] = {"id": task["id"], "suite": task["suite"], "modes": {}}
        ns_use = min(runner.n_split_max, choose_n_split(1, H_KV, n_sms, min_blks_per_split=2, k_blocks=k_062))
        lprev_t = torch.empty((1,), dtype=torch.int32, device=dev)

        for lbl, m in churn_modes:
            for li in range(n_l):
                runner.k_caches[li][:, :, L : L + 80, :].zero_()
                runner.v_caches[li][:, :, L : L + 80, :].zero_()
            for li in range(runner.n_dlayers):
                runner.dk_caches[li][:, :, runner.cur_D_win : runner.cur_D_win + 80, :].zero_()
                runner.dv_caches[li][:, :, runner.cur_D_win : runner.cur_D_win + 80, :].zero_()

            anchor = runner.cur_anchor
            t_len = L
            d_len = runner.cur_D_win
            prev_sets: dict[tuple[int, int], set[int]] = {}
            step_jaccs_all, step_jaccs_mid = [], []
            step0_gold_mid, step_later_gold_mid = [], []
            tot_prop = tot_acc = 0

            for st in range(args.churn_steps):
                d_toks = []
                cur_in = anchor
                for j in range(runner.K):
                    dl = runner._draft_step_1(cur_in, d_len + j)
                    nxt = int(dl.argmax().item())
                    d_toks.append(nxt)
                    cur_in = nxt

                v_ids = torch.tensor([[anchor] + d_toks], dtype=torch.long, device=dev)
                lprev_t[0] = t_len
                pos = torch.arange(t_len, t_len + runner.QL, device=dev, dtype=torch.long).unsqueeze(0)
                hh = target.model.embed_tokens(v_ids)
                c_r, s_r = target.model.rotary_emb(hh, pos)
                c_r, s_r = c_r.unsqueeze(1), s_r.unsqueeze(1)

                with torch.no_grad():
                    for li, layer in enumerate(target.model.layers):
                        resid = hh
                        hn = layer.input_layernorm(hh)
                        sa = layer.self_attn
                        q = sa.q_proj(hn).view(1, runner.QL, runner.H_Q, D).transpose(1, 2)
                        k = sa.k_proj(hn).view(1, runner.QL, H_KV, D).transpose(1, 2)
                        v = sa.v_proj(hn).view(1, runner.QL, H_KV, D).transpose(1, 2)
                        q, k = apply_rope(q, k, c_r, s_r)
                        runner.k_caches[li][0, :, t_len : t_len + runner.QL, :].copy_(k[0])
                        runner.v_caches[li][0, :, t_len : t_len + runner.QL, :].copy_(v[0])
                        q5 = q.view(1, H_KV, G, runner.QL, D).permute(0, 1, 3, 2, 4).contiguous()

                        sc_p = score_stage1_fair(
                            m, q5, runner.cur_sums[li], runner.cur_scores_buf,
                            w_mean=runner.w_mean, w_anchor=runner.w_anchor, w_anchor75=runner.w_anchor75, alpha=alpha,
                        )
                        sel_idx = torch.topk(sc_p, k=k_062, dim=-1).indices.sort(dim=-1).values.to(torch.int32).contiguous()
                        sel_cpu = sel_idx[0].cpu().tolist()
                        for hkv in range(H_KV):
                            cur_set = set(sel_cpu[hkv])
                            key = (li, hkv)
                            if key in prev_sets:
                                ps = prev_sets[key]
                                jv = len(cur_set & ps) / max(1, len(cur_set | ps))
                                step_jaccs_all.append(jv)
                                if 10 <= li <= 24:
                                    step_jaccs_mid.append(jv)
                            prev_sets[key] = cur_set
                            if 10 <= li <= 24 and gold_set:
                                gr = len(cur_set & gold_set) / float(len(gold_set))
                                if st == 0:
                                    step0_gold_mid.append(gr)
                                else:
                                    step_later_gold_mid.append(gr)

                        _qwen_stage3_dynlen_gather_param_kernel[(ns_use, H_KV)](
                            q5, runner.k_caches[li], runner.v_caches[li], sel_idx, lprev_t,
                            runner.mid_o, runner.mid_lse, runner.cur_body_lo, runner.cur_body_hi, k_062, runner.sm_scale,
                            q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                            runner.k_caches[li].stride(0), runner.k_caches[li].stride(1), runner.k_caches[li].stride(2),
                            sel_idx.stride(0), sel_idx.stride(1),
                            runner.mid_o.stride(0), runner.mid_o.stride(1), runner.mid_o.stride(2), runner.mid_o.stride(3), runner.mid_o.stride(4),
                            runner.mid_lse.stride(0), runner.mid_lse.stride(1), runner.mid_lse.stride(2), runner.mid_lse.stride(3),
                            H_KV=H_KV, N_SPLIT=ns_use, Q_LEN=runner.QL, GQA=G, QG_PAD=runner.QG_PAD, D=D, B_BLK=runner.b_blk,
                            num_warps=4,
                        )
                        ao5 = merge_splits(runner.mid_o[:, :, :ns_use], runner.mid_lse[:, :, :ns_use])
                        ao = ao5.permute(0, 2, 1, 3, 4).contiguous().view(1, runner.QL, runner.hidden_size)
                        hh = resid + sa.o_proj(ao)
                        hh = hh + layer.mlp(layer.post_attention_layernorm(hh))

                    t_arg = target.lm_head(target.model.norm(hh))[0].argmax(dim=-1).tolist()
                n_acc = 0
                for j in range(runner.K):
                    if t_arg[j] == d_toks[j]:
                        n_acc += 1
                    else:
                        break
                if n_acc == runner.K:
                    runner._draft_step_1(d_toks[runner.K - 1], d_len + runner.K)
                tot_prop += runner.K
                tot_acc += n_acc
                emitted = d_toks[:n_acc] + [t_arg[n_acc]]
                if any(tk in eos_ids for tk in emitted):
                    break
                t_len += n_acc + 1
                d_len += n_acc + 1
                anchor = t_arg[n_acc]

            arm_ref_key = f"{lbl}_6.25%"
            t_churn["modes"][lbl] = {
                "step_to_step_jaccard_all": round(statistics.mean(step_jaccs_all), 4) if step_jaccs_all else None,
                "step_to_step_jaccard_mid": round(statistics.mean(step_jaccs_mid), 4) if step_jaccs_mid else None,
                "step0_gold_recall_mid": round(100.0 * statistics.mean(step0_gold_mid), 2) if step0_gold_mid else None,
                "later_steps_gold_recall_mid": round(100.0 * statistics.mean(step_later_gold_mid), 2) if step_later_gold_mid else None,
                "spec_acc_8steps_pct": round(100.0 * tot_acc / max(1, tot_prop), 2),
                "task_passed": pass_lookup.get(task["id"], {}).get(arm_ref_key),
            }
        churn_per_task.append(t_churn)

        if (ti + 1) % 10 == 0 or ti == 0:
            print(
                f"  [P1-1 {ti+1:2d}/{len(tasks)}] {task['id']}: Dmax raw={statistics.mean(dmax_raw_all):.4f}->cal={statistics.mean(dmax_cal_all):.4f} | "
                f"H_scale raw={statistics.mean(h_raw_all):.4f}->cal={statistics.mean(h_cal_all):.4f} | "
                f"offdiag_corr={statistics.mean(cov_offdiag_corr_all):.4f}",
                flush=True,
            )

    # Aggregate churn overall and stratified by Pass vs Fail
    churn_summary = {}
    for lbl, _ in churn_modes:
        vals_all = [x["modes"][lbl] for x in churn_per_task if x["modes"][lbl]["step_to_step_jaccard_all"] is not None]
        passed = [v for v in vals_all if v["task_passed"] == 1]
        failed = [v for v in vals_all if v["task_passed"] == 0]

        def _agg_c(sub):
            if not sub:
                return None
            l_gold = [v["later_steps_gold_recall_mid"] for v in sub if v["later_steps_gold_recall_mid"] is not None]
            return {
                "n": len(sub),
                "step_jaccard_all": round(statistics.mean(v["step_to_step_jaccard_all"] for v in sub), 4),
                "step_jaccard_mid": round(statistics.mean(v["step_to_step_jaccard_mid"] for v in sub), 4),
                "step0_gold_recall_mid_pct": round(statistics.mean(v["step0_gold_recall_mid"] for v in sub), 2),
                "later_gold_recall_mid_pct": round(statistics.mean(l_gold), 2) if l_gold else None,
                "spec_acc_8steps_pct": round(statistics.mean(v["spec_acc_8steps_pct"] for v in sub), 2),
            }

        churn_summary[lbl] = {"overall": _agg_c(vals_all), "passed": _agg_c(passed), "failed": _agg_c(failed)}

    out = {
        "entry_id": "V51_P1_1_MEANG_SCALE_COVARIANCE_AND_MULTISTEP_CHURN",
        "hardware": {"gpu_name": torch.cuda.get_device_name(0), "sm_count": n_sms},
        "target_model": Path(args.target).name,
        "n_tasks": len(tasks), "n_layers": n_l, "H_KV": H_KV, "GQA": G,
        "uniform_share": round(1.0 / G, 4),
        "meang_score_scale_balance_independent_exact_sigma": {
            "note": "Evaluated using INDEPENDENT exact centered sigma_g = sqrt(Var_m[v_g^T (u_m - u_bar)]), NOT calibrator sigma_hat_g. Distinct from MaxG argmax block ownership.",
            "raw_meang": {
                "D_max_all_layers": round(statistics.mean(dmax_raw_all), 4),
                "D_max_mid_layers_10_24": round(statistics.mean(dmax_raw_mid), 4),
                "H_scale_all_layers": round(statistics.mean(h_raw_all), 4),
                "H_scale_mid_layers_10_24": round(statistics.mean(h_raw_mid), 4),
                "effective_scale_cv": round(statistics.mean(sigma_ratio_cv_raw), 4),
            },
            "calibrated_meang_s128": {
                "D_max_all_layers": round(statistics.mean(dmax_cal_all), 4),
                "D_max_mid_layers_10_24": round(statistics.mean(dmax_cal_mid), 4),
                "H_scale_all_layers": round(statistics.mean(h_cal_all), 4),
                "H_scale_mid_layers_10_24": round(statistics.mean(h_cal_mid), 4),
                "effective_scale_cv": round(statistics.mean(sigma_ratio_cv_cal), 4),
            },
            "topk_jaccard_raw_vs_cal_625": round(statistics.mean(top1_jacc_raw_vs_cal), 4),
        },
        "meang_covariance_and_signed_contributions": {
            "note": "C_gh = Cov_m(s_g, s_h); Var(P) = a^T C a; signed contribution c_g = a_g (C a)_g (may be negative; never coerced into a probability distribution).",
            "mean_offdiag_head_corr": round(statistics.mean(cov_offdiag_corr_all), 4),
            "raw_meang": {
                "mean_max_signed_share_cg_over_var": round(statistics.mean(cov_max_pos_raw), 4),
                "mean_min_signed_share_cg_over_var": round(statistics.mean(cov_min_share_raw), 4),
                "frac_heads_negative_cg": round(statistics.mean(cov_neg_frac_raw), 4),
                "var_over_diag_var_ratio": round(statistics.mean(cov_eff_var_ratio_raw), 4),
            },
            "calibrated_meang_s128": {
                "mean_max_signed_share_cg_over_var": round(statistics.mean(cov_max_pos_cal), 4),
                "mean_min_signed_share_cg_over_var": round(statistics.mean(cov_min_share_cal), 4),
                "frac_heads_negative_cg": round(statistics.mean(cov_neg_frac_cal), 4),
                "var_over_diag_var_ratio": round(statistics.mean(cov_eff_var_ratio), 4),
            },
        },
        "per_layer_summary": {
            str(li): {k: round(statistics.mean(v), 4) for k, v in d.items() if v}
            for li, d in per_layer_stats.items()
        },
        "multistep_block_churn_625": churn_summary,
        "multistep_churn_per_task": churn_per_task,
        "wall_sec": round(time.monotonic() - t0, 1),
    }

    out_fp = Path(args.out)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    out_fp.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== P1-1 SUMMARY ===", flush=True)
    print(json.dumps({k: out[k] for k in ("meang_score_scale_balance_independent_exact_sigma", "meang_covariance_and_signed_contributions", "multistep_block_churn_625")}, indent=2), flush=True)
    print(f"[DONE P1-1] -> {out_fp} ({out['wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
