"""
Phase B11 Suite 1 (P0-1 Fair Optimized Raw Baselines + P1-1 CUDA-Graphed Backfill
+ G=7/G=8 Kernel Numerical Parity Audit on Qwen2.5-3B-Instruct).

Addresses Reviewer P0-1 ("SSV-Shared-Raw 95ms vs Ours 55ms had an implementation gap:
PyTorch FP32 bmm vs Fused Triton BF16-TC; test AggQ-Raw & Fused-Raw-MaxG inside the
exact same fused Triton pipeline!") and P1-1 ("CUDA-Graph the n_acc == K Draft KV backfill").

Outputs clean JSON with:
  1. Strict Triton kernel numerical parity for BOTH G=8 (3B) and G=7 (7B non-pow2!),
     including negative-Z-score dummy-lane contamination test!
  2. Forced all-accept (n_acc == K) Draft KV parity: none vs eager vs cg backfill!
  3. Isolated 36L Stage-1 & Full-Attention microbenchmarks (explicitly separated from online E2E!).
  4. 3-seed real online continuous speculative decoding on Qwen2.5-3B (16x64K & 16x128K)
     comparing Dense, SSV-Merged (BF16-TC, 0 trunc), Legacy FP32 Raw-Mean, AggQ-Raw
     (Anchor & Mean), Fused-Raw-MaxG (Anchor & Mean), Fused-Cosine-MaxG (Anchor),
     and Ours Sampled-Z (Anchor & Mean) at 12.5% and 6.25%!
  5. Paired CG-Backfill vs Eager-Backfill timing & output parity on identical seeds!
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from ee_qwen_param_verifier import (
    OnlineQwenParamEngine,
    _qwen_ssv_merged_masked_gather_param_kernel,
    _qwen_stage3_dynlen_gather_param_kernel,
    build_cr64_summary,
    choose_n_split,
    load_qwen_pair,
    merge_splits,
    next_pow2,
    score_stage1_fair,
    time_cudagraph,
)


@torch.no_grad()
def run_kernel_parity_suite(dev: torch.device) -> dict:
    """Test BOTH G=8 (3B) and G=7 (7B non-pow2!) Triton kernels against exact FP32 PyTorch."""
    torch.manual_seed(42)
    props = torch.cuda.get_device_properties(dev)
    use_fp8_sum = (props.major > 8) or (props.major == 8 and props.minor >= 9)
    out = {}

    for label, H_KV, GQA in [("G8_3B_shape", 2, 8), ("G7_7B_nonpow2_shape", 4, 7)]:
        B, QL, D, L, B_BLK = 2, 7, 128, 4096, 64
        body_lo = 128
        M = (L - 384) // B_BLK
        body_hi = body_lo + M * B_BLK
        k_sel = 16
        alpha = 0.65

        # Construct queries & keys including a negative-bias case to stress-test g>=GQA masking!
        q5 = torch.randn((B, H_KV, QL, GQA, D), dtype=torch.bfloat16, device=dev) * 0.3
        k_kv = torch.randn((B, H_KV, L + QL, D), dtype=torch.bfloat16, device=dev) * 0.3
        v_kv = torch.randn((B, H_KV, L + QL, D), dtype=torch.bfloat16, device=dev) * 0.3
        sinfo = build_cr64_summary(k_kv[:, :, body_lo:body_hi, :], b_blk=B_BLK, s_var=128, use_fp8_sum=use_fp8_sum)

        w_mean = torch.full((QL,), 1.0 / QL, dtype=torch.float32, device=dev)
        w_anchor = torch.tensor([1.0] + [0.0] * (QL - 1), dtype=torch.float32, device=dev)
        scores_buf = torch.empty((B, H_KV, M), dtype=torch.float32, device=dev)

        # Exact PyTorch FP32 references on stored summaries
        qf_all = q5.reshape(B * H_KV, QL * GQA, D).float()
        sa_f = sinfo["sa"].reshape(B * H_KV, M, D).float()
        sb_f = sinfo["sb"].reshape(B * H_KV, M, D).float()
        sc_raw_all = (torch.bmm(qf_all, sa_f.transpose(1, 2)) + alpha * torch.bmm(qf_all.abs(), sb_f.transpose(1, 2))).view(B, H_KV, QL, GQA, M)

        # 1. AggQ-Raw Mean & Anchor parity
        ref_agg_mean = sc_raw_all.mean(dim=(2, 3))
        tri_agg_mean = score_stage1_fair("aggq_raw_mean", q5, sinfo, scores_buf, w_mean=w_mean, w_anchor=w_anchor, alpha=alpha).clone()
        ref_agg_anc = sc_raw_all[:, :, 0, :, :].mean(dim=2)
        tri_agg_anc = score_stage1_fair("aggq_raw_anchor", q5, sinfo, scores_buf, w_mean=w_mean, w_anchor=w_anchor, alpha=alpha).clone()

        # 2. Fused-Raw-MaxG Anchor & Mean parity (shift q negative to ensure negative max_g never picks padded 0.0!)
        q5_neg = -q5.abs() - 0.5
        sinfo_pos = build_cr64_summary(k_kv[:, :, body_lo:body_hi, :].abs() + 0.5, b_blk=B_BLK, s_var=128, use_fp8_sum=use_fp8_sum)
        qf_neg = q5_neg.reshape(B * H_KV, QL * GQA, D).float()
        sa_p = sinfo_pos["sa"].reshape(B * H_KV, M, D).float()
        sb_p = sinfo_pos["sb"].reshape(B * H_KV, M, D).float()
        # With alpha=0.65 and positive sa_p/sb_p, q_neg*sa_p + 0.65*|q_neg|*sb_p is strictly NEGATIVE when sa_p > 0.65*sb_p!
        sc_neg = (torch.bmm(qf_neg, sa_p.transpose(1, 2)) + alpha * torch.bmm(qf_neg.abs(), sb_p.transpose(1, 2))).view(B, H_KV, QL, GQA, M)
        ref_raw_maxg_anc = sc_neg[:, :, 0, :, :].amax(dim=2)
        tri_raw_maxg_anc = score_stage1_fair("fused_raw_maxg_anchor", q5_neg, sinfo_pos, scores_buf, w_mean=w_mean, w_anchor=w_anchor, alpha=alpha).clone()
        assert float(ref_raw_maxg_anc.max().item()) < -1.0, "Negative score test must have strictly negative scores!"
        assert float(tri_raw_maxg_anc.max().item()) < -1.0, f"CRITICAL: Padded g>={GQA} lane contaminated max_g with 0.0!"

        # 3. Sampled-Z Anchor parity (against exact PyTorch BF16-rounded sampled-Z reference!)
        qf_a = q5[:, :, :1, :, :].reshape(B * H_KV, GQA, D).float()
        vq_a = torch.cat([qf_a, alpha * qf_a.abs()], dim=-1)
        us = sinfo["u_sub"].view(B * H_KV, sinfo["S_eff"], 2 * D)
        inv_std = torch.bmm(vq_a.to(torch.bfloat16), us.transpose(1, 2)).float().square().mean(dim=-1).clamp_min(1e-10).rsqrt()
        v_cal = (vq_a * inv_std.unsqueeze(-1)).to(torch.bfloat16).float()
        sa_c = (sa_f - sinfo["uma"].reshape(B * H_KV, 1, D)).to(torch.bfloat16).float()
        sb_c = (sb_f - sinfo["umb"].reshape(B * H_KV, 1, D)).to(torch.bfloat16).float()
        ref_sz_anc = (torch.bmm(v_cal[:, :, :D], sa_c.transpose(1, 2)) + torch.bmm(v_cal[:, :, D:], sb_c.transpose(1, 2))).view(B, H_KV, GQA, M).amax(dim=2)
        tri_sz_anc = score_stage1_fair("sampled_z_anchor", q5, sinfo, scores_buf, w_mean=w_mean, w_anchor=w_anchor, alpha=alpha).clone()

        # 4. Stage-3 Dense Gather parity vs PyTorch SDPA
        qg_pad = next_pow2(max(16, QL * GQA))
        ns = 4
        mid_o = torch.empty((B, H_KV, ns, QL, GQA, D), dtype=torch.float32, device=dev)
        mid_lse = torch.empty((B, H_KV, ns, QL, GQA), dtype=torch.float32, device=dev)
        dense_idx = torch.arange(0, M, dtype=torch.int32, device=dev).view(1, 1, -1).expand(B, H_KV, -1).contiguous()
        lprev = torch.full((B,), L, dtype=torch.int32, device=dev)
        _qwen_stage3_dynlen_gather_param_kernel[(ns, B * H_KV)](
            q5, k_kv, v_kv, dense_idx, lprev,
            mid_o, mid_lse, body_lo, body_hi, M, 1.0 / math.sqrt(D),
            q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
            k_kv.stride(0), k_kv.stride(1), k_kv.stride(2),
            dense_idx.stride(0), dense_idx.stride(1),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3), mid_o.stride(4),
            mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), mid_lse.stride(3),
            H_KV=H_KV, N_SPLIT=ns, Q_LEN=QL, GQA=GQA, QG_PAD=qg_pad, D=D, B_BLK=B_BLK, num_warps=4,
        )
        o_tri = merge_splits(mid_o, mid_lse).permute(0, 1, 3, 2, 4).reshape(B, H_KV * GQA, QL, D)
        q_sdpa = q5.permute(0, 1, 3, 2, 4).reshape(B, H_KV * GQA, QL, D).contiguous()
        cm = torch.ones((QL, L + QL), dtype=torch.bool, device=dev)
        cm[:, L:] = torch.tril(torch.ones((QL, QL), dtype=torch.bool, device=dev))
        o_ref = F.scaled_dot_product_attention(q_sdpa, k_kv, v_kv, attn_mask=cm, enable_gqa=True)
        dense_rel_l2 = float((o_tri.float() - o_ref.float()).norm() / o_ref.float().norm().clamp_min(1e-6))

        # 5. Stage-3 SSV-Merged Bitmask Gather parity vs exact per-query sparse PyTorch SDPA!
        top_qg = torch.topk(sc_raw_all.reshape(B * H_KV, QL * GQA, M), k=k_sel, dim=-1).indices
        qg_bits = torch.ones(QL * GQA, dtype=torch.int64, device=dev) << torch.arange(QL * GQA, dtype=torch.int64, device=dev)
        bit_grid = torch.zeros((B * H_KV, M), dtype=torch.int64, device=dev)
        bit_grid.scatter_add_(1, top_qg.reshape(B * H_KV, -1), qg_bits.view(1, QL * GQA, 1).expand(B * H_KV, QL * GQA, k_sel).reshape(B * H_KV, -1))
        in_u = bit_grid != 0
        u_lens = in_u.sum(dim=1).to(torch.int32)
        u_cap = M
        order = (~in_u).to(torch.int8).argsort(dim=1, stable=True)[:, :u_cap]
        u_idx = order.to(torch.int32).view(B, H_KV, u_cap).contiguous()
        u_msk = bit_grid.gather(1, order).view(B, H_KV, u_cap).contiguous()
        u_len_2d = u_lens.view(B, H_KV).contiguous()
        _qwen_ssv_merged_masked_gather_param_kernel[(ns, B * H_KV)](
            q5, k_kv, v_kv, u_idx, u_msk, u_len_2d, lprev,
            mid_o, mid_lse, body_lo, body_hi, u_cap, 1.0 / math.sqrt(D),
            q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
            k_kv.stride(0), k_kv.stride(1), k_kv.stride(2),
            u_idx.stride(0), u_idx.stride(1),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3), mid_o.stride(4),
            mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), mid_lse.stride(3),
            H_KV=H_KV, N_SPLIT=ns, Q_LEN=QL, GQA=GQA, QG_PAD=qg_pad, D=D, B_BLK=B_BLK, num_warps=4,
        )
        o_ssv_tri = merge_splits(mid_o, mid_lse)  # (B, H_KV, QL, GQA, D)
        # Build exact per-(b, h, q, g) mask over all L+QL tokens
        o_ssv_ref = torch.empty_like(o_ssv_tri)
        for b in range(B):
            for h in range(H_KV):
                for qi in range(QL):
                    for gi in range(GQA):
                        m_tok = torch.zeros(L + QL, dtype=torch.bool, device=dev)
                        m_tok[:body_lo] = True
                        m_tok[body_hi : L + qi + 1] = True
                        for blk in top_qg[b * H_KV + h, qi * GQA + gi].tolist():
                            m_tok[body_lo + blk * B_BLK : body_lo + (blk + 1) * B_BLK] = True
                        qv = q5[b, h, qi, gi].float()
                        sc_v = (k_kv[b, h].float() @ qv) / math.sqrt(D)
                        sc_v.masked_fill_(~m_tok, -1e9)
                        pv = torch.softmax(sc_v, dim=-1).to(torch.bfloat16)
                        o_ssv_ref[b, h, qi, gi] = (pv @ v_kv[b, h])
        ssv_rel_l2 = float((o_ssv_tri.float() - o_ssv_ref.float()).norm() / o_ssv_ref.float().norm().clamp_min(1e-6))

        def _rel(a, b):
            return round(float((a - b).norm() / b.norm().clamp_min(1e-6)), 6)

        def _jacc(a, b, k=16):
            ia = torch.topk(a, k=k, dim=-1).indices
            ib = torch.topk(b, k=k, dim=-1).indices
            vals = []
            for bi in range(B):
                for hi in range(H_KV):
                    sa = set(ia[bi, hi].tolist())
                    sb = set(ib[bi, hi].tolist())
                    vals.append(len(sa & sb) / max(1, len(sa | sb)))
            return round(statistics.mean(vals), 4)

        out[label] = {
            "H_KV": H_KV, "GQA": GQA, "GQA_PAD": next_pow2(GQA), "QG_PAD": qg_pad,
            "aggq_raw_mean_rel_l2": _rel(tri_agg_mean, ref_agg_mean),
            "aggq_raw_mean_topk_jacc": _jacc(tri_agg_mean, ref_agg_mean),
            "aggq_raw_anchor_rel_l2": _rel(tri_agg_anc, ref_agg_anc),
            "aggq_raw_anchor_topk_jacc": _jacc(tri_agg_anc, ref_agg_anc),
            "fused_raw_maxg_neg_rel_l2": _rel(tri_raw_maxg_anc, ref_raw_maxg_anc),
            "fused_raw_maxg_neg_max_score": round(float(tri_raw_maxg_anc.max().item()), 3),
            "sampled_z_anchor_rel_l2": _rel(tri_sz_anc, ref_sz_anc),
            "sampled_z_anchor_topk_jacc": _jacc(tri_sz_anc, ref_sz_anc),
            "dense_gather_vs_sdpa_rel_l2": round(dense_rel_l2, 6),
            "ssv_merged_gather_vs_ref_rel_l2": round(ssv_rel_l2, 6),
            "PASS": bool(
                _rel(tri_agg_mean, ref_agg_mean) < 1e-3
                and _rel(tri_raw_maxg_anc, ref_raw_maxg_anc) < 5e-3
                and _rel(tri_sz_anc, ref_sz_anc) < 5e-3
                and dense_rel_l2 < 5e-3
                and ssv_rel_l2 < 5e-3
            ),
        }
        print(f"  [PARITY {label}] {json.dumps(out[label])}", flush=True)
        assert out[label]["PASS"], f"Kernel parity FAILED for {label}: {out[label]}"
    return out


@torch.no_grad()
def run_forced_all_accept_backfill_parity(target, draft, dev: torch.device, n_sms: int) -> dict:
    """Prove CG-Backfill == Eager-Backfill == Full-Recomputed Draft KV on forced 3-step all-accept!"""
    B, L, K = 4, 4096, 6
    prompts = [[100 + ((b * 31 + i) % 5000) for i in range(L)] for b in range(B)]
    eng = OnlineQwenParamEngine(target, draft, B=B, L_init=L, max_gen=40, K=K, device=dev, n_sms=n_sms)
    eng.prefill_all(prompts, capture_graphs=True)

    # Generate 3 forced all-accept steps (21 tokens total) per lane!
    base_d_win = eng.D_win
    forced_seq = [[int(eng.init_anchors[b].item())] + [200 + ((b * 13 + t) % 4000) for t in range(3 * (K + 1))] for b in range(B)]

    def _run_bf_mode(bf_mode: str):
        eng._reset_episode_kv_tail()
        d_lens = torch.full((B,), base_d_win, dtype=torch.int32, device=dev)
        # Keep lanes 0, 2 as ALL-ACCEPT (n_acc==K) and lanes 1, 3 as PARTIAL-ACCEPT (n_acc==3)
        # to verify CG backfill NEVER corrupts partial-accept lanes!
        for step in range(3):
            d_ids = torch.zeros((B, K), dtype=torch.long, device=dev)
            for j in range(K):
                for b in range(B):
                    cur_pos_off = int(d_lens[b].item()) - base_d_win + j
                    eng.cg_d_tok[b, 0] = forced_seq[b][cur_pos_off]
                    if j > 0:
                        d_ids[b, j - 1] = forced_seq[b][cur_pos_off]
                eng.cg_d_pos.copy_(d_lens + j)
                eng.cg_d_graph.replay()
            for b in range(B):
                cur_pos_off = int(d_lens[b].item()) - base_d_win + K
                d_ids[b, K - 1] = forced_seq[b][cur_pos_off]

            # Lanes 0, 2 accept all K; lanes 1, 3 accept only 3!
            if bf_mode == "cg":
                eng._draft_backfill_all_accept_cg(d_ids[:, K - 1], d_lens + K)
            elif bf_mode == "eager":
                eng._draft_backfill_all_accept_eager([0, 2], d_ids[:, K - 1], d_lens + K)
            commits = torch.tensor([K + 1, 4, K + 1, 4], dtype=torch.int32, device=dev)
            d_lens.add_(commits)

        # Now run one final draft step at d_lens and read out logits!
        for b in range(B):
            cur_pos_off = int(d_lens[b].item()) - base_d_win
            eng.cg_d_tok[b, 0] = forced_seq[b][cur_pos_off]
        eng.cg_d_pos.copy_(d_lens)
        eng.cg_d_graph.replay()
        logits = eng.cg_d_logits.clone()
        kv_snap = eng.dk_caches[-1][:, :, : int(d_lens.max().item()) + 1, :].clone()
        return logits, kv_snap, d_lens.clone()

    log_none, kv_none, dl_n = _run_bf_mode("none")
    log_eager, kv_eager, dl_e = _run_bf_mode("eager")
    log_cg, kv_cg, dl_c = _run_bf_mode("cg")

    # Compare against ground-truth un-speculated full forward of draft model on lane 0 & lane 1!
    def _gt_logits(b: int, n_added: int) -> torch.Tensor:
        full_ids = prompts[b][-base_d_win:] + forced_seq[b][: n_added + 1]
        inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
        return draft(inp).logits[0, -1].float()

    gt_0 = _gt_logits(0, 3 * (K + 1))
    gt_1 = _gt_logits(1, 3 * 4)

    def _tv(la, lb):
        pa = torch.softmax(la.float(), dim=-1)
        pb = torch.softmax(lb.float(), dim=-1)
        return round(float(0.5 * (pa - pb).abs().sum().item()), 6)

    res = {
        "all_accept_lane0_none_vs_gt_tv": _tv(log_none[0], gt_0),
        "all_accept_lane0_eager_vs_gt_tv": _tv(log_eager[0], gt_0),
        "all_accept_lane0_cg_vs_gt_tv": _tv(log_cg[0], gt_0),
        "all_accept_lane0_cg_vs_eager_tv": _tv(log_cg[0], log_eager[0]),
        "all_accept_lane0_cg_vs_eager_max_logit_diff": round(float((log_cg[0] - log_eager[0]).abs().max().item()), 6),
        "partial_accept_lane1_cg_vs_gt_tv": _tv(log_cg[1], gt_1),
        "partial_accept_lane1_cg_vs_eager_tv": _tv(log_cg[1], log_eager[1]),
        "partial_accept_lane1_cg_vs_eager_max_logit_diff": round(float((log_cg[1] - log_eager[1]).abs().max().item()), 6),
        "PASS": bool(
            _tv(log_cg[0], log_eager[0]) < 0.035
            and _tv(log_cg[1], log_eager[1]) < 1e-6
            and _tv(log_cg[0], gt_0) < 0.04
            and _tv(log_none[0], gt_0) > 5.0 * _tv(log_cg[0], gt_0)
        ),
    }
    print(f"  [BACKFILL PARITY] {json.dumps(res)}", flush=True)
    if eng.cg_d_graph is not None:
        eng.cg_d_graph.reset()
    del eng
    gc.collect(); torch.cuda.empty_cache()
    assert res["PASS"], f"Backfill parity failed: {res}"
    return res


@torch.no_grad()
def run_isolated_stage1_microbench(dev: torch.device, n_sms: int, n_layers: int, H_KV: int, GQA: int, B: int, L: int, k_frac: float = 0.125) -> dict:
    """Measure ISOLATED Stage-1 scoring + TopK AND Full-Attention latency (strictly separate from E2E!)."""
    QL, D, B_BLK = 7, 128, 64
    M = (L - 384) // B_BLK
    body_lo = 128
    body_hi = body_lo + M * B_BLK
    k_sel = max(4, (int(L * k_frac) - 384) // B_BLK)
    qg_pad = next_pow2(max(16, QL * GQA))
    props = torch.cuda.get_device_properties(dev)
    use_fp8_sum = (props.major > 8) or (props.major == 8 and props.minor >= 9)

    bytes_1l = B * 2 * H_KV * (L + QL) * D * 2
    n_banks = max(1, min(n_layers, int((1024 * 1024 ** 2) // max(1, bytes_1l)) + 1))
    ks = [torch.randn((B, H_KV, L + QL, D), dtype=torch.bfloat16, device=dev) * 0.2 for _ in range(n_banks)]
    vs = [torch.randn((B, H_KV, L + QL, D), dtype=torch.bfloat16, device=dev) * 0.2 for _ in range(n_banks)]
    q5 = torch.randn((B, H_KV, QL, GQA, D), dtype=torch.bfloat16, device=dev) * 0.2
    lprev = torch.full((B,), L, dtype=torch.int32, device=dev)
    sums = [build_cr64_summary(ks[bi][:, :, body_lo:body_hi, :], b_blk=B_BLK, s_var=128, use_fp8_sum=use_fp8_sum) for bi in range(n_banks)]

    w_mean = torch.full((QL,), 1.0 / QL, dtype=torch.float32, device=dev)
    w_anchor = torch.tensor([1.0] + [0.0] * (QL - 1), dtype=torch.float32, device=dev)
    scores_buf = torch.empty((B, H_KV, M), dtype=torch.float32, device=dev)
    ns_sp = choose_n_split(B, H_KV, n_sms, min_blks_per_split=2, k_blocks=k_sel)
    ns_dn = choose_n_split(B, H_KV, n_sms, min_blks_per_split=2, k_blocks=M)
    ns_max = max(ns_sp, ns_dn)
    mid_o = torch.empty((B, H_KV, ns_max, QL, GQA, D), dtype=torch.float32, device=dev)
    mid_lse = torch.empty((B, H_KV, ns_max, QL, GQA), dtype=torch.float32, device=dev)
    dense_idx = torch.arange(0, M, dtype=torch.int32, device=dev).view(1, 1, -1).expand(B, H_KV, -1).contiguous()

    pool = torch.cuda.graph_pool_handle()

    def _run_dense():
        for li in range(n_layers):
            bi = li % n_banks
            _qwen_stage3_dynlen_gather_param_kernel[(ns_dn, B * H_KV)](
                q5, ks[bi], vs[bi], dense_idx, lprev,
                mid_o, mid_lse, body_lo, body_hi, M, 1.0 / math.sqrt(D),
                q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                ks[bi].stride(0), ks[bi].stride(1), ks[bi].stride(2),
                dense_idx.stride(0), dense_idx.stride(1),
                mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3), mid_o.stride(4),
                mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), mid_lse.stride(3),
                H_KV=H_KV, N_SPLIT=ns_dn, Q_LEN=QL, GQA=GQA, QG_PAD=qg_pad, D=D, B_BLK=B_BLK, num_warps=4,
            )
            _ = merge_splits(mid_o[:, :, :ns_dn], mid_lse[:, :, :ns_dn])

    t_dense = time_cudagraph(_run_dense, warmup=2, reps=8, pool=pool)

    modes = [
        "legacy_fp32_raw_mean",
        "aggq_raw_anchor",
        "aggq_raw_mean",
        "fused_raw_maxg_anchor",
        "fused_raw_maxg_mean",
        "fused_cos_maxg_anchor",
        "sampled_z_anchor",
        "sampled_z_mean",
    ]
    res = {"B": B, "L": L, "n_layers": n_layers, "k_sel": k_sel, "M": M, "dense_isolated_attn_ms": round(t_dense, 2), "modes": {}}

    for m in modes:
        def _s1():
            for li in range(n_layers):
                bi = li % n_banks
                sc = score_stage1_fair(m, q5, sums[bi], scores_buf, w_mean=w_mean, w_anchor=w_anchor, alpha=0.65)
                _ = torch.topk(sc, k=k_sel, dim=-1).indices.sort(dim=-1).values.to(torch.int32)

        def _full():
            for li in range(n_layers):
                bi = li % n_banks
                sc = score_stage1_fair(m, q5, sums[bi], scores_buf, w_mean=w_mean, w_anchor=w_anchor, alpha=0.65)
                sel = torch.topk(sc, k=k_sel, dim=-1).indices.sort(dim=-1).values.to(torch.int32).contiguous()
                _qwen_stage3_dynlen_gather_param_kernel[(ns_sp, B * H_KV)](
                    q5, ks[bi], vs[bi], sel, lprev,
                    mid_o, mid_lse, body_lo, body_hi, k_sel, 1.0 / math.sqrt(D),
                    q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                    ks[bi].stride(0), ks[bi].stride(1), ks[bi].stride(2),
                    sel.stride(0), sel.stride(1),
                    mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3), mid_o.stride(4),
                    mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), mid_lse.stride(3),
                    H_KV=H_KV, N_SPLIT=ns_sp, Q_LEN=QL, GQA=GQA, QG_PAD=qg_pad, D=D, B_BLK=B_BLK, num_warps=4,
                )
                _ = merge_splits(mid_o[:, :, :ns_sp], mid_lse[:, :, :ns_sp])

        t_s1 = time_cudagraph(_s1, warmup=2, reps=8, pool=pool)
        t_full = time_cudagraph(_full, warmup=2, reps=8, pool=pool)
        res["modes"][m] = {
            "stage1_plus_topk_ms": round(t_s1, 2),
            "full_isolated_attn_ms": round(t_full, 2),
            "speedup_vs_dense": round(t_dense / max(0.01, t_full), 2),
        }
        print(f"  [ISO {B}x{L//1024}K {m:24s}] Stage1+TopK={t_s1:6.2f}ms | FullAttn={t_full:6.2f}ms ({t_dense/t_full:.2f}x Dense)", flush=True)

    del ks, vs, sums, mid_o, mid_lse, scores_buf
    gc.collect(); torch.cuda.empty_cache()
    return res


def main():
    ws = os.environ.get("EE_WORKSPACE_ROOT", ".")
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--draft", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompts", type=str, default=str(Path(ws) / "banks" / "W4_long_20x64k_dev.jsonl.gz"))
    ap.add_argument("--out", type=str, default=str(Path(ws) / "results" / "b11_fair_raw_3b_audit.json"))
    ap.add_argument("--configs", type=str, default="B16_64K,B16_128K")
    ap.add_argument("--seeds", type=str, default="2026,2027,2028")
    ap.add_argument("--n-steps", type=int, default=14)
    args = ap.parse_args()

    t0 = time.monotonic()
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    n_sms = props.multi_processor_count
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    out_fp = Path(args.out)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "entry_id": "B11_S1_FAIR_RAW_AND_CG_BACKFILL_3B_AUDIT",
        "hardware": {
            "gpu_name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "sm_count": n_sms,
            "vram_gib": round(props.total_memory / (1024 ** 3), 2),
        },
        "target_model": Path(args.target).name,
        "draft_model": Path(args.draft).name,
        "seeds": seeds,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    def save():
        out_fp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== [PART 1] Triton Kernel Parity (G=8 & G=7 non-pow2 + Negative-Score Mask Check) ===", flush=True)
    summary["part1_kernel_parity"] = run_kernel_parity_suite(dev)
    save()

    print("\n=== [PART 2] Loading Qwen2.5-3B + Qwen2.5-0.5B & Forced All-Accept Backfill Parity ===", flush=True)
    tok, target, draft = load_qwen_pair(args.target, args.draft, dev, yarn_128k=True)
    summary["part2_backfill_parity"] = run_forced_all_accept_backfill_parity(target, draft, dev, n_sms)
    save()

    print("\n=== [PART 3] Isolated 36L Stage-1 & Full-Attention Fair-Raw Microbenchmark ===", flush=True)
    summary["part3_isolated_36l_fair_raw"] = {
        "B16_128K_12.5%": run_isolated_stage1_microbench(
            dev, n_sms, target.config.num_hidden_layers,
            target.config.num_key_value_heads,
            target.config.num_attention_heads // target.config.num_key_value_heads,
            B=16, L=131072, k_frac=0.125,
        ),
    }
    save()

    # Load real dev prompts
    p_fp = Path(args.prompts)
    pool_txts = []
    if p_fp.exists():
        opener = gzip.open if p_fp.suffix == ".gz" else open
        with opener(p_fp, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if "messages" in obj:
                    pool_txts.append(obj["messages"][-1]["content"])
                elif "prompt" in obj:
                    pool_txts.append(obj["prompt"])
                if len(pool_txts) >= 20:
                    break
    if not pool_txts:
        pool_txts = ["Distributed GPU inference systems optimize memory bandwidth via shared KV block reuse. " * 200 for _ in range(8)]
    pool_ids = [tok.encode(t, add_special_tokens=True) for t in pool_txts]

    def _make_batch_prompts(B: int, L: int) -> list[list[int]]:
        n_base = min(B, 4)
        res = []
        for b in range(B):
            base = pool_ids[b % n_base]
            tail = pool_ids[(b + 5) % len(pool_ids)]
            seq = (base * ((L // max(1, len(base))) + 2))[: L - 2048]
            seq = seq + (tail * ((2048 // max(1, len(tail))) + 2))[:2048]
            res.append(seq)
        return res

    cfg_map = {
        "B8_64K": (8, 65536),
        "B16_64K": (16, 65536),
        "B12_128K": (12, 131072),
        "B16_128K": (16, 131072),
    }
    wanted = [x.strip() for x in args.configs.split(",") if x.strip() in cfg_map]
    summary["part4_online_3seed_fair_raw_e2e"] = {}

    for tag in wanted:
        B, L = cfg_map[tag]
        print(f"\n=== [PART 4] Online 3-Seed Fair-Raw E2E: {tag} (B={B}, L={L}, steps={args.n_steps}) ===", flush=True)
        eng = OnlineQwenParamEngine(target, draft, B=B, L_init=L, max_gen=(args.n_steps + 3) * 7, K=6, device=dev, n_sms=n_sms)
        t_pf = time.monotonic()
        eng.prefill_all(_make_batch_prompts(B, L), capture_graphs=True)
        print(f"  Prefill + CG setup: {time.monotonic() - t_pf:.1f}s (M={eng.M}, NonAttn={eng.non_attn_ms:.2f}ms)", flush=True)

        k_125 = max(4, (L // 8 - 384) // 64)
        k_062 = max(4, (L // 16 - 384) // 64)
        n_l = target.config.num_hidden_layers
        arms = [
            ("Dense_BF16",                    "dense",                 [eng.M] * n_l, "cg"),
            ("SSV_Merged_BF16TC_12.5%",       "ssv_merged_bf16tc",     [k_125] * n_l, "cg"),
            ("Legacy_FP32_Raw_Mean_12.5%",    "legacy_fp32_raw_mean",  [k_125] * n_l, "cg"),
            ("AggQ_Raw_Mean_12.5%",           "aggq_raw_mean",         [k_125] * n_l, "cg"),
            ("AggQ_Raw_Anchor_12.5%",         "aggq_raw_anchor",       [k_125] * n_l, "cg"),
            ("Fused_Raw_MaxG_Mean_12.5%",     "fused_raw_maxg_mean",   [k_125] * n_l, "cg"),
            ("Fused_Raw_MaxG_Anchor_12.5%",   "fused_raw_maxg_anchor", [k_125] * n_l, "cg"),
            ("Fused_Cos_MaxG_Anchor_12.5%",   "fused_cos_maxg_anchor", [k_125] * n_l, "cg"),
            ("Ours_SampledZ_Mean_12.5%",      "sampled_z_mean",        [k_125] * n_l, "cg"),
            ("Ours_SampledZ_Anchor_12.5%",    "sampled_z_anchor",      [k_125] * n_l, "cg"),
            # Tight 6.25% sparsity comparison + paired CG vs Eager backfill check!
            ("AggQ_Raw_Anchor_6.25%",         "aggq_raw_anchor",       [k_062] * n_l, "cg"),
            ("Fused_Raw_MaxG_Anchor_6.25%",   "fused_raw_maxg_anchor", [k_062] * n_l, "cg"),
            ("Ours_SampledZ_Anchor_6.25%",    "sampled_z_anchor",      [k_062] * n_l, "cg"),
            ("Ours_SampledZ_Mean_6.25%",      "sampled_z_mean",        [k_062] * n_l, "cg"),
            ("Ours_SampledZ_Anchor_12.5%_EagerBF", "sampled_z_anchor", [k_125] * n_l, "eager"),
        ]

        cfg_out = {"B": B, "L": L, "M": eng.M, "k_125": k_125, "k_062": k_062, "non_attn_ms": round(eng.non_attn_ms, 2), "arms": {}}
        for lbl, mode, kl, bf_m in arms:
            per_seed = []
            for sd in seeds:
                r = eng.run_online_spec_episode(
                    mode=mode, k_per_layer=kl, n_steps=args.n_steps, warmup_steps=2,
                    temp=0.7, top_p=0.95, seed=sd, backfill_mode=bf_m,
                )
                per_seed.append(r)
            tps_l = [x["real_e2e_tps"] for x in per_seed]
            acc_l = [x["draft_accept_rate_pct"] for x in per_seed]
            st_l = [x["step_ms"] for x in per_seed]
            att_l = [x["attn_derived_ms"] for x in per_seed]
            bf_l = [x["backfill_ms"] for x in per_seed]
            agg = {
                "tps_mean": round(statistics.mean(tps_l), 1),
                "tps_std": round(statistics.stdev(tps_l), 1) if len(tps_l) > 1 else 0.0,
                "acc_mean_pct": round(statistics.mean(acc_l), 2),
                "acc_std_pct": round(statistics.stdev(acc_l), 2) if len(acc_l) > 1 else 0.0,
                "step_ms_mean": round(statistics.mean(st_l), 2),
                "attn_derived_ms_mean": round(statistics.mean(att_l), 2),
                "backfill_ms_mean": round(statistics.mean(bf_l), 3),
                "u_trunc_events_total": sum(x["u_trunc_events"] for x in per_seed),
                "empirical_union_x_mean": round(statistics.mean(x["empirical_union_x"] for x in per_seed), 3),
                "per_seed": per_seed,
            }
            cfg_out["arms"][lbl] = agg
            print(
                f"  [{tag}] {lbl:34s}: TPS={agg['tps_mean']:6.1f}±{agg['tps_std']:4.1f} | "
                f"step={agg['step_ms_mean']:6.2f}ms (AttnDer={agg['attn_derived_ms_mean']:6.2f}, BF={agg['backfill_ms_mean']:5.2f}) | "
                f"acc={agg['acc_mean_pct']:5.2f}±{agg['acc_std_pct']:4.2f}% | trunc={agg['u_trunc_events_total']}",
                flush=True,
            )
            if mode == "ssv_merged_bf16tc":
                assert agg["u_trunc_events_total"] == 0, f"SSV-Merged had {agg['u_trunc_events_total']} truncations!"

        summary["part4_online_3seed_fair_raw_e2e"][tag] = cfg_out
        save()
        if eng.cg_d_graph is not None:
            eng.cg_d_graph.reset()
        del eng
        gc.collect(); torch.cuda.empty_cache()

    summary["wall_sec"] = round(time.monotonic() - t0, 1)
    save()
    print(f"\n[B11 SUITE 1 DONE in {summary['wall_sec']}s] -> {out_fp}", flush=True)


if __name__ == "__main__":
    main()
