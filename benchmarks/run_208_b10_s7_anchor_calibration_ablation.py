"""
Phase B10 Suite 7 — Controlled 4-Way Anchor x Calibration Ablation on GB10 (.208)

Directly answers the pre-submission reviewer's #1 suggested targeted ablation:
Fixed model (Qwen2.5-3B-Instruct 36L pure Full-Attention, 8:1 GQA, BF16 KV + Qwen2.5-0.5B draft),
fixed strictly causal Anchor pooling (q=0, 0.000000 future-draft leakage), fixed block scorer
(evaluated for BOTH CR64 alpha=0.65 AND Quest-64), fixed KV budgets (12.5% and 6.25%),
fixed candidate sequences, and fixed hardware (GB10 .208), varying ONLY cross-head calibration:
  1. Raw Anchor               : uncalibrated max_g s(q_0, m)
  2. Cosine Anchor            : query-norm normalized max_g s(q_0, m) / ||q_0||_2
  3. Exact Z-Score Anchor     : exact two-pass FP32 Z-score over all M blocks
  4. Sampled Z-Score Anchor   : our single-pass exact mu + S=128 strided variance (Ours)

Parts:
  - Part 1: White-box 152K-vocab TV (mean/max), Top-1 match, coupled FA/FR/PM, AND
            layer-averaged Top-k Block Selection Jaccard & Pooled-Score Cosine vs Exact Z-Score Anchor
            on the exact N=10 real 32K-64K prompts + locked K=6 candidates from B10-S1.
  - Part 2: 36-Layer Stage-1 Scoring Latency & Analytical Read-Volume Comparison (16x64K & 16x128K,
            FP8 E4M3 summaries, CUDA-Graphed) across BOTH Anchor (Q=1) and Multi-Query (Q=7),
            explicitly separating Two-Pass Score-Materialization vs Two-Pass Recomputation!
  - Part 3: 3-Seed (2026, 2027, 2028) Real Online Multi-Step Acceptance Rate & E2E TPS (16x64K,
            K=6, T=0.7) for all 4 CR64 Anchor arms + Live 6.25% Needle (N=12) across all 4 arms
            for BOTH CR64 and Quest-64.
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
import triton.language as tl
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _bench_helpers import (  # noqa: E402
    apply_rope,
    build_block_summaries,
    eval_skive_far_frr,
    filter_top_p,
    load_eval_prompts_or_fallback,
    prefill_chunked_kv_fast,
    triton_chunked_causal_gqa_attn,
)
import run_colab_h100_cross_hw_e2e as base  # noqa: E402
import run_b10_s6_presubmission_audit as s6  # noqa: E402

DEFAULT_TARGET_MODEL = os.environ.get("EE_QWEN_TARGET_MODEL", "Qwen/Qwen2.5-3B-Instruct")
DEFAULT_DRAFT_MODEL = os.environ.get("EE_QWEN_DRAFT_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
OUT = Path("results/b10_s7_anchor_calibration_ablation.json")


def _mean_std(vals: list[float]) -> dict:
    if not vals:
        return {"mean": 0.0, "std": 0.0, "values": []}
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {"mean": round(m, 3), "std": round(s, 3), "values": [round(v, 3) for v in vals]}


# ==============================================================================
# PART 1: White-Box 4-Way Anchor x Calibration (TV, Block Jaccard, cFA/cFR/PM)
# ==============================================================================
@torch.no_grad()
def qwen_verify_anchor_cal(
    model,
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
    summaries: list[dict],
    verify_ids: torch.Tensor,
    start_pos: int,
    *,
    scorer: str,      # "cr64" | "quest" | "dense"
    cal: str,         # "raw" | "cos" | "exact_z" | "sampled_z"
    k_keep_val: int,
    b_blk: int = 64,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    """Returns (logits [Q, V], top_idx_per_layer [36 x (H_kv, k)], pooled_scores_per_layer [36 x (H_kv, M)])."""
    cfg = model.config
    h_q = cfg.num_attention_heads
    h_kv = cfg.num_key_value_heads
    d = cfg.hidden_size // h_q
    gqa = h_q // h_kv
    dev = verify_ids.device
    ql = verify_ids.shape[1]

    pos = torch.arange(start_pos, start_pos + ql, device=dev, dtype=torch.long).unsqueeze(0)
    h = model.model.embed_tokens(verify_ids)
    cos, sin = model.model.rotary_emb(h, pos)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)

    sel_all = []
    pooled_all = []

    for li, layer in enumerate(model.model.layers):
        resid = h
        hn = layer.input_layernorm(h)
        sa = layer.self_attn
        q = sa.q_proj(hn).view(1, ql, h_q, d).transpose(1, 2)
        kn = sa.k_proj(hn).view(1, ql, h_kv, d).transpose(1, 2)
        vn = sa.v_proj(hn).view(1, ql, h_kv, d).transpose(1, 2)
        q, kn = apply_rope(q, kn, cos, sin)

        kc = k_caches[li]
        vc = v_caches[li]
        sinfo = summaries[li]
        M = sinfo["n_blks"]
        k_keep = min(int(k_keep_val), M)

        if scorer == "dense" or k_keep >= M:
            k_full = torch.cat([kc.unsqueeze(0), kn], dim=2)
            v_full = torch.cat([vc.unsqueeze(0), vn], dim=2)
            ao = triton_chunked_causal_gqa_attn(q, k_full, v_full, q_start=start_pos)
        else:
            # Strictly causal Anchor: ONLY slot 0 participates in block selection!
            q0 = q[0].view(h_kv, gqa, ql, d)[:, :, 0, :].float()  # [H_kv, G, D]
            if scorer == "quest":
                sc = torch.einsum("hgd,hmd->hgm", q0.clamp(max=0.0), sinfo["k_min"]) + torch.einsum("hgd,hmd->hgm", q0.clamp(min=0.0), sinfo["k_max"])
            else:  # cr64 alpha=0.65
                sc = torch.einsum("hgd,hmd->hgm", q0, sinfo["k_mean"]) + 0.65 * torch.einsum("hgd,hmd->hgm", q0.abs(), sinfo["k_rad"])

            if cal == "raw":
                sc_cal = sc
            elif cal == "cos":
                qn = q0.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                sc_cal = sc / qn
            elif cal == "exact_z":
                mu = sc.mean(dim=-1, keepdim=True)
                std = (sc - mu).square().mean(dim=-1, keepdim=True).clamp_min(1e-10).sqrt()
                sc_cal = (sc - mu) / std
            elif cal == "sampled_z":
                mu = sc.mean(dim=-1, keepdim=True)
                s_idx = torch.linspace(0, M - 1, steps=min(128, M), device=dev).long()
                std = (sc[..., s_idx] - mu).square().mean(dim=-1, keepdim=True).clamp_min(1e-10).sqrt()
                sc_cal = (sc - mu) / std
            else:
                raise ValueError(cal)

            pooled = sc_cal.amax(dim=1)  # [H_kv, M]
            top_idx = torch.topk(pooled, k=k_keep, dim=-1).indices.sort(dim=-1).values
            sel_all.append(top_idx.detach().cpu())
            pooled_all.append(pooled.detach().cpu())

            body_lo, body_hi = sinfo["body_lo"], sinfo["body_hi"]
            ao_parts = []
            for hk in range(h_kv):
                tok_idx = (body_lo + top_idx[hk].unsqueeze(1) * b_blk + torch.arange(b_blk, device=dev).unsqueeze(0)).reshape(-1)
                k_cat = torch.cat([kc[hk, :body_lo, :], kc[hk, tok_idx, :], kc[hk, body_hi:, :], kn[0, hk]], dim=0)
                v_cat = torch.cat([vc[hk, :body_lo, :], vc[hk, tok_idx, :], vc[hk, body_hi:, :], vn[0, hk]], dim=0)
                L_s = k_cat.shape[0]
                q_pos = torch.arange(L_s - ql, L_s, device=dev)[:, None]
                k_pos = torch.arange(0, L_s, device=dev)[None, :]
                cmask = k_pos <= q_pos
                qh = q[0, hk * gqa : (hk + 1) * gqa].unsqueeze(0)
                kh = k_cat.unsqueeze(0).unsqueeze(0).expand(1, gqa, L_s, d)
                vh = v_cat.unsqueeze(0).unsqueeze(0).expand(1, gqa, L_s, d)
                ao_parts.append(F.scaled_dot_product_attention(qh, kh, vh, attn_mask=cmask))
            ao = torch.cat(ao_parts, dim=1)

        ao = ao.transpose(1, 2).contiguous().view(1, ql, h_q * d)
        h = resid + sa.o_proj(ao)
        h = h + layer.mlp(layer.post_attention_layernorm(h))

    logits = model.lm_head(model.model.norm(h))[0]
    return logits, sel_all, pooled_all


def compute_jaccard_and_cos(sel_a, sel_b, pool_a, pool_b) -> tuple[float, float]:
    jacs = []
    coss = []
    for sa, sb, pa, pb in zip(sel_a, sel_b, pool_a, pool_b):
        for hk in range(sa.shape[0]):
            s1 = set(sa[hk].tolist())
            s2 = set(sb[hk].tolist())
            jacs.append(len(s1 & s2) / max(1, len(s1 | s2)))
            p1 = pa[hk].float()
            p2 = pb[hk].float()
            p1 = p1 - p1.mean()
            p2 = p2 - p2.mean()
            coss.append(float(F.cosine_similarity(p1.unsqueeze(0), p2.unsqueeze(0)).item()))
    return statistics.mean(jacs), statistics.mean(coss)


@torch.no_grad()
def run_part1_whitebox(
    target,
    draft,
    tok,
    dev: torch.device,
    *,
    prompts_jsonl: str | Path | None = None,
    banks_dir: str | Path | None = None,
) -> dict:
    print("\n=== [PART 1] Controlled 4-Way Anchor x Calibration White-Box (N=10, 32K-64K, CR64 & Quest) ===", flush=True)
    prompts_raw = load_eval_prompts_or_fallback(prompts_jsonl=prompts_jsonl, banks_dir=banks_dir, n_prompts=10)

    prompts = []
    for idx, txt in enumerate(prompts_raw):
        ids = tok.encode(txt, add_special_tokens=True)
        tlen = 32768 if idx % 2 == 0 else 65536
        if len(ids) < tlen:
            reps = (tlen // max(1, len(ids))) + 1
            ids = (ids * reps)[:tlen]
        else:
            ids = ids[:tlen]
        prompts.append((f"qwen_{idx}_{tlen//1024}k", torch.tensor([ids], dtype=torch.long, device=dev)))

    scorers = ("cr64", "quest")
    cals = ("raw", "cos", "exact_z", "sampled_z")
    fracs = (("12.5pct", 0.125), ("6.25pct", 0.0625))

    acc = {(sc, fl, c): [] for sc in scorers for fl, _ in fracs for c in cals}
    jac_acc = {(sc, fl, c): [] for sc in scorers for fl, _ in fracs for c in cals}
    cos_acc = {(sc, fl, c): [] for sc in scorers for fl, _ in fracs for c in cals}

    for pi, (ptag, pids) in enumerate(prompts):
        t0 = time.monotonic()
        L_p = pids.shape[1]
        kc, vc, last_h = prefill_chunked_kv_fast(target, pids, chunk_size=4096)
        sums = build_block_summaries(kc)
        M_tot = sums[0]["n_blks"]
        anchor = int(target.lm_head(last_h)[0, 0].argmax().item())

        # Identical K=6 verify candidates as B10-S1
        d_ctx = torch.cat([pids[:, -2048:], torch.tensor([[anchor]], device=dev)], dim=1)
        d1_toks, d1_probs = [], []
        cur = d_ctx.clone()
        for _ in range(6):
            dl = draft(cur).logits[0, -1].float()
            dp = filter_top_p(dl.unsqueeze(0), temp=0.7, top_p=0.95)[0]
            nt = int(dl.argmax().item())
            d1_toks.append(nt)
            d1_probs.append(float(dp[nt].item()))
            cur = torch.cat([cur, torch.tensor([[nt]], device=dev)], dim=1)

        v_ids = torch.tensor([[anchor] + d1_toks], dtype=torch.long, device=dev)
        ref_logits, _, _ = qwen_verify_anchor_cal(target, kc, vc, sums, v_ids, L_p, scorer="dense", cal="raw", k_keep_val=M_tot)

        blk_ref = {
            "raw_logits": ref_logits.detach().cpu(),
            "candidates": v_ids.detach().cpu(),
            "draft_probs": torch.tensor(d1_probs, dtype=torch.float32),
        }

        for fl, frac in fracs:
            k_bar = max(4, int(round(frac * M_tot)))
            for sc in scorers:
                # Run exact_z first as block-selection reference
                ez_logits, ez_sel, ez_pool = qwen_verify_anchor_cal(target, kc, vc, sums, v_ids, L_p, scorer=sc, cal="exact_z", k_keep_val=k_bar)
                for c in cals:
                    if c == "exact_z":
                        cl, csel, cpool = ez_logits, ez_sel, ez_pool
                    else:
                        cl, csel, cpool = qwen_verify_anchor_cal(target, kc, vc, sums, v_ids, L_p, scorer=sc, cal=c, k_keep_val=k_bar)
                    blk_c = {
                        "raw_logits": cl.detach().cpu(),
                        "candidates": v_ids.detach().cpu(),
                        "draft_probs": torch.tensor(d1_probs, dtype=torch.float32),
                    }
                    st = eval_skive_far_frr(blk_ref, blk_c)
                    acc[(sc, fl, c)].append(st)
                    j_val, cos_val = compute_jaccard_and_cos(csel, ez_sel, cpool, ez_pool)
                    jac_acc[(sc, fl, c)].append(j_val)
                    cos_acc[(sc, fl, c)].append(cos_val)

        print(f"  [P1 {pi+1}/{len(prompts)} {ptag}] done in {time.monotonic()-t0:.1f}s", flush=True)
        del kc, vc, sums
        torch.cuda.empty_cache()

    out = {}
    for sc in scorers:
        out[sc] = {}
        for fl, _ in fracs:
            out[sc][fl] = {}
            for c in cals:
                rows = acc[(sc, fl, c)]
                out[sc][fl][c] = {
                    "tv_mean": round(statistics.mean(r["tv_mean"] for r in rows), 5),
                    "tv_max": round(max(r["tv_mean"] for r in rows), 5),
                    "top1_pct": round(100.0 * statistics.mean(r["top1_rate"] for r in rows), 2),
                    "coupled_prefix_match_pct": round(100.0 * statistics.mean(r["coupled_prefix_match_rate"] for r in rows), 2),
                    "coupled_fa_tok_pct": round(100.0 * statistics.mean(r["coupled_fa_token_frac"] for r in rows), 3),
                    "coupled_fr_tok_pct": round(100.0 * statistics.mean(r["coupled_fr_token_frac"] for r in rows), 3),
                    "jaccard_vs_exact_z": round(statistics.mean(jac_acc[(sc, fl, c)]), 4),
                    "pooled_cos_vs_exact_z": round(statistics.mean(cos_acc[(sc, fl, c)]), 5),
                }
                v = out[sc][fl][c]
                print(
                    f"  {sc:5s} {fl:7s} {c:9s} | TV={v['tv_mean']:.5f} (max {v['tv_max']:.4f}) "
                    f"| Top1={v['top1_pct']:5.1f}% | cFR={v['coupled_fr_tok_pct']:5.2f}% "
                    f"| Jac={v['jaccard_vs_exact_z']:.4f} | Cos={v['pooled_cos_vs_exact_z']:.5f}",
                    flush=True,
                )
    return out


# ==============================================================================
# PART 2: 36-Layer Stage-1 Scoring Latency Breakdown (1-Pass vs 2-Pass Mat/Recomp)
# ==============================================================================
@triton.jit
def _twopass_recomp_pass1_stats_kernel(
    QA_ptr, QB_ptr, SA_ptr, SB_ptr, SUM1_ptr, SUM2_ptr,
    M,
    stride_qb, stride_qh, stride_qm,
    stride_sb, stride_sh, stride_sm,
    stride_tb, stride_th,
    H_KV: tl.constexpr, QG_EFF: tl.constexpr, QG_PAD: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr,
):
    """Pass 1 of Recomputation Two-Pass Exact Z-Score: streams FP8 summaries once to accumulate exact sum & sum_sq."""
    pid_bh = tl.program_id(0)
    b = pid_bh // H_KV
    h = pid_bh % H_KV
    offs_qg = tl.arange(0, QG_PAD)
    mask_qg = offs_qg < QG_EFF
    offs_d = tl.arange(0, D)

    qa = tl.load(QA_ptr + b * stride_qb + h * stride_qh + offs_qg[:, None] * stride_qm + offs_d[None, :], mask=mask_qg[:, None], other=0.0)
    qb = tl.load(QB_ptr + b * stride_qb + h * stride_qh + offs_qg[:, None] * stride_qm + offs_d[None, :], mask=mask_qg[:, None], other=0.0)

    s1 = tl.zeros((QG_PAD,), dtype=tl.float32)
    s2 = tl.zeros((QG_PAD,), dtype=tl.float32)
    m_pos = 0
    while m_pos < M:
        offs_m = m_pos + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        sa = tl.load(SA_ptr + b * stride_sb + h * stride_sh + offs_m[:, None] * stride_sm + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        sb = tl.load(SB_ptr + b * stride_sb + h * stride_sh + offs_m[:, None] * stride_sm + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        sc = tl.dot(qa, tl.trans(sa), out_dtype=tl.float32) + tl.dot(qb, tl.trans(sb), out_dtype=tl.float32)
        sc = tl.where(mask_m[None, :], sc, 0.0)
        s1 += tl.sum(sc, axis=1)
        s2 += tl.sum(sc * sc, axis=1)
        m_pos += BLOCK_M

    tl.store(SUM1_ptr + b * stride_tb + h * stride_th + offs_qg, s1, mask=mask_qg)
    tl.store(SUM2_ptr + b * stride_tb + h * stride_th + offs_qg, s2, mask=mask_qg)


@triton.jit
def _twopass_recomp_pass2_pool_kernel(
    QA_ptr, QB_ptr, SA_ptr, SB_ptr, MU_ptr, INVSTD_ptr, W_ptr, OUT_ptr,
    M,
    stride_qb, stride_qh, stride_qm,
    stride_sb, stride_sh, stride_sm,
    stride_tb, stride_th,
    stride_ob, stride_oh,
    H_KV: tl.constexpr, Q_LEN: tl.constexpr, GQA: tl.constexpr, QG_PAD: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr,
):
    """Pass 2 of Recomputation Two-Pass Exact Z-Score: re-reads FP8 summaries, applies exact (s-mu)*inv_std, pools."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H_KV
    h = pid_bh % H_KV
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_d = tl.arange(0, D)
    offs_qg = tl.arange(0, QG_PAD)
    mask_qg = offs_qg < (Q_LEN * GQA)

    sa = tl.load(SA_ptr + b * stride_sb + h * stride_sh + offs_m[:, None] * stride_sm + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
    sb = tl.load(SB_ptr + b * stride_sb + h * stride_sh + offs_m[:, None] * stride_sm + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
    qa = tl.load(QA_ptr + b * stride_qb + h * stride_qh + offs_qg[:, None] * stride_qm + offs_d[None, :], mask=mask_qg[:, None], other=0.0)
    qb = tl.load(QB_ptr + b * stride_qb + h * stride_qh + offs_qg[:, None] * stride_qm + offs_d[None, :], mask=mask_qg[:, None], other=0.0)
    mu = tl.load(MU_ptr + b * stride_tb + h * stride_th + offs_qg, mask=mask_qg, other=0.0)
    inv_s = tl.load(INVSTD_ptr + b * stride_tb + h * stride_th + offs_qg, mask=mask_qg, other=1.0)

    sc = tl.dot(qa, tl.trans(sa), out_dtype=tl.float32) + tl.dot(qb, tl.trans(sb), out_dtype=tl.float32)
    z = (sc - mu[:, None]) * inv_s[:, None]
    Q_PAD: tl.constexpr = QG_PAD // GQA
    z3 = tl.reshape(z, (Q_PAD, GQA, BLOCK_M))
    zg = tl.max(z3, axis=1)
    offs_q = tl.arange(0, Q_PAD)
    wq = tl.load(W_ptr + offs_q, mask=offs_q < Q_LEN, other=0.0)
    pooled = tl.sum(zg * wq[:, None], axis=0)
    pooled = tl.where(mask_m, pooled, -1e9)
    tl.store(OUT_ptr + b * stride_ob + h * stride_oh + offs_m, pooled, mask=mask_m)


@triton.jit
def _score_mat_pass1_write_kernel(
    QA_ptr, QB_ptr, SA_ptr, SB_ptr, MAT_ptr,
    M,
    stride_qb, stride_qh, stride_qm,
    stride_sb, stride_sh, stride_sm,
    stride_mb, stride_mh, stride_mq,
    H_KV: tl.constexpr, QG_EFF: tl.constexpr, QG_PAD: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr,
):
    """Pass 1 of Score-Materialization Two-Pass Exact Z-Score: streams FP8 summaries ONCE and writes [B, H_KV, QG, M] FP32."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H_KV
    h = pid_bh % H_KV
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_d = tl.arange(0, D)
    offs_qg = tl.arange(0, QG_PAD)
    mask_qg = offs_qg < QG_EFF

    sa = tl.load(SA_ptr + b * stride_sb + h * stride_sh + offs_m[:, None] * stride_sm + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
    sb = tl.load(SB_ptr + b * stride_sb + h * stride_sh + offs_m[:, None] * stride_sm + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
    qa = tl.load(QA_ptr + b * stride_qb + h * stride_qh + offs_qg[:, None] * stride_qm + offs_d[None, :], mask=mask_qg[:, None], other=0.0)
    qb = tl.load(QB_ptr + b * stride_qb + h * stride_qh + offs_qg[:, None] * stride_qm + offs_d[None, :], mask=mask_qg[:, None], other=0.0)
    sc = tl.dot(qa, tl.trans(sa), out_dtype=tl.float32) + tl.dot(qb, tl.trans(sb), out_dtype=tl.float32)
    tl.store(
        MAT_ptr + b * stride_mb + h * stride_mh + offs_qg[:, None] * stride_mq + offs_m[None, :],
        sc,
        mask=mask_qg[:, None] & mask_m[None, :],
    )


@torch.no_grad()
def run_part2_stage1_latency(dev: torch.device) -> dict:
    print("\n=== [PART 2] 36L Stage-1 Scoring Latency: 1-Pass Raw/Cos/Sampled-Z vs 2-Pass Score-Mat & Recomp ===", flush=True)
    H_KV, GQA, D, B_BLK = 2, 8, 128, 64
    res = {}

    for tag, B, L, n_banks in (("B16_64K", 16, 65536, 36), ("B16_128K", 16, 131072, 36), ("B32_256K_L2Ovf", 32, 262144, 7)):
        M = (L - 384) // B_BLK
        sa_list = [torch.randn((B, H_KV, M, D), dtype=torch.bfloat16, device=dev).to(torch.float8_e4m3fn) for _ in range(n_banks)]
        sb_list = [torch.rand((B, H_KV, M, D), dtype=torch.bfloat16, device=dev).to(torch.float8_e4m3fn) for _ in range(n_banks)]
        uma_list = [torch.randn((B, H_KV, D), dtype=torch.float32, device=dev) * 0.1 for _ in range(n_banks)]
        umb_list = [torch.rand((B, H_KV, D), dtype=torch.float32, device=dev) * 0.1 for _ in range(n_banks)]
        usub_list = [torch.randn((B, H_KV, 128, 2 * D), dtype=torch.bfloat16, device=dev) * 0.1 for _ in range(n_banks)]
        zeros_u = torch.zeros((B, H_KV, D), dtype=torch.float32, device=dev)
        out_buf = torch.empty((B, H_KV, M), dtype=torch.float32, device=dev)

        res[tag] = {}
        for q_lbl, QL, QG_PAD in (("Anchor_Q1", 1, 16), ("MultiQuery_Q7", 7, 64)):
            QG_EFF = QL * GQA
            q5 = torch.randn((B, H_KV, QL, GQA, D), dtype=torch.bfloat16, device=dev) * 0.2
            w_slot = torch.zeros((8,), dtype=torch.float32, device=dev)
            if QL == 1:
                w_slot[0] = 1.0
            else:
                w_slot[:QL] = 1.0 / QL
            mat_buf = torch.empty((B, H_KV, QG_EFF, M), dtype=torch.float32, device=dev)
            sum1_buf = torch.empty((B, H_KV, QG_EFF), dtype=torch.float32, device=dev)
            sum2_buf = torch.empty((B, H_KV, QG_EFF), dtype=torch.float32, device=dev)
            pool = torch.cuda.graph_pool_handle()

            def _bench_36l(fn_1l):
                for _ in range(3):
                    for li in range(n_banks):
                        fn_1l(li)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    for li in range(n_banks):
                        fn_1l(li)
                torch.cuda.synchronize()
                for _ in range(3):
                    g.replay()
                torch.cuda.synchronize()
                s0, s1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                iters = 15
                s0.record()
                for _ in range(iters):
                    g.replay()
                s1.record()
                torch.cuda.synchronize()
                ms = s0.elapsed_time(s1) / iters
                g.reset()
                return round(ms, 2)

            # 1. Raw (1-pass fused)
            def _raw_1l(li):
                qf = q5.reshape(B, H_KV, QG_EFF, D)
                qa = qf.contiguous()
                qb = (0.65 * qf.abs()).contiguous()
                base._qwen_stage1_score_pool_kernel[(triton.cdiv(M, 64), B * H_KV)](
                    qa, qb, zeros_u, zeros_u, sa_list[li], sb_list[li], w_slot, out_buf,
                    B, M, qa.stride(0), qa.stride(1), qa.stride(2),
                    sa_list[li].stride(0), sa_list[li].stride(1), sa_list[li].stride(2),
                    out_buf.stride(0), out_buf.stride(1),
                    H_KV=H_KV, Q_LEN=QL, GQA=GQA, D=D, BLOCK_M=64, HAS_B=True, num_warps=4,
                )

            # 2. Cosine (1-pass fused)
            def _cos_1l(li):
                qf = q5.reshape(B, H_KV, QG_EFF, D).float()
                qn = qf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                q_norm = (qf / qn).to(torch.bfloat16)
                qa = q_norm.contiguous()
                qb = (0.65 * q_norm.abs()).contiguous()
                base._qwen_stage1_score_pool_kernel[(triton.cdiv(M, 64), B * H_KV)](
                    qa, qb, zeros_u, zeros_u, sa_list[li], sb_list[li], w_slot, out_buf,
                    B, M, qa.stride(0), qa.stride(1), qa.stride(2),
                    sa_list[li].stride(0), sa_list[li].stride(1), sa_list[li].stride(2),
                    out_buf.stride(0), out_buf.stride(1),
                    H_KV=H_KV, Q_LEN=QL, GQA=GQA, D=D, BLOCK_M=64, HAS_B=True, num_warps=4,
                )

            # 3. Single-Pass Sampled-Moment Z-Score (Ours, S=128)
            def _sampled_z_1l(li):
                qf = q5.reshape(B * H_KV, QG_EFF, D).float()
                v_q = torch.cat([qf, 0.65 * qf.abs()], dim=-1)
                us = usub_list[li].view(B * H_KV, 128, 2 * D)
                proj = torch.bmm(v_q.to(torch.bfloat16), us.transpose(1, 2)).float()
                inv_std = proj.square().mean(dim=-1).clamp_min(1e-10).rsqrt()
                v_cal = (v_q * inv_std.unsqueeze(-1)).to(torch.bfloat16)
                qa = v_cal[:, :, :D].view(B, H_KV, QG_EFF, D).contiguous()
                qb = v_cal[:, :, D:].view(B, H_KV, QG_EFF, D).contiguous()
                base._qwen_stage1_score_pool_kernel[(triton.cdiv(M, 64), B * H_KV)](
                    qa, qb, uma_list[li], umb_list[li], sa_list[li], sb_list[li], w_slot, out_buf,
                    B, M, qa.stride(0), qa.stride(1), qa.stride(2),
                    sa_list[li].stride(0), sa_list[li].stride(1), sa_list[li].stride(2),
                    out_buf.stride(0), out_buf.stride(1),
                    H_KV=H_KV, Q_LEN=QL, GQA=GQA, D=D, BLOCK_M=64, HAS_B=True, num_warps=4,
                )

            # 4. Two-Pass Exact Z-Score (Score-Materialization: 1 summary read + score tensor R+W!)
            def _twopass_mat_1l(li):
                qf = q5.reshape(B, H_KV, QG_EFF, D)
                qa = qf.contiguous()
                qb = (0.65 * qf.abs()).contiguous()
                _score_mat_pass1_write_kernel[(triton.cdiv(M, 64), B * H_KV)](
                    qa, qb, sa_list[li], sb_list[li], mat_buf,
                    M, qa.stride(0), qa.stride(1), qa.stride(2),
                    sa_list[li].stride(0), sa_list[li].stride(1), sa_list[li].stride(2),
                    mat_buf.stride(0), mat_buf.stride(1), mat_buf.stride(2),
                    H_KV=H_KV, QG_EFF=QG_EFF, QG_PAD=QG_PAD, D=D, BLOCK_M=64, num_warps=4,
                )
                mu = mat_buf.mean(dim=-1, keepdim=True)
                inv_s = (mat_buf - mu).square().mean(dim=-1, keepdim=True).clamp_min(1e-10).rsqrt()
                z = ((mat_buf - mu) * inv_s).view(B, H_KV, QL, GQA, M).amax(dim=3)
                if QL == 1:
                    out_buf.copy_(z[:, :, 0, :])
                else:
                    out_buf.copy_(z.mean(dim=2))

            # 5. Two-Pass Exact Z-Score (Recomputation: 2 FP8 summary reads, ZERO score materialization!)
            def _twopass_recomp_1l(li):
                qf = q5.reshape(B, H_KV, QG_EFF, D)
                qa = qf.contiguous()
                qb = (0.65 * qf.abs()).contiguous()
                _twopass_recomp_pass1_stats_kernel[(B * H_KV,)](
                    qa, qb, sa_list[li], sb_list[li], sum1_buf, sum2_buf,
                    M, qa.stride(0), qa.stride(1), qa.stride(2),
                    sa_list[li].stride(0), sa_list[li].stride(1), sa_list[li].stride(2),
                    sum1_buf.stride(0), sum1_buf.stride(1),
                    H_KV=H_KV, QG_EFF=QG_EFF, QG_PAD=QG_PAD, D=D, BLOCK_M=64, num_warps=4,
                )
                mu = sum1_buf / float(M)
                var = (sum2_buf / float(M) - mu * mu).clamp_min(1e-10)
                inv_s = var.rsqrt()
                _twopass_recomp_pass2_pool_kernel[(triton.cdiv(M, 64), B * H_KV)](
                    qa, qb, sa_list[li], sb_list[li], mu, inv_s, w_slot, out_buf,
                    M, qa.stride(0), qa.stride(1), qa.stride(2),
                    sa_list[li].stride(0), sa_list[li].stride(1), sa_list[li].stride(2),
                    mu.stride(0), mu.stride(1), out_buf.stride(0), out_buf.stride(1),
                    H_KV=H_KV, Q_LEN=QL, GQA=GQA, QG_PAD=QG_PAD, D=D, BLOCK_M=64, num_warps=4,
                )

            ms_raw = _bench_36l(_raw_1l)
            ms_cos = _bench_36l(_cos_1l)
            ms_samp = _bench_36l(_sampled_z_1l)
            ms_2mat = _bench_36l(_twopass_mat_1l)
            ms_2rec = _bench_36l(_twopass_recomp_1l)

            # Analytical logical traffic per step (MiB)
            sum_mib = (n_banks * B * H_KV * M * 2 * D * 1) / (1024 ** 2)
            usub_mib = (n_banks * B * H_KV * 128 * 2 * D * 2) / (1024 ** 2)
            mat_rw_mib = (n_banks * B * H_KV * QG_EFF * M * 4 * 2) / (1024 ** 2)  # 1 write + 1 read (min)

            res[tag][q_lbl] = {
                "raw_1pass_ms": ms_raw,
                "cos_1pass_ms": ms_cos,
                "sampled_z_1pass_ms": ms_samp,
                "exact_z_2pass_scoremat_ms": ms_2mat,
                "exact_z_2pass_recomp_ms": ms_2rec,
                "speedup_sampled_vs_2pass_scoremat_x": round(ms_2mat / max(1e-6, ms_samp), 2),
                "speedup_sampled_vs_2pass_recomp_x": round(ms_2rec / max(1e-6, ms_samp), 2),
                "logical_sum_read_mib_36l": round(sum_mib, 1),
                "logical_usub_read_mib_36l": round(usub_mib, 1),
                "logical_scoremat_rw_mib_36l": round(mat_rw_mib, 1),
            }
            print(
                f"  {tag:8s} {q_lbl:13s} | Raw={ms_raw:5.2f}ms Cos={ms_cos:5.2f}ms Sampled-Z={ms_samp:5.2f}ms "
                f"| 2P-ScoreMat={ms_2mat:5.2f}ms ({ms_2mat/ms_samp:.2f}x) "
                f"| 2P-Recomp={ms_2rec:5.2f}ms ({ms_2rec/ms_samp:.2f}x)",
                flush=True,
            )

        del sa_list, sb_list, uma_list, umb_list, usub_list, mat_buf, sum1_buf, sum2_buf
        gc.collect()
        torch.cuda.empty_cache()

    return res


# ==============================================================================
# PART 3: 3-Seed Real Online Multi-Step Acceptance & E2E + Live 6.25% Needle
# ==============================================================================
class AnchorCalOnlineEngine(s6.AuditOnlineEngine):
    """Extends CUDA-Graphed AuditOnlineEngine with Raw / Cosine / Exact-Z / Sampled-Z Anchor modes."""

    @torch.no_grad()
    def _build_verify_graph(self, *, mode: str, k_per_layer: list[int]) -> torch.cuda.CUDAGraph:
        if mode in ("dense", "cr64_z_anchor", "cr64_z_mean", "ssv_merged_bf16tc"):
            return super()._build_verify_graph(mode=mode, k_per_layer=k_per_layer)
        B, QL = self.B, self.QL
        b_idx = self.cg_b_idx_2d
        self.cg_t_ids.fill_(100)
        self.cg_t_lens.fill_(self.L_init)
        ns_list = [
            min(self.n_split_max, base.choose_n_split(B, 2, self.n_sms, min_blks_per_split=2, k_blocks=min(int(k_per_layer[li]), self.M)))
            for li in range(self.n_layers)
        ]
        zeros_u = torch.zeros((B, 2, 128), dtype=torch.float32, device=self.dev)

        def _body():
            pos = self.cg_t_lens.unsqueeze(1).long() + self.cg_ql_arange
            h = self.target.model.embed_tokens(self.cg_t_ids)
            cos, sin = self.target.model.rotary_emb(h, pos)
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            for li, layer in enumerate(self.target.model.layers):
                resid = h
                hn = layer.input_layernorm(h)
                sa = layer.self_attn
                q = sa.q_proj(hn).view(B, QL, 16, 128).transpose(1, 2)
                k = sa.k_proj(hn).view(B, QL, 2, 128).transpose(1, 2)
                v = sa.v_proj(hn).view(B, QL, 2, 128).transpose(1, 2)
                q, k = base.apply_rope(q, k, cos, sin)
                self.k_caches[li][b_idx, :, pos, :] = k.transpose(1, 2)
                self.v_caches[li][b_idx, :, pos, :] = v.transpose(1, 2)
                q5 = q.view(B, 2, 8, QL, 128).permute(0, 1, 3, 2, 4).contiguous()
                sinfo = self.sum_cr[li]
                k_sel = min(int(k_per_layer[li]), self.M)
                ns_use = ns_list[li]

                if mode in ("cr64_raw_anchor", "cr64_cos_anchor"):
                    qf = q5.reshape(B, 2, QL * 8, 128).float()
                    if mode == "cr64_cos_anchor":
                        qf = qf / qf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    qa = qf.to(torch.bfloat16).contiguous()
                    qb = (0.65 * qf.abs()).to(torch.bfloat16).contiguous()
                    base._qwen_stage1_score_pool_kernel[(triton.cdiv(self.M, 64), B * 2)](
                        qa, qb, zeros_u, zeros_u, sinfo["sa"], sinfo["sb"], self.w_anchor, self.scores_buf,
                        B, self.M, qa.stride(0), qa.stride(1), qa.stride(2),
                        sinfo["sa"].stride(0), sinfo["sa"].stride(1), sinfo["sa"].stride(2),
                        self.scores_buf.stride(0), self.scores_buf.stride(1),
                        H_KV=2, Q_LEN=QL, GQA=8, D=128, BLOCK_M=64, HAS_B=True, num_warps=4,
                    )
                    sel = torch.topk(self.scores_buf, k=k_sel, dim=-1).indices.sort(dim=-1).values.to(torch.int32).contiguous()
                elif mode == "cr64_exact_z_anchor":
                    q0 = q5[:, :, 0, :, :].reshape(B * 2, 8, 128)
                    sa_bf = sinfo["sa_bf"].reshape(B * 2, self.M, 128)
                    sb_bf = sinfo["sb_bf"].reshape(B * 2, self.M, 128)
                    sc = (torch.bmm(q0, sa_bf.transpose(1, 2)).float() + 0.65 * torch.bmm(q0.abs(), sb_bf.transpose(1, 2)).float()).view(B, 2, 8, self.M)
                    mu = sc.mean(dim=-1, keepdim=True)
                    inv_s = (sc - mu).square().mean(dim=-1, keepdim=True).clamp_min(1e-10).rsqrt()
                    pooled = ((sc - mu) * inv_s).amax(dim=2)
                    sel = torch.topk(pooled, k=k_sel, dim=-1).indices.sort(dim=-1).values.to(torch.int32).contiguous()
                else:
                    raise ValueError(mode)

                base._qwen_stage3_dynlen_gather_kernel[(ns_use, B * 2)](
                    q5, self.k_caches[li], self.v_caches[li], sel, self.cg_t_lens,
                    self.mid_o, self.mid_lse, self.body_lo, self.body_hi, k_sel, self.sm_scale,
                    q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                    self.k_caches[li].stride(0), self.k_caches[li].stride(1), self.k_caches[li].stride(2),
                    sel.stride(0), sel.stride(1),
                    self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3), self.mid_o.stride(4),
                    self.mid_lse.stride(0), self.mid_lse.stride(1), self.mid_lse.stride(2), self.mid_lse.stride(3),
                    H_KV=2, N_SPLIT=ns_use, Q_LEN=QL, GQA=8, D=128, B_BLK=64, num_warps=4,
                )
                ao5 = base.merge_splits(self.mid_o[:, :, :ns_use], self.mid_lse[:, :, :ns_use])
                ao = ao5.permute(0, 2, 1, 3, 4).contiguous().view(B, QL, 2048)
                h = resid + sa.o_proj(ao)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            self.cg_t_logits.copy_(self.target.lm_head(self.target.model.norm(h)))

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                _body()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.cg_pool):
            _body()
        torch.cuda.synchronize()
        return g


@torch.no_grad()
def run_part3_online_and_needle(target, draft, tok, dev: torch.device, n_sms: int) -> dict:
    print("\n=== [PART 3A] 3-Seed Real Online Multi-Step Acceptance & E2E (B16x64K, CR64 Anchor, CUDA-Graphed) ===", flush=True)
    dev_p = Path("/tmp/h100_dev_prompts.json.gz")
    if dev_p.exists():
        with gzip.open(dev_p, "rt", encoding="utf-8") as f:
            pool_ids = [tok.encode(t, add_special_tokens=True) for t in json.load(f)["prompts"]]
    else:
        pool_ids = [tok.encode(t, add_special_tokens=True) for t in load_eval_prompts_or_fallback(n_prompts=16)]
    B, L, n_steps, seeds = 16, 65536, 16, [2026, 2027, 2028]
    prompts = [
        ((pool_ids[b % 4] * ((L // max(1, len(pool_ids[b % 4]))) + 2))[: L - 2048]
         + (pool_ids[(b + 5) % len(pool_ids)] * ((2048 // max(1, len(pool_ids[(b + 5) % len(pool_ids)]))) + 2))[:2048])
        for b in range(B)
    ]
    eng = AnchorCalOnlineEngine(target, draft, B=B, L_init=L, max_gen=(n_steps + 8) * 7, K=6, device=dev, n_sms=n_sms)
    eng.prefill_all(prompts, build_quest=False)
    k_125 = max(4, (L // 8 - 384) // 64)
    k_062 = max(4, (L // 16 - 384) // 64)

    online_res = {}
    for lbl, m, kl in (
        ("Dense", "dense", [eng.M] * 36),
        ("CR64_Raw_Anc_12.5%", "cr64_raw_anchor", [k_125] * 36),
        ("CR64_Cos_Anc_12.5%", "cr64_cos_anchor", [k_125] * 36),
        ("CR64_ExactZ_Anc_12.5%", "cr64_exact_z_anchor", [k_125] * 36),
        ("CR64_SampledZ_Anc_12.5%", "cr64_z_anchor", [k_125] * 36),
        ("CR64_Raw_Anc_6.25%", "cr64_raw_anchor", [k_062] * 36),
        ("CR64_Cos_Anc_6.25%", "cr64_cos_anchor", [k_062] * 36),
        ("CR64_ExactZ_Anc_6.25%", "cr64_exact_z_anchor", [k_062] * 36),
        ("CR64_SampledZ_Anc_6.25%", "cr64_z_anchor", [k_062] * 36),
    ):
        r = eng.run_multiseed_arm(mode=m, k_per_layer=kl, seeds=seeds, n_steps=n_steps, warmup_steps=2, temp=0.7, top_p=0.95)
        online_res[lbl] = r
        print(
            f"  {lbl:25s} | Acc={r['draft_accept_rate_pct']['mean']:5.2f}+/-{r['draft_accept_rate_pct']['std']:4.2f}% "
            f"| E2E={r['real_e2e_tps']['mean']:6.1f}+/-{r['real_e2e_tps']['std']:4.1f} "
            f"| Attn={r['attn_36l_ms']['mean']:5.2f}ms",
            flush=True,
        )
    if eng.cg_d_graph is not None:
        eng.cg_d_graph.reset()
    del eng
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== [PART 3B] Live 6.25% Needle Retrieval (N=12: 6x32K + 6x64K) across 4 Calibrations x 2 Scorers ===", flush=True)
    filler = (
        "In distributed systems engineering, memory bandwidth saturation occurs when concurrent requests stream "
        "independent paged key-value blocks across non-uniform memory hierarchies without prefix reuse. "
    )
    filler_ids = tok.encode(filler, add_special_tokens=False)
    depths = [0.10, 0.25, 0.40, 0.55, 0.70, 0.85]
    codes = ["739184", "482916", "615049", "294738", "851263", "309572",
             "947125", "528361", "163948", "784205", "631894", "419527"]
    needle_arms = [
        ("cr64", "raw"), ("cr64", "cos"), ("cr64", "exact_z"), ("cr64", "sampled_z"),
        ("quest", "raw"), ("quest", "cos"), ("quest", "exact_z"), ("quest", "sampled_z"),
    ]
    hits = {f"{sc}_{c}": 0 for sc, c in needle_arms}
    misses = {f"{sc}_{c}": [] for sc, c in needle_arms}
    ci = 0
    for L_n in (32768, 65536):
        for dp in depths:
            code = codes[ci]
            ci += 1
            needle_txt = f"\n[CONFIDENTIAL AUDIT RECORD] The exact verification passcode is {code}. Remember {code}.\n"
            q_txt = "\nQuestion: What is the exact 6-digit verification passcode mentioned in the confidential audit record? Answer with ONLY the 6 digits:\n"
            n_ids = tok.encode(needle_txt, add_special_tokens=False)
            q_ids = tok.encode(q_txt, add_special_tokens=False)
            n_fill = L_n - len(n_ids) - len(q_ids) - 2
            ins = int(n_fill * dp)
            reps = (n_fill // len(filler_ids)) + 2
            f_seq = (filler_ids * reps)[:n_fill]
            p_ids = [tok.bos_token_id or 151643] + f_seq[:ins] + n_ids + f_seq[ins:] + q_ids
            pids_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
            kc, vc, last_h = prefill_chunked_kv_fast(target, pids_t, chunk_size=4096)
            sums = build_block_summaries(kc)
            M_n = sums[0]["n_blks"]
            k_062_n = max(4, int(round(0.0625 * M_n)))
            first_tok = int(target.lm_head(last_h)[0, 0].argmax().item())
            L_cur = pids_t.shape[1]

            for sc, c in needle_arms:
                key = f"{sc}_{c}"
                gen_toks = [first_tok]
                for _ in range(8):
                    v_grow = torch.tensor([gen_toks], dtype=torch.long, device=dev)
                    lg, _, _ = qwen_verify_anchor_cal(target, kc, vc, sums, v_grow, L_cur, scorer=sc, cal=c, k_keep_val=k_062_n)
                    nt = int(lg[-1].argmax().item())
                    gen_toks.append(nt)
                txt_out = tok.decode(gen_toks, skip_special_tokens=True)
                if code in txt_out:
                    hits[key] += 1
                else:
                    misses[key].append(f"{L_n//1024}k_d{dp:.2f}:{txt_out.strip()[:16]}")
            del kc, vc, sums
            torch.cuda.empty_cache()

    needle_out = {k: {"hits": hits[k], "total": 12, "misses": misses[k]} for k in hits}
    for k, v in needle_out.items():
        print(f"  Needle 6.25% {k:16s}: {v['hits']:2d}/12  misses={v['misses']}", flush=True)
    return {"online_3seed_b16_64k": online_res, "needle_625_n12": needle_out}


def main():
    parser = argparse.ArgumentParser(description="Controlled 4-Way Anchor x Calibration Ablation (B10-S7)")
    parser.add_argument("--target-model", default=DEFAULT_TARGET_MODEL, help="HF repo ID or local path for Qwen2.5-3B-Instruct")
    parser.add_argument("--draft-model", default=DEFAULT_DRAFT_MODEL, help="HF repo ID or local path for Qwen2.5-0.5B-Instruct")
    parser.add_argument("--prompts-jsonl", default=None, help="Optional JSONL(.gz) of long-context prompts")
    parser.add_argument("--banks-dir", default=os.environ.get("EE_BANKS_DIR"), help="Optional benchmark bank directory")
    parser.add_argument("--out", default=str(OUT), help="Output JSON path")
    parser.add_argument("--resume-p3", action="store_true", help="Resume Part 3 from saved Part 1+2 JSON")
    args = parser.parse_args()

    out_fp = Path(args.out)
    out_fp.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    dev = torch.device("cuda")
    n_sms = torch.cuda.get_device_properties(0).multi_processor_count
    tok = AutoTokenizer.from_pretrained(str(args.target_model))
    cfg_t = AutoConfig.from_pretrained(str(args.target_model))
    rp = dict(getattr(cfg_t, "rope_parameters", None) or {})
    rp.update({"rope_type": "yarn", "rope_theta": float(rp.get("rope_theta") or 1000000.0), "factor": 4.0, "original_max_position_embeddings": 32768})
    cfg_t.rope_parameters = rp
    cfg_t.max_position_embeddings = 131072

    if out_fp.exists() and args.resume_p3:
        out = json.loads(out_fp.read_text(encoding="utf-8"))
        print("RESUMING PART 3 FROM SAVED PART 1+2 JSON", flush=True)
    else:
        out = {
            "entry_id": "B10_S7_ANCHOR_CALIBRATION_4WAY_ABLATION",
            "gpu": torch.cuda.get_device_name(0),
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        out["part2_stage1_latency_36l"] = run_part2_stage1_latency(dev)
        out_fp.write_text(json.dumps(out, indent=2), encoding="utf-8")

    target = AutoModelForCausalLM.from_pretrained(str(args.target_model), config=cfg_t, dtype=torch.bfloat16).to(dev).eval()
    draft = AutoModelForCausalLM.from_pretrained(str(args.draft_model), dtype=torch.bfloat16).to(dev).eval()

    if "part1_whitebox_anchor_cal_n10" not in out:
        out["part1_whitebox_anchor_cal_n10"] = run_part1_whitebox(
            target, draft, tok, dev, prompts_jsonl=args.prompts_jsonl, banks_dir=args.banks_dir
        )
        out_fp.write_text(json.dumps(out, indent=2), encoding="utf-8")

    out["part3_online_and_needle"] = run_part3_online_and_needle(target, draft, tok, dev, n_sms)
    out["wall_sec"] = round(time.monotonic() - t0, 1)
    out_fp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nALL_B10_S7_DONE in {out['wall_sec']}s -> {out_fp}", flush=True)


if __name__ == "__main__":
    main()
