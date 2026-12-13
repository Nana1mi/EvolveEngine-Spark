"""
Phase B10 Suite 8 — P0 Correctness, Draft KV Backfill, SSV Union-Cap Truncation,
and Post-FP8 Exact-Mean Audit (Standalone PyTorch/Triton, Qwen2.5-3B + 0.5B).

Directly verifies and resolves all P0 code-level reviewer questions:
  1. Forced All-Accept (n_acc == K) Draft KV Parity Test:
     Compares pre-fix (no backfill) vs post-fix (_draft_backfill_all_accept) against
     ground-truth contiguous full draft prefill over 3 consecutive forced all-accept steps.
  2. Post-FP8 vs Pre-FP8 Summary Mean (u_bar) Audit:
     Measures RelL2, centered-score mean drift, and top-k Jaccard between pre-FP8 and
     post-FP8 summary means on real 64K/128K Qwen2.5-3B KV caches.
  3. Paired Before-Fix vs After-Fix 3-Seed Online Multi-Step Qwen Audit + SSV U_cap
     Truncation Telemetry (16x64K & 16x128K, plus 6.25% SSV U_cap check and B10-S7
     4-way Anchor x Calibration post-fix 3-seed verification).
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _bench_helpers import apply_rope, filter_top_p, load_eval_prompts_or_fallback  # noqa: E402
import run_colab_h100_cross_hw_e2e as base  # noqa: E402
import run_b10_s6_presubmission_audit as s6  # noqa: E402
import run_208_b10_s7_anchor_calibration_ablation as s7  # noqa: E402


@torch.no_grad()
def test1_forced_all_accept_draft_kv_parity(target, draft, dev: torch.device, n_sms: int) -> dict:
    """Force n_acc == K (all 6 drafted tokens accepted) for 3 consecutive steps and compare Draft KV & logits vs full contiguous prefill."""
    print("\n=== [TEST 1] Forced All-Accept (n_acc == K) Draft KV Parity Unit Test ===", flush=True)
    B, L_init, K = 4, 2048, 6
    n_forced_steps = 3  # 3 * (K+1) = 21 tokens committed per lane, ALL via n_acc == K!
    eng = base.OnlineQwenCUDAGraphEngine(target, draft, B=B, L_init=L_init, max_gen=64, K=K, device=dev, n_sms=n_sms)
    prompts = [[100 + ((b * 997 + i * 31) % 20000) for i in range(L_init)] for b in range(B)]
    eng.prefill_all(prompts)

    # Save pristine initial draft KV caches & anchors so buggy vs fixed start from bit-identical state
    init_dk = [x.clone() for x in eng.dk_caches]
    init_dv = [x.clone() for x in eng.dv_caches]

    # Pre-generate deterministic forced sequences: for each step s in 0..2, 6 drafted tokens + 1 bonus
    forced_bonus = [torch.tensor([500 + s * 100 + b * 7 for b in range(B)], dtype=torch.long, device=dev) for s in range(n_forced_steps)]

    results = {}
    for variant, do_backfill in (("pre_fix_no_backfill", False), ("post_fix_with_backfill", True)):
        for li in range(eng.n_dlayers):
            eng.dk_caches[li].copy_(init_dk[li])
            eng.dv_caches[li].copy_(init_dv[li])

        d_lens = torch.full((B,), eng.D_win, dtype=torch.int32, device=dev)
        anchors = eng.init_anchors.clone()
        gen = torch.Generator(device=dev).manual_seed(2026)

        # Track exact committed token sequence per lane starting from initial prompt tail (D_win tokens)
        committed_seqs = [list(prompts[b][-eng.D_win:]) for b in range(B)]

        for s in range(n_forced_steps):
            draft_ids, _ = eng._draft_step_k_cg(anchors, d_lens, temp=0.7, top_p=0.95, gen=gen)
            # Record committed tokens: anchor + all K drafted tokens
            for b in range(B):
                committed_seqs[b].append(int(anchors[b].item()))
                committed_seqs[b].extend(int(draft_ids[b, j].item()) for j in range(K))
            if do_backfill:
                eng._draft_backfill_all_accept(list(range(B)), draft_ids[:, K - 1], d_lens + K)
            d_lens.add_(K + 1)
            anchors = forced_bonus[s].clone()

        # Run 1 probe step on the next anchor token to get Draft logits AFTER 3 forced all-accept steps
        eng.cg_d_tok.copy_(anchors.unsqueeze(1))
        eng.cg_d_pos.copy_(d_lens)
        eng.cg_d_graph.replay()
        probe_logits = eng.cg_d_logits.clone()  # [B, V] fp32
        cur_len = int(d_lens[0].item()) + 1  # D_win + 21 + 1

        # Compute exact ground-truth contiguous prefill of committed_seqs[b] + [anchors[b]]
        dk_max_diffs, dv_max_diffs, dk_rel_l2s = [], [], []
        gt_logits = torch.empty_like(probe_logits)
        for b in range(B):
            full_seq = committed_seqs[b] + [int(anchors[b].item())]
            assert len(full_seq) == cur_len
            inp = torch.tensor([full_seq], dtype=torch.long, device=dev)
            pos = torch.arange(0, cur_len, dtype=torch.long, device=dev).unsqueeze(0)
            dh = draft.model.embed_tokens(inp)
            dcos, dsin = draft.model.rotary_emb(dh, pos)
            dcos, dsin = dcos.unsqueeze(1), dsin.unsqueeze(1)
            for li, dl in enumerate(draft.model.layers):
                dres = dh
                dhn = dl.input_layernorm(dh)
                dsa = dl.self_attn
                dq = dsa.q_proj(dhn).view(1, cur_len, 14, 64).transpose(1, 2)
                dk = dsa.k_proj(dhn).view(1, cur_len, 2, 64).transpose(1, 2)
                dv = dsa.v_proj(dhn).view(1, cur_len, 2, 64).transpose(1, 2)
                dq, dk = apply_rope(dq, dk, dcos, dsin)

                cached_k = eng.dk_caches[li][b, :, :cur_len, :].float()
                cached_v = eng.dv_caches[li][b, :, :cur_len, :].float()
                gt_k = dk[0].float()
                gt_v = dv[0].float()
                dk_max_diffs.append(float((cached_k - gt_k).abs().max().item()))
                dv_max_diffs.append(float((cached_v - gt_v).abs().max().item()))
                dk_rel_l2s.append(float(((cached_k - gt_k).norm() / gt_k.norm().clamp_min(1e-9)).item()))

                dao = F.scaled_dot_product_attention(dq, dk, dv, is_causal=True, enable_gqa=True)
                dh = dres + dsa.o_proj(dao.transpose(1, 2).contiguous().view(1, cur_len, -1))
                dh = dh + dl.mlp(dl.post_attention_layernorm(dh))
            gt_logits[b] = draft.lm_head(draft.model.norm(dh[:, -1:, :]))[0, 0].float()

        p_probe = filter_top_p(probe_logits, temp=0.7, top_p=0.95)
        p_gt = filter_top_p(gt_logits, temp=0.7, top_p=0.95)
        tv = (0.5 * (p_probe - p_gt).abs().sum(dim=-1)).tolist()
        top1 = (probe_logits.argmax(dim=-1) == gt_logits.argmax(dim=-1)).float().mean().item()
        logit_max_abs = float((probe_logits - gt_logits).abs().max().item())

        results[variant] = {
            "forced_all_accept_steps": n_forced_steps,
            "committed_tokens_per_lane": n_forced_steps * (K + 1),
            "dk_cache_max_abs_diff": round(max(dk_max_diffs), 6),
            "dv_cache_max_abs_diff": round(max(dv_max_diffs), 6),
            "dk_cache_mean_rel_l2": round(statistics.mean(dk_rel_l2s), 6),
            "next_step_logit_max_abs_diff": round(logit_max_abs, 6),
            "next_step_prob_tv_mean": round(statistics.mean(tv), 6),
            "next_step_prob_tv_max": round(max(tv), 6),
            "next_step_top1_match_pct": round(100.0 * top1, 2),
        }
        print(f"  [{variant:24s}] dk_max={results[variant]['dk_cache_max_abs_diff']:.6f} dv_max={results[variant]['dv_cache_max_abs_diff']:.6f} "
              f"dk_relL2={results[variant]['dk_cache_mean_rel_l2']:.6f} logit_max={logit_max_abs:.5f} TV={results[variant]['next_step_prob_tv_mean']:.6f} Top1={results[variant]['next_step_top1_match_pct']}%", flush=True)

    del eng, init_dk, init_dv
    gc.collect()
    torch.cuda.empty_cache()
    return results


@torch.no_grad()
def test2_fp8_summary_mean_audit(eng: s6.AuditOnlineEngine) -> dict:
    """Measure pre-FP8 vs post-FP8 summary mean (u_bar) difference and top-k Jaccard across all 36 layers."""
    print("\n=== [TEST 2] Pre-FP8 vs Post-FP8 Summary Mean (u_bar) Exactness Audit ===", flush=True)
    um_rel_l2s, z_bias_pre, z_bias_post, jaccards = [], [], [], []
    k_sel = max(4, (eng.L_init // 8 - 384) // 64)
    gen = torch.Generator(device=eng.dev).manual_seed(2026)

    for li in range(eng.n_layers):
        kb = eng.k_caches[li][:, :, eng.body_lo : eng.body_hi, :].view(eng.B, 2, eng.M, eng.b_blk, 128).float()
        km = kb.mean(dim=3)
        kmin = kb.amin(dim=3)
        kmax = kb.amax(dim=3)
        krad = torch.maximum((kmax - km).abs(), (km - kmin).abs())
        u_pre = torch.cat([km, krad], dim=-1)  # [B, 2, M, 256] fp32
        sa_q = km.to(torch.float8_e4m3fn)
        sb_q = krad.to(torch.float8_e4m3fn)
        u_post = torch.cat([sa_q.float(), sb_q.float()], dim=-1)  # exact stored FP8 values

        um_pre = u_pre.mean(dim=2)    # [B, 2, 256]
        um_post = u_post.mean(dim=2)  # [B, 2, 256]
        um_rel_l2s.append(float(((um_pre - um_post).norm() / um_post.norm().clamp_min(1e-9)).item()))

        # Probe with realistic rotated query-like vectors (unit-scaled from actual keys + noise)
        q_raw = eng.k_caches[li][:, :, eng.body_hi - 8 : eng.body_hi, :].float()  # [B, 2, 8, 128]
        v_q = torch.cat([q_raw, 0.65 * q_raw.abs()], dim=-1)  # [B, 2, 8, 256]

        # Score stored FP8 summaries u_post with pre-FP8 vs post-FP8 mean
        sc_raw = torch.einsum("bhgd,bhmd->bhgm", v_q, u_post)  # [B, 2, 8, M]
        mu_pre = torch.einsum("bhgd,bhd->bhg", v_q, um_pre).unsqueeze(-1)
        mu_post = torch.einsum("bhgd,bhd->bhg", v_q, um_post).unsqueeze(-1)
        std_true = (sc_raw - mu_post).square().mean(dim=-1, keepdim=True).clamp_min(1e-10).sqrt()

        z_pre = (sc_raw - mu_pre) / std_true
        z_post = (sc_raw - mu_post) / std_true
        z_bias_pre.append(float(z_pre.mean(dim=-1).abs().max().item()))
        z_bias_post.append(float(z_post.mean(dim=-1).abs().max().item()))

        # Compare GQA max-pooled top-k sets
        idx_pre = torch.topk(z_pre.amax(dim=2), k=k_sel, dim=-1).indices
        idx_post = torch.topk(z_post.amax(dim=2), k=k_sel, dim=-1).indices
        for b in range(min(4, eng.B)):
            for h in range(2):
                s1 = set(idx_pre[b, h].tolist())
                s2 = set(idx_post[b, h].tolist())
                jaccards.append(len(s1 & s2) / max(1, len(s1 | s2)))

    out = {
        "n_layers": eng.n_layers,
        "L_init": eng.L_init,
        "M_blocks": eng.M,
        "k_sel": k_sel,
        "u_mean_rel_l2_mean": round(statistics.mean(um_rel_l2s), 6),
        "u_mean_rel_l2_max": round(max(um_rel_l2s), 6),
        "max_abs_centered_z_bias_pre_fp8_mean": round(max(z_bias_pre), 6),
        "max_abs_centered_z_bias_post_fp8_mean": round(max(z_bias_post), 6),
        "topk_jaccard_pre_vs_post_mean": round(statistics.mean(jaccards), 6),
        "topk_jaccard_pre_vs_post_min": round(min(jaccards), 6),
    }
    print(f"  [FP8 MEAN AUDIT L={eng.L_init}] u_mean_relL2={out['u_mean_rel_l2_mean']:.6f} (max={out['u_mean_rel_l2_max']:.6f}) | "
          f"max|E[z]| pre={out['max_abs_centered_z_bias_pre_fp8_mean']:.6f} post={out['max_abs_centered_z_bias_post_fp8_mean']:.6f} | "
          f"Jaccard={out['topk_jaccard_pre_vs_post_mean']:.6f} (min={out['topk_jaccard_pre_vs_post_min']:.6f})", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description="B10-S8 P0 Correctness, Draft KV Backfill & SSV Truncation Audit")
    parser.add_argument("--target-model", default=os.environ.get("EE_QWEN_TARGET_MODEL", "Qwen/Qwen2.5-3B-Instruct"))
    parser.add_argument("--draft-model", default=os.environ.get("EE_QWEN_DRAFT_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"))
    parser.add_argument("--prompts-gz", default="/tmp/h100_dev_prompts.json.gz")
    parser.add_argument("--out", default="results/gb10_b10_s8_p0_correctness_audit.json")
    args = parser.parse_args()

    t0 = time.monotonic()
    dev = torch.device("cuda")
    n_sms = torch.cuda.get_device_properties(0).multi_processor_count
    tok = AutoTokenizer.from_pretrained(args.target_model)
    cfg_t = AutoConfig.from_pretrained(args.target_model)
    rp = dict(getattr(cfg_t, "rope_parameters", None) or {})
    rp.update({"rope_type": "yarn", "rope_theta": float(rp.get("rope_theta") or 1000000.0), "factor": 4.0, "original_max_position_embeddings": 32768})
    cfg_t.rope_parameters = rp
    cfg_t.max_position_embeddings = 131072

    target = AutoModelForCausalLM.from_pretrained(args.target_model, config=cfg_t, dtype=torch.bfloat16).to(dev).eval()
    draft = AutoModelForCausalLM.from_pretrained(args.draft_model, dtype=torch.bfloat16).to(dev).eval()

    out_fp = Path(args.out)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "entry_id": "B10_S8_P0_CORRECTNESS_DRAFT_KV_SSV_TRUNC_FP8_MEAN",
        "gpu": torch.cuda.get_device_name(0),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # TEST 1: Forced All-Accept Draft KV Parity Test
    summary["test1_forced_all_accept_draft_kv_parity"] = test1_forced_all_accept_draft_kv_parity(target, draft, dev, n_sms)
    out_fp.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Load prompts (exact same pool as B10-S6 / B10-S7)
    p_gz = Path(args.prompts_gz)
    if p_gz.exists():
        with gzip.open(p_gz, "rt", encoding="utf-8") as f:
            pool_ids = [tok.encode(t, add_special_tokens=True) for t in json.load(f)["prompts"]]
    else:
        pool_ids = [tok.encode(t, add_special_tokens=True) for t in load_eval_prompts_or_fallback(n_prompts=16)]

    def make_batch(B: int, L: int):
        return [
            ((pool_ids[b % 4] * ((L // max(1, len(pool_ids[b % 4]))) + 2))[: L - 2048]
             + (pool_ids[(b + 5) % len(pool_ids)] * ((2048 // max(1, len(pool_ids[(b + 5) % len(pool_ids)]))) + 2))[:2048])
            for b in range(B)
        ]

    seeds = [2026, 2027, 2028]
    summary["test3_paired_online_and_ssv_trunc"] = {}

    # 16x64K: Test 2 (FP8 mean), Test 3A (paired before/after + SSV 12.5% & 6.25% trunc), Test 4 (B10-S7 Anchor x Cal post-fix)
    print("\n=== [TEST 3A & 4] 16x64K Paired Before/After Fix + SSV Truncation + B10-S7 AnchorxCal Post-Fix ===", flush=True)
    B, L, n_steps = 16, 65536, 16
    eng64 = s7.AnchorCalOnlineEngine(target, draft, B=B, L_init=L, max_gen=(n_steps + 8) * 7, K=6, device=dev, n_sms=n_sms)
    eng64.prefill_all(make_batch(B, L), build_quest=False)

    summary["test2_fp8_summary_mean_64k"] = test2_fp8_summary_mean_audit(eng64)
    k_125 = max(4, (L // 8 - 384) // 64)
    k_062 = max(4, (L // 16 - 384) // 64)

    res64 = {"B": B, "L": L, "M": eng64.M, "k_125": k_125, "k_062": k_062}
    arms_64 = [
        ("Dense_BF16_postfix",        "dense",              [eng64.M] * 36, True),
        ("Dense_BF16_prefix_nobf",    "dense",              [eng64.M] * 36, False),
        ("SSV_BF16TC_12.5%_postfix",  "ssv_merged_bf16tc",  [k_125] * 36,   True),
        ("SSV_BF16TC_12.5%_prefix",   "ssv_merged_bf16tc",  [k_125] * 36,   False),
        ("SSV_BF16TC_6.25%_postfix",  "ssv_merged_bf16tc",  [k_062] * 36,   True),
        ("Ours_Anchor_12.5%_postfix", "cr64_z_anchor",      [k_125] * 36,   True),
        ("Ours_Mean_12.5%_postfix",   "cr64_z_mean",        [k_125] * 36,   True),
        ("Ours_Mean_6.25%_postfix",   "cr64_z_mean",        [k_062] * 36,   True),
        ("Ours_Mean_6.25%_prefix",    "cr64_z_mean",        [k_062] * 36,   False),
    ]
    for lbl, m, kl, bf in arms_64:
        r = eng64.run_multiseed_arm(mode=m, k_per_layer=kl, seeds=seeds, n_steps=n_steps, warmup_steps=2, backfill_all_accept=bf)
        res64[lbl] = r
        ssv_str = f" | U_max={r['u_max_actual']}/{r['u_cap_used']} trunc={r['u_trunc_events']}/{r['u_total_instances']}" if "SSV" in lbl else ""
        print(f"  [64K {lbl:26s}] TPS={r['real_e2e_tps']['mean']:6.1f}+/-{r['real_e2e_tps']['std']:4.1f} "
              f"Acc={r['draft_accept_rate_pct']['mean']:5.2f}+/-{r['draft_accept_rate_pct']['std']:4.2f}% "
              f"allAcc={r['all_accept_rate_pct']['mean']:4.2f}%{ssv_str}", flush=True)

    # Test 4: B10-S7 4-Way Anchor x Calibration post-fix 3-seed verification (same 16x64K engine!)
    s7_postfix = {}
    for fl, kv in (("12.5pct", k_125), ("6.25pct", k_062)):
        s7_postfix[fl] = {}
        for cname, m in (("raw", "cr64_raw_anchor"), ("cos", "cr64_cos_anchor"), ("exact_z", "cr64_exact_z_anchor"), ("sampled_z", "cr64_z_anchor")):
            r = eng64.run_multiseed_arm(mode=m, k_per_layer=[kv] * 36, seeds=seeds, n_steps=n_steps, warmup_steps=2, backfill_all_accept=True)
            s7_postfix[fl][cname] = r
            print(f"  [S7-POSTFIX {fl} {cname:10s}] TPS={r['real_e2e_tps']['mean']:6.1f}+/-{r['real_e2e_tps']['std']:4.1f} "
                  f"Acc={r['draft_accept_rate_pct']['mean']:5.2f}+/-{r['draft_accept_rate_pct']['std']:4.2f}% "
                  f"allAcc={r['all_accept_rate_pct']['mean']:4.2f}%", flush=True)

    summary["test3_paired_online_and_ssv_trunc"]["B16_L64K"] = res64
    summary["test4_b10_s7_anchor_cal_postfix_64k"] = s7_postfix
    out_fp.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    del eng64
    gc.collect()
    torch.cuda.empty_cache()

    # 16x128K: Test 2 (128K FP8 mean) + Test 3B (paired before/after + SSV 12.5% & 6.25% truncation!)
    print("\n=== [TEST 3B] 16x128K Paired Before/After Fix + SSV Truncation Audit ===", flush=True)
    B, L, n_steps = 16, 131072, 12
    eng128 = s6.AuditOnlineEngine(target, draft, B=B, L_init=L, max_gen=(n_steps + 8) * 7, K=6, device=dev, n_sms=n_sms)
    eng128.prefill_all(make_batch(B, L), build_quest=False)

    summary["test2_fp8_summary_mean_128k"] = test2_fp8_summary_mean_audit(eng128)
    k_125 = max(4, (L // 8 - 384) // 64)
    k_062 = max(4, (L // 16 - 384) // 64)

    res128 = {"B": B, "L": L, "M": eng128.M, "k_125": k_125, "k_062": k_062}
    arms_128 = [
        ("Dense_BF16_postfix",        "dense",              [eng128.M] * 36, True),
        ("Dense_BF16_prefix_nobf",    "dense",              [eng128.M] * 36, False),
        ("SSV_BF16TC_12.5%_postfix",  "ssv_merged_bf16tc",  [k_125] * 36,    True),
        ("SSV_BF16TC_12.5%_prefix",   "ssv_merged_bf16tc",  [k_125] * 36,    False),
        ("SSV_BF16TC_6.25%_postfix",  "ssv_merged_bf16tc",  [k_062] * 36,    True),
        ("Ours_Anchor_12.5%_postfix", "cr64_z_anchor",      [k_125] * 36,    True),
        ("Ours_Mean_12.5%_postfix",   "cr64_z_mean",        [k_125] * 36,    True),
        ("Ours_Mean_6.25%_postfix",   "cr64_z_mean",        [k_062] * 36,    True),
        ("Ours_Mean_6.25%_prefix",    "cr64_z_mean",        [k_062] * 36,    False),
    ]
    for lbl, m, kl, bf in arms_128:
        r = eng128.run_multiseed_arm(mode=m, k_per_layer=kl, seeds=seeds, n_steps=n_steps, warmup_steps=2, backfill_all_accept=bf)
        res128[lbl] = r
        ssv_str = f" | U_max={r['u_max_actual']}/{r['u_cap_used']} trunc={r['u_trunc_events']}/{r['u_total_instances']}" if "SSV" in lbl else ""
        print(f"  [128K {lbl:26s}] TPS={r['real_e2e_tps']['mean']:6.1f}+/-{r['real_e2e_tps']['std']:4.1f} "
              f"Acc={r['draft_accept_rate_pct']['mean']:5.2f}+/-{r['draft_accept_rate_pct']['std']:4.2f}% "
              f"allAcc={r['all_accept_rate_pct']['mean']:4.2f}%{ssv_str}", flush=True)

    summary["test3_paired_online_and_ssv_trunc"]["B16_L128K"] = res128
    summary["wall_sec"] = round(time.monotonic() - t0, 1)
    out_fp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL_B10_S8_P0_AUDIT_DONE in {summary['wall_sec']}s -> {out_fp}", flush=True)


if __name__ == "__main__":
    main()
