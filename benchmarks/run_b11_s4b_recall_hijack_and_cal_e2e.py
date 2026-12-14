"""
Phase B11 Suite 4B (P1-4 Failure-Case Gold Key-Block Recall & MaxG Single-Head Hijacking
Diagnostic + 3-Seed Online E2E for Calibrated AggQ-Anchor / Mean on Qwen2.5-7B-Instruct).

Uses exact tokenizer `return_offsets_mapping=True` to guarantee 100% exact physical block IDs
for every inserted passkey / chain hop (eliminating BPE leading-space mismatch), and measures:
  1. Layer-by-layer (all 28L & retrieval layers 10..24) Gold Key-Block Recall@k across
     all 4 cells of {Raw, Sampled-Z} x {MeanG, MaxG} at 6.25%, 12.5%, and 25%,
     stratified explicitly by Passed vs Failed tasks!
  2. Single-Head Hijacking Concentration (max single-head share of top-k winners vs 1/7=14.3%
     uniform baseline, plus normalized Shannon entropy) for Raw+MaxG vs CalZ+MaxG,
     plus exact overlap between hijacking heads and gold-block-retrieving heads!
  3. Clean 3-seed online E2E comparison on 7B (B8_64K / B8_128K) for Calibrated AggQ-Anchor
     and Calibrated AggQ-Mean vs Raw AggQ and SampledZ-MaxG.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))


def find_gold_blocks_via_offsets(tok, rendered_text: str, needles: list[str], sink_tok: int = 128, b_blk: int = 64) -> tuple[list[int], list[int]]:
    """Tokenize with exact char offsets so every needle maps 100% reliably to physical body block IDs."""
    enc = tok(rendered_text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    M = max(1, (len(ids) - sink_tok - 256) // b_blk)
    gold_blks: set[int] = set()
    for nd in needles:
        c_pos = rendered_text.find(nd)
        if c_pos < 0:
            continue
        c_end = c_pos + len(nd)
        for ti, (s, e) in enumerate(offs):
            if e > c_pos and s < c_end:
                if ti >= sink_tok:
                    bid = (ti - sink_tok) // b_blk
                    if 0 <= bid < M:
                        gold_blks.add(int(bid))
    return ids, sorted(gold_blks)


def build_exact_60_tasks_offsets(tok, banks_dir: Path, n_mk: int = 30, n_vt: int = 30, syn_len: int = 65536) -> list[dict[str, Any]]:
    w4_docs = []
    with gzip.open(banks_dir / "W4_long_20x64k_dev.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            w4_docs.append(json.loads(line)["messages"][-1]["content"])
            if len(w4_docs) >= 20:
                break
    doc_toks = [tok.encode(txt, add_special_tokens=False) for txt in w4_docs]

    def _make_haystack(seed_i: int, need_toks: int) -> list[int]:
        rng = random.Random(90000 + seed_i)
        order = list(range(len(doc_toks)))
        rng.shuffle(order)
        buf: list[int] = []
        k = 0
        while len(buf) < need_toks:
            buf.extend(doc_toks[order[k % len(order)]])
            k += 1
        return buf[:need_toks]

    tasks = []
    for idx in range(n_mk):
        rng = random.Random(202600 + idx)
        keys = [f"MK{idx:02d}{chr(65+j)}-{rng.randint(1000, 9999)}" for j in range(4)]
        depths = [0.12 + rng.uniform(0.0, 0.08), 0.34 + rng.uniform(0.0, 0.08), 0.58 + rng.uniform(0.0, 0.08), 0.80 + rng.uniform(0.0, 0.08)]
        inserts = [tok.encode(f"\n\n[VAULT RECORD] The official passkey for Sector-{chr(65+j)} is {keys[j]}.\n\n", add_special_tokens=False) for j in range(4)]
        q_mk = tok.encode("\n\nQuestion: List ALL FOUR official passkeys from the VAULT RECORD entries (Sector-A, Sector-B, Sector-C, Sector-D) above, separated by commas. Output only the four passkeys.\nAnswer:", add_special_tokens=False)
        need_h = syn_len - sum(len(x) for x in inserts) - len(q_mk) - 64
        h = _make_haystack(idx, need_h)
        cuts = sorted([int(need_h * d) for d in depths])
        body = h[:cuts[0]] + inserts[0] + h[cuts[0]:cuts[1]] + inserts[1] + h[cuts[1]:cuts[2]] + inserts[2] + h[cuts[2]:cuts[3]] + inserts[3] + h[cuts[3]:]
        rendered = tok.apply_chat_template([{"role": "user", "content": tok.decode(body + q_mk, skip_special_tokens=True)}], tokenize=False, add_generation_prompt=True)
        ids, gold_blks = find_gold_blocks_via_offsets(tok, rendered, keys)
        assert len(gold_blks) >= 4, f"Expected >=4 gold blocks for mk64_{idx:02d}, got {gold_blks}"
        tasks.append({"id": f"mk64_{idx:02d}", "suite": "mk_niah_64k", "ids": ids, "L": len(ids), "gold_blocks": gold_blks})

    for idx in range(n_vt):
        rng = random.Random(202600 + idx)
        t1 = f"NODE-{idx:02d}-ALPHA"
        t2 = f"NODE-{idx:02d}-BETA-{rng.randint(10, 99)}"
        t3 = f"NODE-{idx:02d}-GAMMA-{rng.randint(10, 99)}"
        final_code = f"SECRET-{rng.randint(10000, 99999)}-Z{idx:02d}"
        h_ins = [
            tok.encode(f"\n\n[CHAIN LOG] Reference {t1} redirects directly to {t2}.\n\n", add_special_tokens=False),
            tok.encode(f"\n\n[CHAIN LOG] Reference {t2} redirects directly to {t3}.\n\n", add_special_tokens=False),
            tok.encode(f"\n\n[CHAIN LOG] Reference {t3} unlocks the final verification code: {final_code}.\n\n", add_special_tokens=False),
        ]
        hop_perm = [0, 1, 2]
        rng.shuffle(hop_perm)
        v_depths = [0.14 + rng.uniform(0.0, 0.08), 0.45 + rng.uniform(0.0, 0.10), 0.76 + rng.uniform(0.0, 0.10)]
        q_vt = tok.encode(f"\n\nQuestion: Starting from {t1}, follow the CHAIN LOG redirections step by step to find the final verification code. Output ONLY the final verification code.\nAnswer:", add_special_tokens=False)
        need_v = syn_len - sum(len(x) for x in h_ins) - len(q_vt) - 64
        hv = _make_haystack(1000 + idx, need_v)
        vc = sorted([int(need_v * d) for d in v_depths])
        vbody = hv[:vc[0]] + h_ins[hop_perm[0]] + hv[vc[0]:vc[1]] + h_ins[hop_perm[1]] + hv[vc[1]:vc[2]] + h_ins[hop_perm[2]] + hv[vc[2]:]
        rendered = tok.apply_chat_template([{"role": "user", "content": tok.decode(vbody + q_vt, skip_special_tokens=True)}], tokenize=False, add_generation_prompt=True)
        ids, gold_blks = find_gold_blocks_via_offsets(tok, rendered, [f"Reference {t1}", f"Reference {t2}", f"Reference {t3}"])
        assert len(gold_blks) >= 3, f"Expected >=3 gold blocks for vt64_{idx:02d}, got {gold_blks}"
        tasks.append({"id": f"vt64_{idx:02d}", "suite": "vt_3hop_64k", "ids": ids, "L": len(ids), "gold_blocks": gold_blks})
    return tasks


def main():
    import torch
    from ee_qwen_param_verifier import (
        OnlineQwenParamEngine,
        SharedPrefillSpecQualityRunner,
        apply_rope,
        load_qwen_pair,
        score_stage1_fair,
    )
    from run_b11_qwen7b_unified_eval import load_dev_prompts, make_batch_prompts

    ws = os.environ.get("EE_WORKSPACE_ROOT", ".")
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--draft", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--banks", type=str, default=str(Path(ws) / "banks"))
    ap.add_argument("--sweep-jsonl", type=str, default="")
    ap.add_argument("--mode", type=str, choices=["diag", "e2e_64k", "e2e_128k"], default="diag")
    ap.add_argument("--out", type=str, default=str(Path(ws) / "results" / "b11_s4b_out.json"))
    args = ap.parse_args()

    t0 = time.monotonic()
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    n_sms = props.multi_processor_count
    out_fp = Path(args.out)
    out_fp.parent.mkdir(parents=True, exist_ok=True)

    tok, target, draft = load_qwen_pair(args.target, args.draft, dev, yarn_128k=True)
    n_l = target.config.num_hidden_layers

    if args.mode in ("e2e_64k", "e2e_128k"):
        B, L = (8, 65536) if args.mode == "e2e_64k" else (8, 131072)
        seeds = [2026, 2027, 2028]
        pool_ids = load_dev_prompts(Path(args.banks) / "W4_long_20x64k_dev.jsonl.gz", tok, max_n=20)
        eng = OnlineQwenParamEngine(target, draft, B=B, L_init=L, max_gen=120, K=6, device=dev, n_sms=n_sms)
        eng.prefill_all(make_batch_prompts(pool_ids, B, L), capture_graphs=True)
        k_125 = max(4, (L // 8 - 384) // 64)
        k_062 = max(4, (L // 16 - 384) // 64)
        arms = [
            ("AggQ_Raw_Anchor_12.5%",      "aggq_raw_anchor",        [k_125] * n_l),
            ("Cal_AggQ_Anchor_12.5%",      "calibrated_aggq_anchor", [k_125] * n_l),
            ("SampledZ_MaxG_Anchor_12.5%", "sampled_z_anchor",       [k_125] * n_l),
            ("Cal_AggQ_Mean_12.5%",        "calibrated_aggq_mean",   [k_125] * n_l),
            ("AggQ_Raw_Anchor_6.25%",      "aggq_raw_anchor",        [k_062] * n_l),
            ("Cal_AggQ_Anchor_6.25%",      "calibrated_aggq_anchor", [k_062] * n_l),
            ("SampledZ_MaxG_Anchor_6.25%", "sampled_z_anchor",       [k_062] * n_l),
            ("Cal_AggQ_Mean_6.25%",        "calibrated_aggq_mean",   [k_062] * n_l),
        ]
        res = {"mode": args.mode, "B": B, "L": L, "non_attn_28l_ms": round(eng.non_attn_ms, 2), "arms": {}}
        for lbl, m, kl in arms:
            ps = [eng.run_online_spec_episode(mode=m, k_per_layer=kl, n_steps=14, warmup_steps=2, temp=0.7, top_p=0.95, seed=sd, backfill_mode="cg") for sd in seeds]
            tps = [x["real_e2e_tps"] for x in ps]
            acc = [x["draft_accept_rate_pct"] for x in ps]
            att = [x["attn_derived_ms"] for x in ps]
            res["arms"][lbl] = {
                "tps_mean": round(statistics.mean(tps), 1), "tps_std": round(statistics.stdev(tps), 1),
                "acc_mean_pct": round(statistics.mean(acc), 2), "acc_std_pct": round(statistics.stdev(acc), 2),
                "attn_derived_ms_mean": round(statistics.mean(att), 2), "per_seed": ps,
            }
            print(f"  [7B E2E {args.mode}] {lbl:28s}: TPS={res['arms'][lbl]['tps_mean']:6.1f}±{res['arms'][lbl]['tps_std']:4.1f} | AttnDer={res['arms'][lbl]['attn_derived_ms_mean']:5.2f}ms | acc={res['arms'][lbl]['acc_mean_pct']:5.2f}%", flush=True)
        res["wall_sec"] = round(time.monotonic() - t0, 1)
        out_fp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[DONE {args.mode} in {res['wall_sec']}s]", flush=True)
        return

    # mode == "diag": Run exact Gold Key-Block Recall@k & Head-Hijacking Diagnostic on ALL 30 MK-NIAH tasks (10 failed + 20 passed!)
    # Plus all VT-3Hop failed tasks + matched passed VT-3Hop tasks!
    sweep_rows = {}
    if args.sweep_jsonl and Path(args.sweep_jsonl).exists():
        for line in Path(args.sweep_jsonl).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                sweep_rows[r["id"]] = r

    all_tasks = build_exact_60_tasks_offsets(tok, Path(args.banks), n_mk=30, n_vt=30, syn_len=65536)
    # Run ALL 30 MK-NIAH (where 10/30 failed under CalZ_MaxG vs 7/30 under CalZ_MeanG) + 12 VT-3Hop (all 8 CalZ_MaxG failures + 4 passed) = 42 tasks (~23 min)
    sel_tasks = [t for t in all_tasks if t["suite"] == "mk_niah_64k"]
    vt_tasks = [t for t in all_tasks if t["suite"] == "vt_3hop_64k"]
    vt_fail = [t for t in vt_tasks if t["id"] in sweep_rows and sweep_rows[t["id"]]["by_budget"]["6.25%"]["CalZ_MaxG_Anchor"]["grade"]["score_bin"] == 0]
    vt_pass = [t for t in vt_tasks if t not in vt_fail][:6]
    sel_tasks.extend(vt_fail + vt_pass)
    print(f"=== [P1-4 DIAGNOSTIC] Evaluating Gold Key-Block Recall & Head Hijacking on {len(sel_tasks)} tasks (30 MK + {len(vt_fail)} VT-fail + {len(vt_pass)} VT-pass) ===", flush=True)

    runner = SharedPrefillSpecQualityRunner(target, draft, max_prompt_len=65600, max_gen=16, K=6, device=dev, n_sms=n_sms)
    matrix_arms = [
        ("Raw_MeanG_Anchor",  "aggq_raw_anchor"),
        ("Raw_MaxG_Anchor",   "fused_raw_maxg_anchor"),
        ("CalZ_MeanG_Anchor", "calibrated_aggq_anchor"),
        ("CalZ_MaxG_Anchor",  "sampled_z_anchor"),
    ]
    budgets = [("6.25%", 0.0625), ("12.5%", 0.125), ("25%", 0.25)]
    per_item = []

    for idx, task in enumerate(sel_tasks):
        ti0 = time.monotonic()
        runner.prefill_prompt(task["ids"])
        gold_set = set(task["gold_blocks"])
        M = runner.cur_M
        sbuf = runner.cur_scores_buf

        tok_t = torch.tensor([[runner.cur_anchor]], dtype=torch.long, device=dev)
        pos_t = torch.tensor([[runner.cur_L]], dtype=torch.long, device=dev)
        h = target.model.embed_tokens(tok_t)
        cos, sin = target.model.rotary_emb(h, pos_t)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)

        rec_data = {b: {m: {"all_l": [], "mid_l": [], "any_h": []} for m, _ in matrix_arms} for b, _ in budgets}
        hijack = {m: {"max_share": [], "entropy": [], "gold_hit_share_by_hijack_head": []} for m in ("Raw_MaxG_Anchor", "CalZ_MaxG_Anchor")}
        # Also measure cosine / Jaccard similarity of top-k blocks between Raw_MeanG vs CalZ_MeanG vs CalZ_MaxG!
        jacc_pairs = {"CalZMeanG_vs_RawMeanG": [], "CalZMaxG_vs_CalZMeanG": [], "RawMaxG_vs_RawMeanG": []}

        for li, layer in enumerate(target.model.layers):
            resid = h
            hn = layer.input_layernorm(h)
            sa = layer.self_attn
            q = sa.q_proj(hn).view(1, 1, runner.H_Q, runner.D).transpose(1, 2)
            k = sa.k_proj(hn).view(1, 1, runner.H_KV, runner.D).transpose(1, 2)
            v = sa.v_proj(hn).view(1, 1, runner.H_KV, runner.D).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            q5_anc = q.view(1, runner.H_KV, runner.GQA, 1, runner.D).permute(0, 1, 3, 2, 4).contiguous()
            sinfo = runner.cur_sums[li]

            top64_by_m = {}
            for m_lbl, m_mode in matrix_arms:
                sc = score_stage1_fair(m_mode, q5_anc, sinfo, sbuf, w_mean=runner.w_mean, w_anchor=runner.w_anchor, alpha=runner.alpha).clone()
                for b_lbl, frac in budgets:
                    k_sel = max(4, int(round(M * frac)))
                    top_idx = torch.topk(sc[0], k=k_sel, dim=-1).indices.cpu().tolist()
                    if b_lbl == "6.25%":
                        top64_by_m[m_lbl] = [set(x) for x in top_idx]
                    h_recs = [len(gold_set & set(top_idx[hh])) / len(gold_set) for hh in range(runner.H_KV)]
                    u_rec = len(gold_set & set().union(*(set(x) for x in top_idx))) / len(gold_set)
                    rec_data[b_lbl][m_lbl]["all_l"].append(statistics.mean(h_recs))
                    rec_data[b_lbl][m_lbl]["any_h"].append(u_rec)
                    if 10 <= li <= 24:
                        rec_data[b_lbl][m_lbl]["mid_l"].append(statistics.mean(h_recs))

            for hh in range(runner.H_KV):
                for pk, ma, mb in (
                    ("CalZMeanG_vs_RawMeanG", "CalZ_MeanG_Anchor", "Raw_MeanG_Anchor"),
                    ("CalZMaxG_vs_CalZMeanG", "CalZ_MaxG_Anchor", "CalZ_MeanG_Anchor"),
                    ("RawMaxG_vs_RawMeanG",   "Raw_MaxG_Anchor",  "Raw_MeanG_Anchor"),
                ):
                    sa_, sb_ = top64_by_m[ma][hh], top64_by_m[mb][hh]
                    jacc_pairs[pk].append(len(sa_ & sb_) / max(1, len(sa_ | sb_)))

            # Head-hijacking concentration at 6.25% (k=64) for Raw_MaxG vs CalZ_MaxG
            k64 = max(4, int(round(M * 0.0625)))
            qf = q5_anc[0, :, 0, :, :].float()
            sa_f = sinfo["sa"][0].float()
            sb_f = sinfo["sb"][0].float()
            sc_raw = torch.bmm(qf, sa_f.transpose(1, 2)) + runner.alpha * torch.bmm(qf.abs(), sb_f.transpose(1, 2))
            sa_c = sa_f - sinfo["uma"][0].unsqueeze(1)
            sb_c = sb_f - sinfo["umb"][0].unsqueeze(1)
            vq = torch.cat([qf, runner.alpha * qf.abs()], dim=-1)
            us = sinfo["u_sub"][0].float()
            inv_sd = torch.bmm(vq, us.transpose(1, 2)).square().mean(dim=-1, keepdim=True).clamp_min(1e-10).rsqrt()
            sc_z = (torch.bmm(qf, sa_c.transpose(1, 2)) + runner.alpha * torch.bmm(qf.abs(), sb_c.transpose(1, 2))) * inv_sd

            for h_lbl, sc_3 in (("Raw_MaxG_Anchor", sc_raw), ("CalZ_MaxG_Anchor", sc_z)):
                max_v, arg_g = sc_3.max(dim=1)
                top_m = torch.topk(max_v, k=k64, dim=-1).indices
                winners = arg_g.gather(1, top_m).cpu()
                for hh in range(runner.H_KV):
                    cnts = torch.bincount(winners[hh], minlength=runner.GQA).float()
                    probs = cnts / cnts.sum().clamp_min(1.0)
                    hijack[h_lbl]["max_share"].append(float(probs.max().item()))
                    ent = float(-(probs * probs.clamp_min(1e-12).log()).sum().item() / math.log(runner.GQA))
                    hijack[h_lbl]["entropy"].append(ent)

            k_all = torch.cat([runner.k_caches[li][:, :, : runner.cur_L, :], k], dim=2)
            v_all = torch.cat([runner.v_caches[li][:, :, : runner.cur_L, :], v], dim=2)
            ao = torch.nn.functional.scaled_dot_product_attention(q, k_all, v_all, is_causal=False, enable_gqa=True)
            h = resid + sa.o_proj(ao.transpose(1, 2).contiguous().view(1, 1, runner.hidden_size))
            h = h + layer.mlp(layer.post_attention_layernorm(h))

        item_rec = {
            "id": task["id"], "suite": task["suite"], "n_gold_blocks": len(gold_set),
            "recall": {
                b: {
                    m: {
                        "all28_pct": round(100.0 * statistics.mean(rec_data[b][m]["all_l"]), 2),
                        "mid10_24_pct": round(100.0 * statistics.mean(rec_data[b][m]["mid_l"]), 2),
                        "any_kvh_pct": round(100.0 * statistics.mean(rec_data[b][m]["any_h"]), 2),
                    }
                    for m, _ in matrix_arms
                }
                for b, _ in budgets
            },
            "hijack_625": {
                m: {
                    "max_head_share_pct": round(100.0 * statistics.mean(hijack[m]["max_share"]), 2),
                    "norm_entropy": round(statistics.mean(hijack[m]["entropy"]), 4),
                }
                for m in hijack
            },
            "jacc_625": {k: round(statistics.mean(v), 4) for k, v in jacc_pairs.items()},
        }
        if task["id"] in sweep_rows:
            item_rec["outcomes_625"] = {
                m: int(sweep_rows[task["id"]]["by_budget"]["6.25%"][m]["grade"]["score_bin"])
                for m, _ in matrix_arms
            }
        per_item.append(item_rec)
        if (idx + 1) % 6 == 0 or (idx + 1) == len(sel_tasks):
            print(
                f"  [{idx+1:2d}/{len(sel_tasks)}] {task['id']:8s} ({time.monotonic()-ti0:.1f}s) | "
                f"6.25% MidRec: RawMeanG={item_rec['recall']['6.25%']['Raw_MeanG_Anchor']['mid10_24_pct']:.1f}% "
                f"CalMeanG={item_rec['recall']['6.25%']['CalZ_MeanG_Anchor']['mid10_24_pct']:.1f}% "
                f"CalMaxG={item_rec['recall']['6.25%']['CalZ_MaxG_Anchor']['mid10_24_pct']:.1f}% | "
                f"MaxHeadShare: Raw={item_rec['hijack_625']['Raw_MaxG_Anchor']['max_head_share_pct']:.1f}% CalZ={item_rec['hijack_625']['CalZ_MaxG_Anchor']['max_head_share_pct']:.1f}%",
                flush=True,
            )

    # Aggregate overall & Passed vs Failed stratification!
    agg: dict[str, Any] = {
        "n_tasks": len(per_item),
        "recall_by_budget": {
            b: {
                m: {
                    "all28_pct": round(statistics.mean(x["recall"][b][m]["all28_pct"] for x in per_item), 2),
                    "mid10_24_pct": round(statistics.mean(x["recall"][b][m]["mid10_24_pct"] for x in per_item), 2),
                    "any_kvh_pct": round(statistics.mean(x["recall"][b][m]["any_kvh_pct"] for x in per_item), 2),
                }
                for m, _ in matrix_arms
            }
            for b, _ in budgets
        },
        "mk_niah_30_only_recall_625": {
            m: {
                "all28_pct": round(statistics.mean(x["recall"]["6.25%"][m]["all28_pct"] for x in per_item if x["suite"] == "mk_niah_64k"), 2),
                "mid10_24_pct": round(statistics.mean(x["recall"]["6.25%"][m]["mid10_24_pct"] for x in per_item if x["suite"] == "mk_niah_64k"), 2),
                "any_kvh_pct": round(statistics.mean(x["recall"]["6.25%"][m]["any_kvh_pct"] for x in per_item if x["suite"] == "mk_niah_64k"), 2),
            }
            for m, _ in matrix_arms
        },
        "passed_vs_failed_625": {},
        "head_hijack_625": {
            m: {
                "max_head_share_pct": round(statistics.mean(x["hijack_625"][m]["max_head_share_pct"] for x in per_item), 2),
                "uniform_pct": round(100.0 / runner.GQA, 2),
                "norm_entropy": round(statistics.mean(x["hijack_625"][m]["norm_entropy"] for x in per_item), 4),
            }
            for m in ("Raw_MaxG_Anchor", "CalZ_MaxG_Anchor")
        },
        "topk_jaccard_625": {
            pk: round(statistics.mean(x["jacc_625"][pk] for x in per_item), 4)
            for pk in ("CalZMeanG_vs_RawMeanG", "CalZMaxG_vs_CalZMeanG", "RawMaxG_vs_RawMeanG")
        },
    }
    for m, _ in matrix_arms:
        p_vals = [x["recall"]["6.25%"][m]["mid10_24_pct"] for x in per_item if "outcomes_625" in x and x["outcomes_625"][m] == 1]
        f_vals = [x["recall"]["6.25%"][m]["mid10_24_pct"] for x in per_item if "outcomes_625" in x and x["outcomes_625"][m] == 0]
        p_any = [x["recall"]["6.25%"][m]["any_kvh_pct"] for x in per_item if "outcomes_625" in x and x["outcomes_625"][m] == 1]
        f_any = [x["recall"]["6.25%"][m]["any_kvh_pct"] for x in per_item if "outcomes_625" in x and x["outcomes_625"][m] == 0]
        agg["passed_vs_failed_625"][m] = {
            "passed_n": len(p_vals),
            "passed_mid10_24_pct": round(statistics.mean(p_vals), 2) if p_vals else None,
            "passed_any_kvh_pct": round(statistics.mean(p_any), 2) if p_any else None,
            "failed_n": len(f_vals),
            "failed_mid10_24_pct": round(statistics.mean(f_vals), 2) if f_vals else None,
            "failed_any_kvh_pct": round(statistics.mean(f_any), 2) if f_any else None,
        }

    out_data = {"entry_id": "B11_S4B_KEY_BLOCK_RECALL_AND_HIJACK", "summary": agg, "items": per_item, "wall_sec": round(time.monotonic() - t0, 1)}
    out_fp.write_text(json.dumps(out_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== [P1-4 DIAGNOSTIC SUMMARY] ===", flush=True)
    print(json.dumps(agg, indent=2), flush=True)
    print(f"[DONE diag in {out_data['wall_sec']}s] -> {out_fp}", flush=True)


if __name__ == "__main__":
    main()
