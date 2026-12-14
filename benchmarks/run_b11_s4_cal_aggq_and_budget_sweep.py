"""
Phase B11 Suite 4 (Calibrated AggQ-Anchor [Sampled-Z + MeanG + 1-dot Linear Factorization],
2x2 Orthogonal Anchor Ablation, Same-Task 6.25%/12.5%/25% Budget Sweep, and Failure-Case
Gold Key-Block Recall & Head-Hijacking Diagnostic on Qwen2.5-7B-Instruct).

Mathematical identity exploited by Calibrated AggQ:
  P(m) = (1/G) sum_g [ v_g^T (u_m - u_bar) / sigma_g ]
       = ( (1/G) sum_g (v_g / sigma_g) )^T u_m  -  const(m)
where const(m) = v_agg^T u_bar is independent of block index m and preserves exact top-k
rankings with ZERO u_bar subtraction in Stage-1 and ONE single vector dot per block!

Parts:
  Part 1 -- Kernel & Top-K Parity (G=8 & G=7): proves Calibrated AggQ matches explicit
            mean_g(z_g(m)) up to constant shift with top-k Jaccard == 1.0000.
  Part 2 -- 7B Isolated 28L Latency (B1/4/8x64K, B8x128K), 152K-Vocab White-Box Fidelity
            (64K, 6.25% & 12.5%), Multi-Slot Causality (i=0..5), and 3-Seed Online E2E.
  Part 3 -- Same-Task Sparsity Sweep (6.25%, 12.5%, 25%) on exact 60 64K tasks
            (MK-NIAH 30 + VT-3Hop 30) across the full 2x2 Anchor matrix:
              {Raw, Sampled-Z} x {MeanG, MaxG} + Calibrated AggQ-Mean + Dense.
  Part 4 -- Gold Key-Block Recall@k (layers 0..27) & Single-Head Hijacking Concentration
            diagnostic on the exact 60 64K tasks (stratified by Passed vs Failed!).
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

from run_b11_qwen7b_long_quality import (
    grade_task,
    paired_binary_stats,
)


def _compute_gold_block_ids(token_span_starts: list[int], token_span_lens: list[int], sink_tok: int = 128, b_blk: int = 64, M: int = 1017) -> list[int]:
    """Map exact token spans of inserted passkeys / chain hops into physical body block IDs in [0, M-1]."""
    blks: set[int] = set()
    for st, ln in zip(token_span_starts, token_span_lens):
        for pos in range(st, st + ln):
            if pos >= sink_tok:
                bid = (pos - sink_tok) // b_blk
                if 0 <= bid < M:
                    blks.add(int(bid))
    return sorted(blks)


def build_60_tasks_with_gold_blocks(tok, banks_dir: Path, n_mk: int = 30, n_vt: int = 30, syn_len: int = 65536) -> list[dict[str, Any]]:
    """Rebuilds the EXACT same 60 64K tasks (identical RNG seeds to Suite 3!) PLUS exact physical gold block IDs."""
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

    def _render_user(content: str) -> list[int]:
        txt = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        return tok.encode(txt, add_special_tokens=False)

    def _find_subseq_positions(full_ids: list[int], sub_ids: list[int]) -> list[tuple[int, int]]:
        hits = []
        m = len(sub_ids)
        if m == 0:
            return hits
        first = sub_ids[0]
        for i in range(len(full_ids) - m + 1):
            if full_ids[i] == first and full_ids[i : i + m] == sub_ids:
                hits.append((i, m))
        return hits

    tasks: list[dict[str, Any]] = []

    for idx in range(n_mk):
        rng = random.Random(202600 + idx)
        keys = [f"MK{idx:02d}{chr(65+j)}-{rng.randint(1000, 9999)}" for j in range(4)]
        depths = [
            0.12 + rng.uniform(0.0, 0.08),
            0.34 + rng.uniform(0.0, 0.08),
            0.58 + rng.uniform(0.0, 0.08),
            0.80 + rng.uniform(0.0, 0.08),
        ]
        inserts = [
            tok.encode(f"\n\n[VAULT RECORD] The official passkey for Sector-{chr(65+j)} is {keys[j]}.\n\n", add_special_tokens=False)
            for j in range(4)
        ]
        q_mk = tok.encode(
            "\n\nQuestion: List ALL FOUR official passkeys from the VAULT RECORD entries (Sector-A, Sector-B, Sector-C, Sector-D) above, separated by commas. Output only the four passkeys.\nAnswer:",
            add_special_tokens=False,
        )
        need_h = syn_len - sum(len(x) for x in inserts) - len(q_mk) - 64
        h = _make_haystack(idx, need_h)
        cuts = sorted([int(need_h * d) for d in depths])
        body = h[:cuts[0]] + inserts[0] + h[cuts[0]:cuts[1]] + inserts[1] + h[cuts[1]:cuts[2]] + inserts[2] + h[cuts[2]:cuts[3]] + inserts[3] + h[cuts[3]:]
        ids = _render_user(tok.decode(body + q_mk, skip_special_tokens=True))
        M = max(1, (len(ids) - 128 - 256) // 64)
        # Locate each passkey's exact token position inside final rendered ids!
        starts, lens = [], []
        for kstr in keys:
            sub = tok.encode(kstr, add_special_tokens=False)
            pos_hits = _find_subseq_positions(ids, sub)
            if pos_hits:
                starts.append(pos_hits[0][0])
                lens.append(pos_hits[0][1])
        gold_blks = _compute_gold_block_ids(starts, lens, sink_tok=128, b_blk=64, M=M)
        tasks.append({
            "id": f"mk64_{idx:02d}", "suite": "mk_niah_64k", "ids": ids, "L": len(ids),
            "max_new": 96, "gold": keys, "gold_blocks": gold_blks,
        })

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
        q_vt = tok.encode(
            f"\n\nQuestion: Starting from {t1}, follow the CHAIN LOG redirections step by step to find the final verification code. Output ONLY the final verification code.\nAnswer:",
            add_special_tokens=False,
        )
        need_v = syn_len - sum(len(x) for x in h_ins) - len(q_vt) - 64
        hv = _make_haystack(1000 + idx, need_v)
        vc = sorted([int(need_v * d) for d in v_depths])
        vbody = hv[:vc[0]] + h_ins[hop_perm[0]] + hv[vc[0]:vc[1]] + h_ins[hop_perm[1]] + hv[vc[1]:vc[2]] + h_ins[hop_perm[2]] + hv[vc[2]:]
        ids = _render_user(tok.decode(vbody + q_vt, skip_special_tokens=True))
        M = max(1, (len(ids) - 128 - 256) // 64)
        starts, lens = [], []
        for marker in (t2, t3, final_code):
            sub = tok.encode(marker, add_special_tokens=False)
            pos_hits = _find_subseq_positions(ids, sub)
            if pos_hits:
                starts.append(pos_hits[0][0])
                lens.append(pos_hits[0][1])
        gold_blks = _compute_gold_block_ids(starts, lens, sink_tok=128, b_blk=64, M=M)
        tasks.append({
            "id": f"vt64_{idx:02d}", "suite": "vt_3hop_64k", "ids": ids, "L": len(ids),
            "max_new": 64, "gold": final_code, "gold_blocks": gold_blks,
        })

    return tasks


def main():
    import torch
    from ee_qwen_param_verifier import (
        OnlineQwenParamEngine,
        SharedPrefillSpecQualityRunner,
        apply_rope,
        build_cr64_summary,
        filter_top_p,
        load_qwen_pair,
        score_stage1_fair,
    )
    from run_b11_fair_raw_and_3b_audit import run_isolated_stage1_microbench
    from run_b11_qwen7b_unified_eval import load_dev_prompts, make_batch_prompts

    ws = os.environ.get("EE_WORKSPACE_ROOT", ".")
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--draft", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--banks", type=str, default=str(Path(ws) / "banks"))
    ap.add_argument("--prior-625-jsonl", type=str, default="")
    ap.add_argument("--out", type=str, default=str(Path(ws) / "results" / "b11_s4_cal_aggq_and_budget_sweep.json"))
    ap.add_argument("--n-mk", type=int, default=30)
    ap.add_argument("--n-vt", type=int, default=30)
    ap.add_argument("--skip-sweep", action="store_true")
    ap.add_argument("--skip-sys", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    n_sms = props.multi_processor_count
    use_fp8_sum = (props.major > 8) or (props.major == 8 and props.minor >= 9)

    out_fp = Path(args.out)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    ckpt_fp = out_fp.with_suffix(".jsonl")
    summary: dict[str, Any] = {
        "entry_id": "B11_S4_CAL_AGGQ_2X2_AND_BUDGET_SWEEP",
        "hardware": {"gpu_name": props.name, "vram_gib": round(props.total_memory / (1024 ** 3), 2)},
        "target_model": Path(args.target).name,
        "draft_model": Path(args.draft).name,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    def save():
        out_fp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # ==========================================================================
    # PART 1: Mathematical & Triton Kernel Parity for Calibrated AggQ (G=8 & G=7)
    # ==========================================================================
    print("=== [PART 1] Calibrated AggQ Linear Factorization Parity (G=8 & G=7) ===", flush=True)
    torch.manual_seed(123)
    p1 = {}
    for lbl, H_KV, GQA in [("G8_3B", 2, 8), ("G7_7B", 4, 7)]:
        B, QL, D, L, B_BLK = 2, 7, 128, 4096, 64
        M = (L - 384) // B_BLK
        q5 = torch.randn((B, H_KV, QL, GQA, D), dtype=torch.bfloat16, device=dev) * 0.3
        k_kv = torch.randn((B, H_KV, L + QL, D), dtype=torch.bfloat16, device=dev) * 0.3
        sinfo = build_cr64_summary(k_kv[:, :, 128 : 128 + M * B_BLK, :], b_blk=B_BLK, s_var=128, use_fp8_sum=use_fp8_sum)
        w_m = torch.full((QL,), 1.0 / QL, dtype=torch.float32, device=dev)
        w_a = torch.tensor([1.0] + [0.0] * (QL - 1), dtype=torch.float32, device=dev)
        sbuf = torch.empty((B, H_KV, M), dtype=torch.float32, device=dev)

        for mode_name, q_eff in [("calibrated_aggq_anchor", 1), ("calibrated_aggq_mean", QL)]:
            # Exact explicit reference using the SAME sampled inv_std & explicit (u_m - u_bar) subtraction
            q_sel = q5[:, :, :q_eff, :, :].reshape(B * H_KV, q_eff * GQA, D).float()
            vq = torch.cat([q_sel, 0.65 * q_sel.abs()], dim=-1)
            us = sinfo["u_sub"].view(B * H_KV, sinfo["S_eff"], 2 * D)
            inv_sd = torch.bmm(vq.to(torch.bfloat16), us.transpose(1, 2)).float().square().mean(dim=-1).clamp_min(1e-10).rsqrt()
            sa_c = sinfo["sa"].reshape(B * H_KV, M, D).float() - sinfo["uma"].reshape(B * H_KV, 1, D)
            sb_c = sinfo["sb"].reshape(B * H_KV, M, D).float() - sinfo["umb"].reshape(B * H_KV, 1, D)
            sc_c = (torch.bmm(q_sel, sa_c.transpose(1, 2)) + 0.65 * torch.bmm(q_sel.abs(), sb_c.transpose(1, 2))) * inv_sd.unsqueeze(-1)
            ref = sc_c.view(B, H_KV, q_eff, GQA, M).mean(dim=(2, 3))

            tri = score_stage1_fair(mode_name, q5, sinfo, sbuf, w_mean=w_m, w_anchor=w_a, alpha=0.65).clone()
            # Subtract exact per-(b,h) constant offset (mean over M) to verify exact equivalence up to constant C!
            tri_c = tri - tri.mean(dim=-1, keepdim=True)
            ref_c = ref - ref.mean(dim=-1, keepdim=True)
            rel_l2 = float((tri_c - ref_c).norm() / ref_c.norm().clamp_min(1e-6))
            ia = torch.topk(tri, k=16, dim=-1).indices
            ib = torch.topk(ref, k=16, dim=-1).indices
            jacc = statistics.mean(
                len(set(ia[b, h].tolist()) & set(ib[b, h].tolist())) / max(1, len(set(ia[b, h].tolist()) | set(ib[b, h].tolist())))
                for b in range(B) for h in range(H_KV)
            )
            p1[f"{lbl}_{mode_name}"] = {"centered_rel_l2": round(rel_l2, 6), "topk_jaccard": round(jacc, 4), "PASS": bool(rel_l2 < 1e-4 and jacc == 1.0)}
            print(f"  [PARITY {lbl} {mode_name:24s}] centered_rel_l2={rel_l2:.6f} topk_jacc={jacc:.4f}", flush=True)
            assert p1[f"{lbl}_{mode_name}"]["PASS"]
    summary["part1_cal_aggq_parity"] = p1
    save()

    tok, target, draft = load_qwen_pair(args.target, args.draft, dev, yarn_128k=True)
    n_l = target.config.num_hidden_layers
    H_KV = target.config.num_key_value_heads
    GQA = target.config.num_attention_heads // H_KV
    eos_ids = {int(tok.eos_token_id)}
    for sp in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    # ==========================================================================
    # PART 2: 7B Calibrated AggQ Latency, White-Box Fidelity, Causality & E2E
    # ==========================================================================
    if not args.skip_sys:
        print("\n=== [PART 2A] 7B Isolated 28L Stage-1 & Attention Microbenchmark (Calibrated AggQ vs 2x2) ===", flush=True)
        # Quick custom microbench over the exact 2x2 + Mean modes at B8_64K and B8_128K!
        from ee_qwen_param_verifier import _qwen_stage3_dynlen_gather_param_kernel, choose_n_split, merge_splits, next_pow2, time_cudagraph
        iso_out = {}
        iso_modes = ["aggq_raw_anchor", "fused_raw_maxg_anchor", "calibrated_aggq_anchor", "sampled_z_anchor", "calibrated_aggq_mean", "sampled_z_mean"]
        for tag, B_i, L_i in [("B8_64K", 8, 65536), ("B8_128K", 8, 131072)]:
            QL, D, B_BLK = 7, 128, 64
            M = (L_i - 384) // B_BLK
            k_sel = max(4, (L_i // 8 - 384) // B_BLK)
            qg_pad = next_pow2(max(16, QL * GQA))
            bytes_1l = B_i * 2 * H_KV * (L_i + QL) * D * 2
            n_banks = max(1, min(n_l, int((1024 * 1024 ** 2) // max(1, bytes_1l)) + 1))
            ks = [torch.randn((B_i, H_KV, L_i + QL, D), dtype=torch.bfloat16, device=dev) * 0.2 for _ in range(n_banks)]
            vs = [torch.randn((B_i, H_KV, L_i + QL, D), dtype=torch.bfloat16, device=dev) * 0.2 for _ in range(n_banks)]
            q5 = torch.randn((B_i, H_KV, QL, GQA, D), dtype=torch.bfloat16, device=dev) * 0.2
            lprev = torch.full((B_i,), L_i, dtype=torch.int32, device=dev)
            sums = [build_cr64_summary(ks[bi][:, :, 128 : 128 + M * B_BLK, :], b_blk=B_BLK, s_var=128, use_fp8_sum=use_fp8_sum) for bi in range(n_banks)]
            w_m = torch.full((QL,), 1.0 / QL, dtype=torch.float32, device=dev)
            w_a = torch.tensor([1.0] + [0.0] * (QL - 1), dtype=torch.float32, device=dev)
            sbuf = torch.empty((B_i, H_KV, M), dtype=torch.float32, device=dev)
            ns_sp = choose_n_split(B_i, H_KV, n_sms, min_blks_per_split=2, k_blocks=k_sel)
            mid_o = torch.empty((B_i, H_KV, ns_sp, QL, GQA, D), dtype=torch.float32, device=dev)
            mid_lse = torch.empty((B_i, H_KV, ns_sp, QL, GQA), dtype=torch.float32, device=dev)
            pool = torch.cuda.graph_pool_handle()
            iso_out[tag] = {}
            for m in iso_modes:
                def _s1():
                    for li in range(n_l):
                        sc = score_stage1_fair(m, q5, sums[li % n_banks], sbuf, w_mean=w_m, w_anchor=w_a, alpha=0.65)
                        _ = torch.topk(sc, k=k_sel, dim=-1).indices.sort(dim=-1).values.to(torch.int32)
                def _full():
                    for li in range(n_l):
                        bi = li % n_banks
                        sc = score_stage1_fair(m, q5, sums[bi], sbuf, w_mean=w_m, w_anchor=w_a, alpha=0.65)
                        sel = torch.topk(sc, k=k_sel, dim=-1).indices.sort(dim=-1).values.to(torch.int32).contiguous()
                        _qwen_stage3_dynlen_gather_param_kernel[(ns_sp, B_i * H_KV)](
                            q5, ks[bi], vs[bi], sel, lprev, mid_o, mid_lse, 128, 128 + M * B_BLK, k_sel, 1.0 / math.sqrt(D),
                            q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                            ks[bi].stride(0), ks[bi].stride(1), ks[bi].stride(2), sel.stride(0), sel.stride(1),
                            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3), mid_o.stride(4),
                            mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), mid_lse.stride(3),
                            H_KV=H_KV, N_SPLIT=ns_sp, Q_LEN=QL, GQA=GQA, QG_PAD=qg_pad, D=D, B_BLK=B_BLK, num_warps=4,
                        )
                        _ = merge_splits(mid_o, mid_lse)
                t_s1 = time_cudagraph(_s1, warmup=2, reps=8, pool=pool)
                t_full = time_cudagraph(_full, warmup=2, reps=8, pool=pool)
                iso_out[tag][m] = {"stage1_topk_ms": round(t_s1, 2), "full_attn_ms": round(t_full, 2)}
                print(f"  [ISO 7B {tag} {m:24s}] Stage1+TopK={t_s1:5.2f}ms | FullAttn={t_full:5.2f}ms", flush=True)
            del ks, vs, sums, mid_o, mid_lse, sbuf
            gc.collect(); torch.cuda.empty_cache()
        summary["part2a_isolated_28l_cal_aggq"] = iso_out
        save()

        print("\n=== [PART 2B & 2C] 7B White-Box Fidelity + Multi-Slot Causality (i=0..5) for Calibrated AggQ ===", flush=True)
        pool_ids = load_dev_prompts(Path(args.banks) / "W4_long_20x64k_dev.jsonl.gz", tok, max_n=20)
        L_f, K = 65536, 6
        QL = K + 1
        k_125 = max(4, (L_f // 8 - 384) // 64)
        k_062 = max(4, (L_f // 16 - 384) // 64)
        fid_arms = [
            ("AggQ_Raw_Anchor_12.5%",       "aggq_raw_anchor",        k_125),
            ("Fused_Raw_MaxG_Anchor_12.5%", "fused_raw_maxg_anchor",  k_125),
            ("Cal_AggQ_Anchor_12.5%",       "calibrated_aggq_anchor", k_125),
            ("ExactZ_MeanG_Anchor_12.5%",   "exact_z_meang_anchor",   k_125),
            ("SampledZ_MaxG_Anchor_12.5%",  "sampled_z_anchor",       k_125),
            ("Cal_AggQ_Mean_12.5%",         "calibrated_aggq_mean",   k_125),
            ("AggQ_Raw_Anchor_6.25%",       "aggq_raw_anchor",        k_062),
            ("Fused_Raw_MaxG_Anchor_6.25%", "fused_raw_maxg_anchor",  k_062),
            ("Cal_AggQ_Anchor_6.25%",       "calibrated_aggq_anchor", k_062),
            ("ExactZ_MeanG_Anchor_6.25%",   "exact_z_meang_anchor",   k_062),
            ("SampledZ_MaxG_Anchor_6.25%",  "sampled_z_anchor",       k_062),
            ("Cal_AggQ_Mean_6.25%",         "calibrated_aggq_mean",   k_062),
        ]
        fstats = {lbl: {"tv": [], "s0_tv": [], "top1": [], "cfa": [], "cfr": []} for lbl, _, _ in fid_arms}
        cstats = {lbl: {pt: {si: {"dtv": [], "flips": 0, "n": 0} for si in range(K)} for pt in ("realistic_alt", "adversarial")}
                  for lbl in ("Cal_AggQ_Anchor", "Cal_AggQ_Mean")}

        for bi in range(2):
            B_f = 4
            bp = []
            for j in range(B_f):
                idx = (bi * B_f + j) % len(pool_ids)
                base, tail = pool_ids[idx], pool_ids[(idx + 7) % len(pool_ids)]
                bp.append((base * ((L_f // max(1, len(base))) + 2))[: L_f - 2048] + (tail * ((2048 // max(1, len(tail))) + 2))[:2048])
            eng = OnlineQwenParamEngine(target, draft, B=B_f, L_init=L_f, max_gen=32, K=K, device=dev, n_sms=n_sms)
            eng.prefill_all(bp, capture_graphs=True)
            t_lens = torch.full((B_f,), L_f, dtype=torch.int32, device=dev)
            d_lens = torch.full((B_f,), eng.D_win, dtype=torch.int32, device=dev)
            gen1 = torch.Generator(device=dev).manual_seed(7000 + bi)
            d_ids, d_probs = eng._draft_step_k_cg(eng.init_anchors, d_lens, temp=0.7, top_p=0.95, gen=gen1)
            v_ids = torch.cat([eng.init_anchors.unsqueeze(1), d_ids], dim=1)
            log_dn = eng.run_single_verify_logits(mode="dense", k_per_layer=[eng.M] * n_l, verify_ids=v_ids, t_lens=t_lens)
            p_dn = eng._align_target_probs(filter_top_p(log_dn, temp=0.7, top_p=0.95))
            arg_dn = log_dn.argmax(dim=-1)
            q_d = d_probs.gather(-1, d_ids.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
            a_dn = (p_dn[:, :K, :].gather(-1, d_ids.unsqueeze(-1)).squeeze(-1) / q_d).clamp_max(1.0)
            for lbl, m, ks in fid_arms:
                log_sp = eng.run_single_verify_logits(mode=m, k_per_layer=[ks] * n_l, verify_ids=v_ids, t_lens=t_lens)
                p_sp = eng._align_target_probs(filter_top_p(log_sp, temp=0.7, top_p=0.95))
                tv = 0.5 * (p_sp - p_dn).abs().sum(dim=-1)
                t1 = (log_sp.argmax(dim=-1) == arg_dn).float()
                a_sp = (p_sp[:, :K, :].gather(-1, d_ids.unsqueeze(-1)).squeeze(-1) / q_d).clamp_max(1.0)
                fstats[lbl]["tv"].extend(tv.reshape(-1).cpu().tolist())
                fstats[lbl]["s0_tv"].extend(tv[:, 0].cpu().tolist())
                fstats[lbl]["top1"].extend(t1.reshape(-1).cpu().tolist())
                fstats[lbl]["cfa"].extend((a_sp - a_dn).clamp_min(0.0).reshape(-1).cpu().tolist())
                fstats[lbl]["cfr"].extend((a_dn - a_sp).clamp_min(0.0).reshape(-1).cpu().tolist())

            # Multi-slot causality i=0..5 at 6.25% for Cal_AggQ_Anchor & Cal_AggQ_Mean
            eng._reset_episode_kv_tail()
            gen2 = torch.Generator(device=dev).manual_seed(9200 + bi)
            d_alt, _ = eng._draft_step_k_cg(eng.init_anchors, d_lens, temp=1.0, top_p=0.95, gen=gen2)
            d_adv = torch.empty((B_f, K), dtype=torch.long, device=dev)
            for b in range(B_f):
                src = pool_ids[(bi * B_f + b + 11) % len(pool_ids)]
                for j in range(K):
                    d_adv[b, j] = src[(100 + j * 37) % len(src)]
            for lbl, m in (("Cal_AggQ_Anchor", "calibrated_aggq_anchor"), ("Cal_AggQ_Mean", "calibrated_aggq_mean")):
                lb = eng.run_single_verify_logits(mode=m, k_per_layer=[k_062] * n_l, verify_ids=v_ids, t_lens=t_lens)
                pb, ab = torch.softmax(lb.float() / 0.7, dim=-1), lb.argmax(dim=-1)
                for pt_name, do in (("realistic_alt", d_alt), ("adversarial", d_adv)):
                    for si in range(K):
                        pv = v_ids.clone()
                        pv[:, si + 1 :] = do[:, si:]
                        lp = eng.run_single_verify_logits(mode=m, k_per_layer=[k_062] * n_l, verify_ids=pv, t_lens=t_lens)
                        pp, ap_ = torch.softmax(lp.float() / 0.7, dim=-1), lp.argmax(dim=-1)
                        cstats[lbl][pt_name][si]["dtv"].extend((0.5 * (pp[:, si] - pb[:, si]).abs().sum(dim=-1)).cpu().tolist())
                        cstats[lbl][pt_name][si]["flips"] += int((ap_[:, si] != ab[:, si]).sum().item())
                        cstats[lbl][pt_name][si]["n"] += B_f
            if eng.cg_d_graph is not None:
                eng.cg_d_graph.reset()
            del eng
            gc.collect(); torch.cuda.empty_cache()

        fid_out = {}
        for lbl, _, _ in fid_arms:
            s = fstats[lbl]
            fid_out[lbl] = {
                "mean_tv": round(statistics.mean(s["tv"]), 4),
                "max_tv": round(max(s["tv"]), 4),
                "slot0_tv": round(statistics.mean(s["s0_tv"]), 4),
                "top1_pct": round(100.0 * statistics.mean(s["top1"]), 2),
                "cfa": round(statistics.mean(s["cfa"]), 4),
                "cfr": round(statistics.mean(s["cfr"]), 4),
            }
            print(f"  [7B FID 64K] {lbl:28s}: TV={fid_out[lbl]['mean_tv']:.4f} Top1={fid_out[lbl]['top1_pct']:5.2f}% cFA={fid_out[lbl]['cfa']:.4f} cFR={fid_out[lbl]['cfr']:.4f}", flush=True)
        caus_out = {}
        for lbl in cstats:
            caus_out[lbl] = {}
            for pt in ("realistic_alt", "adversarial"):
                all_d = [x for si in range(K) for x in cstats[lbl][pt][si]["dtv"]]
                fl = sum(cstats[lbl][pt][si]["flips"] for si in range(K))
                tn = sum(cstats[lbl][pt][si]["n"] for si in range(K))
                caus_out[lbl][pt] = {"mean_dtv": round(statistics.mean(all_d), 6), "max_dtv": round(max(all_d), 6), "flips": fl, "total": tn, "flip_pct": round(100.0 * fl / max(1, tn), 2)}
            print(f"  [7B CAUSAL 0..5] {lbl:18s}: Adv ΔTV={caus_out[lbl]['adversarial']['mean_dtv']:.6f} flips={caus_out[lbl]['adversarial']['flips']}/48 | Real ΔTV={caus_out[lbl]['realistic_alt']['mean_dtv']:.6f} flips={caus_out[lbl]['realistic_alt']['flips']}/48", flush=True)
        summary["part2b_whitebox_fidelity_64k"] = fid_out
        summary["part2c_multislot_causality_64k"] = caus_out
        save()

    # ==========================================================================
    # PART 3 & 4: Same-Task 6.25% / 12.5% / 25% Budget Sweep + 2x2 Anchor Matrix
    #             + Gold Key-Block Recall & Single-Head Hijacking Diagnostic!
    # ==========================================================================
    if not args.skip_sweep:
        print("\n=== [PART 3 & 4] Exact 60-Task 64K Budget Sweep (6.25%/12.5%/25%) + 2x2 Anchor + Key-Block Recall ===", flush=True)
        tasks = build_60_tasks_with_gold_blocks(tok, Path(args.banks), n_mk=args.n_mk, n_vt=args.n_vt, syn_len=65536)

        # Load prior 6.25% results from Suite 3 JSONL to avoid re-decoding identical Dense & 6.25% arms!
        prior_625: dict[str, dict] = {}
        if args.prior_625_jsonl and Path(args.prior_625_jsonl).exists():
            with Path(args.prior_625_jsonl).open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        if rec["suite"] in ("mk_niah_64k", "vt_3hop_64k"):
                            prior_625[rec["id"]] = rec
            print(f"  Loaded {len(prior_625)} prior 6.25% records from {Path(args.prior_625_jsonl).name}", flush=True)

        done_rows: dict[str, dict] = {}
        if ckpt_fp.exists():
            with ckpt_fp.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        done_rows[r["id"]] = r
            print(f"  Resumed {len(done_rows)} completed sweep items from {ckpt_fp.name}", flush=True)

        runner = SharedPrefillSpecQualityRunner(
            target, draft, max_prompt_len=65600, max_gen=96, K=6, device=dev, n_sms=n_sms
        )

        # Evaluate 4 cells of 2x2 Anchor matrix + Cal_AggQ_Mean across 6.25%, 12.5%, 25%!
        matrix_arms = [
            ("Raw_MeanG_Anchor",       "aggq_raw_anchor"),
            ("Raw_MaxG_Anchor",        "fused_raw_maxg_anchor"),
            ("CalZ_MeanG_Anchor",      "calibrated_aggq_anchor"),
            ("CalZ_MaxG_Anchor",       "sampled_z_anchor"),
            ("CalZ_MeanG_Mean",        "calibrated_aggq_mean"),
        ]
        prior_map = {
            "Raw_MeanG_Anchor": "AggQ_Raw_Anchor",
            "Raw_MaxG_Anchor": "Fused_Raw_MaxG_Anchor",
            "CalZ_MaxG_Anchor": "Ours_SampledZ_Anchor",
        }
        budgets = [("6.25%", 0.0625), ("12.5%", 0.125), ("25%", 0.25)]

        @torch.no_grad()
        def _measure_gold_block_recall_and_hijack(gold_blocks: list[int]) -> dict[str, Any]:
            """Compute step-0 anchor query across all 28 layers -> exact Gold Block Recall@k
            AND MaxG single-head hijack concentration (max_g share & entropy) for all 4 2x2 cells!
            """
            if not gold_blocks:
                return {}
            gold_set = set(gold_blocks)
            # Run 1-token forward of anchor token at position cur_L (exact dense hidden state) to get real q_0 per layer!
            tok_t = torch.tensor([[runner.cur_anchor]], dtype=torch.long, device=dev)
            pos_t = torch.tensor([[runner.cur_L]], dtype=torch.long, device=dev)
            h = target.model.embed_tokens(tok_t)
            cos, sin = target.model.rotary_emb(h, pos_t)
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            rec_data = {
                b_lbl: {m_lbl: {"all_layers": [], "mid_layers_10_24": [], "any_head_hit": []} for m_lbl, _ in matrix_arms[:4]}
                for b_lbl, _ in budgets
            }
            hijack = {
                m_lbl: {"max_head_share_625": [], "norm_entropy_625": []}
                for m_lbl in ("Raw_MaxG_Anchor", "CalZ_MaxG_Anchor")
            }

            M = runner.cur_M
            sbuf = runner.cur_scores_buf
            for li, layer in enumerate(target.model.layers):
                resid = h
                hn = layer.input_layernorm(h)
                sa = layer.self_attn
                q = sa.q_proj(hn).view(1, 1, runner.H_Q, runner.D).transpose(1, 2)
                k = sa.k_proj(hn).view(1, 1, runner.H_KV, runner.D).transpose(1, 2)
                v = sa.v_proj(hn).view(1, 1, runner.H_KV, runner.D).transpose(1, 2)
                q, k = apply_rope(q, k, cos, sin)

                # Compute q5 (1, H_KV, 1, GQA, D) for anchor slot 0
                q5_anc = q.view(1, runner.H_KV, runner.GQA, 1, runner.D).permute(0, 1, 3, 2, 4).contiguous()
                sinfo = runner.cur_sums[li]

                # 1. Exact Gold Block Recall@k for all 4 cells of 2x2 Anchor matrix
                for m_lbl, m_mode in matrix_arms[:4]:
                    sc = score_stage1_fair(
                        m_mode, q5_anc, sinfo, sbuf,
                        w_mean=runner.w_mean, w_anchor=runner.w_anchor, alpha=runner.alpha,
                    ).clone()  # (1, H_KV, M)
                    for b_lbl, frac in budgets:
                        k_sel = max(4, int(round(M * frac)))
                        top_idx = torch.topk(sc[0], k=k_sel, dim=-1).indices.cpu().tolist()  # (H_KV, k_sel)
                        # Per-KV-head recall AND union-across-KV-heads recall
                        head_recs = [len(gold_set & set(top_idx[hh])) / len(gold_set) for hh in range(runner.H_KV)]
                        union_rec = len(gold_set & set().union(*(set(x) for x in top_idx))) / len(gold_set)
                        mean_hr = statistics.mean(head_recs)
                        rec_data[b_lbl][m_lbl]["all_layers"].append(mean_hr)
                        rec_data[b_lbl][m_lbl]["any_head_hit"].append(union_rec)
                        if 10 <= li <= 24:
                            rec_data[b_lbl][m_lbl]["mid_layers_10_24"].append(mean_hr)

                # 2. Head-hijacking concentration at 6.25% (k=64) for Raw_MaxG vs CalZ_MaxG!
                k64 = max(4, int(round(M * 0.0625)))
                qf = q5_anc[0, :, 0, :, :].float()  # (H_KV, GQA, D)
                sa_f = sinfo["sa"][0].float()       # (H_KV, M, D)
                sb_f = sinfo["sb"][0].float()
                sc_raw = torch.bmm(qf, sa_f.transpose(1, 2)) + runner.alpha * torch.bmm(qf.abs(), sb_f.transpose(1, 2))  # (H_KV, GQA, M)
                sa_c = sa_f - sinfo["uma"][0].unsqueeze(1)
                sb_c = sb_f - sinfo["umb"][0].unsqueeze(1)
                vq = torch.cat([qf, runner.alpha * qf.abs()], dim=-1)
                us = sinfo["u_sub"][0].float()
                inv_sd = torch.bmm(vq, us.transpose(1, 2)).square().mean(dim=-1, keepdim=True).clamp_min(1e-10).rsqrt()
                sc_z = (torch.bmm(qf, sa_c.transpose(1, 2)) + runner.alpha * torch.bmm(qf.abs(), sb_c.transpose(1, 2))) * inv_sd

                for h_lbl, sc_3 in (("Raw_MaxG_Anchor", sc_raw), ("CalZ_MaxG_Anchor", sc_z)):
                    max_v, arg_g = sc_3.max(dim=1)  # (H_KV, M)
                    top_m = torch.topk(max_v, k=k64, dim=-1).indices  # (H_KV, k64)
                    winners = arg_g.gather(1, top_m).cpu()  # (H_KV, k64)
                    for hh in range(runner.H_KV):
                        cnts = torch.bincount(winners[hh], minlength=runner.GQA).float()
                        probs = cnts / cnts.sum().clamp_min(1.0)
                        hijack[h_lbl]["max_head_share_625"].append(float(probs.max().item()))
                        ent = float(-(probs * probs.clamp_min(1e-12).log()).sum().item() / math.log(runner.GQA))
                        hijack[h_lbl]["norm_entropy_625"].append(ent)

                # Advance dense hidden state cleanly to next layer
                k_all = torch.cat([runner.k_caches[li][:, :, : runner.cur_L, :], k], dim=2)
                v_all = torch.cat([runner.v_caches[li][:, :, : runner.cur_L, :], v], dim=2)
                ao = torch.nn.functional.scaled_dot_product_attention(q, k_all, v_all, is_causal=False, enable_gqa=True)
                h = resid + sa.o_proj(ao.transpose(1, 2).contiguous().view(1, 1, runner.hidden_size))
                h = h + layer.mlp(layer.post_attention_layernorm(h))

            out_diag = {"n_gold_blocks": len(gold_blocks), "recall": {}, "hijack": {}}
            for b_lbl, _ in budgets:
                out_diag["recall"][b_lbl] = {
                    m_lbl: {
                        "mean_head_recall_28l": round(100.0 * statistics.mean(v["all_layers"]), 2),
                        "mid_layers_10_24_recall": round(100.0 * statistics.mean(v["mid_layers_10_24"]), 2),
                        "any_kvhead_recall_28l": round(100.0 * statistics.mean(v["any_head_hit"]), 2),
                    }
                    for m_lbl, v in rec_data[b_lbl].items()
                }
            for h_lbl, hv in hijack.items():
                out_diag["hijack"][h_lbl] = {
                    "mean_max_head_share_pct": round(100.0 * statistics.mean(hv["max_head_share_625"]), 2),
                    "mean_norm_entropy": round(statistics.mean(hv["norm_entropy_625"]), 4),
                }
            return out_diag

        for idx, task in enumerate(tasks):
            if task["id"] in done_rows:
                continue
            ti0 = time.monotonic()
            runner.prefill_prompt(task["ids"])
            pf_s = time.monotonic() - ti0

            diag = _measure_gold_block_recall_and_hijack(task["gold_blocks"])
            by_budget: dict[str, dict] = {}

            # Dense reference (reuse from prior Suite 3 if available, else compute)
            p_rec = prior_625.get(task["id"])
            if p_rec and "Dense_BF16" in p_rec.get("arms", {}):
                dense_res = p_rec["arms"]["Dense_BF16"]
            else:
                r = runner.decode_arm_spec_greedy(mode="dense", k_sel=runner.cur_M, max_new_tokens=task["max_new"], eos_token_ids=eos_ids)
                txt = tok.decode(r["token_ids"], skip_special_tokens=True)
                dense_res = {"n_tokens": r["n_tokens"], "acc_rate_pct": r["acc_rate_pct"], "grade": grade_task(task, txt), "text_head": txt[:200]}

            for b_lbl, frac in budgets:
                k_sel = max(4, int(round(runner.cur_M * frac)))
                by_budget[b_lbl] = {}
                for m_lbl, m_mode in matrix_arms:
                    # At 6.25%, reuse exact already-computed arms from Suite 3 ONLY for MK/VT where prompt is 100% identical!
                    # Note: VT-3Hop prompt was tightened slightly after Suite 4A? No — Suite 4A ALREADY used the tightened VT prompt!
                    if b_lbl == "6.25%" and p_rec and m_lbl in prior_map and prior_map[m_lbl] in p_rec["arms"]:
                        by_budget[b_lbl][m_lbl] = p_rec["arms"][prior_map[m_lbl]]
                        continue
                    r = runner.decode_arm_spec_greedy(mode=m_mode, k_sel=k_sel, max_new_tokens=task["max_new"], eos_token_ids=eos_ids)
                    txt = tok.decode(r["token_ids"], skip_special_tokens=True)
                    by_budget[b_lbl][m_lbl] = {
                        "n_tokens": r["n_tokens"], "acc_rate_pct": r["acc_rate_pct"],
                        "k_eff": r["k_eff"], "grade": grade_task(task, txt), "text_head": txt[:200],
                    }

            row = {
                "id": task["id"], "suite": task["suite"], "L": task["L"],
                "prefill_s": round(pf_s, 2), "item_wall_s": round(time.monotonic() - ti0, 2),
                "dense": dense_res, "by_budget": by_budget, "diag": diag,
            }
            done_rows[task["id"]] = row
            with ckpt_fp.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

            if (idx + 1) % 5 == 0 or (idx + 1) == len(tasks):
                print(
                    f"  [{idx+1:2d}/{len(tasks)}] {task['id']:8s} ({row['item_wall_s']:4.1f}s) | "
                    f"Dense={dense_res['grade']['score_bin']} | "
                    f"6.25% CalAggQ={by_budget['6.25%']['CalZ_MeanG_Anchor']['grade']['score_bin']} RawAggQ={by_budget['6.25%']['Raw_MeanG_Anchor']['grade']['score_bin']} | "
                    f"12.5% CalAggQ={by_budget['12.5%']['CalZ_MeanG_Anchor']['grade']['score_bin']} RawAggQ={by_budget['12.5%']['Raw_MeanG_Anchor']['grade']['score_bin']} | "
                    f"25% CalAggQ={by_budget['25%']['CalZ_MeanG_Anchor']['grade']['score_bin']}",
                    flush=True,
                )

        # Aggregate full 2x2 x 3-budget summary + Key-Block Recall & Head Hijacking!
        ordered = [done_rows[t["id"]] for t in tasks if t["id"] in done_rows]
        agg: dict[str, Any] = {"n_total": len(ordered), "by_suite": {}, "combined_60": {}, "key_block_recall_and_hijack": {}}
        for grp_name, sub in [
            ("mk_niah_64k", [r for r in ordered if r["suite"] == "mk_niah_64k"]),
            ("vt_3hop_64k", [r for r in ordered if r["suite"] == "vt_3hop_64k"]),
            ("combined_60", ordered),
        ]:
            ref_b = [int(r["dense"]["grade"]["score_bin"]) for r in sub]
            g_out: dict[str, Any] = {"n": len(sub), "dense_acc_pct": round(100.0 * sum(ref_b) / max(1, len(sub)), 2), "budgets": {}}
            for b_lbl, _ in budgets:
                b_out: dict[str, Any] = {"arms": {}, "paired_vs_dense": {}, "paired_cal_aggq_vs_others": {}}
                for m_lbl, _ in matrix_arms:
                    ab = [int(r["by_budget"][b_lbl][m_lbl]["grade"]["score_bin"]) for r in sub]
                    b_out["arms"][m_lbl] = {"correct": sum(ab), "n": len(ab), "acc_pct": round(100.0 * sum(ab) / max(1, len(ab)), 2)}
                    b_out["paired_vs_dense"][m_lbl] = paired_binary_stats(ref_b, ab)
                cal_b = [int(r["by_budget"][b_lbl]["CalZ_MeanG_Anchor"]["grade"]["score_bin"]) for r in sub]
                for other in ("Raw_MeanG_Anchor", "Raw_MaxG_Anchor", "CalZ_MaxG_Anchor", "CalZ_MeanG_Mean"):
                    ob = [int(r["by_budget"][b_lbl][other]["grade"]["score_bin"]) for r in sub]
                    b_out["paired_cal_aggq_vs_others"][other] = paired_binary_stats(ob, cal_b)
                g_out["budgets"][b_lbl] = b_out
            if grp_name == "combined_60":
                agg["combined_60"] = g_out
            else:
                agg["by_suite"][grp_name] = g_out

        # Aggregate P1-4 Key-Block Recall (Overall + Passed vs Failed stratification!) & Head Hijacking!
        diag_summary: dict[str, Any] = {"recall_by_budget": {}, "passed_vs_failed_recall_625": {}, "head_hijack_625": {}}
        for b_lbl, _ in budgets:
            diag_summary["recall_by_budget"][b_lbl] = {}
            for m_lbl, _ in matrix_arms[:4]:
                diag_summary["recall_by_budget"][b_lbl][m_lbl] = {
                    "mean_head_recall_28l_pct": round(statistics.mean(r["diag"]["recall"][b_lbl][m_lbl]["mean_head_recall_28l"] for r in ordered if r["diag"]), 2),
                    "mid_layers_10_24_recall_pct": round(statistics.mean(r["diag"]["recall"][b_lbl][m_lbl]["mid_layers_10_24_recall"] for r in ordered if r["diag"]), 2),
                    "any_kvhead_recall_28l_pct": round(statistics.mean(r["diag"]["recall"][b_lbl][m_lbl]["any_kvhead_recall_28l"] for r in ordered if r["diag"]), 2),
                }
        for m_lbl, _ in matrix_arms[:4]:
            passed = [r["diag"]["recall"]["6.25%"][m_lbl]["mid_layers_10_24_recall"] for r in ordered if r["diag"] and r["by_budget"]["6.25%"][m_lbl]["grade"]["score_bin"] == 1]
            failed = [r["diag"]["recall"]["6.25%"][m_lbl]["mid_layers_10_24_recall"] for r in ordered if r["diag"] and r["by_budget"]["6.25%"][m_lbl]["grade"]["score_bin"] == 0]
            diag_summary["passed_vs_failed_recall_625"][m_lbl] = {
                "passed_n": len(passed), "passed_mid_recall_pct": round(statistics.mean(passed), 2) if passed else None,
                "failed_n": len(failed), "failed_mid_recall_pct": round(statistics.mean(failed), 2) if failed else None,
            }
        for h_lbl in ("Raw_MaxG_Anchor", "CalZ_MaxG_Anchor"):
            diag_summary["head_hijack_625"][h_lbl] = {
                "mean_max_head_share_pct": round(statistics.mean(r["diag"]["hijack"][h_lbl]["mean_max_head_share_pct"] for r in ordered if r["diag"]), 2),
                "uniform_baseline_pct": round(100.0 / GQA, 2),
                "mean_norm_entropy": round(statistics.mean(r["diag"]["hijack"][h_lbl]["mean_norm_entropy"] for r in ordered if r["diag"]), 4),
            }
        agg["key_block_recall_and_hijack"] = diag_summary
        summary["part3_4_budget_sweep_and_diag"] = agg
        save()
        print("\n=== [PART 3 & 4 SUMMARY] ===", flush=True)
        print(json.dumps(agg["combined_60"], indent=2), flush=True)
        print("\n=== [KEY-BLOCK RECALL & HEAD HIJACKING] ===", flush=True)
        print(json.dumps(diag_summary, indent=2), flush=True)

    summary["wall_sec"] = round(time.monotonic() - t0, 1)
    save()
    print(f"\n[B11 SUITE 4 DONE in {summary['wall_sec']}s] -> {out_fp}", flush=True)


if __name__ == "__main__":
    main()
