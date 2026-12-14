"""
EvolveEngine-Spark v5.1 — P0-5 (Iso-Quality / 25% KV Budget Pareto Closure)
& P1-3 (Stronger SSV Representative-Query Shared-Index Baseline Adaptation).

Subcommands (`--part`):
  1. online_b8_64k_a     : B8x64K 3-seed online E2E (6.25%, 12.5%, 25.0%): Dense, AggQ-Raw,
                           Calibrated AggQ, SampledZ-MaxG, SSV-Merged 6.25%.
  2. online_b8_64k_b     : B8x64K 3-seed online E2E (same prompts/seeds/subprocess-clean):
                           Dense control, SSV-Merged (12.5%, 25%, MatchRead-12.5%, MatchRead-25%),
                           SSV-RepQ Longest-Prefix (Raw-MeanG & Raw-MaxG at 6.25%/12.5%/25%).
  3. ssv_repq_causality  : All-slot (i in 0..5, 48 pairs) causality & 152K-vocab white-box
                           fidelity for SSV-RepQ (slot K) vs Calibrated AggQ-Anchor (slot 0).
  4. matched_pareto_ret60: Same-task timed generation on frozen 60 retrieval tasks (30 MK-NIAH +
                           30 VT-3Hop, 64K) across 6.25%/12.5%/25% for Dense, SSV-Merged,
                           SSV-RepQ, AggQ-Raw, SampledZ-MaxG, and Calibrated AggQ-Anchor.
  5. matched_pareto_real40: Same-task timed generation on frozen 40 real long-context tasks
                           (20 EN LongBench-v2 + 20 ZH LongBench-Pro, >=16K) at 12.5% & 25%.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))


def _make_batch_prompts_from_ids(pool_ids: list[list[int]], B: int, L: int) -> list[list[int]]:
    n_base = min(B, 4)
    res = []
    for b in range(B):
        base = pool_ids[b % n_base]
        tail = pool_ids[(b + 5) % len(pool_ids)]
        seq = (base * ((L // max(1, len(base))) + 2))[: L - 2048]
        seq = seq + (tail * ((2048 // max(1, len(tail))) + 2))[:2048]
        res.append(seq)
    return res


def _run_online_group(args, dev, n_sms: int, group_tag: str) -> dict[str, Any]:
    import torch
    from ee_qwen_param_verifier import (
        OnlineQwenParamEngine,
        load_qwen_pair,
        load_real_prompt_pool,
        measure_stream_bw,
        query_gpu_telemetry,
    )

    t0 = time.monotonic()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    stream_bw = measure_stream_bw(dev, gib=1.0, iters=30)
    gpu_tel = query_gpu_telemetry()

    tok, target, draft = load_qwen_pair(args.target, args.draft, dev, yarn_128k=True)
    n_l = target.config.num_hidden_layers
    pool_txts, prompt_meta = load_real_prompt_pool(args.prompts, max_prompts=20)
    pool_ids = [tok.encode(t, add_special_tokens=True) for t in pool_txts]

    B, L = args.batch_size, args.ctx_len
    eng = OnlineQwenParamEngine(target, draft, B=B, L_init=L, max_gen=(args.n_steps + 4) * 7, K=6, device=dev, n_sms=n_sms)
    eng.prefill_all(_make_batch_prompts_from_ids(pool_ids, B, L), capture_graphs=True)

    k_062 = max(4, (L // 16 - 384) // 64)   # ~58 at 64K (5.7% body / 6.25% total)
    k_125 = max(4, (L // 8 - 384) // 64)    # ~122 at 64K
    k_250 = max(4, (L // 4 - 384) // 64)    # ~250 at 64K
    # Approximate matched effective read budget for SSV-Merged (accounting for ~3.1-3.5x union)
    k_ssv_mr125 = max(4, int(round(k_125 / 3.2)))   # ~38 blocks -> ~125 unique blocks read (~12.5% total)
    k_ssv_mr250 = max(4, int(round(k_250 / 3.0)))   # ~83 blocks -> ~250 unique blocks read (~25.0% total)

    if group_tag == "online_b8_64k_a":
        arms = [
            ("Dense_BF16",                    "dense",                  eng.M),
            ("AggQ_Raw_Anchor_6.25%",         "aggq_raw_anchor",        k_062),
            ("AggQ_Raw_Anchor_12.5%",         "aggq_raw_anchor",        k_125),
            ("AggQ_Raw_Anchor_25.0%",         "aggq_raw_anchor",        k_250),
            ("Calibrated_AggQ_Anchor_6.25%",  "calibrated_aggq_anchor", k_062),
            ("Calibrated_AggQ_Anchor_12.5%",  "calibrated_aggq_anchor", k_125),
            ("Calibrated_AggQ_Anchor_25.0%",  "calibrated_aggq_anchor", k_250),
            ("SampledZ_MaxG_Anchor_6.25%",    "sampled_z_anchor",       k_062),
            ("SampledZ_MaxG_Anchor_12.5%",    "sampled_z_anchor",       k_125),
            ("SampledZ_MaxG_Anchor_25.0%",    "sampled_z_anchor",       k_250),
            ("SSV_Merged_BF16TC_6.25%",       "ssv_merged_bf16tc",      k_062),
        ]
    else:
        arms = [
            ("Dense_BF16_Control",            "dense",                  eng.M),
            ("SSV_Merged_BF16TC_12.5%",       "ssv_merged_bf16tc",      k_125),
            ("SSV_Merged_BF16TC_25.0%",       "ssv_merged_bf16tc",      k_250),
            ("SSV_Merged_MatchRead_12.5%",    "ssv_merged_bf16tc",      k_ssv_mr125),
            ("SSV_Merged_MatchRead_25.0%",    "ssv_merged_bf16tc",      k_ssv_mr250),
            ("SSV_RepQ_Raw_MeanG_6.25%",      "ssv_repq_raw_mean",      k_062),
            ("SSV_RepQ_Raw_MeanG_12.5%",      "ssv_repq_raw_mean",      k_125),
            ("SSV_RepQ_Raw_MeanG_25.0%",      "ssv_repq_raw_mean",      k_250),
            ("SSV_RepQ_Raw_MaxG_6.25%",       "ssv_repq_raw_maxg",      k_062),
            ("SSV_RepQ_Raw_MaxG_12.5%",       "ssv_repq_raw_maxg",      k_125),
            ("SSV_RepQ_Raw_MaxG_25.0%",       "ssv_repq_raw_maxg",      k_250),
        ]

    out = {
        "entry_id": f"V51_P0_5_P1_3_{group_tag.upper()}",
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0),
            "compute_capability": f"{torch.cuda.get_device_properties(0).major}.{torch.cuda.get_device_properties(0).minor}",
            "sm_count": n_sms,
            "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2),
            "telemetry": gpu_tel,
            "stream_bw": stream_bw,
        },
        "target_model": Path(args.target).name,
        "draft_model": Path(args.draft).name,
        "prompt_meta": prompt_meta,
        "config": {
            "B": B, "L": L, "M": eng.M, "K": 6, "Q": 7, "n_steps": args.n_steps,
            "temp": 0.7, "top_p": 0.95, "backfill_mode": "cg", "seeds": seeds,
            "k_062": k_062, "k_125": k_125, "k_250": k_250,
            "k_ssv_mr125": k_ssv_mr125, "k_ssv_mr250": k_ssv_mr250,
            "non_attn_ms": round(eng.non_attn_ms, 2),
        },
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "arms": {},
    }

    for lbl, mode, k_val in arms:
        per_seed = []
        for sd in seeds:
            r = eng.run_online_spec_episode(
                mode=mode, k_per_layer=[k_val] * n_l, n_steps=args.n_steps, warmup_steps=2,
                temp=0.7, top_p=0.95, seed=sd, backfill_mode="cg",
            )
            if mode == "ssv_merged_bf16tc" and r["u_trunc_events"] > 0:
                raise RuntimeError(f"SSV truncation in {lbl}: {r['u_trunc_events']}")
            per_seed.append(r)

        def _ms(key: str):
            vals = [x[key] for x in per_seed]
            return round(statistics.mean(vals), 2), round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0

        tps_m, tps_s = _ms("real_e2e_tps")
        acc_m, acc_s = _ms("draft_accept_rate_pct")
        tv_m, _ = _ms("real_tok_per_verify")
        st_m, _ = _ms("step_ms")
        ad_m, _ = _ms("attn_derived_ms")
        dr_m, _ = _ms("draft_ms")
        bf_m, _ = _ms("backfill_ms")
        rj_m, _ = _ms("reject_ms")
        ux_m = round(statistics.mean(x["empirical_union_x"] for x in per_seed), 3)
        read_m = round(statistics.mean(x["dram_read_gib"] for x in per_seed), 3)
        peak_v = max(x["peak_vram_gib"] for x in per_seed)

        out["arms"][lbl] = {
            "mode": mode, "k_sel": k_val,
            "tps_mean": tps_m, "tps_std": tps_s,
            "acc_mean_pct": acc_m, "acc_std_pct": acc_s,
            "tok_per_verify_mean": tv_m,
            "step_ms_mean": st_m, "attn_derived_ms_mean": ad_m,
            "draft_ms_mean": dr_m, "backfill_ms_mean": bf_m, "reject_ms_mean": rj_m,
            "empirical_union_x_mean": ux_m,
            "u_trunc_events_total": sum(x["u_trunc_events"] for x in per_seed),
            "logical_read_gib_step": read_m,
            "peak_vram_gib": peak_v,
            "per_seed": per_seed,
        }
        print(
            f"  [{group_tag}] {lbl:30s}: TPS={tps_m:6.1f}±{tps_s:4.1f} | Acc={acc_m:5.2f}% | "
            f"Step={st_m:6.2f}ms (Attn={ad_m:5.2f}) | Read={read_m:5.2f}GiB | U={ux_m:.2f}x | tr={out['arms'][lbl]['u_trunc_events_total']}",
            flush=True,
        )

    out["wall_sec"] = round(time.monotonic() - t0, 1)
    return out


def _run_ssv_repq_causality(args, dev, n_sms: int) -> dict[str, Any]:
    import torch
    from ee_qwen_param_verifier import (
        OnlineQwenParamEngine,
        filter_top_p,
        load_qwen_pair,
        load_real_prompt_pool,
    )

    t0 = time.monotonic()
    tok, target, draft = load_qwen_pair(args.target, args.draft, dev, yarn_128k=True)
    n_l = target.config.num_hidden_layers
    pool_txts, prompt_meta = load_real_prompt_pool(args.prompts, max_prompts=20)
    pool_ids = [tok.encode(t, add_special_tokens=True) for t in pool_txts]

    B, L, K = 8, 65536, 6
    eng = OnlineQwenParamEngine(target, draft, B=B, L_init=L, max_gen=48, K=K, device=dev, n_sms=n_sms)
    eng.prefill_all(_make_batch_prompts_from_ids(pool_ids, B, L), capture_graphs=False)

    k_062 = max(4, (L // 16 - 384) // 64)
    t_lens = torch.full((B,), L, dtype=torch.int32, device=dev)
    d_lens = torch.full((B,), eng.D_win, dtype=torch.int32, device=dev)
    eng._capture_draft_graph()

    g1 = torch.Generator(device=dev).manual_seed(2026)
    g2 = torch.Generator(device=dev).manual_seed(9999)
    d1, dp1 = eng._draft_step_k_cg(eng.init_anchors, d_lens, 0.7, 0.95, g1)
    eng._reset_episode_kv_tail()
    d2, _ = eng._draft_step_k_cg(eng.init_anchors, d_lens, 0.7, 0.95, g2)
    eng._reset_episode_kv_tail()
    g_adv = torch.Generator(device=dev).manual_seed(77777)
    d_adv = torch.randint(100, min(eng.V_t, eng.V_d) - 100, (B, K), generator=g_adv, device=dev)

    base_ids = torch.cat([eng.init_anchors.unsqueeze(1), d1], dim=1)
    dense_logits = eng.run_single_verify_logits(mode="dense", k_per_layer=[eng.M] * n_l, verify_ids=base_ids, t_lens=t_lens)
    p_dense = eng._align_target_probs(filter_top_p(dense_logits, temp=0.7, top_p=0.95))

    modes = [
        ("AggQ_Raw_Anchor",        "aggq_raw_anchor"),
        ("Calibrated_AggQ_Anchor", "calibrated_aggq_anchor"),
        ("SSV_RepQ_Raw_MeanG",     "ssv_repq_raw_mean"),
        ("SSV_RepQ_Raw_MaxG",      "ssv_repq_raw_maxg"),
        ("SSV_Merged_BF16TC",      "ssv_merged_bf16tc"),
    ]

    caus_out = {}
    wb_out = {}
    u_fixed = torch.rand((B, K), generator=torch.Generator(device=dev).manual_seed(4242), device=dev)
    q_d = dp1.gather(-1, d1.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
    p_d_dense = p_dense[:, :K, :].gather(-1, d1.unsqueeze(-1)).squeeze(-1)
    acc_dense = u_fixed < (p_d_dense / q_d).clamp_max(1.0)

    for lbl, m in modes:
        l_base = eng.run_single_verify_logits(mode=m, k_per_layer=[k_062] * n_l, verify_ids=base_ids, t_lens=t_lens)
        p_sp = eng._align_target_probs(filter_top_p(l_base, temp=0.7, top_p=0.95))
        tv_all = 0.5 * (p_dense - p_sp).abs().sum(dim=-1)
        top1_eq = (dense_logits.argmax(dim=-1) == l_base.argmax(dim=-1)).float().mean().item()
        p_d_sp = p_sp[:, :K, :].gather(-1, d1.unsqueeze(-1)).squeeze(-1)
        acc_sp = u_fixed < (p_d_sp / q_d).clamp_max(1.0)
        cfa = (acc_sp & (~acc_dense)).float().mean().item()
        cfr = ((~acc_sp) & acc_dense).float().mean().item()
        wb_out[lbl] = {
            "mean_tv": round(float(tv_all.mean().item()), 4),
            "max_tv": round(float(tv_all.max().item()), 4),
            "top1_agree_pct": round(100.0 * top1_eq, 2),
            "cfa": round(cfa, 4),
            "cfr": round(cfr, 4),
        }

        if m == "ssv_merged_bf16tc":
            continue

        # All-slot causality: i in 0..K-1 (6 slots x 8 prompts = 48 pairs)
        real_tvs, adv_tvs = [], []
        real_flips, adv_flips = 0, 0
        for slot_i in range(K):
            vid_real = base_ids.clone()
            vid_real[:, slot_i + 1 :] = d2[:, slot_i:]
            vid_adv = base_ids.clone()
            vid_adv[:, slot_i + 1 :] = d_adv[:, slot_i:]

            l_r = eng.run_single_verify_logits(mode=m, k_per_layer=[k_062] * n_l, verify_ids=vid_real, t_lens=t_lens)
            l_a = eng.run_single_verify_logits(mode=m, k_per_layer=[k_062] * n_l, verify_ids=vid_adv, t_lens=t_lens)
            p_b_i = filter_top_p(l_base[:, slot_i, :], temp=0.7, top_p=0.95)
            p_r_i = filter_top_p(l_r[:, slot_i, :], temp=0.7, top_p=0.95)
            p_a_i = filter_top_p(l_a[:, slot_i, :], temp=0.7, top_p=0.95)
            tv_r = (0.5 * (p_b_i - p_r_i).abs().sum(dim=-1)).tolist()
            tv_a = (0.5 * (p_b_i - p_a_i).abs().sum(dim=-1)).tolist()
            real_tvs.extend(tv_r)
            adv_tvs.extend(tv_a)
            real_flips += int((l_base[:, slot_i, :].argmax(dim=-1) != l_r[:, slot_i, :].argmax(dim=-1)).sum().item())
            adv_flips += int((l_base[:, slot_i, :].argmax(dim=-1) != l_a[:, slot_i, :].argmax(dim=-1)).sum().item())

        caus_out[lbl] = {
            "n_pairs": B * K,
            "real_mean_dtv": round(statistics.mean(real_tvs), 6),
            "real_max_dtv": round(max(real_tvs), 6),
            "real_flips": real_flips,
            "real_flip_pct": round(100.0 * real_flips / (B * K), 2),
            "adv_mean_dtv": round(statistics.mean(adv_tvs), 6),
            "adv_max_dtv": round(max(adv_tvs), 6),
            "adv_flips": adv_flips,
            "adv_flip_pct": round(100.0 * adv_flips / (B * K), 2),
        }
        print(
            f"  [CAUS+WB] {lbl:24s}: Real dTV={caus_out[lbl]['real_mean_dtv']:.4f} (flips={real_flips}/48) | "
            f"Adv dTV={caus_out[lbl]['adv_mean_dtv']:.4f} (max={caus_out[lbl]['adv_max_dtv']:.4f}, flips={adv_flips}/48) | "
            f"WB TV={wb_out[lbl]['mean_tv']:.4f} Top1={wb_out[lbl]['top1_agree_pct']:.1f}%",
            flush=True,
        )

    return {
        "entry_id": "V51_P1_3_SSV_REPQ_CAUSALITY_AND_WB",
        "prompt_meta": prompt_meta,
        "L": L, "B": B, "K": K, "k_sel": k_062, "sparsity_pct": 6.25,
        "causality_all_slots_48pairs": caus_out,
        "whitebox_fidelity_64k_625": wb_out,
        "wall_sec": round(time.monotonic() - t0, 1),
    }


def _run_matched_pareto_ret60(args, dev, n_sms: int) -> dict[str, Any]:
    import torch
    from ee_qwen_param_verifier import SharedPrefillSpecQualityRunner, load_qwen_pair
    from run_b11_qwen7b_long_quality import grade_task, paired_binary_stats
    from run_b11_s4_cal_aggq_and_budget_sweep import build_60_tasks_with_gold_blocks

    t0 = time.monotonic()
    tok, target, draft = load_qwen_pair(args.target, args.draft, dev, yarn_128k=True)
    tasks = build_60_tasks_with_gold_blocks(tok, Path(args.banks), n_mk=30, n_vt=30, syn_len=65536)
    eos_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()
    for sp in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    runner = SharedPrefillSpecQualityRunner(target, draft, max_prompt_len=66560, max_gen=128, K=6, device=dev, n_sms=n_sms)

    # Full iso-quality Pareto grid: Dense + SSV-Merged (6.25/12.5/25/MR25) + SSV-RepQ + AggQ-Raw + SampledZ-MaxG + Calibrated AggQ
    arm_specs = [
        ("Dense_BF16",                    "dense",                  1.000),
        ("AggQ_Raw_Anchor_6.25%",         "aggq_raw_anchor",        0.0625),
        ("AggQ_Raw_Anchor_12.5%",         "aggq_raw_anchor",        0.1250),
        ("AggQ_Raw_Anchor_25.0%",         "aggq_raw_anchor",        0.2500),
        ("Calibrated_AggQ_Anchor_6.25%",  "calibrated_aggq_anchor", 0.0625),
        ("Calibrated_AggQ_Anchor_12.5%",  "calibrated_aggq_anchor", 0.1250),
        ("Calibrated_AggQ_Anchor_25.0%",  "calibrated_aggq_anchor", 0.2500),
        ("SampledZ_MaxG_Anchor_6.25%",    "sampled_z_anchor",       0.0625),
        ("SampledZ_MaxG_Anchor_12.5%",    "sampled_z_anchor",       0.1250),
        ("SampledZ_MaxG_Anchor_25.0%",    "sampled_z_anchor",       0.2500),
        ("SSV_RepQ_Raw_MeanG_6.25%",      "ssv_repq_raw_mean",      0.0625),
        ("SSV_RepQ_Raw_MeanG_12.5%",      "ssv_repq_raw_mean",      0.1250),
        ("SSV_RepQ_Raw_MeanG_25.0%",      "ssv_repq_raw_mean",      0.2500),
        ("SSV_Merged_BF16TC_6.25%",       "ssv_merged_bf16tc",      0.0625),
        ("SSV_Merged_BF16TC_12.5%",       "ssv_merged_bf16tc",      0.1250),
        ("SSV_Merged_BF16TC_25.0%",       "ssv_merged_bf16tc",      0.2500),
        ("SSV_Merged_MatchRead_25.0%",    "ssv_merged_bf16tc",      0.0833),
    ]

    out_fp = Path(args.out)
    ckpt_fp = out_fp.with_suffix(".jsonl")
    done_by_id: dict[str, dict[str, Any]] = {}
    if ckpt_fp.exists():
        for line in ckpt_fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_by_id[obj["id"]] = obj

    for ti, task in enumerate(tasks):
        if task["id"] in done_by_id:
            continue
        t_pf0 = time.perf_counter()
        runner.prefill_prompt(task["ids"])
        pf_s = round(time.perf_counter() - t_pf0, 2)
        L = runner.cur_L
        item_rec = {"id": task["id"], "suite": task["suite"], "L": L, "M": runner.cur_M, "prefill_s": pf_s, "arms": {}}
        for lbl, mode, frac in arm_specs:
            k_sel = runner.cur_M if mode == "dense" else max(4, int(round((L * frac - 384) / 64.0)))
            r = runner.decode_arm_spec_greedy(mode=mode, k_sel=k_sel, max_new_tokens=task["max_new"], eos_token_ids=eos_ids)
            full_txt = tok.decode(r["token_ids"], skip_special_tokens=True)
            gr = grade_task(task, full_txt)
            # Individual passkey recall for MK-NIAH (0..4)/4, binary for VT-3Hop
            if task["suite"] == "mk_niah_64k":
                pk_hits = sum(1 for kstr in task["gold"] if kstr in full_txt)
                pk_rec = pk_hits / float(len(task["gold"]))
            else:
                pk_rec = float(gr["score_bin"])
            item_rec["arms"][lbl] = {
                "mode": mode, "frac": frac, "k_eff": r["k_eff"],
                "full_text": full_txt, "grade": gr, "passkey_recall": round(pk_rec, 4),
                "n_tokens": r["n_tokens"], "steps": r["steps"],
                "acc_rate_pct": r["acc_rate_pct"], "tok_per_verify": r["tok_per_verify"],
                "decode_wall_s": r["decode_wall_s"], "decode_tps": r["decode_tps"],
                "empirical_union_x": r["empirical_union_x"], "u_trunc_events": r["u_trunc_events"],
                "logical_kv_read_gib_step": r["logical_kv_read_gib_step"],
            }
        with ckpt_fp.open("a", encoding="utf-8") as f:
            f.write(json.dumps(item_rec, ensure_ascii=False) + "\n")
        done_by_id[task["id"]] = item_rec
        if (ti + 1) % 10 == 0 or ti == 0:
            c25 = item_rec["arms"]["Calibrated_AggQ_Anchor_25.0%"]
            dn = item_rec["arms"]["Dense_BF16"]
            print(
                f"  [RET60 {ti+1:2d}/60] {task['id']} pf={pf_s:.1f}s | Dense ok={dn['grade']['score_bin']} tps={dn['decode_tps']:.1f} | "
                f"Cal25 ok={c25['grade']['score_bin']} tps={c25['decode_tps']:.1f} read={c25['logical_kv_read_gib_step']:.2f}GiB",
                flush=True,
            )

    rows = [done_by_id[t["id"]] for t in tasks]
    agg = {}
    ref_b = [int(r["arms"]["Dense_BF16"]["grade"]["score_bin"]) for r in rows]
    for lbl, mode, frac in arm_specs:
        bins = [int(r["arms"][lbl]["grade"]["score_bin"]) for r in rows]
        mk_bins = [int(r["arms"][lbl]["grade"]["score_bin"]) for r in rows if r["suite"] == "mk_niah_64k"]
        vt_bins = [int(r["arms"][lbl]["grade"]["score_bin"]) for r in rows if r["suite"] == "vt_3hop_64k"]
        pk_recs = [r["arms"][lbl]["passkey_recall"] for r in rows]
        tot_toks = sum(max(0, r["arms"][lbl]["n_tokens"] - 1) for r in rows)
        tot_wall = sum(r["arms"][lbl]["decode_wall_s"] for r in rows)
        tot_steps = sum(r["arms"][lbl]["steps"] for r in rows)
        agg[lbl] = {
            "mode": mode, "nominal_frac": frac,
            "correct": sum(bins), "n": len(bins), "acc_pct": round(100.0 * sum(bins) / len(bins), 2),
            "mk_correct": sum(mk_bins), "vt_correct": sum(vt_bins),
            "passkey_recall_pct": round(100.0 * statistics.mean(pk_recs), 2),
            "agg_decode_tps": round(tot_toks / max(1e-6, tot_wall), 2),
            "mean_item_tps": round(statistics.mean(r["arms"][lbl]["decode_tps"] for r in rows), 2),
            "mean_tok_per_verify": round(tot_toks / max(1, tot_steps), 3),
            "mean_acc_rate_pct": round(statistics.mean(r["arms"][lbl]["acc_rate_pct"] for r in rows), 2),
            "mean_logical_kv_read_gib_step": round(statistics.mean(r["arms"][lbl]["logical_kv_read_gib_step"] for r in rows), 4),
            "mean_empirical_union_x": round(statistics.mean(r["arms"][lbl]["empirical_union_x"] for r in rows), 3),
            "u_trunc_events_total": sum(r["arms"][lbl]["u_trunc_events"] for r in rows),
            "paired_vs_dense": paired_binary_stats(ref_b, bins) if lbl != "Dense_BF16" else None,
        }
        print(
            f"  [SUMMARY RET60] {lbl:28s}: {agg[lbl]['correct']:2d}/60 ({agg[lbl]['acc_pct']:5.1f}%, MK={agg[lbl]['mk_correct']:2d}, VT={agg[lbl]['vt_correct']:2d}) | "
            f"PKRec={agg[lbl]['passkey_recall_pct']:5.1f}% | TPS={agg[lbl]['agg_decode_tps']:5.1f} | Read={agg[lbl]['mean_logical_kv_read_gib_step']:.3f}GiB | U={agg[lbl]['mean_empirical_union_x']:.2f}x",
            flush=True,
        )

    return {
        "entry_id": "V51_P0_5_MATCHED_PARETO_RET60",
        "hardware": {"gpu_name": torch.cuda.get_device_name(0), "sm_count": n_sms},
        "target_model": Path(args.target).name, "draft_model": Path(args.draft).name,
        "n_tasks": len(rows), "summary": agg, "per_item": rows,
        "wall_sec": round(time.monotonic() - t0, 1),
    }


def _run_matched_pareto_real40(args, dev, n_sms: int) -> dict[str, Any]:
    import torch
    from ee_qwen_param_verifier import SharedPrefillSpecQualityRunner, load_qwen_pair
    from run_b11_qwen7b_long_quality import build_tasks, grade_task, paired_binary_stats, paired_cont_stats

    t0 = time.monotonic()
    tok, target, draft = load_qwen_pair(args.target, args.draft, dev, yarn_128k=True)
    all_real = build_tasks(tok, Path(args.banks), n_mk=0, n_vt=0, n_en=20, n_zh=20, max_real_len=65536)
    eos_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()
    for sp in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    max_gen_need = max(int(t["max_new"]) for t in all_real) + 32
    runner = SharedPrefillSpecQualityRunner(target, draft, max_prompt_len=66560, max_gen=max_gen_need, K=6, device=dev, n_sms=n_sms)
    arm_specs = [
        ("Dense_BF16",                    "dense",                  1.000),
        ("AggQ_Raw_Anchor_12.5%",         "aggq_raw_anchor",        0.125),
        ("AggQ_Raw_Anchor_25.0%",         "aggq_raw_anchor",        0.250),
        ("Calibrated_AggQ_Anchor_12.5%",  "calibrated_aggq_anchor", 0.125),
        ("Calibrated_AggQ_Anchor_25.0%",  "calibrated_aggq_anchor", 0.250),
        ("SSV_RepQ_Raw_MeanG_12.5%",      "ssv_repq_raw_mean",      0.125),
        ("SSV_RepQ_Raw_MeanG_25.0%",      "ssv_repq_raw_mean",      0.250),
        ("SSV_Merged_BF16TC_12.5%",       "ssv_merged_bf16tc",      0.125),
        ("SSV_Merged_BF16TC_25.0%",       "ssv_merged_bf16tc",      0.250),
    ]

    out_fp = Path(args.out)
    ckpt_fp = out_fp.with_suffix(".jsonl")
    done_by_id: dict[str, dict[str, Any]] = {}
    if ckpt_fp.exists():
        for line in ckpt_fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_by_id[obj["id"]] = obj

    for ti, task in enumerate(all_real):
        if task["id"] in done_by_id:
            continue
        t_pf0 = time.perf_counter()
        runner.prefill_prompt(task["ids"])
        pf_s = round(time.perf_counter() - t_pf0, 2)
        L = runner.cur_L
        item_rec = {"id": task["id"], "suite": task["suite"], "L": L, "M": runner.cur_M, "prefill_s": pf_s, "arms": {}}
        for lbl, mode, frac in arm_specs:
            k_sel = runner.cur_M if mode == "dense" else max(4, int(round((L * frac - 384) / 64.0)))
            r = runner.decode_arm_spec_greedy(mode=mode, k_sel=k_sel, max_new_tokens=task["max_new"], eos_token_ids=eos_ids)
            full_txt = tok.decode(r["token_ids"], skip_special_tokens=True)
            gr = grade_task(task, full_txt)
            item_rec["arms"][lbl] = {
                "mode": mode, "frac": frac, "k_eff": r["k_eff"],
                "full_text": full_txt, "grade": gr,
                "n_tokens": r["n_tokens"], "steps": r["steps"],
                "acc_rate_pct": r["acc_rate_pct"], "tok_per_verify": r["tok_per_verify"],
                "decode_wall_s": r["decode_wall_s"], "decode_tps": r["decode_tps"],
                "empirical_union_x": r["empirical_union_x"], "u_trunc_events": r["u_trunc_events"],
                "logical_kv_read_gib_step": r["logical_kv_read_gib_step"],
            }
        with ckpt_fp.open("a", encoding="utf-8") as f:
            f.write(json.dumps(item_rec, ensure_ascii=False) + "\n")
        done_by_id[task["id"]] = item_rec
        if (ti + 1) % 8 == 0 or ti == 0:
            print(f"  [REAL40 {ti+1:2d}/{len(all_real)}] {task['id']} ({task['suite']}, L={L}) pf={pf_s:.1f}s", flush=True)

    rows = [done_by_id[t["id"]] for t in all_real]
    summary = {}
    for suite in ("en_longbench_v2", "zh_longbench_pro"):
        srows = [r for r in rows if r["suite"] == suite]
        if not srows:
            continue
        s_agg = {"n": len(srows), "mean_L": round(statistics.mean(r["L"] for r in srows), 0), "arms": {}}
        for lbl, mode, frac in arm_specs:
            tot_toks = sum(max(0, r["arms"][lbl]["n_tokens"] - 1) for r in srows)
            tot_wall = sum(r["arms"][lbl]["decode_wall_s"] for r in srows)
            tot_steps = sum(r["arms"][lbl]["steps"] for r in srows)
            entry = {
                "mode": mode, "nominal_frac": frac,
                "agg_decode_tps": round(tot_toks / max(1e-6, tot_wall), 2),
                "mean_tok_per_verify": round(tot_toks / max(1, tot_steps), 3),
                "mean_acc_rate_pct": round(statistics.mean(r["arms"][lbl]["acc_rate_pct"] for r in srows), 2),
                "mean_logical_kv_read_gib_step": round(statistics.mean(r["arms"][lbl]["logical_kv_read_gib_step"] for r in srows), 4),
                "mean_empirical_union_x": round(statistics.mean(r["arms"][lbl]["empirical_union_x"] for r in srows), 3),
                "u_trunc_events_total": sum(r["arms"][lbl]["u_trunc_events"] for r in srows),
            }
            if suite == "en_longbench_v2":
                bins = [int(r["arms"][lbl]["grade"]["score_bin"]) for r in srows]
                ref_b = [int(r["arms"]["Dense_BF16"]["grade"]["score_bin"]) for r in srows]
                entry.update({"correct": sum(bins), "acc_pct": round(100.0 * sum(bins) / len(bins), 2)})
                if lbl != "Dense_BF16":
                    entry["paired_vs_dense"] = paired_binary_stats(ref_b, bins)
            else:
                recs = [r["arms"][lbl]["grade"]["recall"] for r in srows]
                f1s = [r["arms"][lbl]["grade"]["f1"] for r in srows]
                ref_r = [r["arms"]["Dense_BF16"]["grade"]["recall"] for r in srows]
                ref_f = [r["arms"]["Dense_BF16"]["grade"]["f1"] for r in srows]
                entry.update({"recall_pct": round(100.0 * statistics.mean(recs), 2), "f1_pct": round(100.0 * statistics.mean(f1s), 2)})
                if lbl != "Dense_BF16":
                    entry["paired_vs_dense"] = {"recall": paired_cont_stats(ref_r, recs), "f1": paired_cont_stats(ref_f, f1s)}
            s_agg["arms"][lbl] = entry
        summary[suite] = s_agg
        print(f"  [SUMMARY REAL40 {suite}] N={len(srows)}:", json.dumps({k: {kk: v[kk] for kk in v if kk in ("acc_pct", "recall_pct", "f1_pct", "agg_decode_tps", "mean_logical_kv_read_gib_step")} for k, v in s_agg["arms"].items()}, indent=2), flush=True)

    return {
        "entry_id": "V51_P0_5_MATCHED_PARETO_REAL40",
        "hardware": {"gpu_name": torch.cuda.get_device_name(0), "sm_count": n_sms},
        "target_model": Path(args.target).name, "draft_model": Path(args.draft).name,
        "summary": summary, "per_item": rows,
        "wall_sec": round(time.monotonic() - t0, 1),
    }


def main() -> None:
    ws = os.environ.get("EE_WORKSPACE_ROOT", ".")
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=str, required=True, choices=[
        "online_b8_64k_a", "online_b8_64k_b", "ssv_repq_causality",
        "matched_pareto_ret60", "matched_pareto_real40",
    ])
    ap.add_argument("--target", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--draft", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompts", type=str, default=str(Path(ws) / "banks" / "W4_long_20x64k_dev.jsonl.gz"))
    ap.add_argument("--banks", type=str, default=str(Path(ws) / "banks"))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--ctx-len", type=int, default=65536)
    ap.add_argument("--n-steps", type=int, default=12)
    ap.add_argument("--seeds", type=str, default="2026,2027,2028")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    import torch
    dev = torch.device("cuda")
    n_sms = torch.cuda.get_device_properties(0).multi_processor_count

    if args.part in ("online_b8_64k_a", "online_b8_64k_b"):
        res = _run_online_group(args, dev, n_sms, args.part)
    elif args.part == "ssv_repq_causality":
        res = _run_ssv_repq_causality(args, dev, n_sms)
    elif args.part == "matched_pareto_ret60":
        res = _run_matched_pareto_ret60(args, dev, n_sms)
    else:
        res = _run_matched_pareto_real40(args, dev, n_sms)

    out_fp = Path(args.out)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    out_fp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE {args.part}] -> {out_fp} ({res.get('wall_sec')}s)", flush=True)


if __name__ == "__main__":
    main()
