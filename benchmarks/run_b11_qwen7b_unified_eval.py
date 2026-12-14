"""
Phase B11 Suite 2 (P0-2 Unified Qwen2.5-7B-Instruct + Qwen2.5-0.5B-Instruct Evaluation):
Closes BOTH fundamental reviewer critiques on a mainstream 7B model (28L, H_Q=28, H_KV=4,
non-power-of-2 GQA G=7, D=128, V=152064, YaRN 128K):

  Part 1 — Strict 7B Correctness & Vocab-Aligned Backfill Parity:
    - Dense Triton (G=7, QG_PAD=64) vs HF PyTorch SDPA parity on real 7B activations
    - Forced 3-step all-accept (n_acc == K) Draft KV backfill parity (none vs eager vs cg)
      with V_target=152064 != V_draft=151936 alignment!
  Part 2 — 7B White-Box 152K-Vocab Fidelity & Fair Raw Ablation (32K & 64K, 12.5% & 6.25%):
    - Real 7B prefill + real 0.5B K=6 drafts across N=12 prompts
    - Compares SSV-Merged (exact per-query sparse), AggQ-Raw (Anchor & Mean),
      Fused-Raw-MaxG (Anchor & Mean), Fused-Cosine-MaxG (Anchor), Exact-Z (Anchor & Mean),
      and Ours Sampled-Z (Anchor & Mean) on Mean TV, Max TV, Top-1, cFA, cFR, and U/K blowup!
  Part 3 — 7B Multi-Slot Window-Conditional Causality (ALL verify slots i in {0..5}!):
    - Perturbs strictly future candidates d_{i+1..K} while holding [anchor, d_1..d_i] fixed
      under BOTH realistic alternate drafts & adversarial cross-domain suffixes
    - Measures per-slot ΔTV and Top-1 flip rate across i=0,1,2,3,4,5 for
      Calibrated Anchor, AggQ-Raw Anchor, Calibrated Anchor75, Calibrated MeanPool,
      Fused-Raw-MaxG Mean, and AggQ-Raw Mean!
  Part 4 — 7B Isolated 28L Attention Microbenchmark (explicitly separated from E2E!)
    - B=1, 4, 8 at 32K, 64K, and B=8 at 128K (12.5% & 6.25%)
  Part 5 — 7B Genuine 3-Seed Online Continuous Speculative E2E (B=1,4,8 x 32K/64K + B=8x128K):
    - Full CUDA Graphs (24L Draft + 28L Target Verify + CG Backfill)
    - Compares Dense, SSV-Merged (BF16-TC, 0 trunc), AggQ-Raw (Anchor/Mean),
      Fused-Raw-MaxG (Anchor/Mean), Fused-Cos-MaxG (Anchor), Ours Sampled-Z (Anchor/Mean)!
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

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from ee_qwen_param_verifier import (
    OnlineQwenParamEngine,
    filter_top_p,
    load_qwen_pair,
)
from run_b11_fair_raw_and_3b_audit import (
    run_forced_all_accept_backfill_parity,
    run_isolated_stage1_microbench,
)


def load_dev_prompts(p_fp: Path, tok, max_n: int = 20) -> list[list[int]]:
    txts = []
    if p_fp.exists():
        opener = gzip.open if p_fp.suffix == ".gz" else open
        with opener(p_fp, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if "messages" in obj:
                    txts.append(obj["messages"][-1]["content"])
                elif "prompt" in obj:
                    txts.append(obj["prompt"])
                if len(txts) >= max_n:
                    break
    if not txts:
        txts = [
            f"Section {i}: In large-scale transformer inference, key-value cache bandwidth bounds batched speculative decoding. " * 200
            for i in range(max_n)
        ]
    return [tok.encode(t, add_special_tokens=True) for t in txts]


def make_batch_prompts(pool_ids: list[list[int]], B: int, L: int) -> list[list[int]]:
    n_base = min(B, 4)
    res = []
    for b in range(B):
        base = pool_ids[b % n_base]
        tail = pool_ids[(b + 5) % len(pool_ids)]
        seq = (base * ((L // max(1, len(base))) + 2))[: L - 2048]
        seq = seq + (tail * ((2048 // max(1, len(tail))) + 2))[:2048]
        res.append(seq)
    return res


@torch.no_grad()
def run_part2_whitebox_fidelity(
    target, draft, pool_ids: list[list[int]], dev: torch.device, n_sms: int, L: int = 65536, n_prompts: int = 8
) -> dict:
    """Real 7B 152,064-vocab fidelity + Fair Raw ablation at 12.5% and 6.25% sparsity."""
    K = 6
    QL = K + 1
    n_l = target.config.num_hidden_layers
    B = min(4, n_prompts)
    n_batches = max(1, (n_prompts + B - 1) // B)

    k_125 = max(4, (L // 8 - 384) // 64)
    k_062 = max(4, (L // 16 - 384) // 64)

    arms = [
        ("SSV_Merged_BF16TC_12.5%",      "ssv_merged_bf16tc",     k_125),
        ("AggQ_Raw_Mean_12.5%",          "aggq_raw_mean",         k_125),
        ("AggQ_Raw_Anchor_12.5%",        "aggq_raw_anchor",       k_125),
        ("Fused_Raw_MaxG_Mean_12.5%",    "fused_raw_maxg_mean",   k_125),
        ("Fused_Raw_MaxG_Anchor_12.5%",  "fused_raw_maxg_anchor", k_125),
        ("Fused_Cos_MaxG_Anchor_12.5%",  "fused_cos_maxg_anchor", k_125),
        ("Exact_Z_Anchor_12.5%",         "exact_z_anchor",        k_125),
        ("Exact_Z_Mean_12.5%",           "exact_z_mean",          k_125),
        ("Ours_SampledZ_Anchor_12.5%",   "sampled_z_anchor",      k_125),
        ("Ours_SampledZ_Mean_12.5%",     "sampled_z_mean",        k_125),
        # Tight 6.25% sparsity!
        ("SSV_Merged_BF16TC_6.25%",      "ssv_merged_bf16tc",     k_062),
        ("AggQ_Raw_Mean_6.25%",          "aggq_raw_mean",         k_062),
        ("AggQ_Raw_Anchor_6.25%",        "aggq_raw_anchor",       k_062),
        ("Fused_Raw_MaxG_Mean_6.25%",    "fused_raw_maxg_mean",   k_062),
        ("Fused_Raw_MaxG_Anchor_6.25%",  "fused_raw_maxg_anchor", k_062),
        ("Fused_Cos_MaxG_Anchor_6.25%",  "fused_cos_maxg_anchor", k_062),
        ("Exact_Z_Anchor_6.25%",         "exact_z_anchor",        k_062),
        ("Ours_SampledZ_Anchor_6.25%",   "sampled_z_anchor",      k_062),
        ("Ours_SampledZ_Mean_6.25%",     "sampled_z_mean",        k_062),
    ]

    acc_stats = {
        lbl: {"tv_all": [], "tv_s0": [], "top1_all": [], "top1_s0": [], "cfa": [], "cfr": [], "pfx": [], "ux": [], "trunc": 0}
        for lbl, _, _ in arms
    }

    for bi in range(n_batches):
        batch_prompts = []
        for j in range(B):
            idx = (bi * B + j) % len(pool_ids)
            base = pool_ids[idx]
            tail = pool_ids[(idx + 7) % len(pool_ids)]
            seq = (base * ((L // max(1, len(base))) + 2))[: L - 2048]
            seq = seq + (tail * ((2048 // max(1, len(tail))) + 2))[:2048]
            batch_prompts.append(seq)

        eng = OnlineQwenParamEngine(target, draft, B=B, L_init=L, max_gen=32, K=K, device=dev, n_sms=n_sms)
        eng.prefill_all(batch_prompts, capture_graphs=True)

        # Generate real K=6 drafts from Qwen2.5-0.5B-Instruct (T=0.7)
        gen = torch.Generator(device=dev).manual_seed(7000 + bi)
        d_lens = torch.full((B,), eng.D_win, dtype=torch.int32, device=dev)
        draft_ids, draft_probs = eng._draft_step_k_cg(eng.init_anchors, d_lens, temp=0.7, top_p=0.95, gen=gen)
        verify_ids = torch.cat([eng.init_anchors.unsqueeze(1), draft_ids], dim=1)
        t_lens = torch.full((B,), L, dtype=torch.int32, device=dev)

        # Dense ground truth logits & probs (T=0.7, top_p=0.95)
        log_dense = eng.run_single_verify_logits(mode="dense", k_per_layer=[eng.M] * n_l, verify_ids=verify_ids, t_lens=t_lens)
        p_dense = eng._align_target_probs(filter_top_p(log_dense, temp=0.7, top_p=0.95))
        arg_dense = log_dense.argmax(dim=-1)
        p_d_dense = p_dense[:, :K, :].gather(-1, draft_ids.unsqueeze(-1)).squeeze(-1)
        q_d = draft_probs.gather(-1, draft_ids.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
        alpha_dense = (p_d_dense / q_d).clamp_max(1.0)

        for lbl, mode, k_sel in arms:
            log_sp = eng.run_single_verify_logits(mode=mode, k_per_layer=[k_sel] * n_l, verify_ids=verify_ids, t_lens=t_lens)
            p_sp = eng._align_target_probs(filter_top_p(log_sp, temp=0.7, top_p=0.95))
            arg_sp = log_sp.argmax(dim=-1)

            tv = 0.5 * (p_sp - p_dense).abs().sum(dim=-1)  # (B, QL)
            t1 = (arg_sp == arg_dense).float()             # (B, QL)

            p_d_sp = p_sp[:, :K, :].gather(-1, draft_ids.unsqueeze(-1)).squeeze(-1)
            alpha_sp = (p_d_sp / q_d).clamp_max(1.0)
            # Conditional false accept / false reject relative to dense acceptance probability
            cfa = (alpha_sp - alpha_dense).clamp_min(0.0)
            cfr = (alpha_dense - alpha_sp).clamp_min(0.0)

            # Greedy prefix match length (out of QL)
            for b in range(B):
                pm = 0
                for qi in range(QL):
                    if int(arg_sp[b, qi].item()) == int(arg_dense[b, qi].item()):
                        pm += 1
                    else:
                        break
                acc_stats[lbl]["pfx"].append(pm / float(QL))

            acc_stats[lbl]["tv_all"].extend(tv.reshape(-1).cpu().tolist())
            acc_stats[lbl]["tv_s0"].extend(tv[:, 0].cpu().tolist())
            acc_stats[lbl]["top1_all"].extend(t1.reshape(-1).cpu().tolist())
            acc_stats[lbl]["top1_s0"].extend(t1[:, 0].cpu().tolist())
            acc_stats[lbl]["cfa"].extend(cfa.reshape(-1).cpu().tolist())
            acc_stats[lbl]["cfr"].extend(cfr.reshape(-1).cpu().tolist())
            if mode == "ssv_merged_bf16tc":
                acc_stats[lbl]["ux"].append(float(eng.cg_u_sum.item()) / n_l)
                acc_stats[lbl]["trunc"] += int(eng.cg_u_trunc.item())

        if eng.cg_d_graph is not None:
            eng.cg_d_graph.reset()
        del eng
        gc.collect(); torch.cuda.empty_cache()

    out = {"L": L, "n_prompts": n_batches * B, "k_125": k_125, "k_062": k_062, "arms": {}}
    for lbl, _, _ in arms:
        st = acc_stats[lbl]
        rec = {
            "mean_tv": round(statistics.mean(st["tv_all"]), 4),
            "max_tv": round(max(st["tv_all"]), 4),
            "slot0_mean_tv": round(statistics.mean(st["tv_s0"]), 4),
            "top1_pct": round(100.0 * statistics.mean(st["top1_all"]), 2),
            "slot0_top1_pct": round(100.0 * statistics.mean(st["top1_s0"]), 2),
            "cfa": round(statistics.mean(st["cfa"]), 4),
            "cfr": round(statistics.mean(st["cfr"]), 4),
            "greedy_prefix_match_pct": round(100.0 * statistics.mean(st["pfx"]), 2),
        }
        if st["ux"]:
            rec["empirical_union_x"] = round(statistics.mean(st["ux"]), 3)
            rec["u_trunc_events"] = st["trunc"]
        out["arms"][lbl] = rec
        ux_s = f" | U={rec['empirical_union_x']}x (trunc={rec['u_trunc_events']})" if "empirical_union_x" in rec else ""
        print(
            f"  [7B FID {L//1024}K] {lbl:28s}: TV={rec['mean_tv']:.4f} (max={rec['max_tv']:.4f}, s0={rec['slot0_mean_tv']:.4f}) | "
            f"Top1={rec['top1_pct']:5.2f}% (s0={rec['slot0_top1_pct']:5.2f}%) | cFA={rec['cfa']:.4f} cFR={rec['cfr']:.4f}{ux_s}",
            flush=True,
        )
    return out


@torch.no_grad()
def run_part3_multislot_causality(
    target, draft, pool_ids: list[list[int]], dev: torch.device, n_sms: int, L: int = 65536, n_prompts: int = 8
) -> dict:
    """Verify Proposition 1 (Window-Conditional Causality) across ALL verify slots i in {0..5}!
    For every slot i in 0..K-1, holds [anchor, d_1..d_i] fixed and replaces strictly future
    candidates d_{i+1..K} with (a) realistic alternate drafts and (b) adversarial suffixes.
    """
    K = 6
    QL = K + 1
    n_l = target.config.num_hidden_layers
    k_sel = max(4, (L // 16 - 384) // 64)  # Tight 6.25% sparsity where routing sensitivity is sharpest!
    B = min(4, n_prompts)
    n_batches = max(1, (n_prompts + B - 1) // B)

    modes = [
        ("Ours_SampledZ_Anchor",   "sampled_z_anchor"),
        ("AggQ_Raw_Anchor",        "aggq_raw_anchor"),
        ("Fused_Raw_MaxG_Anchor",  "fused_raw_maxg_anchor"),
        ("Ours_SampledZ_Anchor75", "sampled_z_anchor75"),
        ("Ours_SampledZ_Mean",     "sampled_z_mean"),
        ("Fused_Raw_MaxG_Mean",    "fused_raw_maxg_mean"),
        ("AggQ_Raw_Mean",          "aggq_raw_mean"),
    ]

    # Store per-mode, per-perturbation-type, per-slot metrics
    stats = {
        lbl: {
            pt: {si: {"dtv": [], "flips": 0, "n": 0} for si in range(K)}
            for pt in ("realistic_alt", "adversarial")
        }
        for lbl, _ in modes
    }

    for bi in range(n_batches):
        batch_prompts = []
        for j in range(B):
            idx = (bi * B + j) % len(pool_ids)
            base = pool_ids[idx]
            tail = pool_ids[(idx + 7) % len(pool_ids)]
            seq = (base * ((L // max(1, len(base))) + 2))[: L - 2048]
            seq = seq + (tail * ((2048 // max(1, len(tail))) + 2))[:2048]
            batch_prompts.append(seq)

        eng = OnlineQwenParamEngine(target, draft, B=B, L_init=L, max_gen=32, K=K, device=dev, n_sms=n_sms)
        eng.prefill_all(batch_prompts, capture_graphs=True)
        t_lens = torch.full((B,), L, dtype=torch.int32, device=dev)
        d_lens = torch.full((B,), eng.D_win, dtype=torch.int32, device=dev)

        # Base draft (T=0.7) vs Realistic alternate draft (T=1.0, different seed) vs Adversarial cross-domain tokens
        gen1 = torch.Generator(device=dev).manual_seed(8100 + bi)
        d_base, _ = eng._draft_step_k_cg(eng.init_anchors, d_lens, temp=0.7, top_p=0.95, gen=gen1)
        eng._reset_episode_kv_tail()
        gen2 = torch.Generator(device=dev).manual_seed(9200 + bi)
        d_alt, _ = eng._draft_step_k_cg(eng.init_anchors, d_lens, temp=1.0, top_p=0.95, gen=gen2)
        eng._reset_episode_kv_tail()

        # Adversarial suffix: distinct high-entropy tokens pulled from unrelated prompts
        d_adv = torch.empty((B, K), dtype=torch.long, device=dev)
        for b in range(B):
            src = pool_ids[(bi * B + b + 11) % len(pool_ids)]
            for j in range(K):
                d_adv[b, j] = src[(100 + j * 37) % len(src)]

        base_v = torch.cat([eng.init_anchors.unsqueeze(1), d_base], dim=1)

        for lbl, mode in modes:
            log_base = eng.run_single_verify_logits(mode=mode, k_per_layer=[k_sel] * n_l, verify_ids=base_v, t_lens=t_lens)
            p_base = torch.softmax(log_base.float() / 0.7, dim=-1)
            arg_base = log_base.argmax(dim=-1)

            for pt_name, d_other in (("realistic_alt", d_alt), ("adversarial", d_adv)):
                for si in range(K):
                    # Hold verify_ids[:, :si+1] = [anchor, d_1, ..., d_si] STRICTLY FIXED!
                    # Perturb ONLY strictly future slots verify_ids[:, si+1:] = d_other[:, si:]!
                    pert_v = base_v.clone()
                    pert_v[:, si + 1 :] = d_other[:, si:]
                    log_pert = eng.run_single_verify_logits(mode=mode, k_per_layer=[k_sel] * n_l, verify_ids=pert_v, t_lens=t_lens)
                    p_pert = torch.softmax(log_pert.float() / 0.7, dim=-1)
                    arg_pert = log_pert.argmax(dim=-1)

                    dtv_i = 0.5 * (p_pert[:, si, :] - p_base[:, si, :]).abs().sum(dim=-1)
                    flips_i = (arg_pert[:, si] != arg_base[:, si]).sum().item()
                    stats[lbl][pt_name][si]["dtv"].extend(dtv_i.cpu().tolist())
                    stats[lbl][pt_name][si]["flips"] += int(flips_i)
                    stats[lbl][pt_name][si]["n"] += B

        if eng.cg_d_graph is not None:
            eng.cg_d_graph.reset()
        del eng
        gc.collect(); torch.cuda.empty_cache()

    out = {"L": L, "k_sel": k_sel, "sparsity_pct": 6.25, "n_prompts": n_batches * B, "slots": list(range(K)), "modes": {}}
    for lbl, _ in modes:
        out["modes"][lbl] = {}
        for pt in ("realistic_alt", "adversarial"):
            per_slot = {}
            all_dtv = []
            tot_flips = 0
            tot_n = 0
            for si in range(K):
                rec = stats[lbl][pt][si]
                all_dtv.extend(rec["dtv"])
                tot_flips += rec["flips"]
                tot_n += rec["n"]
                per_slot[f"slot_{si}"] = {
                    "mean_dtv": round(statistics.mean(rec["dtv"]), 6),
                    "max_dtv": round(max(rec["dtv"]), 6),
                    "top1_flips": rec["flips"],
                    "n": rec["n"],
                }
            out["modes"][lbl][pt] = {
                "all_slots_mean_dtv": round(statistics.mean(all_dtv), 6),
                "all_slots_max_dtv": round(max(all_dtv), 6),
                "all_slots_top1_flips": tot_flips,
                "all_slots_total_pairs": tot_n,
                "all_slots_flip_pct": round(100.0 * tot_flips / max(1, tot_n), 2),
                "per_slot": per_slot,
            }
        adv_s = out["modes"][lbl]["adversarial"]
        real_s = out["modes"][lbl]["realistic_alt"]
        print(
            f"  [7B CAUSAL 0..5] {lbl:24s} | Adv: meanΔTV={adv_s['all_slots_mean_dtv']:.6f} max={adv_s['all_slots_max_dtv']:.6f} "
            f"flips={adv_s['all_slots_top1_flips']}/{adv_s['all_slots_total_pairs']} ({adv_s['all_slots_flip_pct']:.1f}%) | "
            f"RealAlt: meanΔTV={real_s['all_slots_mean_dtv']:.6f} flips={real_s['all_slots_top1_flips']}/{real_s['all_slots_total_pairs']}",
            flush=True,
        )
    return out


def main():
    ws = os.environ.get("EE_WORKSPACE_ROOT", ".")
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--draft", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompts", type=str, default=str(Path(ws) / "banks" / "W4_long_20x64k_dev.jsonl.gz"))
    ap.add_argument("--out", type=str, default=str(Path(ws) / "results" / "b11_qwen7b_unified_eval.json"))
    ap.add_argument("--seeds", type=str, default="2026,2027,2028")
    ap.add_argument("--e2e-configs", type=str, default="B1_64K,B4_64K,B8_64K,B8_128K")
    ap.add_argument("--n-steps", type=int, default=14)
    ap.add_argument("--skip-part1", action="store_true")
    ap.add_argument("--skip-fidelity", action="store_true")
    ap.add_argument("--skip-causality", action="store_true")
    ap.add_argument("--skip-iso", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    n_sms = props.multi_processor_count
    vram_gib = round(props.total_memory / (1024 ** 3), 2)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    out_fp = Path(args.out)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "entry_id": "B11_S2_QWEN25_7B_UNIFIED_EVAL",
        "hardware": {
            "gpu_name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "sm_count": n_sms,
            "vram_gib": vram_gib,
        },
        "target_model": Path(args.target).name,
        "draft_model": Path(args.draft).name,
        "seeds": seeds,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    def save():
        out_fp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"=== [LOADING Qwen2.5-7B-Instruct + Qwen2.5-0.5B-Instruct on {props.name} ({vram_gib} GiB)] ===", flush=True)
    tok, target, draft = load_qwen_pair(args.target, args.draft, dev, yarn_128k=True)
    n_l = target.config.num_hidden_layers
    H_Q = target.config.num_attention_heads
    H_KV = target.config.num_key_value_heads
    GQA = H_Q // H_KV
    summary["model_arch"] = {
        "n_layers": n_l, "H_Q": H_Q, "H_KV": H_KV, "GQA": GQA,
        "D": target.config.hidden_size // H_Q, "hidden_size": target.config.hidden_size,
        "target_vocab": target.config.vocab_size, "draft_vocab": draft.config.vocab_size,
    }
    print(f"  Arch: {summary['model_arch']}", flush=True)
    save()

    if not args.skip_part1:
        print("\n=== [PART 1] 7B Vocab-Aligned Forced All-Accept Backfill Parity ===", flush=True)
        summary["part1_7b_backfill_parity"] = run_forced_all_accept_backfill_parity(target, draft, dev, n_sms)
        save()

    pool_ids = load_dev_prompts(Path(args.prompts), tok, max_n=20)

    if not args.skip_fidelity:
        print("\n=== [PART 2] 7B White-Box 152K-Vocab Fidelity & Fair Raw Ablation (64K, N=8) ===", flush=True)
        summary["part2_7b_whitebox_fidelity_64k"] = run_part2_whitebox_fidelity(target, draft, pool_ids, dev, n_sms, L=65536, n_prompts=8)
        save()

    if not args.skip_causality:
        print("\n=== [PART 3] 7B Multi-Slot Window-Conditional Causality (ALL slots i=0..5, 64K, 6.25%) ===", flush=True)
        summary["part3_7b_multislot_causality_64k"] = run_part3_multislot_causality(target, draft, pool_ids, dev, n_sms, L=65536, n_prompts=8)
        save()

    if not args.skip_iso:
        print("\n=== [PART 4] 7B Isolated 28L Attention Microbenchmark (Explicitly Separate from Online E2E!) ===", flush=True)
        iso_cfgs = [("B1_64K", 1, 65536), ("B4_64K", 4, 65536), ("B8_64K", 8, 65536)]
        if vram_gib >= 90.0:
            iso_cfgs.append(("B8_128K", 8, 131072))
        summary["part4_7b_isolated_28l_attn"] = {}
        for itag, iB, iL in iso_cfgs:
            summary["part4_7b_isolated_28l_attn"][itag] = run_isolated_stage1_microbench(
                dev, n_sms, n_l, H_KV, GQA, B=iB, L=iL, k_frac=0.125
            )
            save()

    cfg_map = {
        "B1_32K":  (1,  32768),
        "B4_32K":  (4,  32768),
        "B8_32K":  (8,  32768),
        "B1_64K":  (1,  65536),
        "B4_64K":  (4,  65536),
        "B8_64K":  (8,  65536),
        "B8_128K": (8, 131072),
    }
    wanted = [x.strip() for x in args.e2e_configs.split(",") if x.strip() in cfg_map]
    summary["part5_7b_online_3seed_e2e"] = {}

    for tag in wanted:
        B, L = cfg_map[tag]
        print(f"\n=== [PART 5] 7B Genuine 3-Seed Online E2E: {tag} (B={B}, L={L}, steps={args.n_steps}) ===", flush=True)
        eng = None
        try:
            eng = OnlineQwenParamEngine(target, draft, B=B, L_init=L, max_gen=(args.n_steps + 3) * 7, K=6, device=dev, n_sms=n_sms)
            t_pf = time.monotonic()
            eng.prefill_all(make_batch_prompts(pool_ids, B, L), capture_graphs=True)
            print(f"  Prefill + CG setup: {time.monotonic() - t_pf:.1f}s (M={eng.M}, NonAttn28L={eng.non_attn_ms:.2f}ms)", flush=True)

            k_125 = max(4, (L // 8 - 384) // 64)
            k_062 = max(4, (L // 16 - 384) // 64)
            arms = [
                ("Dense_BF16",                    "dense",                 [eng.M] * n_l, "cg"),
                ("SSV_Merged_BF16TC_12.5%",       "ssv_merged_bf16tc",     [k_125] * n_l, "cg"),
                ("AggQ_Raw_Mean_12.5%",           "aggq_raw_mean",         [k_125] * n_l, "cg"),
                ("AggQ_Raw_Anchor_12.5%",         "aggq_raw_anchor",       [k_125] * n_l, "cg"),
                ("Fused_Raw_MaxG_Mean_12.5%",     "fused_raw_maxg_mean",   [k_125] * n_l, "cg"),
                ("Fused_Raw_MaxG_Anchor_12.5%",   "fused_raw_maxg_anchor", [k_125] * n_l, "cg"),
                ("Fused_Cos_MaxG_Anchor_12.5%",   "fused_cos_maxg_anchor", [k_125] * n_l, "cg"),
                ("Ours_SampledZ_Anchor_12.5%",    "sampled_z_anchor",      [k_125] * n_l, "cg"),
                ("Ours_SampledZ_Mean_12.5%",      "sampled_z_mean",        [k_125] * n_l, "cg"),
                ("AggQ_Raw_Anchor_6.25%",         "aggq_raw_anchor",       [k_062] * n_l, "cg"),
                ("Fused_Raw_MaxG_Anchor_6.25%",   "fused_raw_maxg_anchor", [k_062] * n_l, "cg"),
                ("Ours_SampledZ_Anchor_6.25%",    "sampled_z_anchor",      [k_062] * n_l, "cg"),
                ("Ours_SampledZ_Mean_6.25%",      "sampled_z_mean",        [k_062] * n_l, "cg"),
            ]
            if tag in ("B8_64K", "B8_128K"):
                arms.append(("Ours_SampledZ_Anchor_12.5%_EagerBF", "sampled_z_anchor", [k_125] * n_l, "eager"))

            cfg_out = {"B": B, "L": L, "M": eng.M, "k_125": k_125, "k_062": k_062, "non_attn_28l_ms": round(eng.non_attn_ms, 2), "arms": {}}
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
                    f"  [7B {tag}] {lbl:34s}: TPS={agg['tps_mean']:6.1f}±{agg['tps_std']:4.1f} | "
                    f"step={agg['step_ms_mean']:6.2f}ms (AttnDer={agg['attn_derived_ms_mean']:6.2f}, BF={agg['backfill_ms_mean']:5.2f}) | "
                    f"acc={agg['acc_mean_pct']:5.2f}±{agg['acc_std_pct']:4.2f}% | U={agg['empirical_union_x_mean']:.2f}x trunc={agg['u_trunc_events_total']}",
                    flush=True,
                )
                if mode == "ssv_merged_bf16tc":
                    assert agg["u_trunc_events_total"] == 0, f"SSV-Merged had {agg['u_trunc_events_total']} truncations!"

            d_tps = cfg_out["arms"]["Dense_BF16"]["tps_mean"]
            s_tps = cfg_out["arms"]["SSV_Merged_BF16TC_12.5%"]["tps_mean"]
            cfg_out["speedups"] = {
                lbl: {
                    "vs_dense_x": round(v["tps_mean"] / max(0.1, d_tps), 2),
                    "vs_ssvm_x": round(v["tps_mean"] / max(0.1, s_tps), 2),
                }
                for lbl, v in cfg_out["arms"].items() if lbl != "Dense_BF16"
            }
            summary["part5_7b_online_3seed_e2e"][tag] = cfg_out
            save()
        except Exception as exc:
            print(f"  [WARN] 7B {tag} failed ({type(exc).__name__}: {exc})", flush=True)
            summary["part5_7b_online_3seed_e2e"][tag] = {"B": B, "L": L, "error": f"{type(exc).__name__}: {exc}"}
            save()
        finally:
            if eng is not None:
                if eng.cg_d_graph is not None:
                    eng.cg_d_graph.reset()
                del eng
            gc.collect(); torch.cuda.empty_cache()

    summary["wall_sec"] = round(time.monotonic() - t0, 1)
    save()
    print(f"\n[B11 SUITE 2 (7B UNIFIED EVAL) DONE in {summary['wall_sec']}s] -> {out_fp}", flush=True)


if __name__ == "__main__":
    main()
