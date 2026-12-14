"""
Phase B11 Suite 4C: Real Long-Context Quality Verification (N=83) for Calibrated AggQ.

Evaluates Calibrated AggQ-Anchor (Sampled-Z + MeanG + 1-dot Anchor) and
Calibrated AggQ-Mean (Sampled-Z + MeanG + 1-dot Multi-Slot) on the EXACT SAME
83 strictly >=16K real long-context tasks as Suite 3 (EN LongBench-v2 N=43,
ZH LongBench-Pro N=40, 12.5% KV budget, K=6 greedy speculative decoding,
Qwen2.5-7B-Instruct + Qwen2.5-0.5B-Instruct, identical prompts/budgets/graders).

Saves:
  1. Complete raw generated text (`full_text`), per-item grades, and speculative
     acceptance rates for every single item (no truncation).
  2. Live Dense_BF16 determinism parity check against the frozen Suite 3 JSONL
     on the first 2 EN and first 2 ZH items.
  3. Exact paired statistics (McNemar p, paired 95% CI, wins/losses) against
     Dense_BF16 and all 5 frozen Suite 3 sparse arms.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from run_b11_qwen7b_long_quality import (
    build_tasks,
    grade_task,
    paired_binary_stats,
    paired_cont_stats,
)


def aggregate_with_ref(
    rows: list[dict[str, Any]],
    ref_by_id: dict[str, dict[str, Any]],
    new_arm_names: list[str],
) -> dict[str, Any]:
    ref_arm_names = [
        "Dense_BF16",
        "AggQ_Raw_Anchor",
        "AggQ_Raw_Mean",
        "Fused_Raw_MaxG_Anchor",
        "Ours_SampledZ_Anchor",
        "Ours_SampledZ_Mean",
    ]
    all_arms = ref_arm_names + new_arm_names

    by_suite: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_suite.setdefault(r["suite"], []).append(r)

    suites_out: dict[str, Any] = {}
    for suite, srows in by_suite.items():
        # Combine arm dicts per item
        merged = []
        for r in srows:
            ref_r = ref_by_id.get(r["id"])
            m_arms = {}
            if ref_r is not None:
                m_arms.update(ref_r["arms"])
            m_arms.update(r["arms"])
            merged.append({"id": r["id"], "L": r["L"], "arms": m_arms})

        avail_arms = [a for a in all_arms if all(a in x["arms"] for x in merged)]
        s_out: dict[str, Any] = {
            "n": len(merged),
            "mean_L": round(statistics.mean(x["L"] for x in merged), 0),
            "min_L": min(x["L"] for x in merged),
            "max_L": max(x["L"] for x in merged),
            "active_sparse_pct": round(
                100.0
                * sum(1 for x in merged if x["arms"]["Calibrated_AggQ_Anchor"]["active_sparse"])
                / max(1, len(merged)),
                1,
            ),
            "arms": {},
            "paired_cal_anchor_vs": {},
            "paired_vs_dense": {},
        }

        if suite == "zh_longbench_pro":
            for a in avail_arms:
                ar = [x["arms"][a]["grade"]["recall"] for x in merged]
                af = [x["arms"][a]["grade"]["f1"] for x in merged]
                acc = [x["arms"][a]["acc_rate_pct"] for x in merged]
                s_out["arms"][a] = {
                    "recall_pct": round(100.0 * statistics.mean(ar), 2),
                    "f1_pct": round(100.0 * statistics.mean(af), 2),
                    "mean_spec_acc_pct": round(statistics.mean(acc), 2),
                }
            if "Dense_BF16" in avail_arms:
                ref_r = [x["arms"]["Dense_BF16"]["grade"]["recall"] for x in merged]
                ref_f = [x["arms"]["Dense_BF16"]["grade"]["f1"] for x in merged]
                for a in avail_arms:
                    if a == "Dense_BF16":
                        continue
                    s_out["paired_vs_dense"][a] = {
                        "recall": paired_cont_stats(ref_r, [x["arms"][a]["grade"]["recall"] for x in merged]),
                        "f1": paired_cont_stats(ref_f, [x["arms"][a]["grade"]["f1"] for x in merged]),
                    }
            cal_r = [x["arms"]["Calibrated_AggQ_Anchor"]["grade"]["recall"] for x in merged]
            cal_f = [x["arms"]["Calibrated_AggQ_Anchor"]["grade"]["f1"] for x in merged]
            for other in avail_arms:
                if other == "Calibrated_AggQ_Anchor":
                    continue
                s_out["paired_cal_anchor_vs"][other] = {
                    "recall": paired_cont_stats([x["arms"][other]["grade"]["recall"] for x in merged], cal_r),
                    "f1": paired_cont_stats([x["arms"][other]["grade"]["f1"] for x in merged], cal_f),
                }
        else:
            for a in avail_arms:
                ab = [int(x["arms"][a]["grade"]["score_bin"]) for x in merged]
                acc = [x["arms"][a]["acc_rate_pct"] for x in merged]
                s_out["arms"][a] = {
                    "correct": sum(ab),
                    "n": len(ab),
                    "acc_pct": round(100.0 * sum(ab) / max(1, len(ab)), 2),
                    "mean_spec_acc_pct": round(statistics.mean(acc), 2),
                }
            if "Dense_BF16" in avail_arms:
                ref_b = [int(x["arms"]["Dense_BF16"]["grade"]["score_bin"]) for x in merged]
                for a in avail_arms:
                    if a == "Dense_BF16":
                        continue
                    s_out["paired_vs_dense"][a] = paired_binary_stats(
                        ref_b, [int(x["arms"][a]["grade"]["score_bin"]) for x in merged]
                    )
            cal_b = [int(x["arms"]["Calibrated_AggQ_Anchor"]["grade"]["score_bin"]) for x in merged]
            for other in avail_arms:
                if other == "Calibrated_AggQ_Anchor":
                    continue
                s_out["paired_cal_anchor_vs"][other] = paired_binary_stats(
                    [int(x["arms"][other]["grade"]["score_bin"]) for x in merged], cal_b
                )

        suites_out[suite] = s_out
    return suites_out


def main() -> None:
    ws = os.environ.get("EE_WORKSPACE_ROOT", ".")
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--draft", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--banks", type=str, default=str(Path(ws) / "banks"))
    ap.add_argument("--ref-jsonl", type=str, default=str(Path(ws) / "results" / "gb10_208_b11_qwen7b_long_quality.jsonl"))
    ap.add_argument("--out", type=str, default=str(Path(ws) / "results" / "gb10_208_b11_s4c_cal_aggq_real83.json"))
    ap.add_argument("--n-en", type=int, default=43)
    ap.add_argument("--n-zh", type=int, default=40)
    ap.add_argument("--max-real-len", type=int, default=65536)
    args = ap.parse_args()

    import torch
    from ee_qwen_param_verifier import SharedPrefillSpecQualityRunner, load_qwen_pair

    t0 = time.monotonic()
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    n_sms = props.multi_processor_count

    out_fp = Path(args.out)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    ckpt_fp = out_fp.with_suffix(".jsonl")

    ref_by_id: dict[str, dict[str, Any]] = {}
    ref_fp = Path(args.ref_jsonl)
    if ref_fp.exists():
        with ref_fp.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("suite") in ("en_longbench_v2", "zh_longbench_pro"):
                        ref_by_id[rec["id"]] = rec
        print(f"Loaded {len(ref_by_id)} frozen reference real tasks from {ref_fp.name}", flush=True)

    print("=== [B11 SUITE 4C: Calibrated AggQ Real Long-Context 83-Task Control] ===", flush=True)
    tok, target, draft = load_qwen_pair(args.target, args.draft, dev, yarn_128k=True)
    eos_ids = {int(tok.eos_token_id)}
    for sp in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    tasks = build_tasks(
        tok,
        Path(args.banks),
        n_mk=0,
        n_vt=0,
        n_en=args.n_en,
        n_zh=args.n_zh,
        syn_len=65536,
        max_real_len=args.max_real_len,
    )
    print(f"Built {len(tasks)} real long-context tasks (EN={sum(t['suite']=='en_longbench_v2' for t in tasks)}, ZH={sum(t['suite']=='zh_longbench_pro' for t in tasks)})", flush=True)

    # Strict identity check against frozen Suite 3 real tasks
    if ref_by_id:
        ref_ids = list(ref_by_id.keys())
        cur_ids = [t["id"] for t in tasks]
        assert set(cur_ids) == set(ref_ids), f"Task ID mismatch! cur={len(cur_ids)} ref={len(ref_ids)}"
        for t in tasks:
            assert t["L"] == ref_by_id[t["id"]]["L"], f"Length mismatch on {t['id']}: {t['L']} != {ref_by_id[t['id']]['L']}"
            assert t["sparsity_frac"] == ref_by_id[t["id"]]["sparsity_frac"], f"Sparsity mismatch on {t['id']}"
        print(f"VERIFIED 100% exact (id, L, sparsity_frac) identity across all {len(tasks)} tasks vs frozen Suite 3!", flush=True)

    new_arms = [
        ("Calibrated_AggQ_Anchor", "calibrated_aggq_anchor"),
        ("Calibrated_AggQ_Mean", "calibrated_aggq_mean"),
    ]
    new_arm_names = [a[0] for a in new_arms]

    done_rows: dict[str, dict[str, Any]] = {}
    if ckpt_fp.exists():
        with ckpt_fp.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_rows[rec["id"]] = rec
        print(f"Resumed {len(done_rows)} completed tasks from {ckpt_fp.name}", flush=True)

    # Pick first 2 EN and first 2 ZH items for live Dense determinism parity check
    en_ids = [t["id"] for t in tasks if t["suite"] == "en_longbench_v2"]
    zh_ids = [t["id"] for t in tasks if t["suite"] == "zh_longbench_pro"]
    parity_check_ids = set(en_ids[:2] + zh_ids[:2])
    parity_checks: list[dict[str, Any]] = []

    max_prompt_len = max(t["L"] for t in tasks) + 64
    max_gen_all = max(t["max_new"] for t in tasks)
    runner = SharedPrefillSpecQualityRunner(
        target, draft, max_prompt_len=max_prompt_len, max_gen=max_gen_all,
        K=6, device=dev, n_sms=n_sms,
    )

    for idx, task in enumerate(tasks):
        if task["id"] in done_rows:
            if "dense_parity_check" in done_rows[task["id"]]:
                parity_checks.append(done_rows[task["id"]]["dense_parity_check"])
            continue

        ti0 = time.monotonic()
        runner.prefill_prompt(task["ids"])
        pf_s = time.monotonic() - ti0

        k_sel = max(4, int(round(runner.cur_M * task["sparsity_frac"])))
        if task["id"] in ref_by_id:
            assert k_sel == ref_by_id[task["id"]]["k_sel"], f"k_sel mismatch on {task['id']}: {k_sel} != {ref_by_id[task['id']]['k_sel']}"

        arm_res = {}
        for aname, amode in new_arms:
            r = runner.decode_arm_spec_greedy(
                mode=amode, k_sel=k_sel, max_new_tokens=task["max_new"], eos_token_ids=eos_ids
            )
            gen_text = tok.decode(r["token_ids"], skip_special_tokens=True)
            g = grade_task(task, gen_text)
            arm_res[aname] = {
                "n_tokens": r["n_tokens"],
                "acc_rate_pct": r["acc_rate_pct"],
                "steps": r["steps"],
                "k_eff": r["k_eff"],
                "M": r["M"],
                "active_sparse": r["active_sparse"],
                "grade": g,
                "full_text": gen_text,
            }

        row: dict[str, Any] = {
            "id": task["id"],
            "suite": task["suite"],
            "L": task["L"],
            "sparsity_frac": task["sparsity_frac"],
            "k_sel": k_sel,
            "gold": task["gold"],
            "prefill_s": round(pf_s, 2),
            "item_wall_s": round(time.monotonic() - ti0, 2),
            "arms": arm_res,
        }

        if task["id"] in parity_check_ids and task["id"] in ref_by_id:
            rd = runner.decode_arm_spec_greedy(
                mode="dense", k_sel=k_sel, max_new_tokens=task["max_new"], eos_token_ids=eos_ids
            )
            d_text = tok.decode(rd["token_ids"], skip_special_tokens=True)
            d_grade = grade_task(task, d_text)
            ref_d = ref_by_id[task["id"]]["arms"]["Dense_BF16"]
            pchk = {
                "id": task["id"],
                "exact_head_match": (d_text[:260] == ref_d["text_head"]),
                "exact_n_tokens_match": (rd["n_tokens"] == ref_d["n_tokens"]),
                "exact_grade_match": (d_grade == ref_d["grade"]),
            }
            row["dense_parity_check"] = pchk
            parity_checks.append(pchk)
            print(f"    [DENSE PARITY {task['id']}] {pchk}", flush=True)

        done_rows[task["id"]] = row
        with ckpt_fp.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        if (idx + 1) % 5 == 0 or (idx + 1) == len(tasks):
            ordered = [done_rows[t["id"]] for t in tasks if t["id"] in done_rows]
            agg = aggregate_with_ref(ordered, ref_by_id, new_arm_names)
            summary = {
                "entry_id": "B11_S4C_CALIBRATED_AGGQ_REAL83_QUALITY",
                "hardware": {"gpu_name": props.name, "vram_gib": round(props.total_memory / (1024 ** 3), 2)},
                "target_model": Path(args.target).name,
                "draft_model": Path(args.draft).name,
                "completed_items": len(ordered),
                "total_items": len(tasks),
                "dense_determinism_checks": parity_checks,
                "suites": agg,
                "per_item": ordered,
                "wall_sec": round(time.monotonic() - t0, 1),
            }
            out_fp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            ca = arm_res["Calibrated_AggQ_Anchor"]["grade"]
            cm = arm_res["Calibrated_AggQ_Mean"]["grade"]
            s_ca = f"{ca['score_bin']}" if "score_bin" in ca else f"R={ca['recall']:.2f}/F1={ca['f1']:.2f}"
            s_cm = f"{cm['score_bin']}" if "score_bin" in cm else f"R={cm['recall']:.2f}/F1={cm['f1']:.2f}"
            print(
                f"  [{idx+1:2d}/{len(tasks)}] {task['id']:22s} L={task['L']:5d} ({row['item_wall_s']:4.1f}s) | CalAnchor: {s_ca} | CalMean: {s_cm}",
                flush=True,
            )

    ordered = [done_rows[t["id"]] for t in tasks if t["id"] in done_rows]
    agg = aggregate_with_ref(ordered, ref_by_id, new_arm_names)
    summary = {
        "entry_id": "B11_S4C_CALIBRATED_AGGQ_REAL83_QUALITY",
        "hardware": {"gpu_name": props.name, "vram_gib": round(props.total_memory / (1024 ** 3), 2)},
        "target_model": Path(args.target).name,
        "draft_model": Path(args.draft).name,
        "completed_items": len(ordered),
        "total_items": len(tasks),
        "dense_determinism_checks": parity_checks,
        "suites": agg,
        "per_item": ordered,
        "wall_sec": round(time.monotonic() - t0, 1),
    }
    out_fp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== [FINAL SUITE 4C REAL-83 SUMMARY] ===", flush=True)
    print(json.dumps(agg, indent=2, ensure_ascii=False), flush=True)
    print(f"[B11 SUITE 4C DONE in {summary['wall_sec']}s] -> {out_fp}", flush=True)


if __name__ == "__main__":
    main()
