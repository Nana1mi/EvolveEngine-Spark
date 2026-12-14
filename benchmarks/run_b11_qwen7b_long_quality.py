"""
Phase B11 Suite 3 (P0-2 Unified 100%-Active-Sparse Qwen2.5-7B-Instruct Long-Context
Task-Level Quality Suite):

Evaluates 4 distinct long-context task families (ALL strictly >= 16K, 100% active-sparse,
zero <think> truncation, audited word-bounded graders) using genuine greedy speculative
decoding (Qwen2.5-7B-Instruct + Qwen2.5-0.5B-Instruct, K=6) with shared per-prompt prefill
across ALL 6 fair arms:
  1. Dense_BF16              (exact dense greedy reference)
  2. AggQ_Raw_Anchor         (pre-aggregated 1-dot linear Raw at slot 0, 0% leak)
  3. AggQ_Raw_Mean           (pre-aggregated 1-dot linear Raw across all slots)
  4. Fused_Raw_MaxG_Anchor   (fused Triton BF16-TC max_g at slot 0, uncalibrated)
  5. Ours_SampledZ_Anchor    (single-pass sampled-moment Z + max_g at slot 0, 0% leak)
  6. Ours_SampledZ_Mean      (single-pass sampled-moment Z + max_g across all slots)

Tasks (100% active sparse):
  - MK-NIAH 4-Key (64K, tight 6.25% = 4K KV budget, N=40)
  - VT-3Hop       (64K, tight 6.25% = 4K KV budget, N=40)
  - EN LongBench-v2 (16K..100K, 12.5% KV budget, N=55)
  - ZH LongBench-Pro (16K..96K, 12.5% KV budget, N=60)

Saves per-item incremental JSONL checkpoint so progress is 100% resumable and auditable,
and reports exact paired differences, McNemar p-values, and 95% CIs without overclaiming.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))


# ==============================================================================
# 1. Clean, Audited Graders (Word-Bounded MCQ + Exact LongBench-Pro ZH)
# ==============================================================================
def extract_mcq_clean(text: str) -> str | None:
    """Strictly word-bounded A-D MCQ extractor (eliminates un-bounded re.I prefix bugs!)."""
    if not text:
        return None
    # Priority 1: explicit \boxed{X}
    ms = re.findall(r"\\boxed\{\s*\(?([A-D])\)?\s*\}", text)
    if ms:
        return ms[-1].upper()
    # Priority 2: explicit "Final Answer: X" / "The answer is (X)" with STRICT uppercase [A-D] and word boundary!
    ms = re.findall(
        r"(?:[Ff]inal\s+[Aa]nswer|[Cc]orrect\s+[Aa]nswer|[Tt]he\s+[Aa]nswer|[Aa]nswer)\s*(?:is|[:：])\s*(?:\*\*|\()?([A-D])(?:\*\*|\))?(?:\b|[\.\,\;\)\n]|$)",
        text,
    )
    if ms:
        return ms[-1].upper()
    # Priority 3: bold standalone option **A** or **(A)**
    ms = re.findall(r"\*\*\(?([A-D])\)?\.?\*\*", text)
    if ms:
        return ms[-1].upper()
    # Priority 4: final line standalone option letter
    ms = re.findall(r"(?:^|\n)\s*(?:Option\s+)?\(?([A-D])\)?[\.\)]?\s*$", text.strip())
    if ms:
        return ms[-1].upper()
    # Priority 5: last standalone uppercase option token A/B/C/D
    ms = re.findall(r"\b([A-D])\b", text)
    return ms[-1].upper() if ms else None


def _norm_zh(s: str) -> str:
    s = re.sub(r"[\s\u3000]+", "", str(s))
    s = re.sub(r"[，。、；：！？「」『』（）()【】\[\]《》“”\"'.,;:!?\\-]", "", s)
    return s.lower()


def _char_f1(pred: str, gold: str) -> float:
    p = list(_norm_zh(pred))
    g = list(_norm_zh(gold))
    if not p or not g:
        return 0.0
    cp, cg = Counter(p), Counter(g)
    common = sum((cp & cg).values())
    if common == 0:
        return 0.0
    prec = common / len(p)
    rec = common / len(g)
    return 2.0 * prec * rec / (prec + rec)


def grade_longbench_pro_zh(answer_text: str, gold_list: list[str]) -> dict[str, Any]:
    """Exact audited LongBench-Pro ZH grader matching B10-S4."""
    # Prefer text after [答案] marker if present
    if "[答案]" in answer_text:
        ans_slice = answer_text.split("[答案]")[-1]
    else:
        ans_slice = answer_text
    pred_norm = _norm_zh(ans_slice)
    if not gold_list:
        return {"item_recall": 0.0, "char_f1": 0.0, "exact_all": False}
    hits, f1s = 0, []
    for g in gold_list:
        gn = _norm_zh(str(g))
        if gn and gn in pred_norm:
            hits += 1
            f1s.append(1.0)
        else:
            chunks = [c for c in re.split(r"[\n。；;]+", ans_slice) if c.strip()] or [ans_slice]
            f1s.append(max((_char_f1(c, str(g)) for c in chunks), default=0.0))
    return {
        "item_recall": round(hits / len(gold_list), 4),
        "char_f1": round(sum(f1s) / len(f1s), 4),
        "exact_all": hits == len(gold_list),
    }


def paired_binary_stats(ref_bin: list[int], cand_bin: list[int]) -> dict[str, Any]:
    assert len(ref_bin) == len(cand_bin)
    n = len(ref_bin)
    if n == 0:
        return {"n": 0}
    diffs = [c - r for r, c in zip(ref_bin, cand_bin)]
    mean_d = sum(diffs) / n
    wins = sum(1 for d in diffs if d == 1)
    losses = sum(1 for d in diffs if d == -1)
    var_d = sum((d - mean_d) ** 2 for d in diffs) / max(1, n - 1) if n > 1 else 0.0
    se = math.sqrt(var_d / n)
    k_disc = wins + losses
    if k_disc == 0:
        p_mc = 1.0
    else:
        m = min(wins, losses)
        p_mc = min(1.0, 2.0 * sum(math.comb(k_disc, j) * (0.5 ** k_disc) for j in range(m + 1)))
    return {
        "n": n,
        "ref_acc_pct": round(100.0 * sum(ref_bin) / n, 2),
        "cand_acc_pct": round(100.0 * sum(cand_bin) / n, 2),
        "delta_pp": round(100.0 * mean_d, 2),
        "ci95_pp": [round(100.0 * (mean_d - 1.96 * se), 2), round(100.0 * (mean_d + 1.96 * se), 2)],
        "wins": wins,
        "losses": losses,
        "mcnemar_p": round(p_mc, 4),
    }


def paired_cont_stats(ref_vals: list[float], cand_vals: list[float]) -> dict[str, Any]:
    assert len(ref_vals) == len(cand_vals)
    n = len(ref_vals)
    if n == 0:
        return {"n": 0}
    diffs = [c - r for r, c in zip(ref_vals, cand_vals)]
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / max(1, n - 1) if n > 1 else 0.0
    se = math.sqrt(var_d / n)
    return {
        "n": n,
        "ref_mean_pct": round(100.0 * sum(ref_vals) / n, 2),
        "cand_mean_pct": round(100.0 * sum(cand_vals) / n, 2),
        "delta_pp": round(100.0 * mean_d, 2),
        "ci95_pp": [round(100.0 * (mean_d - 1.96 * se), 2), round(100.0 * (mean_d + 1.96 * se), 2)],
    }


# ==============================================================================
# 2. Task Builders (Qwen2.5 Chat Template, 100% Active Sparse >= 16K)
# ==============================================================================
def build_tasks(
    tok,
    banks_dir: Path,
    *,
    n_mk: int,
    n_vt: int,
    n_en: int,
    n_zh: int,
    syn_len: int = 65536,
    max_real_len: int = 98304,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # Load W4 haystack pool for MK-NIAH & VT-3Hop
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

    # 1. MK-NIAH 4-Key (64K, tight 6.25% sparsity!)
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
        tasks.append({
            "id": f"mk64_{idx:02d}",
            "suite": "mk_niah_64k",
            "ids": ids,
            "L": len(ids),
            "sparsity_frac": 0.0625,
            "max_new": 96,
            "gold": keys,
        })

    # 2. VT-3Hop (64K, tight 6.25% sparsity!)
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
        tasks.append({
            "id": f"vt64_{idx:02d}",
            "suite": "vt_3hop_64k",
            "ids": ids,
            "L": len(ids),
            "sparsity_frac": 0.0625,
            "max_new": 64,
            "gold": final_code,
        })

    # 3. Real EN LongBench-v2 (16K..max_real_len, 12.5% sparsity, clean \boxed{X} suffix!)
    en_cands = []
    for fn in ("Q_tasks_baseline_cert.jsonl.gz", "Q_tasks_baseline_cert_expand.jsonl.gz"):
        with gzip.open(banks_dir / fn, "rt", encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                if o.get("benchmark") != "longbench_v2":
                    continue
                msgs = [dict(m) for m in o["messages"]]
                msgs[-1]["content"] = (
                    msgs[-1]["content"].rstrip()
                    + "\n\nGive a concise 1-2 sentence justification and finish immediately with the single chosen option letter in the exact format: Final Answer: \\boxed{X} (where X is A, B, C, or D)."
                )
                txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                ids = tok.encode(txt, add_special_tokens=False)
                if 16384 <= len(ids) <= max_real_len:
                    en_cands.append({
                        "id": f"en_{o.get('source_sample_id', len(en_cands))}",
                        "suite": "en_longbench_v2",
                        "ids": ids,
                        "L": len(ids),
                        "sparsity_frac": 0.125,
                        "max_new": 192,
                        "gold": str(o["answer"]).strip().upper(),
                        "domain": o.get("domain", "unknown"),
                    })
    tasks.extend(en_cands[:n_en])

    # 4. Real ZH LongBench-Pro (16K..max_real_len, 12.5% sparsity!)
    zh_cands = []
    with gzip.open(banks_dir / "Q_zh_long_context_baseline_cert.jsonl.gz", "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            o = json.loads(line)
            msgs = [dict(m) for m in o["messages"]]
            msgs[-1]["content"] = (
                msgs[-1]["content"].rstrip()
                + "\n\n请用简洁要点思考（不超过3-4句），随后立即输出“[答案]”及最终答案。"
            )
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok.encode(txt, add_special_tokens=False)
            if 16384 <= len(ids) <= max_real_len:
                gold_l = o.get("answer") or []
                if not isinstance(gold_l, list):
                    gold_l = [str(gold_l)]
                zh_cands.append({
                    "id": f"zh_{o.get('source_id', i)}",
                    "suite": "zh_longbench_pro",
                    "ids": ids,
                    "L": len(ids),
                    "sparsity_frac": 0.125,
                    "max_new": 384,
                    "gold": gold_l,
                    "bucket": o.get("declared_length_bucket", "unk"),
                })
    tasks.extend(zh_cands[:n_zh])
    return tasks


def grade_task(task: dict[str, Any], text: str) -> dict[str, Any]:
    suite = task["suite"]
    if suite == "mk_niah_64k":
        keys = task["gold"]
        hits = sum(1 for k in keys if k in text)
        return {"score_bin": int(hits == len(keys)), "recall": round(hits / len(keys), 4)}
    if suite == "vt_3hop_64k":
        ok = int(str(task["gold"]) in text)
        return {"score_bin": ok, "recall": float(ok)}
    if suite == "en_longbench_v2":
        pred = extract_mcq_clean(text)
        ok = int(pred == task["gold"])
        return {"score_bin": ok, "pred": pred, "gold": task["gold"]}
    if suite == "zh_longbench_pro":
        g = grade_longbench_pro_zh(text, task["gold"])
        return {"recall": g["item_recall"], "f1": g["char_f1"], "exact_all": int(g["exact_all"])}
    raise ValueError(suite)


def aggregate_results(rows: list[dict[str, Any]], arm_names: list[str]) -> dict[str, Any]:
    by_suite: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_suite.setdefault(r["suite"], []).append(r)

    summary_suites: dict[str, Any] = {}
    for suite, srows in by_suite.items():
        s_out: dict[str, Any] = {
            "n": len(srows),
            "mean_L": round(statistics.mean(r["L"] for r in srows), 0),
            "min_L": min(r["L"] for r in srows),
            "max_L": max(r["L"] for r in srows),
            "active_sparse_pct": round(
                100.0 * sum(1 for r in srows if r["arms"]["Ours_SampledZ_Anchor"]["active_sparse"]) / max(1, len(srows)), 1
            ),
            "arms": {},
            "paired_vs_dense": {},
            "paired_sampledz_anchor_vs_raw": {},
        }
        if suite == "zh_longbench_pro":
            ref_r = [r["arms"]["Dense_BF16"]["grade"]["recall"] for r in srows]
            ref_f = [r["arms"]["Dense_BF16"]["grade"]["f1"] for r in srows]
            for a in arm_names:
                ar = [r["arms"][a]["grade"]["recall"] for r in srows]
                af = [r["arms"][a]["grade"]["f1"] for r in srows]
                acc = [r["arms"][a]["acc_rate_pct"] for r in srows]
                s_out["arms"][a] = {
                    "recall_pct": round(100.0 * statistics.mean(ar), 2),
                    "f1_pct": round(100.0 * statistics.mean(af), 2),
                    "mean_spec_acc_pct": round(statistics.mean(acc), 2),
                }
                if a != "Dense_BF16":
                    s_out["paired_vs_dense"][a] = {
                        "recall": paired_cont_stats(ref_r, ar),
                        "f1": paired_cont_stats(ref_f, af),
                    }
            for raw_a in ("AggQ_Raw_Anchor", "AggQ_Raw_Mean", "Fused_Raw_MaxG_Anchor"):
                if raw_a in arm_names:
                    s_out["paired_sampledz_anchor_vs_raw"][raw_a] = {
                        "recall": paired_cont_stats(
                            [r["arms"][raw_a]["grade"]["recall"] for r in srows],
                            [r["arms"]["Ours_SampledZ_Anchor"]["grade"]["recall"] for r in srows],
                        ),
                        "f1": paired_cont_stats(
                            [r["arms"][raw_a]["grade"]["f1"] for r in srows],
                            [r["arms"]["Ours_SampledZ_Anchor"]["grade"]["f1"] for r in srows],
                        ),
                    }
        else:
            ref_b = [int(r["arms"]["Dense_BF16"]["grade"]["score_bin"]) for r in srows]
            for a in arm_names:
                ab = [int(r["arms"][a]["grade"]["score_bin"]) for r in srows]
                acc = [r["arms"][a]["acc_rate_pct"] for r in srows]
                rec = {
                    "correct": sum(ab),
                    "n": len(ab),
                    "acc_pct": round(100.0 * sum(ab) / max(1, len(ab)), 2),
                    "mean_spec_acc_pct": round(statistics.mean(acc), 2),
                }
                if suite == "mk_niah_64k":
                    rec["passkey_recall_pct"] = round(100.0 * statistics.mean(r["arms"][a]["grade"]["recall"] for r in srows), 2)
                s_out["arms"][a] = rec
                if a != "Dense_BF16":
                    s_out["paired_vs_dense"][a] = paired_binary_stats(ref_b, ab)
            for raw_a in ("AggQ_Raw_Anchor", "AggQ_Raw_Mean", "Fused_Raw_MaxG_Anchor"):
                if raw_a in arm_names:
                    s_out["paired_sampledz_anchor_vs_raw"][raw_a] = paired_binary_stats(
                        [int(r["arms"][raw_a]["grade"]["score_bin"]) for r in srows],
                        [int(r["arms"]["Ours_SampledZ_Anchor"]["grade"]["score_bin"]) for r in srows],
                    )
        summary_suites[suite] = s_out

    # Combined binary across MK-NIAH + VT-3Hop + EN-LongBench-v2
    bin_rows = [r for r in rows if r["suite"] in ("mk_niah_64k", "vt_3hop_64k", "en_longbench_v2")]
    if bin_rows:
        ref_all = [int(r["arms"]["Dense_BF16"]["grade"]["score_bin"]) for r in bin_rows]
        comb = {"n": len(bin_rows), "arms": {}, "paired_vs_dense": {}, "paired_sampledz_anchor_vs_raw": {}}
        for a in arm_names:
            ab = [int(r["arms"][a]["grade"]["score_bin"]) for r in bin_rows]
            comb["arms"][a] = {
                "correct": sum(ab), "n": len(ab),
                "acc_pct": round(100.0 * sum(ab) / len(ab), 2),
                "mean_spec_acc_pct": round(statistics.mean(r["arms"][a]["acc_rate_pct"] for r in bin_rows), 2),
            }
            if a != "Dense_BF16":
                comb["paired_vs_dense"][a] = paired_binary_stats(ref_all, ab)
        for raw_a in ("AggQ_Raw_Anchor", "AggQ_Raw_Mean", "Fused_Raw_MaxG_Anchor"):
            if raw_a in arm_names:
                comb["paired_sampledz_anchor_vs_raw"][raw_a] = paired_binary_stats(
                    [int(r["arms"][raw_a]["grade"]["score_bin"]) for r in bin_rows],
                    [int(r["arms"]["Ours_SampledZ_Anchor"]["grade"]["score_bin"]) for r in bin_rows],
                )
        summary_suites["combined_binary"] = comb
    return summary_suites


def main():
    ws = os.environ.get("EE_WORKSPACE_ROOT", ".")
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--draft", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--banks", type=str, default=str(Path(ws) / "banks"))
    ap.add_argument("--out", type=str, default=str(Path(ws) / "results" / "b11_qwen7b_long_quality.json"))
    ap.add_argument("--n-mk", type=int, default=40)
    ap.add_argument("--n-vt", type=int, default=40)
    ap.add_argument("--n-en", type=int, default=55)
    ap.add_argument("--n-zh", type=int, default=55)
    ap.add_argument("--max-real-len", type=int, default=98304)
    args = ap.parse_args()

    import torch
    from ee_qwen_param_verifier import (
        SharedPrefillSpecQualityRunner,
        load_qwen_pair,
    )

    t0 = time.monotonic()
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    n_sms = props.multi_processor_count

    out_fp = Path(args.out)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    ckpt_fp = out_fp.with_suffix(".jsonl")

    print(f"=== [B11 SUITE 3: Qwen2.5-7B-Instruct Unified 100%-Active-Sparse Quality Suite] ===", flush=True)
    tok, target, draft = load_qwen_pair(args.target, args.draft, dev, yarn_128k=True)
    eos_ids = {int(tok.eos_token_id)}
    for sp in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    tasks = build_tasks(
        tok, Path(args.banks),
        n_mk=args.n_mk, n_vt=args.n_vt, n_en=args.n_en, n_zh=args.n_zh,
        syn_len=65536, max_real_len=args.max_real_len,
    )
    print(f"  Built {len(tasks)} strictly >=16K tasks (max_L={max(t['L'] for t in tasks)}, min_L={min(t['L'] for t in tasks)})", flush=True)
    for st_name in ("mk_niah_64k", "vt_3hop_64k", "en_longbench_v2", "zh_longbench_pro"):
        sub = [t for t in tasks if t["suite"] == st_name]
        if sub:
            print(f"    {st_name:18s}: n={len(sub):3d}, L=[{min(t['L'] for t in sub)}..{max(t['L'] for t in sub)}], frac={sub[0]['sparsity_frac']}", flush=True)

    arms = [
        ("Dense_BF16",            "dense"),
        ("AggQ_Raw_Anchor",       "aggq_raw_anchor"),
        ("AggQ_Raw_Mean",         "aggq_raw_mean"),
        ("Fused_Raw_MaxG_Anchor", "fused_raw_maxg_anchor"),
        ("Ours_SampledZ_Anchor",  "sampled_z_anchor"),
        ("Ours_SampledZ_Mean",    "sampled_z_mean"),
    ]
    arm_names = [a[0] for a in arms]

    # Resume from incremental JSONL checkpoint if present
    done_rows: dict[str, dict[str, Any]] = {}
    if ckpt_fp.exists():
        with ckpt_fp.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_rows[rec["id"]] = rec
        print(f"  Resumed {len(done_rows)} completed tasks from {ckpt_fp.name}", flush=True)

    max_prompt_len = max(t["L"] for t in tasks) + 64
    max_gen_all = max(t["max_new"] for t in tasks)
    runner = SharedPrefillSpecQualityRunner(
        target, draft, max_prompt_len=max_prompt_len, max_gen=max_gen_all,
        K=6, device=dev, n_sms=n_sms,
    )

    for idx, task in enumerate(tasks):
        if task["id"] in done_rows:
            continue
        ti0 = time.monotonic()
        runner.prefill_prompt(task["ids"])
        pf_s = time.monotonic() - ti0

        k_sel = max(4, int(round(runner.cur_M * task["sparsity_frac"])))
        arm_res = {}
        for aname, amode in arms:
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
                "text_head": gen_text[:260],
            }

        row = {
            "id": task["id"],
            "suite": task["suite"],
            "L": task["L"],
            "sparsity_frac": task["sparsity_frac"],
            "k_sel": k_sel,
            "prefill_s": round(pf_s, 2),
            "item_wall_s": round(time.monotonic() - ti0, 2),
            "arms": arm_res,
        }
        done_rows[task["id"]] = row
        with ckpt_fp.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        if (idx + 1) % 5 == 0 or (idx + 1) == len(tasks):
            ordered = [done_rows[t["id"]] for t in tasks if t["id"] in done_rows]
            agg = aggregate_results(ordered, arm_names)
            summary = {
                "entry_id": "B11_S3_QWEN25_7B_UNIFIED_ACTIVE_SPARSE_QUALITY",
                "hardware": {"gpu_name": props.name, "vram_gib": round(props.total_memory / (1024 ** 3), 2)},
                "target_model": Path(args.target).name,
                "draft_model": Path(args.draft).name,
                "completed_items": len(ordered),
                "total_items": len(tasks),
                "suites": agg,
                "wall_sec": round(time.monotonic() - t0, 1),
            }
            out_fp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            sc_line = " | ".join(
                f"{a.replace('Ours_SampledZ_', 'Z_').replace('Fused_Raw_MaxG_', 'FR_').replace('AggQ_Raw_', 'AQ_')}: "
                + (
                    f"{arm_res[a]['grade']['score_bin']}"
                    if "score_bin" in arm_res[a]["grade"]
                    else f"R={arm_res[a]['grade']['recall']:.2f}"
                )
                for a in arm_names
            )
            print(
                f"  [{idx+1:3d}/{len(tasks)}] {task['id']:16s} L={task['L']:5d} ({row['item_wall_s']:4.1f}s, pf={pf_s:3.1f}s) | {sc_line}",
                flush=True,
            )

    ordered = [done_rows[t["id"]] for t in tasks if t["id"] in done_rows]
    agg = aggregate_results(ordered, arm_names)
    summary = {
        "entry_id": "B11_S3_QWEN25_7B_UNIFIED_ACTIVE_SPARSE_QUALITY",
        "hardware": {"gpu_name": props.name, "vram_gib": round(props.total_memory / (1024 ** 3), 2)},
        "target_model": Path(args.target).name,
        "draft_model": Path(args.draft).name,
        "completed_items": len(ordered),
        "total_items": len(tasks),
        "suites": agg,
        "wall_sec": round(time.monotonic() - t0, 1),
    }
    out_fp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== [FINAL 7B QUALITY SUMMARY] ===", flush=True)
    print(json.dumps(agg, indent=2, ensure_ascii=False), flush=True)
    print(f"[B11 SUITE 3 DONE in {summary['wall_sec']}s] -> {out_fp}", flush=True)


if __name__ == "__main__":
    main()
