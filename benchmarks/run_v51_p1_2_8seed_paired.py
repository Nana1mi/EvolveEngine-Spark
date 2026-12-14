"""
EvolveEngine-Spark v5.1 — P1-2: Pre-Registered Fixed 8-Seed Paired Statistical Comparison
on GB10 Qwen2.5-7B-Instruct (64K/128K x 6.25%/12.5%).

Pre-Registered Protocol (FROZEN before execution; NO additional seeds added regardless of p-value):
  - Fixed 8 independent (prompt_seed, sampling_seed) pairs:
      [(101, 3001), (102, 3002), (103, 3003), (104, 3004),
       (105, 3005), (106, 3006), (107, 3007), (108, 3008)]
  - Distinct document batches per seed: draws from combined 40 real long-context documents
    (W4_long_20x64k_dev.jsonl.gz + W4_long_20x64k_baseline_cert.jsonl.gz) using prompt_seed
    to permute base & tail document pairings so seeds do NOT repeat identical documents.
  - Strict pairing: within each (cell, seed), AggQ_Raw_Anchor, Calibrated_AggQ_Anchor, and
    SampledZ_MaxG_Anchor run on the EXACT same prefilled KV cache, sampling_seed, T=0.7,
    top_p=0.95, K=6, n_steps=12, CG-Backfill.
  - Statistical unit: n=8 independent episodes (NEVER treating decode steps as independent).
  - Tests: Paired mean diff, 95% t-CI (df=7, t_crit=2.364624), two-sided paired t-test,
    exact two-sided sign-flip permutation test (all 2^8 = 256 sign flips), Wilcoxon signed-rank,
    and Holm-Bonferroni correction across the 4 cells.

Run cleanly via `--worker` per (L, seed) subprocess OR orchestrator mode (`--orchestrate`)!
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

PREREGISTERED_SEEDS: list[tuple[int, int]] = [
    (101, 3001),
    (102, 3002),
    (103, 3003),
    (104, 3004),
    (105, 3005),
    (106, 3006),
    (107, 3007),
    (108, 3008),
]


def _t_dist_two_sided_p(t_abs: float, df: int) -> float:
    """Exact two-sided Student-t p-value via Simpson numerical integration (pure stdlib)."""
    if t_abs <= 0.0:
        return 1.0
    c = math.gamma((df + 1) / 2.0) / (math.sqrt(df * math.pi) * math.gamma(df / 2.0))
    n = 4000
    h = t_abs / n
    s = 0.0
    for i in range(n + 1):
        x = i * h
        y = c * ((1.0 + (x * x) / df) ** (-(df + 1) / 2.0))
        w = 1.0 if (i == 0 or i == n) else (4.0 if i % 2 == 1 else 2.0)
        s += w * y
    cdf_half = (h / 3.0) * s
    return max(0.0, min(1.0, 1.0 - 2.0 * cdf_half))


def _exact_wilcoxon_two_sided_p(diffs: list[float]) -> float:
    """Exact two-sided Wilcoxon signed-rank p-value over non-zero diffs (pure stdlib)."""
    nz = [d for d in diffs if abs(d) > 1e-12]
    m = len(nz)
    if m == 0:
        return 1.0
    # Average ranks for ties
    abs_sorted = sorted((abs(d), i) for i, d in enumerate(nz))
    ranks = [0.0] * m
    i = 0
    while i < m:
        j = i
        while j + 1 < m and abs(abs_sorted[j + 1][0] - abs_sorted[i][0]) <= 1e-12:
            j += 1
        avg_r = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[abs_sorted[k][1]] = avg_r
        i = j + 1
    w_pos = sum(r for d, r in zip(nz, ranks) if d > 0)
    w_neg = sum(r for d, r in zip(nz, ranks) if d < 0)
    w_obs = min(w_pos, w_neg)
    tot_r = sum(ranks)
    le_cnt = 0
    for bits in itertools.product((0, 1), repeat=m):
        wp = sum(r for b, r in zip(bits, ranks) if b == 1)
        if min(wp, tot_r - wp) <= w_obs + 1e-12:
            le_cnt += 1
    return min(1.0, le_cnt / float(2 ** m))


def _paired_stats_8(base_vals: list[float], test_vals: list[float]) -> dict[str, Any]:
    n = len(base_vals)
    assert n == len(test_vals) and n >= 2
    diffs = [t - b for b, t in zip(base_vals, test_vals)]
    rel_pcts = [100.0 * (t - b) / max(1e-9, b) for b, t in zip(base_vals, test_vals)]
    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs)
    se_d = sd_d / math.sqrt(n)
    t_crit = 2.364624 if n == 8 else 2.0
    ci_lo = mean_d - t_crit * se_d
    ci_hi = mean_d + t_crit * se_d
    t_stat = mean_d / se_d if se_d > 1e-12 else 0.0
    p_t = _t_dist_two_sided_p(abs(t_stat), df=n - 1)

    # Exact two-sided sign-flip permutation test over all 2^n sign assignments
    obs_abs = abs(mean_d)
    ge_cnt = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        m_perm = abs(sum(s * d for s, d in zip(signs, diffs)) / n)
        if m_perm >= obs_abs - 1e-12:
            ge_cnt += 1
    p_perm = ge_cnt / float(2 ** n)

    # Exact Wilcoxon signed-rank (pure stdlib)
    p_wilcox = _exact_wilcoxon_two_sided_p(diffs)

    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    ties = n - wins - losses

    return {
        "n": n,
        "base_mean": round(statistics.mean(base_vals), 2),
        "base_std": round(statistics.stdev(base_vals), 2),
        "test_mean": round(statistics.mean(test_vals), 2),
        "test_std": round(statistics.stdev(test_vals), 2),
        "mean_diff": round(mean_d, 2),
        "mean_rel_pct": round(statistics.mean(rel_pcts), 2),
        "sd_diff": round(sd_d, 2),
        "ci95_diff": [round(ci_lo, 2), round(ci_hi, 2)],
        "t_stat": round(t_stat, 3),
        "p_paired_t": round(p_t, 5),
        "p_exact_perm": round(p_perm, 5),
        "p_wilcoxon": round(p_wilcox, 5) if p_wilcox is not None else None,
        "wins_losses_ties": f"{wins}:{losses}:{ties}",
        "per_seed_diffs": [round(d, 2) for d in diffs],
        "per_seed_rel_pct": [round(r, 2) for r in rel_pcts],
    }


def _holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, p * (m - i))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 5)
    return adj


def _build_distinct_batch_for_seed(pool_ids: list[list[int]], B: int, L: int, prompt_seed: int) -> tuple[list[list[int]], list[tuple[int, int]]]:
    rng = random.Random(prompt_seed)
    n_pool = len(pool_ids)
    order = list(range(n_pool))
    rng.shuffle(order)
    res = []
    pair_ids = []
    for b in range(B):
        i_base = order[(2 * b) % n_pool]
        i_tail = order[(2 * b + 1) % n_pool]
        base = pool_ids[i_base]
        tail = pool_ids[i_tail]
        seq = (base * ((L // max(1, len(base))) + 2))[: L - 2048]
        seq = seq + (tail * ((2048 // max(1, len(tail))) + 2))[:2048]
        res.append(seq)
        pair_ids.append((i_base, i_tail))
    return res, pair_ids


def _run_worker(args) -> None:
    import torch
    from ee_qwen_param_verifier import OnlineQwenParamEngine, load_qwen_pair, load_real_prompt_pool

    dev = torch.device("cuda")
    n_sms = torch.cuda.get_device_properties(0).multi_processor_count
    tok, target, draft = load_qwen_pair(args.target, args.draft, dev, yarn_128k=True)
    n_l = target.config.num_hidden_layers

    banks = Path(args.banks)
    txts1, m1 = load_real_prompt_pool(banks / "W4_long_20x64k_dev.jsonl.gz", max_prompts=20)
    txts2, m2 = load_real_prompt_pool(banks / "W4_long_20x64k_baseline_cert.jsonl.gz", max_prompts=20)
    pool_ids = [tok.encode(t, add_special_tokens=True) for t in (txts1 + txts2)]

    B, L = 8, int(args.worker_L)
    p_seed, s_seed = int(args.worker_pseed), int(args.worker_sseed)
    batch_ids, doc_pairs = _build_distinct_batch_for_seed(pool_ids, B, L, p_seed)

    eng = OnlineQwenParamEngine(target, draft, B=B, L_init=L, max_gen=(args.n_steps + 4) * 7, K=6, device=dev, n_sms=n_sms)
    eng.prefill_all(batch_ids, capture_graphs=True)

    k_062 = max(4, (L // 16 - 384) // 64)
    k_125 = max(4, (L // 8 - 384) // 64)

    res: dict[str, Any] = {
        "L": L, "B": B, "prompt_seed": p_seed, "sampling_seed": s_seed,
        "doc_pairs": doc_pairs, "prompt_pool_meta": [m1, m2], "cells": {},
    }

    for b_lbl, k_val in (("6.25%", k_062), ("12.5%", k_125)):
        cell_key = f"{L // 1024}K_{b_lbl}"
        res["cells"][cell_key] = {}
        for a_lbl, mode in (
            ("AggQ_Raw_Anchor", "aggq_raw_anchor"),
            ("Calibrated_AggQ_Anchor", "calibrated_aggq_anchor"),
            ("SampledZ_MaxG_Anchor", "sampled_z_anchor"),
        ):
            r = eng.run_online_spec_episode(
                mode=mode, k_per_layer=[k_val] * n_l, n_steps=args.n_steps, warmup_steps=2,
                temp=0.7, top_p=0.95, seed=s_seed, backfill_mode="cg",
            )
            res["cells"][cell_key][a_lbl] = r
            print(
                f"  [8SD L={L//1024}K p={p_seed}/s={s_seed}] {cell_key:10s} {a_lbl:24s}: "
                f"TPS={r['real_e2e_tps']:6.1f} | Acc={r['draft_accept_rate_pct']:5.2f}% | Step={r['step_ms']:6.2f}ms",
                flush=True,
            )

    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


def _run_orchestrate(args) -> None:
    t0 = time.monotonic()
    out_fp = Path(args.out)
    tmp_dir = out_fp.parent / (out_fp.stem + "_shards")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    shards = []
    for L in (65536, 131072):
        for p_seed, s_seed in PREREGISTERED_SEEDS:
            sfp = tmp_dir / f"L{L//1024}k_p{p_seed}_s{s_seed}.json"
            if not sfp.exists():
                cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    "--worker", "--worker-L", str(L),
                    "--worker-pseed", str(p_seed), "--worker-sseed", str(s_seed),
                    "--target", args.target, "--draft", args.draft,
                    "--banks", args.banks, "--n-steps", str(args.n_steps),
                    "--out", str(sfp),
                ]
                subprocess.run(cmd, check=True)
            shards.append(json.loads(sfp.read_text(encoding="utf-8")))

    # Aggregate 4 cells across the 8 pre-registered paired seeds
    cells = ["64K_6.25%", "64K_12.5%", "128K_6.25%", "128K_12.5%"]
    cell_out = {}
    p_t_map = {}
    p_perm_map = {}

    for ck in cells:
        rows = []
        for sh in shards:
            if ck in sh["cells"]:
                rows.append({
                    "prompt_seed": sh["prompt_seed"],
                    "sampling_seed": sh["sampling_seed"],
                    "doc_pairs": sh["doc_pairs"],
                    "AggQ_Raw_Anchor": sh["cells"][ck]["AggQ_Raw_Anchor"],
                    "Calibrated_AggQ_Anchor": sh["cells"][ck]["Calibrated_AggQ_Anchor"],
                    "SampledZ_MaxG_Anchor": sh["cells"][ck]["SampledZ_MaxG_Anchor"],
                })
        rows.sort(key=lambda x: x["prompt_seed"])
        assert len(rows) == 8, f"Expected 8 seeds for {ck}, got {len(rows)}"

        raw_tps = [r["AggQ_Raw_Anchor"]["real_e2e_tps"] for r in rows]
        cal_tps = [r["Calibrated_AggQ_Anchor"]["real_e2e_tps"] for r in rows]
        zmx_tps = [r["SampledZ_MaxG_Anchor"]["real_e2e_tps"] for r in rows]

        raw_acc = [r["AggQ_Raw_Anchor"]["draft_accept_rate_pct"] for r in rows]
        cal_acc = [r["Calibrated_AggQ_Anchor"]["draft_accept_rate_pct"] for r in rows]
        zmx_acc = [r["SampledZ_MaxG_Anchor"]["draft_accept_rate_pct"] for r in rows]

        st_cal_tps = _paired_stats_8(raw_tps, cal_tps)
        st_cal_acc = _paired_stats_8(raw_acc, cal_acc)
        st_zmx_tps = _paired_stats_8(raw_tps, zmx_tps)
        st_zmx_acc = _paired_stats_8(raw_acc, zmx_acc)
        st_cal_vs_zmx_tps = _paired_stats_8(zmx_tps, cal_tps)

        p_t_map[ck] = st_cal_tps["p_paired_t"]
        p_perm_map[ck] = st_cal_tps["p_exact_perm"]

        cell_out[ck] = {
            "cal_aggq_vs_aggq_raw_tps": st_cal_tps,
            "cal_aggq_vs_aggq_raw_acc_pp": st_cal_acc,
            "sampledz_maxg_vs_aggq_raw_tps": st_zmx_tps,
            "sampledz_maxg_vs_aggq_raw_acc_pp": st_zmx_acc,
            "cal_aggq_vs_sampledz_maxg_tps": st_cal_vs_zmx_tps,
            "per_seed_table": [
                {
                    "prompt_seed": r["prompt_seed"], "sampling_seed": r["sampling_seed"],
                    "raw_tps": r["AggQ_Raw_Anchor"]["real_e2e_tps"],
                    "cal_tps": r["Calibrated_AggQ_Anchor"]["real_e2e_tps"],
                    "zmx_tps": r["SampledZ_MaxG_Anchor"]["real_e2e_tps"],
                    "diff_cal_vs_raw_tps": round(r["Calibrated_AggQ_Anchor"]["real_e2e_tps"] - r["AggQ_Raw_Anchor"]["real_e2e_tps"], 2),
                    "raw_acc": r["AggQ_Raw_Anchor"]["draft_accept_rate_pct"],
                    "cal_acc": r["Calibrated_AggQ_Anchor"]["draft_accept_rate_pct"],
                    "zmx_acc": r["SampledZ_MaxG_Anchor"]["draft_accept_rate_pct"],
                    "diff_cal_vs_raw_acc_pp": round(r["Calibrated_AggQ_Anchor"]["draft_accept_rate_pct"] - r["AggQ_Raw_Anchor"]["draft_accept_rate_pct"], 2),
                    "raw_step_ms": r["AggQ_Raw_Anchor"]["step_ms"],
                    "cal_step_ms": r["Calibrated_AggQ_Anchor"]["step_ms"],
                }
                for r in rows
            ],
        }

    holm_t = _holm_bonferroni(p_t_map)
    holm_perm = _holm_bonferroni(p_perm_map)
    for ck in cells:
        cell_out[ck]["cal_aggq_vs_aggq_raw_tps"]["p_holm_bonferroni_t"] = holm_t[ck]
        cell_out[ck]["cal_aggq_vs_aggq_raw_tps"]["p_holm_bonferroni_perm"] = holm_perm[ck]

    # Pooled across-cell mean paired delta per seed (each seed averaged across 4 cells -> n=8 independent seed units!)
    seed_avg_raw = [statistics.mean(cell_out[ck]["per_seed_table"][i]["raw_tps"] for ck in cells) for i in range(8)]
    seed_avg_cal = [statistics.mean(cell_out[ck]["per_seed_table"][i]["cal_tps"] for ck in cells) for i in range(8)]
    seed_avg_raw_acc = [statistics.mean(cell_out[ck]["per_seed_table"][i]["raw_acc"] for ck in cells) for i in range(8)]
    seed_avg_cal_acc = [statistics.mean(cell_out[ck]["per_seed_table"][i]["cal_acc"] for ck in cells) for i in range(8)]

    summary = {
        "entry_id": "V51_P1_2_PREREGISTERED_8SEED_PAIRED_7B_GB10",
        "preregistered_seeds": PREREGISTERED_SEEDS,
        "protocol": {
            "B": 8, "K": 6, "n_steps": args.n_steps, "temp": 0.7, "top_p": 0.95,
            "backfill_mode": "cg", "prompt_pool": "40 real docs (W4 dev + cert), distinct shuffled doc pairs per prompt_seed",
            "multiple_comparison": "Holm-Bonferroni across 4 cells; no additional seeds added",
        },
        "cells": cell_out,
        "pooled_across_4cells_per_seed_n8": {
            "cal_aggq_vs_aggq_raw_tps": _paired_stats_8(seed_avg_raw, seed_avg_cal),
            "cal_aggq_vs_aggq_raw_acc_pp": _paired_stats_8(seed_avg_raw_acc, seed_avg_cal_acc),
        },
        "wall_sec": round(time.monotonic() - t0, 1),
    }

    out_fp.parent.mkdir(parents=True, exist_ok=True)
    out_fp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== P1-2 FIXED 8-SEED PAIRED SUMMARY ===", flush=True)
    for ck in cells:
        st = cell_out[ck]["cal_aggq_vs_aggq_raw_tps"]
        sa = cell_out[ck]["cal_aggq_vs_aggq_raw_acc_pp"]
        print(
            f"  {ck:10s}: Raw={st['base_mean']:5.1f}±{st['base_std']:4.1f} -> Cal={st['test_mean']:5.1f}±{st['test_std']:4.1f} "
            f"(d={st['mean_diff']:+5.2f} / {st['mean_rel_pct']:+5.2f}%, 95%CI={st['ci95_diff']}, "
            f"p_t={st['p_paired_t']:.4f}, p_holm={st['p_holm_bonferroni_t']:.4f}, W:L={st['wins_losses_ties']}) | "
            f"Acc d={sa['mean_diff']:+5.2f}pp (p_t={sa['p_paired_t']:.4f})",
            flush=True,
        )
    print(f"[DONE P1-2] -> {out_fp} ({summary['wall_sec']}s)", flush=True)


def main() -> None:
    ws = os.environ.get("EE_WORKSPACE_ROOT", ".")
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--worker-L", type=int, default=65536)
    ap.add_argument("--worker-pseed", type=int, default=101)
    ap.add_argument("--worker-sseed", type=int, default=3001)
    ap.add_argument("--target", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--draft", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--banks", type=str, default=str(Path(ws) / "banks"))
    ap.add_argument("--n-steps", type=int, default=12)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    if args.worker:
        _run_worker(args)
    else:
        _run_orchestrate(args)


if __name__ == "__main__":
    main()
