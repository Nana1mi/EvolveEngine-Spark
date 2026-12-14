"""
EvolveEngine-Spark v5.1 — P0-2 (Cross-Hardware Calibrated AggQ-Anchor & SSV-RepQ)
& P0-3 (Paired Eager vs CUDA-Graphed Backfill Across ALL Arms).

Evaluates the unified parameterized verifier (`OnlineQwenParamEngine`) on A100-40GB,
A100-80GB, RTX PRO 6000, or GB10 with:
  - Verified real prompts via `load_real_prompt_pool` (logs SHA-256, zero silent fallback).
  - Measured STREAM copy bandwidth + GPU clocks/power/driver telemetry + peak VRAM.
  - Isolated L-layer Stage-1+TopK & Full-Attention breakdown across all modes.
  - Unified online 3-seed comparison (T=0.7, top_p=0.95, K=6, zero-trunc SSV-Merged) across:
      1. Dense_BF16
      2. SSV_Merged_BF16TC (12.5%, 6.25%)
      3. SSV_RepQ_Raw_MeanG (12.5%, 6.25%)   [SSV Sec 4.3 longest-prefix shared-index adaptation]
      4. AggQ_Raw_Anchor (12.5%, 6.25%)
      5. Fused_Raw_MaxG_Anchor (12.5%, 6.25%)
      6. SampledZ_MaxG_Anchor (12.5%, 6.25%)
      7. Calibrated_AggQ_Anchor (12.5%, 6.25%)
  - Optional `--paired-backfill` (P0-3): runs BOTH Eager and CG backfill on EVERY arm
    (including Dense and SSV baselines) on the exact same prefilled KV and seeds.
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


def _make_batch_prompts(pool_ids: list[list[int]], B: int, L: int) -> list[list[int]]:
    n_base = min(B, 4)
    res = []
    for b in range(B):
        base = pool_ids[b % n_base]
        tail = pool_ids[(b + 5) % len(pool_ids)]
        seq = (base * ((L // max(1, len(base))) + 2))[: L - 2048]
        seq = seq + (tail * ((2048 // max(1, len(tail))) + 2))[:2048]
        res.append(seq)
    return res


def _run_isolated_stage1_and_attn(dev, n_sms: int, n_layers: int, H_KV: int, GQA: int, D: int, B: int, L: int, k_frac: float = 0.125) -> dict[str, Any]:
    import torch
    from ee_qwen_param_verifier import (
        build_cr64_summary,
        choose_n_split,
        merge_splits,
        next_pow2,
        score_stage1_fair,
        time_cudagraph,
        _qwen_stage3_dynlen_gather_param_kernel,
    )

    QL = 7
    b_blk, sink_tok, recent_tok = 64, 128, 256
    M = max(1, (L - sink_tok - recent_tok) // b_blk)
    body_lo = sink_tok
    body_hi = body_lo + M * b_blk
    k_sel = max(4, (int(L * k_frac) - 384) // 64)
    sm_scale = 1.0 / (D ** 0.5)
    qg_pad = next_pow2(max(16, QL * GQA))
    props = torch.cuda.get_device_properties(dev)
    use_fp8 = (props.major > 8) or (props.major == 8 and props.minor >= 9)

    q5 = torch.randn((B, H_KV, QL, GQA, D), dtype=torch.bfloat16, device=dev) * 0.1
    k_c = torch.randn((B, H_KV, L + 16, D), dtype=torch.bfloat16, device=dev) * 0.1
    v_c = torch.randn((B, H_KV, L + 16, D), dtype=torch.bfloat16, device=dev) * 0.1
    sinfo = build_cr64_summary(k_c[:, :, body_lo:body_hi, :], b_blk=b_blk, s_var=128, use_fp8_sum=use_fp8)
    scores_buf = torch.empty((B, H_KV, M), dtype=torch.float32, device=dev)
    w_mean = torch.full((QL,), 1.0 / QL, dtype=torch.float32, device=dev)
    w_anchor = torch.tensor([1.0] + [0.0] * (QL - 1), dtype=torch.float32, device=dev)
    dense_idx = torch.arange(0, M, device=dev, dtype=torch.int32).view(1, 1, -1).expand(B, H_KV, -1).contiguous()
    t_lens = torch.full((B,), L, dtype=torch.int32, device=dev)

    ns_dense = choose_n_split(B, H_KV, n_sms, min_blks_per_split=2, k_blocks=M)
    ns_sp = choose_n_split(B, H_KV, n_sms, min_blks_per_split=2, k_blocks=k_sel)
    ns_max = max(ns_dense, ns_sp)
    mid_o = torch.empty((B, H_KV, ns_max, QL, GQA, D), dtype=torch.float32, device=dev)
    mid_lse = torch.empty((B, H_KV, ns_max, QL, GQA), dtype=torch.float32, device=dev)

    def _dense_1l():
        _qwen_stage3_dynlen_gather_param_kernel[(ns_dense, B * H_KV)](
            q5, k_c, v_c, dense_idx, t_lens, mid_o, mid_lse, body_lo, body_hi, M, sm_scale,
            q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
            k_c.stride(0), k_c.stride(1), k_c.stride(2),
            dense_idx.stride(0), dense_idx.stride(1),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3), mid_o.stride(4),
            mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), mid_lse.stride(3),
            H_KV=H_KV, N_SPLIT=ns_dense, Q_LEN=QL, GQA=GQA, QG_PAD=qg_pad, D=D, B_BLK=b_blk, num_warps=4,
        )
        return merge_splits(mid_o[:, :, :ns_dense], mid_lse[:, :, :ns_dense])

    t_dense_all = time_cudagraph(lambda: [_dense_1l() for _ in range(n_layers)], warmup=2, reps=6)
    modes = [
        "aggq_raw_anchor",
        "ssv_repq_raw_mean",
        "fused_raw_maxg_anchor",
        "sampled_z_anchor",
        "calibrated_aggq_anchor",
        "calibrated_aggq_mean",
        "sampled_z_mean",
    ]
    res: dict[str, Any] = {
        "B": B, "L": L, "n_layers": n_layers, "M": M, "k_sel": k_sel,
        "use_fp8_sum": use_fp8, "dense_isolated_attn_ms": round(t_dense_all, 2), "modes": {},
    }
    for m in modes:
        def _s1_topk():
            for _ in range(n_layers):
                sc = score_stage1_fair(m, q5, sinfo, scores_buf, w_mean=w_mean, w_anchor=w_anchor, alpha=0.65)
                _ = torch.topk(sc, k=k_sel, dim=-1).indices.sort(dim=-1).values.to(torch.int32)

        def _full():
            for _ in range(n_layers):
                sc = score_stage1_fair(m, q5, sinfo, scores_buf, w_mean=w_mean, w_anchor=w_anchor, alpha=0.65)
                sel = torch.topk(sc, k=k_sel, dim=-1).indices.sort(dim=-1).values.to(torch.int32).contiguous()
                _qwen_stage3_dynlen_gather_param_kernel[(ns_sp, B * H_KV)](
                    q5, k_c, v_c, sel, t_lens, mid_o, mid_lse, body_lo, body_hi, k_sel, sm_scale,
                    q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                    k_c.stride(0), k_c.stride(1), k_c.stride(2),
                    sel.stride(0), sel.stride(1),
                    mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3), mid_o.stride(4),
                    mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), mid_lse.stride(3),
                    H_KV=H_KV, N_SPLIT=ns_sp, Q_LEN=QL, GQA=GQA, QG_PAD=qg_pad, D=D, B_BLK=b_blk, num_warps=4,
                )
                _ = merge_splits(mid_o[:, :, :ns_sp], mid_lse[:, :, :ns_sp])

        t_s1 = time_cudagraph(_s1_topk, warmup=2, reps=6)
        t_fl = time_cudagraph(_full, warmup=2, reps=6)
        res["modes"][m] = {
            "stage1_plus_topk_ms": round(t_s1, 2),
            "full_isolated_attn_ms": round(t_fl, 2),
            "speedup_vs_dense": round(t_dense_all / max(1e-6, t_fl), 2),
        }

    del q5, k_c, v_c, sinfo, scores_buf, mid_o, mid_lse
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--draft", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompts", type=str, required=True)
    ap.add_argument("--configs", type=str, default="B4_64K")
    ap.add_argument("--seeds", type=str, default="2026,2027,2028")
    ap.add_argument("--n-steps", type=int, default=12)
    ap.add_argument("--include-25pct", action="store_true")
    ap.add_argument("--paired-backfill", action="store_true", help="P0-3: run BOTH eager and cg backfill on all arms")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    import torch
    import triton
    from ee_qwen_param_verifier import (
        OnlineQwenParamEngine,
        load_qwen_pair,
        load_real_prompt_pool,
        measure_stream_bw,
        query_gpu_telemetry,
    )

    t0 = time.monotonic()
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    n_sms = props.multi_processor_count
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    stream_bw = measure_stream_bw(dev, gib=1.5, iters=30)
    gpu_tel = query_gpu_telemetry()
    print(f"=== [V51 P0-2 CROSS-HW] {props.name} | SM {props.major}.{props.minor} | {n_sms} SMs | {props.total_memory/1024**3:.2f} GiB | STREAM={stream_bw['stream_copy_gbs']} GB/s ===", flush=True)

    tok, target, draft = load_qwen_pair(args.target, args.draft, dev, yarn_128k=True)
    n_l = target.config.num_hidden_layers
    H_KV = target.config.num_key_value_heads
    GQA = target.config.num_attention_heads // H_KV
    D = target.config.hidden_size // target.config.num_attention_heads

    pool_txts, prompt_meta = load_real_prompt_pool(args.prompts, max_prompts=20)
    pool_ids = [tok.encode(t, add_special_tokens=True) for t in pool_txts]
    print(f"  Loaded {prompt_meta['n_prompts_loaded']} real prompts from {prompt_meta['path_name']} (sha256={prompt_meta['sha256_16']})", flush=True)

    cfg_map = {
        "B4_64K":   (4,  65536),
        "B8_64K":   (8,  65536),
        "B8_128K":  (8,  131072),
        "B12_128K": (12, 131072),
        "B16_128K": (16, 131072),
    }
    wanted = [x.strip() for x in args.configs.split(",") if x.strip() in cfg_map]

    out: dict[str, Any] = {
        "entry_id": "V51_P0_2_P0_3_CROSS_HW_CAL_AGGQ",
        "hardware": {
            "gpu_name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "sm_count": n_sms,
            "vram_gib": round(props.total_memory / (1024 ** 3), 2),
            "torch_version": torch.__version__,
            "triton_version": triton.__version__,
            "cuda_version": torch.version.cuda,
            "telemetry": gpu_tel,
            "stream_bw": stream_bw,
        },
        "target_model": Path(args.target).name,
        "draft_model": Path(args.draft).name,
        "prompt_meta": prompt_meta,
        "seeds": seeds,
        "n_steps": args.n_steps,
        "paired_backfill": bool(args.paired_backfill),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "isolated_stage1_attn": {},
        "online_e2e": {},
    }

    out_fp = Path(args.out)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    def save():
        out_fp.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    for tag in wanted:
        B, L = cfg_map[tag]
        print(f"\n--- Isolated Stage-1 & Full Attn: {tag} (B={B}, L={L}) ---", flush=True)
        out["isolated_stage1_attn"][tag] = _run_isolated_stage1_and_attn(dev, n_sms, n_l, H_KV, GQA, D, B, L, k_frac=0.125)
        save()

        print(f"\n--- Online 3-Seed E2E: {tag} (B={B}, L={L}, paired_backfill={args.paired_backfill}) ---", flush=True)
        torch.cuda.reset_peak_memory_stats(dev)
        eng = OnlineQwenParamEngine(target, draft, B=B, L_init=L, max_gen=(args.n_steps + 4) * 7, K=6, device=dev, n_sms=n_sms)
        eng.prefill_all(_make_batch_prompts(pool_ids, B, L), capture_graphs=True)

        k_062 = max(4, (L // 16 - 384) // 64)
        k_125 = max(4, (L // 8 - 384) // 64)
        k_250 = max(4, (L // 4 - 384) // 64)

        bf_modes = ["cg", "eager"] if args.paired_backfill else ["cg"]
        cfg_res: dict[str, Any] = {
            "B": B, "L": L, "M": eng.M, "k_062": k_062, "k_125": k_125, "k_250": k_250,
            "non_attn_ms": round(eng.non_attn_ms, 2), "by_backfill": {},
        }

        for bfm in bf_modes:
            arms = [
                ("Dense_BF16",                    "dense",                  eng.M),
                ("SSV_Merged_BF16TC_12.5%",       "ssv_merged_bf16tc",      k_125),
                ("SSV_RepQ_Raw_MeanG_12.5%",      "ssv_repq_raw_mean",      k_125),
                ("AggQ_Raw_Anchor_12.5%",         "aggq_raw_anchor",        k_125),
                ("Fused_Raw_MaxG_Anchor_12.5%",   "fused_raw_maxg_anchor",  k_125),
                ("SampledZ_MaxG_Anchor_12.5%",    "sampled_z_anchor",       k_125),
                ("Calibrated_AggQ_Anchor_12.5%",  "calibrated_aggq_anchor", k_125),
                ("SSV_Merged_BF16TC_6.25%",       "ssv_merged_bf16tc",      k_062),
                ("SSV_RepQ_Raw_MeanG_6.25%",      "ssv_repq_raw_mean",      k_062),
                ("AggQ_Raw_Anchor_6.25%",         "aggq_raw_anchor",        k_062),
                ("Fused_Raw_MaxG_Anchor_6.25%",   "fused_raw_maxg_anchor",  k_062),
                ("SampledZ_MaxG_Anchor_6.25%",    "sampled_z_anchor",       k_062),
                ("Calibrated_AggQ_Anchor_6.25%",  "calibrated_aggq_anchor", k_062),
            ]
            if args.include_25pct and bfm == "cg":
                arms.extend([
                    ("AggQ_Raw_Anchor_25.0%",         "aggq_raw_anchor",        k_250),
                    ("Calibrated_AggQ_Anchor_25.0%",  "calibrated_aggq_anchor", k_250),
                    ("SSV_RepQ_Raw_MeanG_25.0%",      "ssv_repq_raw_mean",      k_250),
                ])
            bf_arms = {}
            for lbl, mode, k_val in arms:
                per_seed = []
                for sd in seeds:
                    r = eng.run_online_spec_episode(
                        mode=mode, k_per_layer=[k_val] * n_l, n_steps=args.n_steps, warmup_steps=2,
                        temp=0.7, top_p=0.95, seed=sd, backfill_mode=bfm,
                    )
                    if mode == "ssv_merged_bf16tc" and r["u_trunc_events"] > 0:
                        raise RuntimeError(f"SSV truncation in {tag}/{bfm}/{lbl}: {r['u_trunc_events']}")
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
                bf_arms[lbl] = {
                    "mode": mode, "k_sel": k_val, "backfill_mode": bfm,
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
                    f"  [{tag} bf={bfm:5s}] {lbl:30s}: TPS={tps_m:6.1f}±{tps_s:4.1f} | Acc={acc_m:5.2f}% | "
                    f"Step={st_m:6.2f}ms (Attn={ad_m:5.2f}, BF={bf_m:5.2f}) | Read={read_m:5.2f}G | U={ux_m:.2f}x | Peak={peak_v:.1f}G",
                    flush=True,
                )
            cfg_res["by_backfill"][bfm] = bf_arms
            out["online_e2e"][tag] = cfg_res
            save()

        del eng
        gc.collect()
        torch.cuda.empty_cache()

    out["wall_sec"] = round(time.monotonic() - t0, 1)
    save()
    print(f"\n[DONE V51 P0-2 CROSS-HW in {out['wall_sec']}s] -> {out_fp}", flush=True)


if __name__ == "__main__":
    main()
