"""
Phase B10 Suite 6 — Pre-Submission Audit Suite (All 3 GPUs: GB10, RTX PRO 6000, A100-SXM4-80GB)

Addresses all 4 high-priority reviewer audit items in one clean, CUDA-Graphed pass:
  - Audit 1: Fine-grained batch crossover B in {1, 2, 3, 4, 8, 16} x 64K + 16x128K, PLUS
             same-GPU FP8 E4M3 vs BF16 summary single-variable ablation (on SM>=8.9 GPUs)
             to isolate pure FP8 savings vs SM-count/architecture differences.
  - Audit 2: SSV-Merged fairness audit decomposing:
             (i) FP32-bmm scoring + gather, (ii) BF16 Tensor-Core scoring + gather, and
             (iii) 0.00ms-selection Gather-Only physical DRAM floor vs Ours full pipeline.
  - Audit 3: 3-seed repeats (seeds 2026, 2027, 2028; mean +/- std) of genuine online
             multi-step Qwen2.5-3B + 0.5B E2E with BF16-TC SSV-Merged, including
             A100's previously missing 128K online configs (B8x128K, B12x128K) and
             PRO 6000 / GB10 16x64K & 16x128K (resolving Anchor vs Mean across 3 seeds).
  - Audit 4: Server-GPU quality & counterfactual causality verification:
             (i) Exact B10-2 Live 6.25% Needle (N=12: 6x32K + 6x64K) across Dense,
                 SSV-Merged, Vanilla Quest, Ours CR64+Z+Anchor, Ours CR64+Z+Mean;
             (ii) Counterfactual Slot-0 future-draft causality audit (N=6 real 32K/64K
                 prompts, K=6, realistic D1 vs D2 & adversarial D_adv) verifying
                 Anchor == 0.00000 TV drift on server GPUs (FP8 & BF16 summaries).
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

# Reuse verified kernels and helpers directly from run_colab_h100_cross_hw_e2e.py
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import run_colab_h100_cross_hw_e2e as base  # noqa: E402


def _mean_std(vals: list[float]) -> dict:
    if not vals:
        return {"mean": 0.0, "std": 0.0, "values": []}
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {"mean": round(m, 2), "std": round(s, 2), "values": [round(v, 2) for v in vals]}


# ==============================================================================
# AUDIT 1 & 2: Fine-Grained B={1,2,3,4,8,16} Crossover + SSV Fairness + FP8/BF16
# ==============================================================================
@torch.no_grad()
def run_audit12_crossover_ssv_fp8(dev: torch.device, n_sms: int, vram_gib: float, smoke: bool = False) -> dict:
    QL, H_KV, GQA, D, B_BLK = 7, 2, 8, 128, 64
    sm_scale = 1.0 / math.sqrt(D)
    w_mean = torch.full((QL,), 1.0 / QL, dtype=torch.float32, device=dev)
    props = torch.cuda.get_device_properties(dev)
    hw_has_fp8 = (props.major > 8) or (props.major == 8 and props.minor >= 9)
    default_sum_dtype = torch.float8_e4m3fn if hw_has_fp8 else torch.bfloat16

    if smoke:
        cfgs = [("B1_4K", 1, 4096), ("B2_4K", 2, 4096), ("B4_4K", 4, 4096)]
    else:
        cfgs = [
            ("B1_64K",    1,  65536),
            ("B2_64K",    2,  65536),
            ("B3_64K",    3,  65536),
            ("B4_64K",    4,  65536),
            ("B8_64K",    8,  65536),
            ("B16_64K",  16,  65536),
            ("B16_128K", 16, 131072),
        ]

    crossover = {}
    fp8_vs_bf16_ablation = {}

    def _bench_one(tag: str, B: int, L: int, sum_dtype: torch.dtype, run_ssv_fairness: bool = True) -> dict:
        bytes_1l = B * 2 * 2 * (L + QL) * D * 2
        max_kv_bytes = int(min(24.0, vram_gib * 0.45) * (1024 ** 3))
        n_banks = max(1, min(36, int((512 * 1024 ** 2) // max(1, bytes_1l)) + 1))
        if n_banks * bytes_1l > max_kv_bytes:
            n_banks = max(1, max_kv_bytes // max(1, bytes_1l))

        M = (L - 384) // B_BLK
        body_lo = 128
        body_hi = body_lo + M * B_BLK
        k_125 = max(4, (L // 8 - 384) // B_BLK)
        k_062 = max(4, (L // 16 - 384) // B_BLK)

        ks = [torch.randn((B, H_KV, L + QL, D), dtype=torch.bfloat16, device=dev) * 0.2 for _ in range(n_banks)]
        vs = [torch.randn((B, H_KV, L + QL, D), dtype=torch.bfloat16, device=dev) * 0.2 for _ in range(n_banks)]
        q5 = torch.randn((B, H_KV, QL, GQA, D), dtype=torch.bfloat16, device=dev) * 0.2
        lprev = torch.full((B,), L, dtype=torch.int32, device=dev)
        dense_idx = torch.arange(0, M, dtype=torch.int32, device=dev).view(1, 1, -1).expand(B, H_KV, -1).contiguous()
        idx_sub = torch.linspace(0, M - 1, 128, device=dev).long()
        sums = []
        for bi in range(n_banks):
            kb = ks[bi][:, :, body_lo:body_hi, :].view(B, H_KV, M, B_BLK, D).float()
            km = kb.mean(dim=3)
            krad = (kb - km.unsqueeze(3)).abs().amax(dim=3)
            u = torch.cat([km, krad], dim=-1)
            um = u.mean(dim=2)
            sums.append({
                "sa": km.to(sum_dtype).contiguous(),
                "sb": krad.to(sum_dtype).contiguous(),
                "sa_bf": km.to(torch.bfloat16).contiguous(),
                "sb_bf": krad.to(torch.bfloat16).contiguous(),
                "uma": um[:, :, :D].contiguous(),
                "umb": um[:, :, D:].contiguous(),
                "u_sub": (u[:, :, idx_sub, :] - um.unsqueeze(2)).to(torch.bfloat16).contiguous(),
            })

        ns_dense = base.choose_n_split(B, H_KV, n_sms, min_blks_per_split=4, k_blocks=M)
        ns_sp125 = base.choose_n_split(B, H_KV, n_sms, min_blks_per_split=2, k_blocks=k_125)
        ns_sp062 = base.choose_n_split(B, H_KV, n_sms, min_blks_per_split=2, k_blocks=k_062)
        u_3x = min(M, int(round(k_125 * 3.01)))
        ns_ssvm = base.choose_n_split(B, H_KV, n_sms, min_blks_per_split=2, k_blocks=u_3x)
        ns_max = max(ns_dense, ns_sp125, ns_sp062, ns_ssvm)
        mid_o = torch.empty((B, H_KV, ns_max, QL, GQA, D), dtype=torch.float32, device=dev)
        mid_lse = torch.empty((B, H_KV, ns_max, QL, GQA), dtype=torch.float32, device=dev)
        scores_buf = torch.empty((B, H_KV, M), dtype=torch.float32, device=dev)
        u_idx_3x = torch.arange(0, u_3x, dtype=torch.int32, device=dev).view(1, 1, -1).expand(B, H_KV, -1).contiguous()
        u_msk_3x = torch.full((B, H_KV, u_3x), (1 << (QL * GQA)) - 1, dtype=torch.int64, device=dev)
        u_len_3x = torch.full((B, H_KV), u_3x, dtype=torch.int32, device=dev)
        pool = torch.cuda.graph_pool_handle()

        def _dense_1l(bi):
            base._qwen_stage3_dynlen_gather_kernel[(ns_dense, B * H_KV)](
                q5, ks[bi], vs[bi], dense_idx, lprev,
                mid_o, mid_lse, body_lo, body_hi, M, sm_scale,
                q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                ks[bi].stride(0), ks[bi].stride(1), ks[bi].stride(2),
                dense_idx.stride(0), dense_idx.stride(1),
                mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3), mid_o.stride(4),
                mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), mid_lse.stride(3),
                H_KV=H_KV, N_SPLIT=ns_dense, Q_LEN=QL, GQA=GQA, D=D, B_BLK=B_BLK, num_warps=4,
            )
            return base.merge_splits(mid_o[:, :, :ns_dense], mid_lse[:, :, :ns_dense])

        def _stage1_1l(bi):
            qf = q5.reshape(B * H_KV, QL * GQA, D).float()
            v_q = torch.cat([qf, 0.65 * qf.abs()], dim=-1)
            us = sums[bi]["u_sub"].view(B * H_KV, 128, 2 * D)
            proj = torch.bmm(v_q.to(torch.bfloat16), us.transpose(1, 2)).float()
            inv_std = proj.square().mean(dim=-1).clamp_min(1e-10).rsqrt()
            v_cal = (v_q * inv_std.unsqueeze(-1)).to(torch.bfloat16)
            qa = v_cal[:, :, :D].view(B, H_KV, QL * GQA, D).contiguous()
            qb = v_cal[:, :, D:].view(B, H_KV, QL * GQA, D).contiguous()
            base._qwen_stage1_score_pool_kernel[(triton.cdiv(M, 64), B * H_KV)](
                qa, qb, sums[bi]["uma"], sums[bi]["umb"], sums[bi]["sa"], sums[bi]["sb"], w_mean, scores_buf,
                B, M, qa.stride(0), qa.stride(1), qa.stride(2),
                sums[bi]["sa"].stride(0), sums[bi]["sa"].stride(1), sums[bi]["sa"].stride(2),
                scores_buf.stride(0), scores_buf.stride(1),
                H_KV=H_KV, Q_LEN=QL, GQA=GQA, D=D, BLOCK_M=64, HAS_B=True, num_warps=4,
            )

        def _ours_1l(bi, k_sel, ns_use):
            _stage1_1l(bi)
            sel_idx = torch.topk(scores_buf, k=k_sel, dim=-1).indices.sort(dim=-1).values.to(torch.int32).contiguous()
            base._qwen_stage3_dynlen_gather_kernel[(ns_use, B * H_KV)](
                q5, ks[bi], vs[bi], sel_idx, lprev,
                mid_o, mid_lse, body_lo, body_hi, k_sel, sm_scale,
                q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                ks[bi].stride(0), ks[bi].stride(1), ks[bi].stride(2),
                sel_idx.stride(0), sel_idx.stride(1),
                mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3), mid_o.stride(4),
                mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), mid_lse.stride(3),
                H_KV=H_KV, N_SPLIT=ns_use, Q_LEN=QL, GQA=GQA, D=D, B_BLK=B_BLK, num_warps=4,
            )
            return base.merge_splits(mid_o[:, :, :ns_use], mid_lse[:, :, :ns_use])

        def _ssv_gather_1l(bi):
            base._qwen_ssv_merged_masked_gather_kernel[(ns_ssvm, B * H_KV)](
                q5, ks[bi], vs[bi], u_idx_3x, u_msk_3x, u_len_3x, lprev,
                mid_o, mid_lse, body_lo, body_hi, u_3x, sm_scale,
                q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                ks[bi].stride(0), ks[bi].stride(1), ks[bi].stride(2),
                u_idx_3x.stride(0), u_idx_3x.stride(1),
                mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3), mid_o.stride(4),
                mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), mid_lse.stride(3),
                H_KV=H_KV, N_SPLIT=ns_ssvm, Q_LEN=QL, GQA=GQA, D=D, B_BLK=B_BLK, num_warps=4,
            )
            return base.merge_splits(mid_o[:, :, :ns_ssvm], mid_lse[:, :, :ns_ssvm])

        def _ssv_bf16tc_1l(bi):
            q_bf = q5.reshape(B * H_KV, QL * GQA, D)
            sa_bf = sums[bi]["sa_bf"].reshape(B * H_KV, M, D)
            sb_bf = sums[bi]["sb_bf"].reshape(B * H_KV, M, D)
            sc = torch.bmm(q_bf, sa_bf.transpose(1, 2)).float() + 0.65 * torch.bmm(q_bf.abs(), sb_bf.transpose(1, 2)).float()
            _ = torch.topk(sc, k=k_125, dim=-1).indices
            return _ssv_gather_1l(bi)

        def _ssv_fp32_1l(bi):
            qf = q5.reshape(B * H_KV, QL * GQA, D).float()
            sa_f = sums[bi]["sa"].reshape(B * H_KV, M, D).float()
            sb_f = sums[bi]["sb"].reshape(B * H_KV, M, D).float()
            sc = torch.bmm(qf, sa_f.transpose(1, 2)) + 0.65 * torch.bmm(qf.abs(), sb_f.transpose(1, 2))
            _ = torch.topk(sc, k=k_125, dim=-1).indices
            return _ssv_gather_1l(bi)

        t_dense = base.time_cudagraph(lambda: [_dense_1l(li % n_banks) for li in range(36)], pool=pool)
        t_s1 = base.time_cudagraph(lambda: [_stage1_1l(li % n_banks) for li in range(36)], pool=pool)
        t_o12 = base.time_cudagraph(lambda: [_ours_1l(li % n_banks, k_125, ns_sp125) for li in range(36)], pool=pool)
        t_o06 = base.time_cudagraph(lambda: [_ours_1l(li % n_banks, k_062, ns_sp062) for li in range(36)], pool=pool)

        rec = {
            "B": B, "L": L, "summary_dtype": str(sum_dtype),
            "dense_36l_ms": round(t_dense, 2),
            "stage1_36l_ms": round(t_s1, 2),
            "ours_12.5%_36l_ms": round(t_o12, 2),
            "ours_6.25%_36l_ms": round(t_o06, 2),
            "speedup_12.5%_vs_dense": round(t_dense / max(0.01, t_o12), 2),
            "speedup_6.25%_vs_dense": round(t_dense / max(0.01, t_o06), 2),
        }
        if run_ssv_fairness:
            t_ssv_g = base.time_cudagraph(lambda: [_ssv_gather_1l(li % n_banks) for li in range(36)], pool=pool)
            t_ssv_bf = base.time_cudagraph(lambda: [_ssv_bf16tc_1l(li % n_banks) for li in range(36)], pool=pool)
            t_ssv_f32 = base.time_cudagraph(lambda: [_ssv_fp32_1l(li % n_banks) for li in range(36)], pool=pool)
            rec.update({
                "ssv_gather_only_floor_ms": round(t_ssv_g, 2),
                "ssv_bf16tc_full_ms": round(t_ssv_bf, 2),
                "ssv_fp32_full_ms": round(t_ssv_f32, 2),
                "ours12.5_vs_ssv_gather_floor_x": round(t_ssv_g / max(0.01, t_o12), 2),
                "ours6.25_vs_ssv_gather_floor_x": round(t_ssv_g / max(0.01, t_o06), 2),
                "ours12.5_vs_ssv_bf16tc_x": round(t_ssv_bf / max(0.01, t_o12), 2),
                "ours6.25_vs_ssv_bf16tc_x": round(t_ssv_bf / max(0.01, t_o06), 2),
            })

        del ks, vs, sums, mid_o, mid_lse, scores_buf
        gc.collect()
        torch.cuda.empty_cache()
        return rec

    for tag, B, L in cfgs:
        r = _bench_one(tag, B, L, default_sum_dtype, run_ssv_fairness=True)
        crossover[tag] = r
        print(
            f"  [AUDIT1/2 {tag:8s} {str(default_sum_dtype).split('.')[-1]:13s}] "
            f"Dn={r['dense_36l_ms']:5.2f}ms | SSV(GFloor={r['ssv_gather_only_floor_ms']:5.2f}, BF16TC={r['ssv_bf16tc_full_ms']:5.2f}, FP32={r['ssv_fp32_full_ms']:5.2f}) | "
            f"O12.5={r['ours_12.5%_36l_ms']:5.2f}ms ({r['speedup_12.5%_vs_dense']:.2f}x Dn, {r['ours12.5_vs_ssv_gather_floor_x']:.2f}x GFloor) | "
            f"O6.25={r['ours_6.25%_36l_ms']:5.2f}ms ({r['speedup_6.25%_vs_dense']:.2f}x Dn, {r['ours6.25_vs_ssv_gather_floor_x']:.2f}x GFloor) | S1={r['stage1_36l_ms']:.2f}ms",
            flush=True,
        )

    if hw_has_fp8:
        print("\n  --- Same-GPU FP8 E4M3 vs BF16 Summary Single-Variable Ablation ---", flush=True)
        ab_cfgs = [("B4_4K", 4, 4096)] if smoke else [("B16_64K", 16, 65536), ("B16_128K", 16, 131072)]
        for tag, B, L in ab_cfgs:
            r_fp8 = crossover[tag]
            r_bf16 = _bench_one(tag, B, L, torch.bfloat16, run_ssv_fairness=False)
            fp8_vs_bf16_ablation[tag] = {
                "fp8_stage1_ms": r_fp8["stage1_36l_ms"],
                "bf16_stage1_ms": r_bf16["stage1_36l_ms"],
                "fp8_stage1_speedup_x": round(r_bf16["stage1_36l_ms"] / max(0.01, r_fp8["stage1_36l_ms"]), 2),
                "fp8_ours12.5_ms": r_fp8["ours_12.5%_36l_ms"],
                "bf16_ours12.5_ms": r_bf16["ours_12.5%_36l_ms"],
                "fp8_ours6.25_ms": r_fp8["ours_6.25%_36l_ms"],
                "bf16_ours6.25_ms": r_bf16["ours_6.25%_36l_ms"],
            }
            ab = fp8_vs_bf16_ablation[tag]
            print(
                f"    [FP8 vs BF16 {tag:8s}] Stage-1: FP8={ab['fp8_stage1_ms']:.2f}ms vs BF16={ab['bf16_stage1_ms']:.2f}ms ({ab['fp8_stage1_speedup_x']:.2f}x) | "
                f"Ours12.5: {ab['fp8_ours12.5_ms']:.2f} vs {ab['bf16_ours12.5_ms']:.2f}ms | Ours6.25: {ab['fp8_ours6.25_ms']:.2f} vs {ab['bf16_ours6.25_ms']:.2f}ms",
                flush=True,
            )

    return {
        "fine_grained_crossover_and_ssv_fairness": crossover,
        "same_gpu_fp8_vs_bf16_summary_ablation": fp8_vs_bf16_ablation,
    }


# ==============================================================================
# SUBCLASS OnlineQwenCUDAGraphEngine: BF16-TC SSV-Merged + Multi-Seed Support
# ==============================================================================
class AuditOnlineEngine(base.OnlineQwenCUDAGraphEngine):
    """Upgrades SSV-Merged scoring to BF16 Tensor Cores (zero FP32 handicap!) and adds multi-seed episode helper."""

    @torch.no_grad()
    def prefill_all(self, prompt_ids_list: list[list[int]], build_quest: bool = False):
        super().prefill_all(prompt_ids_list)
        # Also keep BF16 copies of sa/sb for fair BF16-TC SSV-Merged, and optional Quest summaries for Needle
        for li in range(self.n_layers):
            self.sum_cr[li]["sa_bf"] = self.sum_cr[li]["sa"].to(torch.bfloat16).contiguous()
            self.sum_cr[li]["sb_bf"] = self.sum_cr[li]["sb"].to(torch.bfloat16).contiguous()
        if build_quest:
            self.sum_quest = []
            sum_dtype = torch.float8_e4m3fn if self.use_fp8_sum else torch.bfloat16
            for li in range(self.n_layers):
                kb = self.k_caches[li][:, :, self.body_lo : self.body_hi, :].view(self.B, 2, self.M, self.b_blk, 128).float()
                kmin = kb.amin(dim=3)
                kmax = kb.amax(dim=3)
                self.sum_quest.append({
                    "sa": kmin.to(sum_dtype).contiguous(),
                    "sb": kmax.to(sum_dtype).contiguous(),
                    "zero_um": torch.zeros((self.B, 2, 128), dtype=torch.float32, device=self.dev),
                })

    @torch.no_grad()
    def _build_verify_graph(self, *, mode: str, k_per_layer: list[int]) -> torch.cuda.CUDAGraph:
        if mode != "ssv_merged_bf16tc":
            return super()._build_verify_graph(mode=mode, k_per_layer=k_per_layer)

        # Fair BF16 Tensor-Core SSV-Merged (no FP32 matmul handicap!)
        B, QL = self.B, self.QL
        b_idx = self.cg_b_idx_2d
        self.cg_t_ids.fill_(100)
        self.cg_t_lens.fill_(self.L_init)
        ns_list, ucap_list = [], []
        for li in range(self.n_layers):
            k_sel = min(int(k_per_layer[li]), self.M)
            u_cap = min(self.M, max(k_sel * 9, k_sel + 64))
            ns_list.append(min(self.n_split_max, base.choose_n_split(B, 2, self.n_sms, min_blks_per_split=2, k_blocks=min(self.M, int(k_sel * 3)))))
            ucap_list.append(u_cap)

        def _body():
            self.cg_u_sum.zero_()
            self.cg_u_max.zero_()
            self.cg_u_trunc.zero_()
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
                u_cap = ucap_list[li]
                q_bf = q5.reshape(B * 2, QL * 8, 128)
                sa_bf = sinfo["sa_bf"].reshape(B * 2, self.M, 128)
                sb_bf = sinfo["sb_bf"].reshape(B * 2, self.M, 128)
                sc = torch.bmm(q_bf, sa_bf.transpose(1, 2)).float() + 0.65 * torch.bmm(q_bf.abs(), sb_bf.transpose(1, 2)).float()
                top_qg = torch.topk(sc, k=k_sel, dim=-1).indices
                bit_grid = torch.zeros((B * 2, self.M), dtype=torch.int64, device=self.dev)
                bits_exp = self.qg_bits.view(1, QL * 8, 1).expand(B * 2, QL * 8, k_sel)
                bit_grid.scatter_add_(1, top_qg.reshape(B * 2, -1), bits_exp.reshape(B * 2, -1))
                in_union = bit_grid != 0
                u_lens = in_union.sum(dim=1).to(torch.int32)
                self.cg_u_sum.add_(u_lens.float().mean() / float(max(1, k_sel)))
                torch.maximum(self.cg_u_max, u_lens.amax(), out=self.cg_u_max)
                self.cg_u_trunc.add_((u_lens > u_cap).sum())
                order = (~in_union).to(torch.int8).argsort(dim=1, stable=True)[:, :u_cap]
                u_idx = order.to(torch.int32).view(B, 2, u_cap).contiguous()
                u_msk = bit_grid.gather(1, order).view(B, 2, u_cap).contiguous()
                u_len_2d = u_lens.view(B, 2).contiguous()
                base._qwen_ssv_merged_masked_gather_kernel[(ns_use, B * 2)](
                    q5, self.k_caches[li], self.v_caches[li], u_idx, u_msk, u_len_2d, self.cg_t_lens,
                    self.mid_o, self.mid_lse, self.body_lo, self.body_hi, u_cap, self.sm_scale,
                    q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                    self.k_caches[li].stride(0), self.k_caches[li].stride(1), self.k_caches[li].stride(2),
                    u_idx.stride(0), u_idx.stride(1),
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
    def run_multiseed_arm(self, *, mode: str, k_per_layer: list[int], seeds: list[int], n_steps: int, warmup_steps: int = 2, temp: float = 0.7, top_p: float = 0.95, backfill_all_accept: bool = True) -> dict:
        """Captures ONE verify graph and replays all seeds cleanly with KV tail resets and n_acc==K draft backfill."""
        B, K = self.B, self.K
        v_graph = self._build_verify_graph(mode=mode, k_per_layer=k_per_layer)
        u_cap_used = min(self.M, max(int(k_per_layer[0]) * 9, int(k_per_layer[0]) + 64))
        per_seed = []
        for si, sd in enumerate(seeds):
            w_st = warmup_steps if si == 0 else 1
            self._reset_episode_kv_tail()
            gen = torch.Generator(device=self.dev).manual_seed(sd)
            t_lens = torch.full((B,), self.L_init, dtype=torch.int32, device=self.dev)
            d_lens = torch.full((B,), self.D_win, dtype=torch.int32, device=self.dev)
            anchors = self.init_anchors.clone()
            tot_prop = tot_acc = tot_com = tot_all_acc = 0
            u_max_obs = 0
            u_trunc_obs = 0
            dr_l, vf_l, st_l, ux_l = [], [], [], []
            e0, e1, e2, e3 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

            for st in range(w_st + n_steps):
                if st == w_st:
                    self._reset_episode_kv_tail()
                    t_lens.fill_(self.L_init)
                    d_lens.fill_(self.D_win)
                    anchors = self.init_anchors.clone()
                    gen = torch.Generator(device=self.dev).manual_seed(sd)
                    tot_prop = tot_acc = tot_com = tot_all_acc = 0
                    u_max_obs = 0
                    u_trunc_obs = 0
                    dr_l.clear(); vf_l.clear(); st_l.clear(); ux_l.clear()

                torch.cuda.synchronize()
                e0.record()
                draft_ids, draft_probs = self._draft_step_k_cg(anchors, d_lens, temp, top_p, gen)
                e1.record()
                self.cg_t_ids[:, 0].copy_(anchors)
                self.cg_t_ids[:, 1:].copy_(draft_ids)
                self.cg_t_lens.copy_(t_lens)
                v_graph.replay()
                e2.record()

                p_all = base.filter_top_p(self.cg_t_logits, temp=temp, top_p=top_p)
                u_rand = torch.rand((B, K), generator=gen, device=self.dev)
                p_d = p_all[:, :K, :].gather(-1, draft_ids.unsqueeze(-1)).squeeze(-1)
                q_d = draft_probs.gather(-1, draft_ids.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
                acc_mask = (u_rand < (p_d / q_d).clamp_max(1.0)).cpu().tolist()
                next_anchors = torch.empty((B,), dtype=torch.long, device=self.dev)
                step_acc = step_com = 0
                commits_host = []
                all_acc_lanes = []
                for b in range(B):
                    n_acc = 0
                    for j in range(K):
                        if acc_mask[b][j]:
                            n_acc += 1
                        else:
                            break
                    if n_acc < K:
                        res = (p_all[b, n_acc] - draft_probs[b, n_acc]).clamp_min(0.0)
                        rs = float(res.sum().item())
                        res = res / rs if rs > 1e-12 else p_all[b, n_acc]
                        bonus = torch.multinomial(res, 1, generator=gen)[0]
                    else:
                        all_acc_lanes.append(b)
                        bonus = torch.multinomial(p_all[b, K], 1, generator=gen)[0]
                    next_anchors[b] = bonus
                    commits_host.append(n_acc + 1)
                    step_acc += n_acc
                    step_com += (n_acc + 1)
                if backfill_all_accept and all_acc_lanes:
                    self._draft_backfill_all_accept(all_acc_lanes, draft_ids[:, K - 1], d_lens + K)
                c_t = torch.tensor(commits_host, dtype=torch.int32, device=self.dev)
                t_lens.add_(c_t)
                d_lens.add_(c_t)
                anchors = next_anchors
                e3.record()
                torch.cuda.synchronize()

                if st >= w_st:
                    tot_prop += B * K
                    tot_acc += step_acc
                    tot_com += step_com
                    tot_all_acc += len(all_acc_lanes)
                    dr_l.append(e0.elapsed_time(e1))
                    vf_l.append(e1.elapsed_time(e2))
                    st_l.append(e0.elapsed_time(e3))
                    ux_l.append(float(self.cg_u_sum.item()) / self.n_layers if "ssv_merged" in mode else 1.0)
                    if "ssv_merged" in mode:
                        u_max_obs = max(u_max_obs, int(self.cg_u_max.item()))
                        u_trunc_obs += int(self.cg_u_trunc.item())

            wall_s = sum(st_l) / 1000.0
            mean_st = statistics.mean(st_l)
            mean_vf = statistics.mean(vf_l)
            mean_at = max(0.05, mean_vf - self.non_attn_36l_ms)
            per_seed.append({
                "seed": sd,
                "real_e2e_tps": round(tot_com / max(1e-9, wall_s), 1),
                "step_ms": round(mean_st, 2),
                "attn_36l_ms": round(mean_at, 2),
                "draft_k6_ms": round(statistics.mean(dr_l), 2),
                "draft_accept_rate_pct": round(100.0 * tot_acc / max(1, tot_prop), 2),
                "real_tok_per_verify": round(tot_com / float(n_steps * B), 3),
                "empirical_union_x": round(statistics.mean(ux_l), 3),
                "u_max_actual": u_max_obs,
                "u_cap_used": u_cap_used if "ssv_merged" in mode else 0,
                "u_trunc_events": u_trunc_obs,
                "u_total_instances": (n_steps * self.n_layers * B * 2) if "ssv_merged" in mode else 0,
                "all_accept_lane_steps": tot_all_acc,
                "all_accept_rate_pct": round(100.0 * tot_all_acc / max(1, B * n_steps), 2),
                "backfill_all_accept": bool(backfill_all_accept),
            })

        v_graph.reset()
        del v_graph
        gc.collect()
        torch.cuda.empty_cache()

        return {
            "real_e2e_tps": _mean_std([x["real_e2e_tps"] for x in per_seed]),
            "step_ms": _mean_std([x["step_ms"] for x in per_seed]),
            "attn_36l_ms": _mean_std([x["attn_36l_ms"] for x in per_seed]),
            "draft_accept_rate_pct": _mean_std([x["draft_accept_rate_pct"] for x in per_seed]),
            "empirical_union_x": _mean_std([x["empirical_union_x"] for x in per_seed]),
            "u_max_actual": max(x["u_max_actual"] for x in per_seed),
            "u_cap_used": per_seed[0]["u_cap_used"] if per_seed else 0,
            "u_trunc_events": sum(x["u_trunc_events"] for x in per_seed),
            "u_total_instances": sum(x["u_total_instances"] for x in per_seed),
            "all_accept_rate_pct": _mean_std([x["all_accept_rate_pct"] for x in per_seed]),
            "backfill_all_accept": bool(backfill_all_accept),
            "non_attn_36l_ms": round(self.non_attn_36l_ms, 2),
            "per_seed": per_seed,
        }

    @torch.no_grad()
    def eager_verify_step_logits(self, token_ids: torch.Tensor, l_prev: int, mode: str, k_sel: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Eager 36L forward (B=1) returning [1, QL, V] FP32 logits & per-layer selected block sets for Audit 4."""
        B, QL = 1, self.QL
        pos = torch.arange(l_prev, l_prev + QL, dtype=torch.long, device=self.dev).unsqueeze(0)
        lprev_t = torch.full((1,), l_prev, dtype=torch.int32, device=self.dev)
        h = self.target.model.embed_tokens(token_ids)
        cos, sin = self.target.model.rotary_emb(h, pos)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        sel_sets = []
        for li, layer in enumerate(self.target.model.layers):
            resid = h
            hn = layer.input_layernorm(h)
            sa = layer.self_attn
            q = sa.q_proj(hn).view(1, QL, 16, 128).transpose(1, 2)
            k = sa.k_proj(hn).view(1, QL, 2, 128).transpose(1, 2)
            v = sa.v_proj(hn).view(1, QL, 2, 128).transpose(1, 2)
            q, k = base.apply_rope(q, k, cos, sin)
            self.k_caches[li][0, :, l_prev : l_prev + QL, :].copy_(k[0])
            self.v_caches[li][0, :, l_prev : l_prev + QL, :].copy_(v[0])
            q5 = q.view(1, 2, 8, QL, 128).permute(0, 1, 3, 2, 4).contiguous()
            ns_use = min(self.n_split_max, base.choose_n_split(1, 2, self.n_sms, min_blks_per_split=2, k_blocks=(self.M if mode == "dense" else k_sel)))

            if mode == "dense" or k_sel >= self.M:
                sel_idx = self.dense_idx
                base._qwen_stage3_dynlen_gather_kernel[(ns_use, 2)](
                    q5, self.k_caches[li], self.v_caches[li], sel_idx, lprev_t,
                    self.mid_o, self.mid_lse, self.body_lo, self.body_hi, self.M, self.sm_scale,
                    q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                    self.k_caches[li].stride(0), self.k_caches[li].stride(1), self.k_caches[li].stride(2),
                    sel_idx.stride(0), sel_idx.stride(1),
                    self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3), self.mid_o.stride(4),
                    self.mid_lse.stride(0), self.mid_lse.stride(1), self.mid_lse.stride(2), self.mid_lse.stride(3),
                    H_KV=2, N_SPLIT=ns_use, Q_LEN=QL, GQA=8, D=128, B_BLK=64, num_warps=4,
                )
                ao5 = base.merge_splits(self.mid_o[:, :, :ns_use], self.mid_lse[:, :, :ns_use])
                sel_sets.append(None)
            elif mode == "ssv_merged_bf16tc":
                sinfo = self.sum_cr[li]
                q_bf = q5.reshape(2, QL * 8, 128)
                sa_bf = sinfo["sa_bf"].reshape(2, self.M, 128)
                sb_bf = sinfo["sb_bf"].reshape(2, self.M, 128)
                sc = torch.bmm(q_bf, sa_bf.transpose(1, 2)).float() + 0.65 * torch.bmm(q_bf.abs(), sb_bf.transpose(1, 2)).float()
                top_qg = torch.topk(sc, k=k_sel, dim=-1).indices
                bit_grid = torch.zeros((2, self.M), dtype=torch.int64, device=self.dev)
                bits_exp = self.qg_bits.view(1, QL * 8, 1).expand(2, QL * 8, k_sel)
                bit_grid.scatter_add_(1, top_qg.reshape(2, -1), bits_exp.reshape(2, -1))
                in_union = bit_grid != 0
                u_lens = in_union.sum(dim=1).to(torch.int32)
                u_cap = int(max(k_sel, int(u_lens.max().item())))
                order = (~in_union).to(torch.int8).argsort(dim=1, stable=True)[:, :u_cap]
                u_idx = order.to(torch.int32).view(1, 2, u_cap).contiguous()
                u_msk = bit_grid.gather(1, order).view(1, 2, u_cap).contiguous()
                u_len_2d = u_lens.view(1, 2).contiguous()
                ns_u = min(self.n_split_max, base.choose_n_split(1, 2, self.n_sms, min_blks_per_split=2, k_blocks=u_cap))
                base._qwen_ssv_merged_masked_gather_kernel[(ns_u, 2)](
                    q5, self.k_caches[li], self.v_caches[li], u_idx, u_msk, u_len_2d, lprev_t,
                    self.mid_o, self.mid_lse, self.body_lo, self.body_hi, u_cap, self.sm_scale,
                    q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                    self.k_caches[li].stride(0), self.k_caches[li].stride(1), self.k_caches[li].stride(2),
                    u_idx.stride(0), u_idx.stride(1),
                    self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3), self.mid_o.stride(4),
                    self.mid_lse.stride(0), self.mid_lse.stride(1), self.mid_lse.stride(2), self.mid_lse.stride(3),
                    H_KV=2, N_SPLIT=ns_u, Q_LEN=QL, GQA=8, D=128, B_BLK=64, num_warps=4,
                )
                ao5 = base.merge_splits(self.mid_o[:, :, :ns_u], self.mid_lse[:, :, :ns_u])
                sel_sets.append(None)
            elif mode == "quest_cos_anchor":
                sinfo = self.sum_quest[li]
                qf = q5.reshape(2, QL * 8, 128).float()
                inv_std = qf.norm(dim=-1).clamp_min(1e-6).reciprocal()
                qa = (torch.clamp(qf, max=0.0) * inv_std.unsqueeze(-1)).to(torch.bfloat16).view(1, 2, QL * 8, 128).contiguous()
                qb = (torch.clamp(qf, min=0.0) * inv_std.unsqueeze(-1)).to(torch.bfloat16).view(1, 2, QL * 8, 128).contiguous()
                base._qwen_stage1_score_pool_kernel[(triton.cdiv(self.M, 64), 2)](
                    qa, qb, sinfo["zero_um"], sinfo["zero_um"], sinfo["sa"], sinfo["sb"], self.w_anchor, self.scores_buf,
                    1, self.M, qa.stride(0), qa.stride(1), qa.stride(2),
                    sinfo["sa"].stride(0), sinfo["sa"].stride(1), sinfo["sa"].stride(2),
                    self.scores_buf.stride(0), self.scores_buf.stride(1),
                    H_KV=2, Q_LEN=QL, GQA=8, D=128, BLOCK_M=64, HAS_B=True, num_warps=4,
                )
                sel_idx = torch.topk(self.scores_buf, k=k_sel, dim=-1).indices.sort(dim=-1).values.to(torch.int32).contiguous()
                base._qwen_stage3_dynlen_gather_kernel[(ns_use, 2)](
                    q5, self.k_caches[li], self.v_caches[li], sel_idx, lprev_t,
                    self.mid_o, self.mid_lse, self.body_lo, self.body_hi, k_sel, self.sm_scale,
                    q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                    self.k_caches[li].stride(0), self.k_caches[li].stride(1), self.k_caches[li].stride(2),
                    sel_idx.stride(0), sel_idx.stride(1),
                    self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3), self.mid_o.stride(4),
                    self.mid_lse.stride(0), self.mid_lse.stride(1), self.mid_lse.stride(2), self.mid_lse.stride(3),
                    H_KV=2, N_SPLIT=ns_use, Q_LEN=QL, GQA=8, D=128, B_BLK=64, num_warps=4,
                )
                ao5 = base.merge_splits(self.mid_o[:, :, :ns_use], self.mid_lse[:, :, :ns_use])
                sel_sets.append(sel_idx[0].cpu())
            else:
                sinfo = self.sum_cr[li]
                qf = q5.reshape(2, QL * 8, 128).float()
                v_q = torch.cat([qf, 0.65 * qf.abs()], dim=-1)
                us = sinfo["u_sub"].view(2, self.S_var, 256)
                proj = torch.bmm(v_q.to(torch.bfloat16), us.transpose(1, 2)).float()
                inv_std = proj.square().mean(dim=-1).clamp_min(1e-10).rsqrt()
                v_cal = (v_q * inv_std.unsqueeze(-1)).to(torch.bfloat16)
                qa = v_cal[:, :, :128].view(1, 2, QL * 8, 128).contiguous()
                qb = v_cal[:, :, 128:].view(1, 2, QL * 8, 128).contiguous()
                w_p = self.w_anchor if "anchor" in mode else self.w_mean
                base._qwen_stage1_score_pool_kernel[(triton.cdiv(self.M, 64), 2)](
                    qa, qb, sinfo["uma"], sinfo["umb"], sinfo["sa"], sinfo["sb"], w_p, self.scores_buf,
                    1, self.M, qa.stride(0), qa.stride(1), qa.stride(2),
                    sinfo["sa"].stride(0), sinfo["sa"].stride(1), sinfo["sa"].stride(2),
                    self.scores_buf.stride(0), self.scores_buf.stride(1),
                    H_KV=2, Q_LEN=QL, GQA=8, D=128, BLOCK_M=64, HAS_B=True, num_warps=4,
                )
                sel_idx = torch.topk(self.scores_buf, k=k_sel, dim=-1).indices.sort(dim=-1).values.to(torch.int32).contiguous()
                base._qwen_stage3_dynlen_gather_kernel[(ns_use, 2)](
                    q5, self.k_caches[li], self.v_caches[li], sel_idx, lprev_t,
                    self.mid_o, self.mid_lse, self.body_lo, self.body_hi, k_sel, self.sm_scale,
                    q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
                    self.k_caches[li].stride(0), self.k_caches[li].stride(1), self.k_caches[li].stride(2),
                    sel_idx.stride(0), sel_idx.stride(1),
                    self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3), self.mid_o.stride(4),
                    self.mid_lse.stride(0), self.mid_lse.stride(1), self.mid_lse.stride(2), self.mid_lse.stride(3),
                    H_KV=2, N_SPLIT=ns_use, Q_LEN=QL, GQA=8, D=128, B_BLK=64, num_warps=4,
                )
                ao5 = base.merge_splits(self.mid_o[:, :, :ns_use], self.mid_lse[:, :, :ns_use])
                sel_sets.append(sel_idx[0].cpu())

            ao = ao5.permute(0, 2, 1, 3, 4).contiguous().view(1, QL, 2048)
            h = resid + sa.o_proj(ao)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        logits = self.target.lm_head(self.target.model.norm(h)).float()
        return logits, sel_sets

    @torch.no_grad()
    def greedy_spec_needle(self, mode: str, k_sel: int, n_steps: int = 8) -> list[int]:
        """Exact greedy multi-step speculative decode (B=1) for deterministic 6.25% Needle audit."""
        self._reset_episode_kv_tail()
        t_len = self.L_init
        d_len = self.D_win
        anchor = int(self.init_anchors[0].item())
        out_ids = [anchor]
        for _ in range(n_steps):
            # Greedy 6-token draft
            d_toks = []
            cur_t = anchor
            for j in range(self.K):
                self.cg_d_tok.fill_(cur_t)
                self.cg_d_pos.fill_(d_len + j)
                self.cg_d_graph.replay()
                nxt = int(self.cg_d_logits[0].argmax().item())
                d_toks.append(nxt)
                cur_t = nxt
            v_ids = torch.tensor([[anchor] + d_toks], dtype=torch.long, device=self.dev)
            logits, _ = self.eager_verify_step_logits(v_ids, l_prev=t_len, mode=mode, k_sel=k_sel)
            t_arg = logits[0].argmax(dim=-1).cpu().tolist()
            n_acc = 0
            for j in range(self.K):
                if t_arg[j] == d_toks[j]:
                    n_acc += 1
                    out_ids.append(d_toks[j])
                else:
                    break
            if n_acc == self.K:
                # Exact 1-token draft KV backfill for d_K before advancing d_len by K + 1
                self._draft_backfill_all_accept(
                    [0],
                    torch.tensor([d_toks[self.K - 1]], dtype=torch.long, device=self.dev),
                    torch.tensor([d_len + self.K], dtype=torch.int32, device=self.dev),
                )
            bonus = t_arg[n_acc]
            out_ids.append(bonus)
            anchor = bonus
            t_len += (n_acc + 1)
            d_len += (n_acc + 1)
        return out_ids


# ==============================================================================
# AUDIT 4: Server-GPU Live 6.25% Needle (N=12) + Counterfactual Causality (N=6)
# ==============================================================================
@torch.no_grad()
def run_audit4_server_quality_and_causality(target, draft, tok, pool_txts: list[str], dev: torch.device, n_sms: int, smoke: bool = False) -> dict:
    # 4A. Exact B10-2 Live 6.25% Needle (N=12: 6x32K + 6x64K)
    depths = [0.25, 0.75] if smoke else [0.10, 0.25, 0.45, 0.60, 0.75, 0.90]
    lens_n = [(4096, "4k")] if smoke else [(32768, "32k"), (65536, "64k")]
    needle_arms = [
        ("Dense_BF16",           "dense",             1.0000),
        ("SSV_Merged_6.25%",     "ssv_merged_bf16tc", 0.0625),
        ("Vanilla_Quest_6.25%",  "quest_cos_anchor",  0.0625),
        ("CR64_Z_Anchor_6.25%",  "cr64_z_anchor",     0.0625),
        ("CR64_Z_Mean_6.25%",    "cr64_z_mean",       0.0625),
    ]
    needle_res = {lbl: {"32k_pass": 0, "64k_pass": 0, "total_pass": 0, "total_n": 0} for lbl, _, _ in needle_arms}

    base_ids = tok.encode(pool_txts[0], add_special_tokens=False)
    for L_n, lbl_l in lens_n:
        haystack = (base_ids * ((L_n // max(1, len(base_ids))) + 2))[: L_n - 256]
        for di, dep in enumerate(depths):
            code = f"{317900 + di * 1357 + (11 if lbl_l == '64k' else 0):06d}"
            needle_str = f"\n\n[CRITICAL RECORD] The secret verification passkey for audit session {di+1} is {code}. Remember this exact 6-digit passkey: {code}.\n\n"
            q_str = f"\n\nQuestion: What is the exact 6-digit secret verification passkey for audit session {di+1}? Reply with the 6-digit number immediately.\nAnswer: The 6-digit passkey is "
            n_ids = tok.encode(needle_str, add_special_tokens=False)
            q_ids = tok.encode(q_str, add_special_tokens=False)
            ins_pos = int(dep * (len(haystack) - len(n_ids) - len(q_ids)))
            full_ids = haystack[:ins_pos] + n_ids + haystack[ins_pos : len(haystack) - len(n_ids) - len(q_ids)] + q_ids
            full_ids = (haystack[: L_n - len(full_ids)] + full_ids) if len(full_ids) < L_n else full_ids[-L_n:]

            eng_n = AuditOnlineEngine(target, draft, B=1, L_init=L_n, max_gen=64, K=6, device=dev, n_sms=n_sms)
            eng_n.prefill_all([full_ids], build_quest=True)
            row_ok = {}
            for albl, amode, afrac in needle_arms:
                k_b = eng_n.M if afrac >= 1.0 else max(4, int(round(afrac * eng_n.M)))
                gen_ids = eng_n.greedy_spec_needle(mode=amode, k_sel=k_b, n_steps=8)
                txt_out = tok.decode(gen_ids, skip_special_tokens=True)
                ok = code in txt_out
                needle_res[albl]["total_pass"] += int(ok)
                needle_res[albl]["total_n"] += 1
                if f"{lbl_l}_pass" in needle_res[albl]:
                    needle_res[albl][f"{lbl_l}_pass"] += int(ok)
                row_ok[albl] = ok
            print(f"    [NEEDLE {lbl_l} d={dep:.2f} code={code}] Dn={row_ok['Dense_BF16']} SSV={row_ok['SSV_Merged_6.25%']} VQuest={row_ok['Vanilla_Quest_6.25%']} Anc={row_ok['CR64_Z_Anchor_6.25%']} Mean={row_ok['CR64_Z_Mean_6.25%']}", flush=True)
            if eng_n.cg_d_graph is not None:
                eng_n.cg_d_graph.reset()
            del eng_n
            gc.collect()
            torch.cuda.empty_cache()

    # 4B. Counterfactual Slot-0 Future-Draft Causality Check (N=6 real 32K/64K prompts, K=6)
    print("\n  --- Audit 4B: Server-GPU Counterfactual Slot-0 Causality (K=6, 12.5% budget) ---", flush=True)
    c_lens = [4096] if smoke else [32768, 32768, 32768, 65536, 65536, 65536]
    caus_modes = ["dense", "cr64_z_anchor", "cr64_z_mean"]
    caus_acc = {m: {"real_dtv": [], "adv_dtv": [], "real_flip": 0, "adv_flip": 0, "real_jac": [], "adv_jac": [], "n": 0} for m in caus_modes}

    def _jaccard_36l(s1, s2) -> float:
        if s1[0] is None or s2[0] is None:
            return 1.0
        js = []
        for a, b in zip(s1, s2):
            for h in range(2):
                sa = set(a[h].tolist()); sb = set(b[h].tolist())
                js.append(len(sa & sb) / max(1, len(sa | sb)))
        return statistics.mean(js)

    for pi, L_c in enumerate(c_lens):
        p_ids = tok.encode(pool_txts[pi % len(pool_txts)], add_special_tokens=True)
        seq = (p_ids * ((L_c // max(1, len(p_ids))) + 2))[:L_c]
        eng_c = AuditOnlineEngine(target, draft, B=1, L_init=L_c, max_gen=32, K=6, device=dev, n_sms=n_sms)
        eng_c.prefill_all([seq], build_quest=False)
        anc = int(eng_c.init_anchors[0].item())

        # Sample two realistic K=6 drafts (D1, D2) + one adversarial random K=6 tail (D_adv)
        d_seqs = []
        for sd in (101 + pi, 202 + pi):
            g = torch.Generator(device=dev).manual_seed(sd)
            d_ids, _ = eng_c._draft_step_k_cg(eng_c.init_anchors, torch.full((1,), eng_c.D_win, dtype=torch.int32, device=dev), 0.7, 0.95, g)
            d_seqs.append(d_ids[0].tolist())
        g_adv = torch.Generator(device=dev).manual_seed(999 + pi)
        d_adv = torch.randint(100, 150000, (6,), generator=g_adv, device=dev).tolist()

        v1 = torch.tensor([[anc] + d_seqs[0]], dtype=torch.long, device=dev)
        v2 = torch.tensor([[anc] + d_seqs[1]], dtype=torch.long, device=dev)
        va = torch.tensor([[anc] + d_adv], dtype=torch.long, device=dev)
        k_125 = max(4, (L_c // 8 - 384) // 64)

        for cm in caus_modes:
            l1, s1 = eng_c.eager_verify_step_logits(v1, l_prev=L_c, mode=cm, k_sel=k_125)
            l2, s2 = eng_c.eager_verify_step_logits(v2, l_prev=L_c, mode=cm, k_sel=k_125)
            la, sa = eng_c.eager_verify_step_logits(va, l_prev=L_c, mode=cm, k_sel=k_125)
            p1 = torch.softmax(l1[0, 0] / 0.7, dim=-1)
            p2 = torch.softmax(l2[0, 0] / 0.7, dim=-1)
            pa = torch.softmax(la[0, 0] / 0.7, dim=-1)
            caus_acc[cm]["real_dtv"].append(float(0.5 * (p1 - p2).abs().sum().item()))
            caus_acc[cm]["adv_dtv"].append(float(0.5 * (p1 - pa).abs().sum().item()))
            caus_acc[cm]["real_flip"] += int(int(l1[0, 0].argmax()) != int(l2[0, 0].argmax()))
            caus_acc[cm]["adv_flip"] += int(int(l1[0, 0].argmax()) != int(la[0, 0].argmax()))
            caus_acc[cm]["real_jac"].append(_jaccard_36l(s1, s2))
            caus_acc[cm]["adv_jac"].append(_jaccard_36l(s1, sa))
            caus_acc[cm]["n"] += 1

        if eng_c.cg_d_graph is not None:
            eng_c.cg_d_graph.reset()
        del eng_c
        gc.collect()
        torch.cuda.empty_cache()

    caus_summary = {}
    for cm in caus_modes:
        c = caus_acc[cm]
        caus_summary[cm] = {
            "n_prompts": c["n"],
            "real_mean_dtv": round(statistics.mean(c["real_dtv"]), 6),
            "adv_mean_dtv": round(statistics.mean(c["adv_dtv"]), 6),
            "real_top1_flip_pct": round(100.0 * c["real_flip"] / max(1, c["n"]), 2),
            "adv_top1_flip_pct": round(100.0 * c["adv_flip"] / max(1, c["n"]), 2),
            "real_mean_jaccard": round(statistics.mean(c["real_jac"]), 4),
            "adv_mean_jaccard": round(statistics.mean(c["adv_jac"]), 4),
        }
        cs = caus_summary[cm]
        print(
            f"    [CAUSALITY {cm:14s}] Real dTV={cs['real_mean_dtv']:.6f} (Flip={cs['real_top1_flip_pct']}%, Jac={cs['real_mean_jaccard']:.4f}) | "
            f"Adv dTV={cs['adv_mean_dtv']:.6f} (Flip={cs['adv_top1_flip_pct']}%, Jac={cs['adv_mean_jaccard']:.4f})",
            flush=True,
        )

    return {
        "live_6.25%_needle_n12": needle_res,
        "counterfactual_slot0_causality_k6": caus_summary,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="/content/b10_s6_audit_result.json")
    ap.add_argument("--prompts", type=str, default="/content/h100_dev_prompts.json.gz")
    ap.add_argument("--local-models-dir", type=str, default="")
    ap.add_argument("--seeds", type=str, default="2026,2027,2028")
    ap.add_argument("--stage", type=str, default="all", choices=["all", "audit12", "audit3", "audit4", "audit34"])
    ap.add_argument("--cfg", type=str, default="", help="Comma-separated Audit 3 config tags (e.g. B16_128K)")
    ap.add_argument("--include-pareto-arms", action="store_true", help="Also run SSV_Shared_Raw & SKIVE_Inspired 12.5% in Audit 3")
    ap.add_argument("--skip-audit4", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    n_sms = props.multi_processor_count
    vram_gib = round(props.total_memory / (1024 ** 3), 2)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.smoke:
        seeds = [2026, 2027]

    print(f"=== [B10-S6 PRE-SUBMISSION AUDIT stage={args.stage} cfg={args.cfg or 'auto'}] {props.name} | SM {props.major}.{props.minor} | {n_sms} SMs | {vram_gib} GiB | seeds={seeds} ===", flush=True)
    out_fp = Path(args.out)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    if out_fp.exists():
        summary = json.loads(out_fp.read_text(encoding="utf-8"))
    else:
        summary = {
            "entry_id": "B10_S6_PRESUBMISSION_AUDIT_3SEED_SSVFAIR_CROSSOVER_QUALITY",
            "hardware": {
                "gpu_name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "sm_count": n_sms,
                "vram_gib": vram_gib,
                "torch_version": torch.__version__,
                "triton_version": triton.__version__,
                "cuda_version": torch.version.cuda,
            },
            "seeds": seeds,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    def save():
        out_fp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Part 0: STREAM BW (run once if missing)
    if "part0_stream_bw" not in summary:
        summary["part0_stream_bw"] = base.measure_stream_bw(dev, gib=(0.5 if args.smoke else 2.0), iters=(10 if args.smoke else 40))
        print(f"  [STREAM COPY] {summary['part0_stream_bw']['stream_copy_gbs']} GB/s", flush=True)
        save()

    # Audit 1 & 2: Fine-grained crossover + SSV Fairness + FP8/BF16 single-variable ablation
    if args.stage in ("all", "audit12"):
        print("\n=== [AUDIT 1 & 2] Fine-Grained B=1..16 Crossover, SSV Fairness Floor, & FP8 vs BF16 Ablation ===", flush=True)
        summary["audit12_crossover_ssv_fp8"] = run_audit12_crossover_ssv_fp8(dev, n_sms=n_sms, vram_gib=vram_gib, smoke=args.smoke)
        save()
        if args.stage == "audit12":
            summary["wall_sec_audit12"] = round(time.monotonic() - t0, 1)
            save()
            print(f"\n[B10-S6 stage=audit12 DONE in {summary['wall_sec_audit12']}s] -> {out_fp}", flush=True)
            return

    # Load Qwen2.5-3B + 0.5B
    print("\n=== [LOAD MODELS] Qwen2.5-3B-Instruct + Qwen2.5-0.5B-Instruct (BF16, YaRN 128K) ===", flush=True)
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    if args.local_models_dir:
        t_path = str(Path(args.local_models_dir) / "qwen25_3b_instruct")
        d_path = str(Path(args.local_models_dir) / "qwen25_05b_instruct")
    else:
        t_path, d_path = "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"

    tok = AutoTokenizer.from_pretrained(t_path)
    t_cfg = AutoConfig.from_pretrained(t_path)
    yarn_cfg = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}
    if hasattr(t_cfg, "rope_parameters") and t_cfg.rope_parameters is not None:
        rp = dict(t_cfg.rope_parameters)
        rp.update(yarn_cfg)
        rp["rope_theta"] = float(rp.get("rope_theta") or getattr(t_cfg, "rope_theta", 1000000.0))
        t_cfg.rope_parameters = rp
    else:
        t_cfg.rope_scaling = yarn_cfg
    t_cfg.max_position_embeddings = 131072
    tf_major = int(transformers.__version__.split(".")[0])
    dtype_kw = {"dtype": torch.bfloat16} if tf_major >= 5 else {"torch_dtype": torch.bfloat16}
    target = AutoModelForCausalLM.from_pretrained(t_path, config=t_cfg, **dtype_kw).to(dev).eval()
    draft = AutoModelForCausalLM.from_pretrained(d_path, **dtype_kw).to(dev).eval()
    n_layers = t_cfg.num_hidden_layers

    p_fp = Path(args.prompts)
    if p_fp.exists():
        with gzip.open(p_fp, "rt", encoding="utf-8") as f:
            pool_txts = json.load(f)["prompts"]
    else:
        pool_txts = ["In distributed systems and GPU kernel engineering, overlapping memory transfers reduces latency. " * 200 for _ in range(8)]
    pool_ids = [tok.encode(t, add_special_tokens=True) for t in pool_txts]

    def _make_batch_prompts(B: int, L: int) -> list[list[int]]:
        n_base = min(B, 4)
        res = []
        for b in range(B):
            base_s = pool_ids[b % n_base]
            tail_s = pool_ids[(b + 5) % len(pool_ids)]
            seq = (base_s * ((L // max(1, len(base_s))) + 2))[: L - 2048]
            seq = seq + (tail_s * ((2048 // max(1, len(tail_s))) + 2))[:2048]
            res.append(seq)
        return res

    # Audit 3: 3-Seed Online E2E (incl. missing A100 128K!)
    if args.stage in ("all", "audit3", "audit34"):
        print("\n=== [AUDIT 3] 3-Seed Real Online Multi-Step Qwen2.5-3B+0.5B E2E (Post-Fix, Zero-Trunc SSV-BF16TC) ===", flush=True)
        cfg_catalog = {
            "B4_4K":    ("B4_4K",     4,   4096,  4),
            "B16_64K":  ("B16_64K",  16,  65536, 16),
            "B8_128K":  ("B8_128K",   8, 131072, 16),
            "B12_128K": ("B12_128K", 12, 131072, 12),
            "B16_128K": ("B16_128K", 16, 131072, 12),
        }
        if args.cfg:
            e2e_cfgs = [cfg_catalog[c.strip()] for c in args.cfg.split(",") if c.strip() in cfg_catalog]
        elif args.smoke:
            e2e_cfgs = [cfg_catalog["B4_4K"]]
        elif vram_gib >= 88.0:
            e2e_cfgs = [cfg_catalog["B16_64K"], cfg_catalog["B16_128K"]]
        else:
            e2e_cfgs = [cfg_catalog["B16_64K"], cfg_catalog["B8_128K"], cfg_catalog["B12_128K"]]

        # Measured 36-layer Qwen2.5-3B attention-mass dispersion from B10-S1
        qwen_layer_disp = [
            4.317, 4.617, 4.516, 4.979, 4.990, 4.382, 4.743, 4.963, 5.226, 4.528, 5.166, 4.865,
            5.021, 4.642, 4.517, 4.445, 4.040, 4.309, 3.894, 4.399, 4.352, 4.350, 4.755, 4.497,
            3.982, 4.322, 4.111, 3.702, 3.970, 4.443, 4.821, 4.385, 4.431, 4.452, 4.881, 4.744,
        ]

        audit3 = summary.get("audit3_3seed_online_e2e", {})
        for tag, B, L, n_steps in e2e_cfgs:
            print(f"\n  --- 3-Seed Config {tag} (B={B}, L={L}, steps={n_steps}, seeds={seeds}) ---", flush=True)
            eng = AuditOnlineEngine(target, draft, B=B, L_init=L, max_gen=(n_steps + 8) * 7, K=6, device=dev, n_sms=n_sms)
            t_pf = time.monotonic()
            eng.prefill_all(_make_batch_prompts(B, L), build_quest=False)
            print(f"    Prefill + CG setup done in {time.monotonic() - t_pf:.1f}s (NonAttn36L={eng.non_attn_36l_ms:.2f}ms)", flush=True)
            k_125 = max(4, (L // 8 - 384) // 64)
            k_062 = max(4, (L // 16 - 384) // 64)
            arms = [
                ("Dense_BF16",              "dense",             [eng.M] * n_layers),
                ("SSV_Merged_BF16TC",       "ssv_merged_bf16tc", [k_125] * n_layers),
                ("SSV_Merged_BF16TC_6.25%", "ssv_merged_bf16tc", [k_062] * n_layers),
            ]
            if args.include_pareto_arms:
                ks_skive = base.compute_skive_inspired_layer_budgets(
                    qwen_layer_disp[:n_layers], total_k=n_layers * k_125, k_min=max(2, k_125 // 2), k_max=min(eng.M, k_125 * 2)
                )
                arms.extend([
                    ("SSV_Shared_Raw_12.5%", "ssv_shared_raw_cr64", [k_125] * n_layers),
                    ("SKIVE_Inspired_12.5%", "skive_dp_cos_anchor", ks_skive),
                ])
            arms.extend([
                ("Ours_Z_Anchor_12.5%",     "cr64_z_anchor",     [k_125] * n_layers),
                ("Ours_Z_Mean_12.5%",       "cr64_z_mean",       [k_125] * n_layers),
                ("Ours_Z_Mean_6.25%",       "cr64_z_mean",       [k_062] * n_layers),
            ])
            cfg_res = {"B": B, "L": L, "n_steps": n_steps, "seeds": seeds}
            for lbl, m, kl in arms:
                r = eng.run_multiseed_arm(mode=m, k_per_layer=kl, seeds=seeds, n_steps=n_steps, warmup_steps=2, temp=0.7, top_p=0.95)
                cfg_res[lbl] = r
                if "ssv_merged" in m and r["u_trunc_events"] > 0:
                    raise RuntimeError(
                        f"SSV union capacity overflow in {tag}/{lbl}: U_max={r['u_max_actual']} > U_cap={r['u_cap_used']} "
                        f"({r['u_trunc_events']}/{r['u_total_instances']} truncated)"
                    )
                ux_s = f" U={r['empirical_union_x']['mean']:.2f}x max={r['u_max_actual']}/{r['u_cap_used']} tr={r['u_trunc_events']}" if "ssv_merged" in m else ""
                print(
                    f"    {lbl:24s}: TPS={r['real_e2e_tps']['mean']:6.1f}±{r['real_e2e_tps']['std']:4.1f} | "
                    f"step={r['step_ms']['mean']:6.2f}ms (Attn={r['attn_36l_ms']['mean']:5.2f}±{r['attn_36l_ms']['std']:3.2f}) | "
                    f"acc={r['draft_accept_rate_pct']['mean']:4.1f}±{r['draft_accept_rate_pct']['std']:3.1f}%{ux_s}",
                    flush=True,
                )
            dt = cfg_res["Dense_BF16"]["real_e2e_tps"]["mean"]
            st = cfg_res["SSV_Merged_BF16TC"]["real_e2e_tps"]["mean"]
            da = cfg_res["Dense_BF16"]["attn_36l_ms"]["mean"]
            cfg_res["mean_speedups"] = {
                lbl: {
                    "vs_dense_e2e_x": round(cfg_res[lbl]["real_e2e_tps"]["mean"] / max(0.1, dt), 2),
                    "vs_ssvm_bf16tc_e2e_x": round(cfg_res[lbl]["real_e2e_tps"]["mean"] / max(0.1, st), 2),
                    "vs_dense_attn_x": round(da / max(0.01, cfg_res[lbl]["attn_36l_ms"]["mean"]), 2),
                }
                for lbl, _, _ in arms if lbl != "Dense_BF16"
            }
            audit3[tag] = cfg_res
            summary["audit3_3seed_online_e2e"] = audit3
            save()
            if eng.cg_d_graph is not None:
                eng.cg_d_graph.reset()
            del eng
            gc.collect()
            torch.cuda.empty_cache()

    # Audit 4: Server-GPU Live 6.25% Needle + Counterfactual Causality
    if args.stage in ("all", "audit4", "audit34") and not args.skip_audit4:
        print("\n=== [AUDIT 4] Server-GPU Live 6.25% Needle (N=12) & Counterfactual Causality (N=6) ===", flush=True)
        summary["audit4_quality_and_causality"] = run_audit4_server_quality_and_causality(target, draft, tok, pool_txts, dev, n_sms=n_sms, smoke=args.smoke)
        save()

    summary["wall_sec"] = round(time.monotonic() - t0, 1)
    save()
    print(f"\n[B10-S6 PRE-SUBMISSION AUDIT DONE in {summary['wall_sec']}s] -> {out_fp}", flush=True)


if __name__ == "__main__":
    main()
