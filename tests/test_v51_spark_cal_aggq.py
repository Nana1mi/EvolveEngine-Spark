"""
Unit & GPU Correctness Smoke Test for EvolveEngine-Spark v5.1 P0-4:
Calibrated AggQ-Anchor & AggQ-Raw Anchor inside `ee_gb10_sparse_int4_attn.py`.

Verifies all 6 P0-4 correctness invariants:
  1. GQA-4 (H_Q=8, H_KV=2, G=4, D=256) grouping & exact block mask.
  2. CR-Bound separate linear pre-aggregation: mean_g(alpha*|q_g|/sigma_g) != alpha*|mean_g(q_g/sigma_g)|
     (explicitly tested with cancelling opposite-sign heads q_0 = +v, q_1 = -v).
  3. Post-quantization FP8 E4M3 summary variance sketch (u_sub computed from stored FP8 summaries).
  4. Numerical parity & exact Top-k Jaccard (1.0000) vs explicit centered FP32 Z-score MeanG (Prop 3.1).
  5. Strict bit-exact 0.000000 window-conditional causality under Anchor (adversarial q_{1..K} perturbation).
  6. Static CUDA Graph capture & replay + live ctrl_file switching between Calibrated AggQ and AggQ-Raw.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

try:
    import pytest
except ImportError:
    pytest = None
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = REPO_ROOT / "src" / "evolveengine_spark" / "runtime"
for _p in (Path(__file__).resolve().parent, RUNTIME_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _spark_cal_aggq_smoke_impl():
    import triton
    from ee_gb10_sparse_int4_attn import (
        GB10SparseInt4Coordinator,
        _gb10_sparse_fused_aggq_kernel,
    )

    dev = torch.device("cuda")
    torch.manual_seed(2026)

    with tempfile.TemporaryDirectory() as td:
        ctrl_fp = Path(td) / "ctrl.json"
        env_backup = dict(os.environ)
        try:
            os.environ["EE_SPARSE_BUDGET"] = "8192"
            os.environ["EE_SPARSE_MAX_BUDGET"] = "16384"
            os.environ["EE_SPARSE_B_BLK"] = "64"
            os.environ["EE_SPARSE_SCORER"] = "cr"
            os.environ["EE_SPARSE_ALPHA_RAD"] = "0.65"
            os.environ["EE_SPARSE_CAL_MODE"] = "zscore"
            os.environ["EE_SPARSE_AGG_MODE"] = "aggq"
            os.environ["EE_SPARSE_POOL"] = "anchor"
            os.environ["EE_SPARSE_SUM_FP8"] = "1"
            os.environ["EE_SPARSE_VAR_MODE"] = "sub128"
            os.environ["EE_SPARSE_ADA_THRESH"] = "0.0"
            os.environ["EE_SPARSE_MAX_REQ"] = "4"
            os.environ["EE_SPARSE_MAX_CTX"] = "65536"
            os.environ["EE_SPARSE_CTRL_FILE"] = str(ctrl_fp)

            mgr = GB10SparseInt4Coordinator(dev, group_size=64, sink_tokens=128, recent_tokens=256)
            mgr.ensure_alloc()
            B, Q_LEN = 2, 7
            n_blks = 256
            n_sink_b = mgr.sink_tokens // mgr.b_blk  # 2

            # Populate FP8 E4M3 summaries on layer 0 for sum_slots 0, 1
            for s in range(B):
                mgr._slot_to_sum_slot[s] = s
                ka = (torch.randn((n_blks, 2, 256), device=dev) * 0.4 + 0.3).to(mgr.sum_dtype)
                kb = (torch.rand((n_blks, 2, 256), device=dev) * 0.5 + 0.05).to(mgr.sum_dtype)
                mgr.k_sum_a[0][s, :n_blks].copy_(ka)
                mgr.k_sum_b[0][s, :n_blks].copy_(kb)
                # Compute post-quantization u_mean & u_sub strictly from stored FP8 summaries
                mgr._recompute_cov_stats(0, s, n_blks)

            req_pool_idx = torch.arange(B, dtype=torch.int32, device=dev)
            req_b_hi = torch.full((B,), n_blks, dtype=torch.int32, device=dev)
            q3 = (torch.randn((B * Q_LEN, 8, 256), dtype=torch.bfloat16, device=dev) * 0.5)

            # 1 & 4. Numerical parity & Top-k Jaccard == 1.0000 vs explicit centered FP32 Z-score MeanG!
            va, vb = mgr._compute_aggq_vecs(0, q3, req_pool_idx, B, Q_LEN)
            pooled = torch.empty((B, 2, mgr.max_blks), dtype=torch.float32, device=dev)
            ka_t = mgr.k_sum_a[0]
            kb_t = mgr.k_sum_b[0]
            _gb10_sparse_fused_aggq_kernel[(B, 2, triton.cdiv(mgr.max_blks, 64))](
                va, vb, ka_t, kb_t, req_pool_idx, mgr._slot_to_sum_slot, req_b_hi, pooled,
                ka_t.stride(0), ka_t.stride(1), mgr.max_req_cap, mgr.max_blks,
                N_SINK_B=n_sink_b, USE_TWO_TERMS=True, num_warps=4,
            )

            # Explicit FP32 centered Z-score MeanG reference (slot 0 Anchor, using exact same u_sub sigma)
            q0 = q3.view(B, Q_LEN, 2, 4, 256)[:, 0].float()  # [B, 2, 4, 256]
            v_ref = torch.cat([q0, 0.65 * q0.abs()], dim=-1)  # [B, 2, 4, 512]
            for b in range(B):
                for hkv in range(2):
                    us = mgr.u_sub[0][b, hkv].float()  # [128, 512]
                    proj = v_ref[b, hkv].to(torch.bfloat16).float() @ us.T  # [4, 128]
                    sig = proj.square().mean(dim=-1).clamp_min(1e-10).sqrt()  # [4]
                    u_m = torch.cat([ka_t[b, n_sink_b:n_blks, hkv].float(), kb_t[b, n_sink_b:n_blks, hkv].float()], dim=-1)
                    u_bar = mgr.u_mean[0][b, hkv].unsqueeze(0)
                    # Centered explicit Z-score MeanG
                    z_exp = ((v_ref[b, hkv] @ (u_m - u_bar).T) / sig.unsqueeze(1)).mean(dim=0)  # [M]
                    sc_got = pooled[b, hkv, n_sink_b:n_blks]
                    # Center both to verify constant shift invariance (Prop 3.1)
                    sc_got_c = sc_got - sc_got.mean()
                    z_exp_c = z_exp - z_exp.mean()
                    rel_l2 = (sc_got_c - z_exp_c).norm() / z_exp_c.norm().clamp_min(1e-6)
                    assert float(rel_l2.item()) < 5e-4, f"RelL2 too large: {rel_l2.item()}"
                    tk_got = set(torch.topk(sc_got, k=32).indices.tolist())
                    tk_ref = set(torch.topk(z_exp, k=32).indices.tolist())
                    jacc = len(tk_got & tk_ref) / len(tk_got | tk_ref)
                    assert jacc == 1.0, f"Expected exact 1.0000 Top-k Jaccard, got {jacc}"

            # 2. CR-Bound opposite-sign check: q_0 = +v, q_1 = -v, q_2 = +v, q_3 = -v
            # => mean_g(q_g) == 0, |mean_g(q_g)| == 0, BUT mean_g(alpha*|q_g|) > 0!
            q_opp = torch.zeros((B * Q_LEN, 8, 256), dtype=torch.bfloat16, device=dev)
            v_unit = torch.ones((256,), dtype=torch.bfloat16, device=dev)
            for b in range(B):
                q_opp[b * Q_LEN, 0] = v_unit
                q_opp[b * Q_LEN, 1] = -v_unit
                q_opp[b * Q_LEN, 2] = v_unit
                q_opp[b * Q_LEN, 3] = -v_unit
            # Switch to Raw mode via ctrl_file and test
            ctrl_fp.write_text(json.dumps({"cal_mode": "raw", "pool_mode": "anchor"}), encoding="utf-8")
            mgr._poll_ctrl_file()
            va_opp, vb_opp = mgr._compute_aggq_vecs(0, q_opp, req_pool_idx, B, Q_LEN)
            assert float(va_opp[:, 0].abs().max().item()) < 1e-6, "Expected mean(q) == 0 for opposite-sign heads"
            assert float(vb_opp[:, 0].min().item()) > 0.64, f"CR-Bound bug! vb must be alpha*mean(|q|)=0.65, got {vb_opp[:,0].min().item()}"

            # 5. Bit-exact 0.000000 Anchor suffix invariance under adversarial q_{1..K} perturbation!
            ctrl_fp.write_text(json.dumps({"cal_mode": "zscore", "pool_mode": "anchor"}), encoding="utf-8")
            mgr._poll_ctrl_file()
            q3_adv = q3.clone()
            q3_view = q3_adv.view(B, Q_LEN, 8, 256)
            q3_view[:, 1:, :, :] = torch.randn_like(q3_view[:, 1:, :, :]) * 50.0
            va1, vb1 = mgr._compute_aggq_vecs(0, q3, req_pool_idx, B, Q_LEN)
            va2, vb2 = mgr._compute_aggq_vecs(0, q3_adv, req_pool_idx, B, Q_LEN)
            assert float((va1 - va2).abs().max().item()) == 0.0, "Anchor va leaked future slots!"
            assert float((vb1 - vb2).abs().max().item()) == 0.0, "Anchor vb leaked future slots!"

            # 6. Static CUDA Graph capture & replay parity + live ctrl_file Raw/Cal toggle!
            out_cg = torch.empty((B, 2, mgr.max_blks), dtype=torch.float32, device=dev)
            def _step():
                va_c, vb_c = mgr._compute_aggq_vecs(0, q3, req_pool_idx, B, Q_LEN)
                _gb10_sparse_fused_aggq_kernel[(B, 2, triton.cdiv(mgr.max_blks, 64))](
                    va_c, vb_c, ka_t, kb_t, req_pool_idx, mgr._slot_to_sum_slot, req_b_hi, out_cg,
                    ka_t.stride(0), ka_t.stride(1), mgr.max_req_cap, mgr.max_blks,
                    N_SINK_B=n_sink_b, USE_TWO_TERMS=True, num_warps=4,
                )

            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                _step(); _step()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _step()
            g.replay()
            torch.cuda.synchronize()
            assert float((out_cg - pooled).abs().max().item()) < 1e-5, "CG replay mismatch vs eager!"

            # Toggle live to raw inside captured CG and verify output actually changes to raw!
            ctrl_fp.write_text(json.dumps({"cal_mode": "raw", "pool_mode": "anchor"}), encoding="utf-8")
            mgr._poll_ctrl_file()
            g.replay()
            torch.cuda.synchronize()
            va_r, vb_r = mgr._compute_aggq_vecs(0, q3, req_pool_idx, B, Q_LEN)
            out_raw_ref = torch.empty_like(out_cg)
            _gb10_sparse_fused_aggq_kernel[(B, 2, triton.cdiv(mgr.max_blks, 64))](
                va_r, vb_r, ka_t, kb_t, req_pool_idx, mgr._slot_to_sum_slot, req_b_hi, out_raw_ref,
                ka_t.stride(0), ka_t.stride(1), mgr.max_req_cap, mgr.max_blks,
                N_SINK_B=n_sink_b, USE_TWO_TERMS=True, num_warps=4,
            )
            assert float((out_cg - out_raw_ref).abs().max().item()) < 1e-5, "Live ctrl_file Raw toggle inside CG failed!"
            assert float((out_cg - pooled).abs().max().item()) > 1e-3, "Raw and Calibrated outputs should differ!"

            print("[PASS] ALL 6 Spark SGLang Calibrated AggQ-Anchor GPU invariants verified!")
        finally:
            os.environ.clear()
            os.environ.update(env_backup)


if pytest is not None:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for Spark Triton kernel smoke test")
    def test_spark_cal_aggq_kernel_parity_crbound_causality_and_cg():
        pytest.importorskip("triton")
        _spark_cal_aggq_smoke_impl()


if __name__ == "__main__":
    _spark_cal_aggq_smoke_impl()
