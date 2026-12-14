"""
20-second GPU Unit Verification & Microbenchmark of ee_fast_accept_sampling.py on .216:
1. Bit-exact per-draw verification (identical uniform_samples & uniform_samples_final) vs
   reference full-vocab PyTorch/SGLang (top_k -> top_p -> min_p -> coin*q < p -> norm(relu(p-q)))
   across 5 distributions:
     - Sharp real-like Spark-X2.6 logits (entropy ~0.4 nat) at T=0.7, top_p=0.95
     - Medium-entropy logits (entropy ~1.8 nat) at T=1.0, top_p=0.95
     - top_k=40 + top_p=0.95
     - min_p=0.05 + top_p=0.95
     - Extreme high-entropy uniform noise (forces OVERFLOW fallback path!)
2. 10,000-trial Monte Carlo empirical distribution TV check on rejection + residual sampling.
3. CUDA-event latency benchmark at B=20, K=3 and B=20, K=7 vs stock SGLang SoftmaxTemp + AcceptSampling!
"""
import json, sys, time
from pathlib import Path
from types import SimpleNamespace
if "pytest" in sys.modules:
    import pytest
    pytest.importorskip("triton")
    pytest.importorskip("sglang")
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "evolveengine_spark" / "runtime"))
from ee_fast_accept_sampling import fast_exact_accept_sampling
from sglang.kernels.ops.speculative.dspark.dspark_accept import SoftmaxTemp, AcceptSampling


def ref_exact_accept(candidates, target_logits, draft_logits, temp, top_k, top_p, min_p, u_acc, u_fin):
    """Gold-standard exact FP64/FP32 PyTorch reference implementing exact top_k -> top_p -> min_p."""
    bs, W = candidates.shape
    K = W - 1
    V = target_logits.shape[-1]
    device = target_logits.device
    t_probs = F.softmax(target_logits.float().view(bs * W, V) / temp, dim=-1)
    if top_k > 0 and top_k < V:
        sp, idx = torch.sort(t_probs, dim=-1, descending=True)
        ranks = torch.arange(V, device=device)[None, :]
        sp = sp.masked_fill(ranks >= top_k, 0.0)
        sp = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        t_probs = torch.zeros_like(t_probs).scatter_(1, idx, sp)
    if top_p < 1.0:
        sp, idx = torch.sort(t_probs, dim=-1, descending=True)
        cs = torch.cumsum(sp, dim=-1)
        mask = (cs - sp) > top_p
        mask[:, 0] = False
        sp = sp.masked_fill(mask, 0.0)
        sp = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        t_probs = torch.zeros_like(t_probs).scatter_(1, idx, sp)
    if min_p > 0.0:
        thr = t_probs.max(dim=-1, keepdim=True).values * min_p
        t_probs = t_probs.masked_fill(t_probs < thr, 0.0)
        t_probs = t_probs / t_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    t_probs = t_probs.view(bs, W, V)
    d_probs = F.softmax(draft_logits.float() / temp, dim=-1)

    clens, bonuses = [], []
    for b in range(bs):
        na = 0
        for k in range(K):
            tok = int(candidates[b, k + 1].item())
            p = float(t_probs[b, k, tok].item())
            q = float(d_probs[b, k, tok].item())
            if float(u_acc[b, k].item()) * q < p:
                na += 1
            else:
                break
        if na == K:
            w = t_probs[b, K]
        else:
            w = torch.clamp(t_probs[b, na] - d_probs[b, na], min=0.0)
        ns = float(w.sum().item())
        if ns <= 0:
            bon = int(t_probs[b, na].argmax().item())
        else:
            cdf = torch.cumsum(w, dim=0)
            tu = float(u_fin[b].item()) * ns
            hits = torch.nonzero(cdf > tu, as_tuple=False)
            bon = int(hits[0].item()) if len(hits) > 0 else int(torch.nonzero(w > 0, as_tuple=False)[-1].item())
        clens.append(na)
        bonuses.append(bon)
    return torch.tensor(clens, dtype=torch.int32, device=device), torch.tensor(bonuses, dtype=torch.int64, device=device)


def make_realistic_logits(bs, W, V, entropy_mode, device):
    K = W - 1
    if entropy_mode == "sharp":
        # Realistic Spark-X2.6 T=0.7 logits: ~65% singleton top1>0.95, ~35% 2..30 nucleus tokens
        tl = torch.randn((bs * W, V), dtype=torch.bfloat16, device=device) * 0.8 - 10.0
        for r in range(bs * W):
            if r % 3 != 0:
                tl[r, (r * 37) % V] = 10.0
                tl[r, (r * 37 + 1) % V] = 4.0
            else:
                base = (r * 97) % (V - 32)
                tl[r, base:base + 12] = torch.linspace(6.0, 2.0, 12, device=device, dtype=torch.bfloat16)
        dl = tl.view(bs, W, V)[:, :K, :].clone() + torch.randn((bs, K, V), dtype=torch.bfloat16, device=device) * 0.4
    elif entropy_mode == "medium":
        tl = torch.randn((bs * W, V), dtype=torch.bfloat16, device=device) * 1.1 - 8.0
        for r in range(bs * W):
            base = (r * 131) % (V - 64)
            tl[r, base:base + 40] = torch.linspace(5.5, 1.5, 40, device=device, dtype=torch.bfloat16)
        dl = tl.view(bs, W, V)[:, :K, :].clone() + torch.randn((bs, K, V), dtype=torch.bfloat16, device=device) * 0.6
    else:  # uniform_overflow
        # Near-uniform over 131K vocab -> guarantees OVERFLOW fallback path triggers!
        tl = torch.randn((bs * W, V), dtype=torch.bfloat16, device=device) * 0.1
        dl = torch.randn((bs, K, V), dtype=torch.bfloat16, device=device) * 0.1
    # Propose candidates from draft top-3
    cand = torch.zeros((bs, W), dtype=torch.int64, device=device)
    cand[:, 1:] = dl.argmax(dim=-1)
    return cand, tl, dl


def main():
    torch.manual_seed(1234)
    device = torch.device("cuda:0")
    V = 131072
    print("=== 1. Exact Correctness Parity (Fixed Uniforms vs Gold FP32 Reference) ===", flush=True)
    tests = [
        ("sharp_T07_tp095", "sharp", 0.7, -1, 0.95, 0.0, False, True, False),
        ("medium_T10_tp095", "medium", 1.0, -1, 0.95, 0.0, False, True, False),
        ("medium_tk40_tp095", "medium", 0.7, 40, 0.95, 0.0, True, True, False),
        ("medium_mp005_tp095", "medium", 0.7, -1, 0.95, 0.05, False, True, True),
        ("medium_tk50_mp010", "medium", 0.7, 50, 0.95, 0.10, True, True, True),
        ("overflow_uniform_tp095", "overflow", 1.0, -1, 0.95, 0.0, False, True, False),
    ]
    bs, W = 20, 4
    K = W - 1
    for name, emode, temp, tk, tp, mp, ntk, ntp, nmp in tests:
        cand, tl, dl = make_realistic_logits(bs, W, V, emode, device)
        u_acc = torch.rand((bs, K), dtype=torch.float32, device=device)
        u_fin = torch.rand((bs,), dtype=torch.float32, device=device)
        temps = torch.full((bs,), temp, dtype=torch.float32, device=device)
        tps = torch.full((bs,), tp, dtype=torch.float32, device=device)
        tks = torch.full((bs,), tk if tk > 0 else V, dtype=torch.int32, device=device)
        mps = torch.full((bs,), mp, dtype=torch.float32, device=device)

        cl_fast, bon_fast, _, stats = fast_exact_accept_sampling(
            candidates=cand, target_logits=tl, draft_logits=dl, temperatures=temps,
            top_ps=tps, top_ks=tks, min_ps=mps, need_top_k=ntk, need_top_p=ntp, need_min_p=nmp,
            uniform_samples=u_acc, uniform_samples_final=u_fin, return_stats=True,
        )
        cl_ref, bon_ref = ref_exact_accept(cand, tl, dl, temp, tk, tp, mp, u_acc, u_fin)
        cl_match = int((cl_fast == cl_ref).sum().item())
        bon_match = int((bon_fast == bon_ref).sum().item())
        print(f"  [{name:24s}] clen_match={cl_match}/{bs} bonus_match={bon_match}/{bs} stats={stats}", flush=True)

    print("\n=== 2. 10,000-Draw Monte Carlo Distribution Exactness Check (T=0.7, top_p=0.95) ===", flush=True)
    # Single realistic 12-token nucleus where exact accept + residual must recover exact target distribution p!
    cand1, tl1, dl1 = make_realistic_logits(1, 2, V, "medium", device)
    # Measure exact target p at slot 0
    p_true = F.softmax(tl1[0].float() / 0.7, dim=-1)
    sp, idx = torch.sort(p_true, descending=True)
    cs = torch.cumsum(sp, dim=0)
    mask = (cs - sp) > 0.95
    mask[0] = False
    sp = sp.masked_fill(mask, 0.0)
    sp = sp / sp.sum()
    p_filt = torch.zeros_like(p_true).scatter_(0, idx, sp)

    # Sample 10,000 times from draft q -> verify with fast_exact_accept_sampling -> emitted token MUST match p_filt!
    q_true = F.softmax(dl1[0, 0].float() / 0.7, dim=-1)
    N_MC = 10000
    d_draws = torch.multinomial(q_true, num_samples=N_MC, replacement=True)
    # Run in batches of 200
    counts = torch.zeros(V, dtype=torch.float64, device="cpu")
    temps_b = torch.full((200,), 0.7, dtype=torch.float32, device=device)
    tps_b = torch.full((200,), 0.95, dtype=torch.float32, device=device)
    tl_b = tl1.unsqueeze(0).expand(200, 2, V).reshape(400, V).contiguous()
    dl_b = dl1.expand(200, 1, V).contiguous()
    for i in range(0, N_MC, 200):
        c_b = torch.zeros((200, 2), dtype=torch.int64, device=device)
        c_b[:, 1] = d_draws[i:i+200]
        cl, bon, _ = fast_exact_accept_sampling(
            candidates=c_b, target_logits=tl_b, draft_logits=dl_b,
            temperatures=temps_b, top_ps=tps_b, need_top_k=False, need_top_p=True, need_min_p=False,
        )
        emitted = torch.where(cl > 0, c_b[:, 1], bon).cpu()
        for t in emitted.tolist():
            counts[t] += 1.0
    p_emp = counts / N_MC
    tv_mc = float(0.5 * (p_emp - p_filt.cpu().double()).abs().sum().item())
    outside_mass = float(p_emp[p_filt.cpu() <= 0].sum().item())
    print(f"  [MC 10k exactness] TV(emp, true_target_top_p095)={tv_mc:.5f} (expected sampling noise ~0.015), outside_nucleus_mass={outside_mass:.6f}", flush=True)

    print("\n=== 3. CUDA-Event Latency Benchmark: Fast Sparse-Nucleus vs Stock SGLang (B=20, K=3 & K=7) ===", flush=True)
    for K in (3, 7):
        W = K + 1
        cand, tl, dl = make_realistic_logits(20, W, V, "sharp", device)
        temps = torch.full((20,), 0.7, dtype=torch.float32, device=device)
        tps = torch.full((20,), 0.95, dtype=torch.float32, device=device)
        tks = torch.full((20,), V, dtype=torch.int32, device=device)
        sinfo = SimpleNamespace(
            temperatures=temps.view(20, 1),
            top_ks=tks,
            top_ps=tps,
            need_top_k_sampling=False,
            need_top_p_sampling=True,
            need_min_p_sampling=False,
            is_all_greedy=False,
            is_any_greedy=False,
        )
        dinput = SimpleNamespace(max_top_k=None, uniform_top_k_value=None)

        def run_stock():
            dp = SoftmaxTemp.execute(logits=dl.reshape(20 * K, V), temperatures=temps, rows_per_request=K).view(20, K, V)
            return AcceptSampling.execute(candidates=cand, target_logits=tl, draft_probs=dp, sampling_info=sinfo, draft_input=dinput, gamma=K, verify_num_draft_tokens=W)

        def run_fast():
            return fast_exact_accept_sampling(candidates=cand, target_logits=tl, draft_logits=dl, temperatures=temps, top_ps=tps, need_top_k=False, need_top_p=True, need_min_p=False)

        for _ in range(5):
            run_stock()
            run_fast()
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(30):
            run_stock()
        ev1.record(); torch.cuda.synchronize()
        ms_stock = ev0.elapsed_time(ev1) / 30.0

        ev0.record()
        for _ in range(30):
            run_fast()
        ev1.record(); torch.cuda.synchronize()
        ms_fast = ev0.elapsed_time(ev1) / 30.0
        print(f"  [B=20 K={K}] stock={ms_stock:.3f} ms  vs  fast_exact={ms_fast:.3f} ms  ({ms_stock/ms_fast:.2f}x speedup!)", flush=True)


if __name__ == "__main__":
    main()
