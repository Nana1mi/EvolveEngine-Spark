"""
Standalone Unit Parity + CUDA-Graph + Speed Benchmark on .216 for:
  1. ee_fused_markov_sample.py (Fused Add + In-Place Store + In-Register Philox Gumbel Sample + Exact draft_logz/qcand)
  2. ee_fast_accept_sampling.py with precomputed draft_logz/nan/qcand
"""
import sys
from pathlib import Path
if "pytest" in sys.modules:
    import pytest
    pytest.importorskip("triton")
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "evolveengine_spark" / "runtime"))
from ee_fused_markov_sample import FusedMarkovScratch, fused_markov_sample_block
from ee_fast_accept_sampling import fast_exact_accept_sampling


class DummyVanillaMarkov(nn.Module):
    def __init__(self, vocab: int, rank: int, device: torch.device):
        super().__init__()
        self.markov_w1 = nn.Embedding(vocab, rank, device=device, dtype=torch.bfloat16)
        self.markov_w2 = nn.Linear(rank, vocab, bias=False, device=device, dtype=torch.bfloat16)
        nn.init.normal_(self.markov_w1.weight, std=0.1)
        nn.init.normal_(self.markov_w2.weight, std=0.1)

    def compute_step_bias(self, token_ids: torch.Tensor, hidden_states=None) -> torch.Tensor:
        return self.markov_w2(self.markov_w1(token_ids.long()))


def cuda_ms(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main():
    torch.manual_seed(42)
    device = torch.device("cuda")
    V = 131072
    R = 256
    mh = DummyVanillaMarkov(V, R, device)

    # 1. Exactness of corrected_out, logz, qcand, greedy tokens
    bs, K = 8, 4
    base = torch.randn((bs, K, V), dtype=torch.bfloat16, device=device) * 2.0
    anchor = torch.randint(0, V, (bs,), dtype=torch.int64, device=device)
    temps = torch.full((bs,), 0.7, dtype=torch.float32, device=device)
    greedy_all = torch.ones((bs,), dtype=torch.int32, device=device)
    scratch = FusedMarkovScratch(32, V, device)
    corr_out = torch.empty((bs, K, V), dtype=torch.bfloat16, device=device)
    logz_out = torch.empty((bs, K), dtype=torch.float32, device=device)
    nan_out = torch.empty((bs, K), dtype=torch.int32, device=device)
    qcand_out = torch.empty((bs, K), dtype=torch.float32, device=device)
    tok_out = torch.empty((bs, K), dtype=torch.int64, device=device)

    fused_markov_sample_block(
        markov_head=mh, base_logits=base, first_prev_tokens=anchor,
        temperatures=temps, greedy_i32=greedy_all,
        corrected_out=corr_out, draft_logz_out=logz_out,
        draft_nan_out=nan_out, draft_qcand_out=qcand_out,
        out_tokens_2d=tok_out, scratch=scratch,
    )
    # Reference greedy
    prev = anchor.clone()
    ref_toks, ref_corr = [], []
    for k in range(K):
        sl = base[:, k, :] + mh.compute_step_bias(prev, None)
        nt = torch.argmax(sl, dim=-1)
        ref_toks.append(nt)
        ref_corr.append(sl)
        prev = nt
    ref_toks = torch.stack(ref_toks, dim=1)
    ref_corr = torch.stack(ref_corr, dim=1)
    ref_s = ref_corr.float() / temps[:, None, None]
    ref_logz = torch.logsumexp(ref_s, dim=-1)
    ref_p = torch.softmax(ref_s, dim=-1)
    ref_qc = torch.gather(ref_p, -1, ref_toks.unsqueeze(-1)).squeeze(-1)

    print(f"[GREEDY] tok_eq={torch.equal(tok_out, ref_toks)} corr_max_diff={(corr_out - ref_corr).abs().max().item():.6f} "
          f"logz_err={(logz_out - ref_logz).abs().max().item():.2e} qcand_err={(qcand_out - ref_qc).abs().max().item():.2e}")
    assert torch.equal(tok_out, ref_toks)
    assert (corr_out - ref_corr).abs().max().item() == 0.0
    assert (logz_out - ref_logz).abs().max().item() < 1e-4
    assert (qcand_out - ref_qc).abs().max().item() < 1e-4

    # 2. Stochastic MC parity + CUDA graph replay randomness test (small 1-row distribution with 10 active logits)
    # Put 8 prominent tokens on row 0, run 8000 replays inside a CUDA Graph!
    bs_mc, K_mc = 1, 1
    base_mc = torch.full((1, 1, V), -40.0, dtype=torch.bfloat16, device=device)
    active_ids = [10, 500, 1024, 4099, 12345, 65535, 100001, 131070]
    active_vals = [3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.2, -0.1]
    for tid, val in zip(active_ids, active_vals):
        base_mc[0, 0, tid] = val
    # Zero markov bias for clean exact reference
    mh_zero = DummyVanillaMarkov(V, R, device)
    mh_zero.markov_w1.weight.data.zero_()
    mh_zero.markov_w2.weight.data.zero_()
    t_mc = torch.tensor([0.7], dtype=torch.float32, device=device)
    g_mc = torch.tensor([0], dtype=torch.int32, device=device)
    anc_mc = torch.tensor([0], dtype=torch.int64, device=device)
    c_mc = torch.empty((1, 1, V), dtype=torch.bfloat16, device=device)
    lz_mc = torch.empty((1, 1), dtype=torch.float32, device=device)
    nn_mc = torch.empty((1, 1), dtype=torch.int32, device=device)
    qc_mc = torch.empty((1, 1), dtype=torch.float32, device=device)
    tk_mc = torch.empty((1, 1), dtype=torch.int64, device=device)
    sc_mc = FusedMarkovScratch(4, V, device)

    # Warmup & capture CUDA Graph
    for _ in range(3):
        fused_markov_sample_block(
            markov_head=mh_zero, base_logits=base_mc, first_prev_tokens=anc_mc,
            temperatures=t_mc, greedy_i32=g_mc, corrected_out=c_mc,
            draft_logz_out=lz_mc, draft_nan_out=nn_mc, draft_qcand_out=qc_mc,
            out_tokens_2d=tk_mc, scratch=sc_mc,
        )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fused_markov_sample_block(
            markov_head=mh_zero, base_logits=base_mc, first_prev_tokens=anc_mc,
            temperatures=t_mc, greedy_i32=g_mc, corrected_out=c_mc,
            draft_logz_out=lz_mc, draft_nan_out=nn_mc, draft_qcand_out=qc_mc,
            out_tokens_2d=tk_mc, scratch=sc_mc,
        )
    N_MC = 6000
    counts = torch.zeros(V, dtype=torch.int64, device=device)
    ones = torch.ones((1,), dtype=torch.int64, device=device)
    for _ in range(N_MC):
        sc_mc.seed_buf.add_(17)
        g.replay()
        counts.scatter_add_(0, tk_mc.view(-1), ones)
    emp = counts.float() / N_MC
    ref_mc = torch.softmax(base_mc[0, 0].float() / 0.7, dim=-1)
    tv = 0.5 * (emp - ref_mc).abs().sum().item()
    print(f"[CUDA-GRAPH MC N={N_MC}] TV={tv:.5f} (active emp={[round(emp[i].item(),3) for i in active_ids[:4]]} vs ref={[round(ref_mc[i].item(),3) for i in active_ids[:4]]})")
    assert tv < 0.025, f"MC TV too high: {tv}"

    # 3. Parity of fast_exact_accept_sampling with vs without precomputed draft stats
    bs2, K2 = 20, 3
    W2 = K2 + 1
    base2 = torch.randn((bs2, K2, V), dtype=torch.bfloat16, device=device) * 3.0
    tlog2 = torch.randn((bs2, W2, V), dtype=torch.bfloat16, device=device) * 3.0
    anc2 = torch.randint(0, V, (bs2,), dtype=torch.int64, device=device)
    t2 = torch.full((bs2,), 0.7, dtype=torch.float32, device=device)
    tp2 = torch.full((bs2,), 0.95, dtype=torch.float32, device=device)
    g2 = torch.zeros((bs2,), dtype=torch.int32, device=device)
    c2 = torch.empty((bs2, K2, V), dtype=torch.bfloat16, device=device)
    lz2 = torch.empty((bs2, K2), dtype=torch.float32, device=device)
    nn2 = torch.empty((bs2, K2), dtype=torch.int32, device=device)
    qc2 = torch.empty((bs2, K2), dtype=torch.float32, device=device)
    tk2 = torch.empty((bs2, K2), dtype=torch.int64, device=device)
    sc2 = FusedMarkovScratch(32, V, device)
    fused_markov_sample_block(
        markov_head=mh, base_logits=base2, first_prev_tokens=anc2,
        temperatures=t2, greedy_i32=g2, corrected_out=c2,
        draft_logz_out=lz2, draft_nan_out=nn2, draft_qcand_out=qc2,
        out_tokens_2d=tk2, scratch=sc2,
    )
    cand2 = torch.cat([anc2[:, None], tk2], dim=1)
    ua = torch.rand((bs2, K2), dtype=torch.float32, device=device)
    uf = torch.rand((bs2,), dtype=torch.float32, device=device)
    cl_a, bn_a, _ = fast_exact_accept_sampling(
        candidates=cand2, target_logits=tlog2, draft_logits=c2,
        temperatures=t2, top_ps=tp2, need_top_p=True,
        uniform_samples=ua, uniform_samples_final=uf,
    )
    cl_b, bn_b, _ = fast_exact_accept_sampling(
        candidates=cand2, target_logits=tlog2, draft_logits=c2,
        temperatures=t2, top_ps=tp2, need_top_p=True,
        uniform_samples=ua, uniform_samples_final=uf,
        precomputed_draft_logz=lz2, precomputed_draft_nan=nn2, precomputed_draft_qcand=qc2,
    )
    print(f"[ACCEPT PRECOMPUTED PARITY] cl_eq={torch.equal(cl_a, cl_b)} bonus_eq={torch.equal(bn_a, bn_b)}")
    assert torch.equal(cl_a, cl_b) and torch.equal(bn_a, bn_b)

    # 4. Speed Benchmark: Stock Markov Sampling vs Fused Markov Sampling + Accept Sampling
    from sglang.kernels.ops.speculative.dspark.dspark_draft_model import SampleStepTokens
    for K_b in (3, 7):
        W_b = K_b + 1
        bs_b = 20
        base_b = torch.randn((bs_b, K_b, V), dtype=torch.bfloat16, device=device) * 3.0
        tlog_b = torch.randn((bs_b, W_b, V), dtype=torch.bfloat16, device=device) * 3.0
        # Realistic sharp target logits (top token +10)
        tlog_b[:, :, 42] += 12.0
        anc_b = torch.randint(0, V, (bs_b,), dtype=torch.int64, device=device)
        t_b = torch.full((bs_b,), 0.7, dtype=torch.float32, device=device)
        tp_b = torch.full((bs_b,), 0.95, dtype=torch.float32, device=device)
        gm_b = torch.zeros((bs_b,), dtype=torch.bool, device=device)
        gi_b = torch.zeros((bs_b,), dtype=torch.int32, device=device)
        exp_b = torch.empty((bs_b, V), dtype=torch.float32, device=device)
        corr_b = torch.empty((bs_b, K_b, V), dtype=torch.bfloat16, device=device)
        lz_b = torch.empty((bs_b, K_b), dtype=torch.float32, device=device)
        nn_b = torch.empty((bs_b, K_b), dtype=torch.int32, device=device)
        qc_b = torch.empty((bs_b, K_b), dtype=torch.float32, device=device)
        tk_b = torch.empty((bs_b, K_b), dtype=torch.int64, device=device)
        sc_b = FusedMarkovScratch(32, V, device)

        def run_stock_markov():
            prev = anc_b
            toks, corrs = [], []
            for k in range(K_b):
                sl = base_b[:, k, :] + mh.compute_step_bias(prev, None)
                noise = exp_b.exponential_()
                nt = SampleStepTokens.execute(step_logits=sl, temperatures=t_b, greedy_mask=gm_b, exp_noise=noise)
                toks.append(nt)
                corrs.append(sl.unsqueeze(1))
                prev = nt
            cat = torch.cat(corrs, dim=1)
            corr_b.copy_(cat)
            return torch.stack(toks, dim=1)

        def run_fused_markov():
            return fused_markov_sample_block(
                markov_head=mh, base_logits=base_b, first_prev_tokens=anc_b,
                temperatures=t_b, greedy_i32=gi_b, corrected_out=corr_b,
                draft_logz_out=lz_b, draft_nan_out=nn_b, draft_qcand_out=qc_b,
                out_tokens_2d=tk_b, scratch=sc_b,
            )

        cand_b = torch.cat([anc_b[:, None], run_fused_markov()], dim=1)

        def run_fast_acc_no_pre():
            return fast_exact_accept_sampling(
                candidates=cand_b, target_logits=tlog_b, draft_logits=corr_b,
                temperatures=t_b, top_ps=tp_b, need_top_p=True,
            )

        def run_fast_acc_pre():
            return fast_exact_accept_sampling(
                candidates=cand_b, target_logits=tlog_b, draft_logits=corr_b,
                temperatures=t_b, top_ps=tp_b, need_top_p=True,
                precomputed_draft_logz=lz_b, precomputed_draft_nan=nn_b, precomputed_draft_qcand=qc_b,
            )

        ms_sm = cuda_ms(run_stock_markov)
        ms_fm = cuda_ms(run_fused_markov)
        ms_an = cuda_ms(run_fast_acc_no_pre)
        ms_ap = cuda_ms(run_fast_acc_pre)
        print(f"[BENCH B=20 K={K_b}] Markov: stock={ms_sm:.3f}ms -> fused={ms_fm:.3f}ms ({ms_sm/ms_fm:.2f}x) | "
              f"Accept: fast_nopre={ms_an:.3f}ms -> fast_pre={ms_ap:.3f}ms (total saved vs stock markov: {ms_sm - ms_fm + ms_an - ms_ap:.3f}ms)")


if __name__ == "__main__":
    main()
