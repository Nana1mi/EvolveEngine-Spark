"""Self-contained benchmark helpers for standalone reproduction of EvolveEngine-Spark evaluations.

All routines here are dependency-free beyond standard PyTorch / Triton / Python stdlib so that
every script under ``benchmarks/`` runs directly from a fresh clone of this repository without
requiring internal lab harness modules.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any

import torch
import triton
import triton.language as tl


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read a ``.jsonl`` or ``.jsonl.gz`` file into a list of dicts."""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    rows: list[dict[str, Any]] = []
    with opener(p, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query [B, Hq, S, D] and key [B, Hkv, S, D]."""
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


@torch.no_grad()
def filter_top_p(logits: torch.Tensor, temp: float = 0.7, top_p: float = 0.95) -> torch.Tensor:
    """Temperature-scaled top-p filtered probability distribution over the last dimension."""
    x = logits.float() / max(1e-6, float(temp))
    probs = torch.softmax(x, dim=-1)
    if top_p >= 0.9999:
        return probs
    s_probs, s_idx = torch.sort(probs, dim=-1, descending=True)
    csum = torch.cumsum(s_probs, dim=-1)
    keep = (csum - s_probs) <= top_p
    keep[..., 0] = True
    s_probs = s_probs * keep.float()
    s_probs = s_probs / s_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    out = torch.zeros_like(probs)
    out.scatter_(-1, s_idx, s_probs)
    return out


def compute_skive_inspired_layer_budgets(
    layer_importance_weights: list[float],
    total_k: int,
    k_min: int,
    k_max: int,
) -> list[int]:
    """SKIVE-inspired non-uniform per-layer block budget allocation.

    Maximizes the separable concave surrogate utility
    ``sum_l w_l * log(1 + k_l / 8.0)`` subject to ``sum_l k_l == total_k`` and
    ``k_min <= k_l <= k_max`` via exact greedy marginal-gain allocation (which is
    globally optimal for concave separable objectives).

    Note: This is a SKIVE-inspired per-layer budget allocation baseline using a
    concave surrogate utility over measured per-layer attention-mass dispersion,
    rather than the full original SKIVE dynamic programming solver over empirical
    per-position acceptance probability curves.
    """
    n_l = len(layer_importance_weights)
    w = [max(0.05, float(x)) for x in layer_importance_weights]
    ks = [int(k_min)] * n_l
    rem = int(total_k) - sum(ks)
    while rem > 0:
        best_l = -1
        best_gain = -1.0
        for l_idx in range(n_l):
            if ks[l_idx] >= k_max:
                continue
            gain = w[l_idx] * (
                math.log(1.0 + (ks[l_idx] + 1) / 8.0) - math.log(1.0 + ks[l_idx] / 8.0)
            )
            if gain > best_gain:
                best_gain = gain
                best_l = l_idx
        if best_l < 0:
            break
        ks[best_l] += 1
        rem -= 1
    return ks


# Backward-compatible alias for older harness imports
compute_skive_dp_layer_budgets = compute_skive_inspired_layer_budgets


@triton.jit
def _qwen_chunked_causal_flash_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    Q_START,
    Q_LEN,
    KV_LEN,
    SM_SCALE,
    stride_qh,
    stride_qq,
    stride_kh,
    stride_kl,
    stride_oh,
    stride_oq,
    GQA: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    h_kv = pid_h // GQA

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < Q_LEN
    q_abs = Q_START + offs_m
    offs_d = tl.arange(0, D)

    q_ptrs = Q_ptr + pid_h * stride_qh + offs_m[:, None] * stride_qq + offs_d[None, :]
    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

    scale_log2 = SM_SCALE * 1.4426950408889634
    m_i = tl.full((BLOCK_M,), -1e9, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

    max_kv = tl.minimum(KV_LEN, Q_START + (pid_m + 1) * BLOCK_M)
    kb_base = K_ptr + h_kv * stride_kh
    vb_base = V_ptr + h_kv * stride_kh
    offs_n_base = tl.arange(0, BLOCK_N)

    full_end = Q_START + pid_m * BLOCK_M
    n_pos = 0
    while n_pos + BLOCK_N <= full_end:
        offs_n = n_pos + offs_n_base
        k = tl.load(kb_base + offs_n[:, None] * stride_kl + offs_d[None, :])
        v = tl.load(vb_base + offs_n[:, None] * stride_kl + offs_d[None, :])
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
        m_i = m_ij
        n_pos += BLOCK_N

    while n_pos < max_kv:
        offs_n = n_pos + offs_n_base
        vm = offs_n < KV_LEN
        k = tl.load(kb_base + offs_n[:, None] * stride_kl + offs_d[None, :], mask=vm[:, None], other=0.0)
        v = tl.load(vb_base + offs_n[:, None] * stride_kl + offs_d[None, :], mask=vm[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
        causal = offs_n[None, :] <= q_abs[:, None]
        qk = tl.where(vm[None, :] & causal, qk, -1e9)
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
        m_i = m_ij
        n_pos += BLOCK_N

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out = (acc * inv_l[:, None]).to(tl.bfloat16)
    o_ptrs = O_ptr + pid_h * stride_oh + offs_m[:, None] * stride_oq + offs_d[None, :]
    tl.store(o_ptrs, out, mask=mask_m[:, None])


@torch.no_grad()
def triton_chunked_causal_gqa_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_start: int,
) -> torch.Tensor:
    """Chunked causal GQA FlashAttention in Triton for [1, H_Q, Sc, D] queries."""
    _, h_q, sc, d = q.shape
    h_kv = k.shape[1]
    kv_len = k.shape[2]
    gqa = h_q // h_kv
    q2 = q[0].contiguous()
    k2 = k[0].contiguous()
    v2 = v[0].contiguous()
    out = torch.empty_like(q2)
    block_m, block_n = 64, 64
    grid = (triton.cdiv(sc, block_m), h_q)
    _qwen_chunked_causal_flash_kernel[grid](
        q2, k2, v2, out,
        q_start, sc, kv_len, 1.0 / math.sqrt(d),
        q2.stride(0), q2.stride(1),
        k2.stride(0), k2.stride(1),
        out.stride(0), out.stride(1),
        GQA=gqa, D=d, BLOCK_M=block_m, BLOCK_N=block_n,
        num_warps=4, num_stages=2,
    )
    return out.unsqueeze(0)


@torch.no_grad()
def prefill_chunked_kv_fast(
    model,
    input_ids: torch.Tensor,
    chunk_size: int = 4096,
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    """Zero-OOM Triton chunked causal prefill returning per-layer BF16 K/V caches and final hidden."""
    L = input_ids.shape[1]
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    h_q = cfg.num_attention_heads
    h_kv = cfg.num_key_value_heads
    d = cfg.hidden_size // h_q
    dev = input_ids.device

    k_caches = [torch.empty((h_kv, L, d), dtype=torch.bfloat16, device=dev) for _ in range(n_layers)]
    v_caches = [torch.empty((h_kv, L, d), dtype=torch.bfloat16, device=dev) for _ in range(n_layers)]

    last_h = None
    for s0 in range(0, L, chunk_size):
        s1 = min(L, s0 + chunk_size)
        ids_c = input_ids[:, s0:s1]
        pos = torch.arange(s0, s1, device=dev, dtype=torch.long).unsqueeze(0)
        h = model.model.embed_tokens(ids_c)
        cos, sin = model.model.rotary_emb(h, pos)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        sc = s1 - s0
        for li, layer in enumerate(model.model.layers):
            resid = h
            hn = layer.input_layernorm(h)
            sa = layer.self_attn
            q = sa.q_proj(hn).view(1, sc, h_q, d).transpose(1, 2)
            k = sa.k_proj(hn).view(1, sc, h_kv, d).transpose(1, 2)
            v = sa.v_proj(hn).view(1, sc, h_kv, d).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            k_caches[li][:, s0:s1, :] = k[0]
            v_caches[li][:, s0:s1, :] = v[0]
            ao = triton_chunked_causal_gqa_attn(
                q,
                k_caches[li][:, :s1, :].unsqueeze(0),
                v_caches[li][:, :s1, :].unsqueeze(0),
                q_start=s0,
            )
            ao = ao.transpose(1, 2).contiguous().view(1, sc, h_q * d)
            h = resid + sa.o_proj(ao)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        if s1 == L:
            last_h = model.model.norm(h[:, -1:, :])
    return k_caches, v_caches, last_h


@torch.no_grad()
def build_block_summaries(
    k_caches: list[torch.Tensor],
    b_blk: int = 64,
    sink_tok: int = 128,
    recent_tok: int = 256,
) -> list[dict[str, Any]]:
    """Precompute per-layer block summaries (k_mean, k_rad, k_min, k_max) for body blocks."""
    n_layers = len(k_caches)
    h_kv, L, d = k_caches[0].shape
    body_lo = sink_tok
    body_hi = max(body_lo, L - recent_tok)
    n_blks = (body_hi - body_lo) // b_blk
    eff_hi = body_lo + n_blks * b_blk
    summaries = []
    for li in range(n_layers):
        kb = k_caches[li][:, body_lo:eff_hi, :].view(h_kv, n_blks, b_blk, d).float()
        k_mean = kb.mean(dim=2)
        k_min = kb.amin(dim=2)
        k_max = kb.amax(dim=2)
        k_rad = torch.maximum((k_max - k_mean).abs(), (k_mean - k_min).abs())
        summaries.append({
            "body_lo": body_lo,
            "body_hi": eff_hi,
            "n_blks": n_blks,
            "k_mean": k_mean,
            "k_rad": k_rad,
            "k_min": k_min,
            "k_max": k_max,
        })
    return summaries


def eval_block_pair(ref_blk: dict[str, Any], cand_blk: dict[str, Any]) -> dict[str, Any]:
    """Compare dense reference logits vs candidate sparse logits over locked verify slots."""
    rc = ref_blk["candidates"].reshape(-1).long()
    cc = cand_blk["candidates"].reshape(-1).long()
    same_cand_slots = [int(rc[i] == cc[i]) for i in range(min(len(rc), len(cc)))]
    same_all = bool(torch.equal(rc, cc))
    n_locked = 0
    for s in same_cand_slots:
        if s == 1:
            n_locked += 1
        else:
            break
    if n_locked == 0:
        n_locked = 1

    rl = ref_blk["raw_logits"].float()
    cl = cand_blk["raw_logits"].float()
    if rl.ndim == 3:
        rl, cl = rl[0], cl[0]
    Q = min(rl.shape[0], cl.shape[0])
    rl, cl = rl[:Q], cl[:Q]

    pr = filter_top_p(rl, temp=0.7, top_p=0.95)
    pc = filter_top_p(cl, temp=0.7, top_p=0.95)
    tv_slots = (0.5 * (pr - pc).abs().sum(dim=-1)).tolist()

    pr_u = torch.softmax(rl / 0.7, dim=-1)
    pc_u = torch.softmax(cl / 0.7, dim=-1)
    tv_unfilt = (0.5 * (pr_u - pc_u).abs().sum(dim=-1)).tolist()
    top1 = (rl.argmax(dim=-1) == cl.argmax(dim=-1)).int().tolist()

    draft_toks = rc[1:]
    K = len(draft_toks)
    p_ref_c = [float(pr[j, draft_toks[j]].item()) for j in range(K)]
    p_cand_c = [float(pc[j, draft_toks[j]].item()) for j in range(K)]
    e_ref, e_cand = 1.0, 1.0
    sr, sc_ = 1.0, 1.0
    for j in range(K):
        sr *= p_ref_c[j]
        sc_ *= p_cand_c[j]
        e_ref += sr
        e_cand += sc_

    g_ref = 1
    for j in range(K):
        if int(rl[j].argmax().item()) == int(draft_toks[j].item()):
            g_ref += 1
        else:
            break
    g_cand = 1
    for j in range(K):
        if int(cl[j].argmax().item()) == int(draft_toks[j].item()):
            g_cand += 1
        else:
            break

    return {
        "same_all_candidates": same_all,
        "n_locked_slots": n_locked,
        "tv_locked_mean": round(sum(tv_slots[:n_locked]) / n_locked, 5),
        "tv_mean": round(sum(tv_slots) / Q, 5),
        "tv_slot0": round(tv_slots[0], 5),
        "tv_slots_0_3": round(sum(tv_slots[:min(4, n_locked)]) / min(4, n_locked), 5),
        "tv_slots_4_7": round(sum(tv_slots[4:]) / max(1, Q - 4), 5),
        "tv_by_slot": [round(x, 5) for x in tv_slots],
        "tv_unfilt_mean": round(sum(tv_unfilt[:n_locked]) / n_locked, 5),
        "top1_rate": round(sum(top1[:n_locked]) / n_locked, 4),
        "top1_slot0": top1[0],
        "e_commit_ref": round(e_ref, 4),
        "e_commit_cand": round(e_cand, 4),
        "e_commit_ratio": round(e_cand / max(1e-6, e_ref), 4),
        "greedy_commit_ref": g_ref,
        "greedy_commit_cand": g_cand,
    }


def eval_skive_far_frr(
    ref_blk: dict[str, Any],
    cand_blk: dict[str, Any],
    n_mc: int = 1024,
) -> dict[str, Any]:
    """Coupled speculative verification fidelity metrics (TV, Top-1, cFA, cFR, PM, TP)."""
    base = eval_block_pair(ref_blk, cand_blk)
    rc = ref_blk["candidates"].reshape(-1).long()
    draft_toks = rc[1:]
    K = len(draft_toks)

    rl = ref_blk["raw_logits"].float()
    cl = cand_blk["raw_logits"].float()
    if rl.ndim == 3:
        rl, cl = rl[0], cl[0]
    pr = filter_top_p(rl[: K + 1], temp=0.7, top_p=0.95)
    pc = filter_top_p(cl[: K + 1], temp=0.7, top_p=0.95)

    q_arr = None
    for kname in ("draft_probs", "draft_prob", "cand_probs"):
        if kname in ref_blk:
            q_arr = ref_blk[kname].float().reshape(-1)
            break

    a_ref: list[float] = []
    a_sp: list[float] = []
    for j in range(K):
        pr_j = float(pr[j, draft_toks[j]].item())
        pc_j = float(pc[j, draft_toks[j]].item())
        if q_arr is not None and j < len(q_arr) and float(q_arr[j].item()) > 1e-6:
            qj = float(q_arr[j].item())
            a_ref.append(min(1.0, pr_j / qj))
            a_sp.append(min(1.0, pc_j / qj))
        else:
            a_ref.append(pr_j)
            a_sp.append(pc_j)

    tp_slots = [min(r, s) for r, s in zip(a_ref, a_sp)]
    fa_slots = [max(0.0, s - r) for r, s in zip(a_ref, a_sp)]
    fr_slots = [max(0.0, r - s) for r, s in zip(a_ref, a_sp)]

    sum_ref_acc = sum(a_ref)
    sum_ref_rej = sum(1.0 - r for r in a_ref)
    sum_fa = sum(fa_slots)
    sum_fr = sum(fr_slots)

    gen = torch.Generator(device="cpu").manual_seed(20261212)
    u = torch.rand((n_mc, K), generator=gen)
    ar_t = torch.tensor(a_ref, dtype=torch.float32).unsqueeze(0)
    as_t = torch.tensor(a_sp, dtype=torch.float32).unsqueeze(0)
    acc_r = u <= ar_t
    acc_s = u <= as_t
    pref_r = torch.cumprod(acc_r.int(), dim=1)
    pref_s = torch.cumprod(acc_s.int(), dim=1)
    len_r = pref_r.sum(dim=1)
    len_s = pref_s.sum(dim=1)
    exact_prefix_match = float((len_r == len_s).float().mean().item())
    fa_committed = float(((pref_s == 1) & (pref_r == 0)).float().sum().item())
    fr_committed = float(((pref_r == 1) & (pref_s == 0)).float().sum().item())
    tot_s_committed = max(1.0, float(pref_s.sum().item()))
    tot_r_committed = max(1.0, float(pref_r.sum().item()))
    tp_commit_len = float(torch.minimum(len_r, len_s).float().mean().item()) + 1.0

    g_fa = sum(
        1
        for j in range(K)
        if int(cl[j].argmax().item()) == int(draft_toks[j].item())
        and int(rl[j].argmax().item()) != int(draft_toks[j].item())
    )
    g_fr = sum(
        1
        for j in range(K)
        if int(rl[j].argmax().item()) == int(draft_toks[j].item())
        and int(cl[j].argmax().item()) != int(draft_toks[j].item())
    )

    base.update({
        "K": K,
        "true_draft_accept_ref": round((base["e_commit_ref"] - 1.0) / max(1, K), 4),
        "true_draft_accept_cand": round((base["e_commit_cand"] - 1.0) / max(1, K), 4),
        "slot_tp_mean": round(sum(tp_slots) / max(1, K), 5),
        "slot_fa_mean": round(sum_fa / max(1, K), 5),
        "slot_fr_mean": round(sum_fr / max(1, K), 5),
        "cond_far": round(sum_fa / max(1e-6, sum_ref_rej), 5),
        "cond_frr": round(sum_fr / max(1e-6, sum_ref_acc), 5),
        "coupled_prefix_match_rate": round(exact_prefix_match, 4),
        "coupled_fa_token_frac": round(fa_committed / tot_s_committed, 5),
        "coupled_fr_token_frac": round(fr_committed / tot_r_committed, 5),
        "skive_tp_commit_len": round(tp_commit_len, 4),
        "skive_tp_commit_ratio": round(tp_commit_len / max(1e-6, base["e_commit_ref"]), 4),
        "greedy_fa_slots": g_fa,
        "greedy_fr_slots": g_fr,
    })
    return base


def load_eval_prompts_or_fallback(
    prompts_jsonl: str | Path | None = None,
    banks_dir: str | Path | None = None,
    n_prompts: int = 10,
) -> list[str]:
    """Load real long-context evaluation prompts from JSONL, or deterministic fallback prose."""
    if prompts_jsonl is not None:
        p = Path(prompts_jsonl)
        if p.exists():
            rows = load_jsonl(p)
            texts = [
                r["messages"][-1]["content"] if "messages" in r else str(r.get("prompt", r.get("text", "")))
                for r in rows
            ]
            return [t for t in texts if t][:n_prompts]

    if banks_dir is not None:
        bd = Path(banks_dir)
        w4_p = bd / "W4_long_20x64k_baseline_cert.jsonl.gz"
        q_p = bd / "Q_tasks_baseline_cert.jsonl.gz"
        if w4_p.exists() and q_p.exists():
            w4 = load_jsonl(w4_p)
            cert480 = load_jsonl(q_p)
            lbv2 = [t for t in cert480 if t.get("task_domain") == "long_context_qa"]
            half = n_prompts // 2
            raw = [w4[i]["messages"][-1]["content"] for i in range(min(half, len(w4)))]
            raw += [lbv2[i]["messages"][-1]["content"] for i in range(min(n_prompts - len(raw), len(lbv2)))]
            if raw:
                return raw

    # Deterministic standalone technical-report prompts for clean-clone verification
    templates = [
        "Systems Engineering Audit Report #{i}: Analysis of batched speculative verification across grouped-query attention heads, DRAM bandwidth utilization, and page-table cache coherence across distributed worker nodes. Section {s} records measured tail latencies, token acceptance dynamics, and memory allocation invariants across long-horizon multi-turn workflows. ",
        "Distributed Storage & Compiler Monograph #{i}: Evaluation of asynchronous prefetch pipelines, quantized KV-cache compression with orthogonal Hadamard rotations, and static CUDA Graph replay schedules. Record {s} summarizes block-level variance statistics, split-K reduction stability, and throughput scaling curves under concurrent request arrivals. ",
    ]
    out: list[str] = []
    for idx in range(n_prompts):
        tpl = templates[idx % len(templates)]
        chunks = [tpl.format(i=idx + 1, s=s) for s in range(1, 140)]
        chunks.append(f"\nSummarize the main architectural findings of Report #{idx + 1} concisely:")
        out.append("".join(chunks))
    return out
