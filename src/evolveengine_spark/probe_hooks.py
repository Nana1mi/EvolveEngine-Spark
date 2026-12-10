"""Standalone pre-sampler and verify-logit probe hook source for overlay correctness audits."""

CLEAN_PROBE_PY = r'''import json
import os
from pathlib import Path
import torch

def _cfg():
    p = os.environ.get("EE_SA_CFG")
    if not p:
        return {}
    fp = Path(p)
    return json.loads(fp.read_bytes()) if fp.is_file() else {}

_LAST_REJ = {}
_PRE_SAMPLER_LOGITS = {}

def capture_pre_sampler_logits(batch, logits_output):
    if torch.cuda.is_current_stream_capturing():
        return
    cfg = _cfg()
    if cfg.get("mode") != "decode" or not getattr(batch, "rids", None):
        return
    chains = cfg.get("chains", {})
    if any(rid not in chains for rid in batch.rids):
        return
    if batch.forward_mode.is_decode():
        _PRE_SAMPLER_LOGITS["logits"] = logits_output.next_token_logits.detach().float().cpu()
        _PRE_SAMPLER_LOGITS["rids"] = list(batch.rids)
        _PRE_SAMPLER_LOGITS["positions"] = batch.positions.tolist()
        _PRE_SAMPLER_LOGITS["input_ids"] = batch.input_ids.tolist()

def force_and_save_decode(batch, logits_output, next_token_ids):
    if torch.cuda.is_current_stream_capturing():
        return next_token_ids
    cfg = _cfg()
    if cfg.get("mode") != "decode" or not getattr(batch, "rids", None):
        return next_token_ids
    chains = cfg.get("chains", {})
    if any(rid not in chains for rid in batch.rids):
        return next_token_ids
    res = next_token_ids.tolist()
    root = Path(cfg["root"])
    if batch.forward_mode.is_decode():
        snap = _PRE_SAMPLER_LOGITS.pop("logits", None)
        positions = batch.positions.tolist()
        for row, (rid, pos) in enumerate(zip(batch.rids, positions, strict=True)):
            info = chains[rid]
            offset = pos - info["anchor_pos"]
            toks = info["tokens"]
            if 0 <= offset < len(toks) and snap is not None:
                torch.save(
                    dict(
                        raw_logits=snap[row].to(torch.bfloat16),
                        input_token=int(batch.input_ids[row]),
                        pos=int(pos),
                        batch=len(batch.rids),
                    ),
                    root / f"dec-{rid}-{offset:03d}.pt",
                )
                if offset + 1 < len(toks):
                    res[row] = toks[offset + 1]
    else:
        for row, rid in enumerate(batch.rids):
            res[row] = chains[rid]["tokens"][0]
    return torch.tensor(res, dtype=next_token_ids.dtype, device=next_token_ids.device)

def record_verify_logits(candidates, target_logits, target_probs, draft_probs):
    if torch.cuda.is_current_stream_capturing():
        return
    cfg = _cfg()
    if cfg.get("mode") != "verify":
        return
    if candidates.shape[0] != cfg.get("batch", 1):
        return
    bs, slots = candidates.shape
    _LAST_REJ["data"] = dict(
        candidates=candidates.detach().cpu(),
        raw_logits=target_logits.detach().view(bs, slots, -1).to(torch.bfloat16).cpu(),
        p=target_probs.detach().float().cpu(),
        q=draft_probs.detach().float().cpu(),
    )

def record_verify_block(batch, candidates, prefix_lens, graph, layout, accept):
    if torch.cuda.is_current_stream_capturing():
        return
    cfg = _cfg()
    if cfg.get("mode") != "verify":
        return
    if len(batch.reqs) != cfg.get("batch", 1):
        return
    rids = [req.rid for req in batch.reqs]
    if cfg.get("rid_prefix") and not all(r.startswith(cfg["rid_prefix"]) for r in rids):
        return
    rej = _LAST_REJ.pop("data", None)
    if rej is None:
        return
    root = Path(cfg["root"])
    max_blocks = int(cfg.get("max_blocks", 12))
    blk = 0
    while (root / f"blk-{blk:02d}.pt").exists() and blk < max_blocks:
        blk += 1
    if blk >= max_blocks:
        return
    torch.save(
        dict(
            rids=rids,
            candidates=rej["candidates"],
            raw_logits=rej["raw_logits"],
            p=rej["p"],
            q=rej["q"],
            prefix_lens=prefix_lens.detach().cpu(),
            commit_lens=accept.commit_lens.detach().cpu(),
            out_tokens=accept.out_tokens.detach().cpu(),
            graph=bool(graph),
        ),
        root / f"blk-{blk:02d}.pt",
    )
'''
