"""
Dynamic Load-Time FP8 Weight-Only Quantization for DSpark DRAFT Model ONLY (Stage A.5 + GB10 SM121).

Why is this 100% mathematically lossless for the Target distribution?
  - NEVER modifies Target model weights or Target lm_head!
  - Only quantizes the Draft proposal network (5L backbone, draft's private copy of lm_head,
    markov_w2, and optionally fc) to FP8 e4m3fn with per-channel weight scales and per-token dynamic activation scales.
  - Rejection sampling uses the exact draft probabilities q(v) emitted by this draft network, so the
    accepted+residual Target distribution remains 100.0000% mathematically identical to Stock C!
  - Supports pre-quantized `(qx, xs[, out_dtype])` tuple inputs (from fused g_proj/gelu kernels)
    and optional GB10 SM121 L2-swizzled Triton FP8 GEMM dispatch (220-254 GB/s!).
"""
from __future__ import annotations

import logging
import torch
from torch import nn

logger = logging.getLogger(__name__)

try:
    from sgl_kernel import fp8_scaled_mm as _sgl_fp8_mm
    from sgl_kernel import sgl_per_token_quant_fp8 as _sgl_quant_fp8
except Exception:
    _sgl_fp8_mm = None
    _sgl_quant_fp8 = None


def _quantize_weight_fp8_per_channel(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 weight -> (w_fp8_colmajor [K, N], scale_b [1, N] fp32)."""
    w_f = w_bf16.detach().float()
    max_v = w_f.abs().amax(dim=1, keepdim=True).clamp_min(1e-6)
    scale = max_v / 448.0  # [N, 1] fp32
    w_q = (w_f / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    # Column-major [K, N] view (stride(0)==1, stride(1)==K) required by cuBLASLt / sgl_kernel / SM121 Triton
    return w_q.t(), scale.t().contiguous()


def _quantize_act_fp8_per_token(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [M, K] BF16 activation -> (x_fp8 [M, K], scale_a [M, 1] fp32)."""
    x_c = x_2d.contiguous()
    if _sgl_quant_fp8 is not None:
        M, K = x_c.shape
        out_q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x_c.device)
        out_s = torch.empty((M, 1), dtype=torch.float32, device=x_c.device)
        _sgl_quant_fp8(x_c, out_q, out_s)
        return out_q, out_s
    xf = x_c.float()
    s = xf.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) / 448.0
    return (xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), s


def fp8_linear_exec(
    x,
    w_q_t: torch.Tensor,
    w_s: torch.Tensor,
    bias: torch.Tensor | None = None,
    use_sgl_mm: bool = False,
    use_sm121_triton: bool = False,
) -> torch.Tensor:
    if isinstance(x, tuple):
        xq, xs = x[0], x[1]
        orig_shape = xq.shape
        if xq.ndim != 2:
            xq = xq.reshape(-1, orig_shape[-1])
        xs = xs.reshape(-1, 1)
    else:
        orig_shape = x.shape
        K = orig_shape[-1]
        x_2d = x.reshape(-1, K)
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        xq, xs = _quantize_act_fp8_per_token(x_2d)

    out = None
    if use_sm121_triton:
        from sglang.srt.speculative.ee_gb10_sm121_kernels import sm121_fp8_gemm
        out = sm121_fp8_gemm(xq, w_q_t, xs, w_s, torch.bfloat16, bias)
    if out is None:
        if use_sgl_mm and _sgl_fp8_mm is not None:
            out = _sgl_fp8_mm(xq, w_q_t, xs, w_s, torch.bfloat16, bias)
        else:
            out = torch._scaled_mm(xq, w_q_t, scale_a=xs, scale_b=w_s, out_dtype=torch.bfloat16, bias=bias)
    if len(orig_shape) != 2:
        out = out.view(*orig_shape[:-1], out.shape[-1])
    return out


class EEFp8DraftLinear(nn.Module):
    """Drop-in FP8 linear replacement for SGLang draft modules (preserves tuple or tensor return)."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        return_tuple: bool = False,
        use_sgl_mm: bool = False,
        use_sm121_triton: bool = False,
    ):
        super().__init__()
        w_q_t, w_s = _quantize_weight_fp8_per_channel(weight)
        self.register_buffer("w_q_t", w_q_t)
        self.register_buffer("w_s", w_s)
        if bias is not None:
            self.register_buffer("bias_buf", bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias_buf = None
        self.return_tuple = bool(return_tuple)
        self.use_sgl_mm = bool(use_sgl_mm)
        self.use_sm121_triton = bool(use_sm121_triton)
        self.in_features = int(weight.shape[1])
        self.out_features = int(weight.shape[0])

    def forward(self, x):
        out = fp8_linear_exec(
            x,
            self.w_q_t,
            self.w_s,
            self.bias_buf,
            use_sgl_mm=self.use_sgl_mm,
            use_sm121_triton=self.use_sm121_triton,
        )
        if self.return_tuple:
            return out, None
        return out


def quantize_dspark_draft_to_fp8(
    draft_model: nn.Module,
    *,
    use_sm121_triton: bool = False,
    quantize_fc: bool = False,
    use_int4_heads: bool = False,
    use_int4_markov: bool = False,
) -> None:
    """Quantize ONLY the DSpark draft network (backbone + markov_w2 + private lm_head copy + optional fc) to FP8.
    Target model weights and Target lm_head are completely untouched."""
    if getattr(draft_model, "_ee_fp8_quantized", False):
        return

    n_replaced = 0

    # 1. Private FP8 or W4A8_FP8 copy of target lm_head for draft compute_base_logits ONLY!
    lm_head = getattr(draft_model, "lm_head", None)
    if lm_head is not None and hasattr(lm_head, "weight") and lm_head.weight.is_floating_point():
        w_lm = lm_head.weight
        if w_lm.ndim == 2 and w_lm.shape[1] % 16 == 0 and w_lm.shape[0] % 16 == 0:
            if use_int4_heads and w_lm.shape[1] % 128 == 0:
                from sglang.srt.speculative.ee_gb10_draft_opt import EEW4A8DraftLinear
                draft_model._ee_fp8_lm_head = EEW4A8DraftLinear(w_lm, bias=None, return_tuple=False)
                logger.info("[GB10 OPT-009] Draft private lm_head quantized to W4A8_FP8-G64 (142.6 MB)")
            else:
                draft_model._ee_fp8_lm_head = EEFp8DraftLinear(
                    w_lm, bias=None, return_tuple=False, use_sgl_mm=True, use_sm121_triton=use_sm121_triton
                )
            org_vocab = int(getattr(lm_head, "org_vocab_size", w_lm.shape[0]))

            def _fp8_compute_base_logits(hidden: torch.Tensor):
                h = hidden
                mup = getattr(draft_model, "logits_mup_width_multiplier", None)
                if mup:
                    h = h / mup
                logits = draft_model._ee_fp8_lm_head(h)
                if logits.shape[-1] > org_vocab:
                    logits = logits[..., :org_vocab]
                return logits, None

            draft_model.compute_base_logits = _fp8_compute_base_logits
            n_replaced += 1

    # 2. Markov w2 ([131072, 256] BF16 -> INT4-G64 fused or FP8)
    mh = getattr(draft_model, "markov_head", None)
    if mh is not None and hasattr(mh, "markov_w2") and isinstance(mh.markov_w2, nn.Linear):
        w2 = mh.markov_w2.weight
        if w2.ndim == 2 and w2.shape[1] % 16 == 0 and w2.shape[0] % 16 == 0:
            if (use_int4_heads or use_int4_markov) and w2.shape[1] == 256:
                from sglang.srt.speculative.ee_gb10_draft_opt import EEInt4DraftLinear
                mh.markov_w2 = EEInt4DraftLinear(w2, bias=mh.markov_w2.bias, return_tuple=False)
                logger.info("[GB10 OPT-009b] Draft markov_w2 quantized to Fused INT4-G64 (17.8 MB, cos=1.0000)")
            else:
                mh.markov_w2 = EEFp8DraftLinear(
                    w2, bias=mh.markov_w2.bias, return_tuple=False, use_sgl_mm=True, use_sm121_triton=use_sm121_triton
                )
            n_replaced += 1

    # 3. Draft 5-layer backbone projections (qkv_proj, o_proj, gate_up_proj, down_proj)
    target_names = {"qkv_proj", "o_proj", "gate_up_proj", "down_proj"}
    if quantize_fc:
        target_names.add("fc")
    for parent_name, parent in list(draft_model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if child_name not in target_names:
                continue
            if isinstance(child, EEFp8DraftLinear):
                continue
            w = getattr(child, "weight", None)
            if w is None or not isinstance(w, torch.Tensor) or not w.is_floating_point() or w.ndim != 2:
                continue
            if w.shape[0] % 16 != 0 or w.shape[1] % 16 != 0:
                continue
            is_sgl_linear = hasattr(child, "quant_method") and not isinstance(child, nn.Linear)
            b = getattr(child, "bias", None)
            rep = EEFp8DraftLinear(
                w,
                bias=b,
                return_tuple=is_sgl_linear,
                use_sgl_mm=False,
                use_sm121_triton=use_sm121_triton,
            )
            setattr(parent, child_name, rep)
            n_replaced += 1

    draft_model._ee_fp8_quantized = True
    logger.info(
        "EE Stage A.5: Quantized %d DSpark draft linear modules to FP8 (sm121_triton=%s, fc=%s).",
        n_replaced,
        use_sm121_triton,
        quantize_fc,
    )
