"""Experimental Spark DSpark backbone for SGLang 0.5.20."""

import torch
from torch import nn

from sglang.srt.layers.activation import GeluAndMul
from sglang.srt.layers.linear import ColumnParallelLinear
from sglang.srt.models.dflash import DFlashAttention, DFlashDecoderLayer
from sglang.srt.models.dspark import DSparkDraftModel, gather_and_crop_vocab, project_through_lm_head


class SparkDSparkAttention(DFlashAttention):
    def __init__(self, config, layer_id, quant_config=None, prefix=''):
        super().__init__(config, layer_id, quant_config, prefix)
        del self.q_norm, self.k_norm
        self.g_proj = ColumnParallelLinear(config.hidden_size, self.total_num_heads, bias=False,
                                           prefix=f'{prefix}.g_proj')

    def forward(self, positions, hidden_states, forward_batch):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v, forward_batch)
        gate, _ = self.g_proj(hidden_states)
        gate = gate.float().sigmoid().to(attn_output.dtype)
        head_output = attn_output.view(-1, self.num_heads, self.head_dim) * gate.unsqueeze(-1)
        output, _ = self.o_proj(head_output.reshape_as(attn_output))
        return output

    def apply_k_norm(self, k):
        return k


class SparkDSparkLayer(DFlashDecoderLayer):
    attention_cls = SparkDSparkAttention

    def __init__(self, config, *args, **kwargs):
        # Instantiate the base projection modules, then install the GGUF activation.
        super().__init__(config, *args, **kwargs)
        self.mlp.act_fn = GeluAndMul(approximate='tanh')


class SparkDSparkDraftModel(DSparkDraftModel):
    decoder_layer_cls = SparkDSparkLayer
    supports_fused_context_kv = False

    def __init__(self, config, quant_config=None, prefix=''):
        import copy

        config = copy.copy(config)
        if config.hidden_act != 'gelu':
            raise ValueError('Spark DSpark requires the GGUF GELU activation')
        config.hidden_act = 'silu'
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self.aux_hidden_norm_weight = nn.Parameter(
            torch.empty(self.num_context_features, config.hidden_size, dtype=torch.float32),
            requires_grad=False,
        )

    def project_target_hidden(self, target_hidden):
        if target_hidden.ndim != 2 or target_hidden.shape[-1] != self.fc.in_features:
            raise ValueError('unexpected Spark DSpark target feature shape')
        features = target_hidden.reshape(-1, *self.aux_hidden_norm_weight.shape).float()
        scale = (features.square().mean(-1, keepdim=True) + self.config.rms_norm_eps).rsqrt()
        normalized = (features * scale * self.aux_hidden_norm_weight).flatten(1)
        return self.hidden_norm(self.fc(normalized.to(self.fc.weight.dtype)))

    def _build_fused_kv_write_bundle(self, pool):
        return None

    def _stacked_ctx_kv_params(self):
        return None

    def compute_base_logits(self, hidden):
        lm_head = self.lm_head
        if lm_head is None:
            raise RuntimeError('attach the pinned Target LM head before drafting')
        if self.logits_mup_width_multiplier:
            hidden = hidden / self.logits_mup_width_multiplier
        local_logits = project_through_lm_head(hidden, lm_head)
        if not hasattr(lm_head, 'org_vocab_size'):
            if local_logits.shape[-1] < self.config.vocab_size:
                raise ValueError('unexpected Target vocab width')
            return local_logits[..., :self.config.vocab_size], None
        return gather_and_crop_vocab(local_logits, lm_head), None


EntryClass = SparkDSparkDraftModel
