"""vLLM implementation of per-pass Ouro weight substitution."""
from torch import nn
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.ouro import OuroDecoderLayer, OuroForCausalLM, OuroMLP, OuroModel
from vllm.model_executor.models.utils import maybe_prefix

NORMS = ("input_layernorm", "input_layernorm_2", "post_attention_layernorm", "post_attention_layernorm_2")


class OuroMixedDecoderLayer(OuroDecoderLayer):
    def __init__(self, config, cache_config=None, quant_config=None, prefix=""):
        super().__init__(config, cache_config, quant_config, prefix)
        self.pattern, self.alt_char = config.loop_pattern, config.alt_char
        if len(self.pattern) < config.total_ut_steps or set(self.pattern) - {"T", "B"}:
            raise ValueError(f"loop_pattern {self.pattern!r} does not cover {config.total_ut_steps} loops with T/B")
        a = self.self_attn
        self.alt = nn.Module()
        self.alt.self_attn = nn.Module()
        self.alt.self_attn.qkv_proj = QKVParallelLinear(self.hidden_size, a.head_dim, a.total_num_heads, a.total_num_kv_heads, bias=False,
                                                        quant_config=quant_config, prefix=f"{prefix}.alt.self_attn.qkv_proj")
        self.alt.self_attn.o_proj = RowParallelLinear(a.total_num_heads * a.head_dim, self.hidden_size, bias=False,
                                                      quant_config=quant_config, prefix=f"{prefix}.alt.self_attn.o_proj")
        self.alt.mlp = OuroMLP(self.hidden_size, config.intermediate_size, config.hidden_act, quant_config=quant_config,
                               prefix=f"{prefix}.alt.mlp")
        for name in NORMS:
            setattr(self.alt, name, RMSNorm(config.hidden_size, eps=config.rms_norm_eps))

    def forward(self, positions, hidden_states, current_ut, residual=None):
        """OuroDecoderLayer.forward with this pass's weights; the pass's own KV cache."""
        w = self.alt if self.pattern[current_ut] == self.alt_char else self
        a = self.self_attn
        if residual is None:
            residual = hidden_states
            hidden_states = w.input_layernorm(hidden_states)
        else:
            hidden_states, residual = w.input_layernorm(hidden_states, residual)
        qkv, _ = w.self_attn.qkv_proj(hidden_states)
        q, k, v = qkv.split([a.q_size, a.kv_size, a.kv_size], dim=-1)
        q, k = a.rotary_emb(positions, q, k)
        hidden_states, _ = w.self_attn.o_proj(a.attn[current_ut](q, k, v))
        hidden_states = w.input_layernorm_2(hidden_states)
        hidden_states, residual = w.post_attention_layernorm(hidden_states, residual)
        hidden_states = w.mlp(hidden_states)
        hidden_states = w.post_attention_layernorm_2(hidden_states)
        return hidden_states, residual


class OuroMixedForCausalLM(OuroForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        self.config, self.quant_config = config, vllm_config.quant_config
        self.model = OuroModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"), decoder_layer_type=OuroMixedDecoderLayer)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size, quant_config=self.quant_config,
                                      prefix=maybe_prefix(prefix, "lm_head"))
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors
