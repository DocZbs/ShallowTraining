"""Huginn depth control, LoRA targets and answer generation."""
import functools
import sys

import torch
from torch import nn

INIT_SCALE = 0.0


def _masked_attention(state):
    def forward(self, x, freqs_cis, block_idx, mask=None, past_key_values=None):
        rope = sys.modules[type(self).__module__].apply_rotary_emb_complex_like
        B, S, E = x.shape
        q, k, v = self.Wqkv(x).split(self.chunks, dim=2)
        q = q.view(B, S, self.n_head, self.head_dim)
        k = k.view(B, S, self.n_kv_heads, self.head_dim)
        v = v.view(B, S, self.n_kv_heads, self.head_dim)
        if self.config.qk_bias:
            q_bias, k_bias = self.qk_bias.split(1, dim=0)
            q, k = (q + q_bias).to(q.dtype), (k + k_bias).to(q.dtype)
        q, k = rope(q, k, freqs_cis=freqs_cis)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, block_idx)
        K = k.shape[2]
        if (S, K) not in state["masks"]:  # every layer of one forward call has the same S and K
            keep = state["keep"]
            if keep is None:
                keep = torch.ones(B, K, dtype=torch.bool, device=q.device)
            if S == K and bool((keep[:, 1:] <= keep[:, :-1]).all()):
                # No cache and pads only at the end: causal attention alone never lets a real token see a pad.
                state["masks"][S, K] = None
            else:
                allowed = torch.ones(S, K, dtype=torch.bool, device=q.device).tril(K - S)[None] & keep[:, None, -K:].bool()
                idx = torch.arange(S, device=q.device)
                allowed[:, idx, K - S + idx] = True
                state["masks"][S, K] = allowed[:, None]
        mask = state["masks"][S, K]
        if mask is None:
            y = nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        else:
            y = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
        return self.proj(y.transpose(1, 2).reshape(B, S, E).contiguous())
    return forward


def patch_padding(model):
    """Make the model honour `attention_mask` (see the module docstring). Idempotent."""
    if getattr(model, "_r2l_padding", False):
        return model
    state = {"keep": None, "masks": {}}
    attention = _masked_attention(state)
    for module in model.modules():
        if type(module).__name__ == "CausalSelfAttention":
            module.forward = attention.__get__(module)
    forward, prepare = model.forward, model.prepare_inputs_for_generation

    @functools.wraps(forward)  # generate() checks its keyword arguments against this signature
    def masked_forward(*args, attention_mask=None, **kwargs):
        state["keep"], state["masks"] = attention_mask, {}
        try:
            return forward(*args, **kwargs)
        finally:
            state["keep"], state["masks"] = None, {}

    @functools.wraps(prepare)
    def masked_prepare(input_ids, attention_mask=None, **kwargs):
        out = prepare(input_ids, attention_mask=attention_mask, **kwargs)
        out["attention_mask"] = attention_mask  # the released version drops it
        return out

    model.forward, model.prepare_inputs_for_generation = masked_forward, masked_prepare
    model._r2l_padding = True
    return model


def contiguous_cache(model, capacity):
    """An empty KV cache for `model.generate`: the released cache's "full" lookup, with each layer's
    keys and values in one buffer of `capacity` tokens (grown if exceeded) instead of per-token views."""
    base = sys.modules[type(model).__module__].HuginnDynamicCache

    class ContiguousCache(base):  # a subclass, so the released prepare_inputs_for_generation keeps it
        def __init__(self):
            super().__init__(lookup_strategy="full")
            self.buffers = {}

        def update(self, key_states, value_states, step_idx_tensor, lookup_strategy=None):
            step = int(step_idx_tensor)
            if step == 0:  # as the released cache: the first prelude layer counts the tokens
                self._seen_tokens += key_states.shape[-2]
            end = self._seen_tokens
            start = end - key_states.shape[-2]
            if step not in self.buffers:
                shape = (*key_states.shape[:2], max(capacity, end), key_states.shape[-1])
                self.buffers[step] = [key_states.new_empty(shape), value_states.new_empty(shape)]
            for i, new in enumerate((key_states, value_states)):
                buf = self.buffers[step][i]
                if buf.shape[2] < end:
                    grown = buf.new_empty(*buf.shape[:2], 2 * end, buf.shape[3])
                    grown[:, :, :start] = buf[:, :, :start]
                    buf = self.buffers[step][i] = grown
                buf[:, :, start:end] = new
            return tuple(buf[:, :, :end] for buf in self.buffers[step])

        def reset(self):
            self._seen_tokens = 0
            self.buffers.clear()

        def clear_last_k_entries(self, k=0):
            assert self._seen_tokens >= k
            self._seen_tokens -= k

        def get_memory_usage(self):
            return sum(b.nelement() * b.element_size() for pair in self.buffers.values() for b in pair) / 2 ** 20

    return ContiguousCache()


def load(model_dir, device, dtype="bfloat16"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=getattr(torch, dtype))
    return patch_padding(model.to(device).eval()), tok


# Huginn is a base model: asked plainly it answers in a word, without the \boxed{} the checks read
# (and a system prompt alone gave reasoning but no box). Two short worked examples, written for
# this purpose (from no dataset), show the format. Fixed before any Huginn evaluation.
SYSTEM = ("You are a helpful assistant that can assist users with mathematical reasoning. "
          "Think step by step, then give the final answer within \\boxed{}.")
EXAMPLES = [
    ("A baker makes 4 trays of 12 cookies and sells 30 of them. How many cookies are left?\n\n"
     "Put the final answer within \\boxed{}.",
     "The baker makes 4 * 12 = 48 cookies. After selling 30, 48 - 30 = 18 cookies are left.\n\n\\boxed{18}"),
    ("Which gas do plants take in from the air to make their food?\n\nA. Oxygen\nB. Carbon dioxide\nC. Nitrogen\n"
     "D. Helium\n\nAnswer with the letter of the correct option within \\boxed{}, e.g. \\boxed{B}.",
     "Plants make sugar by photosynthesis from water and carbon dioxide taken from the air, using sunlight. "
     "So the answer is carbon dioxide, option B.\n\n\\boxed{B}"),
]


def chat(tok, question):
    turns = [{"role": "system", "content": SYSTEM}]
    for q, a in EXAMPLES:
        turns += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return tok.apply_chat_template(turns + [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)


def stop_ids(model, tok):
    extra = getattr(model.generation_config, "eos_token_id", None)
    return {tok.eos_token_id, tok.pad_token_id} | set(extra if isinstance(extra, (list, tuple)) else [extra] if extra is not None else [])


KV_BUDGET = 40e9  # bytes of KV cache per generate call


def kv_rows(model, steps, tokens):
    """Rows whose KV cache fits KV_BUDGET: one key and value per token for each of 4 * steps + 4 layers."""
    c = model.config
    per_token = (4 * steps + 4) * 2 * c.num_key_value_heads * (c.n_embd // c.num_attention_heads) * 2
    return max(1, int(KV_BUDGET // (per_token * tokens)))


def generate(model, tok, texts, max_new_tokens, steps, sample=False, temperature=1.0, chunk=None):
    """Left-padded batch generation at `steps` recurrences, in chunks of `chunk` rows (default: as many
    as fit KV_BUDGET, since the KV cache holds every recurrence); returns (completion texts, token
    counts, truncated flags, token ids) like shallow_training/language/sensenova.generate. A completion that ended keeps
    its end token."""
    from transformers import GenerationConfig
    eos = stop_ids(model, tok)
    config = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=sample, temperature=temperature if sample else None,
                              top_p=None, top_k=None, use_cache=True, pad_token_id=tok.pad_token_id,
                              eos_token_id=sorted(i for i in eos if i is not None), bos_token_id=tok.bos_token_id)
    texts_out, lengths, truncated, ids = [], [], [], []
    longest = max(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts)
    chunk = chunk or kv_rows(model, steps, longest + max_new_tokens)
    for s in range(0, len(texts), chunk):
        enc = tok(texts[s:s + chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        cache = contiguous_cache(model, enc["input_ids"].shape[1] + max_new_tokens)
        with torch.inference_mode():
            out = model.generate(enc["input_ids"], config, attention_mask=enc["attention_mask"], num_steps=steps,
                                 init_scale=INIT_SCALE, past_key_values=cache)
        for row in out[:, enc["input_ids"].shape[1]:].tolist():
            n = next((i + 1 for i, t in enumerate(row) if t in eos), len(row))
            texts_out.append(tok.decode(row[:n], skip_special_tokens=True))
            lengths.append(n)
            truncated.append(n == len(row) and row[-1] not in eos)
            ids.append(row[:n])
    return texts_out, lengths, truncated, ids


def train_steps(steps, grad_steps=None):
    """`num_steps` for a training forward: the last `grad_steps` recurrences carry gradients (all by default)."""
    grad = steps if grad_steps is None else min(steps, grad_steps)
    return (steps - grad, grad)


def lora_targets(model):
    """The shared weights: every linear layer of the recurrent block and its input adapter."""
    core = model.transformer.core_block
    for i, block in enumerate(core):
        for name, module in block.named_modules():
            if isinstance(module, nn.Linear):
                yield f"core.{i}.{name}", block, name
    yield "adapter", model.transformer, "adapter"
