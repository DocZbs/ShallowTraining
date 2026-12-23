"""LoopVL model loading, recurrent schedules, decoding and adapter utilities."""
import os
import re
import sys
from pathlib import Path

B = Path(os.environ.get("SHALLOW_ASSET_ROOT", ".")).resolve()
REVISION = "6c14bed1d62fbecb559d5902459c6093c38da405"  # github.com/Tier-Flow/LoopVL main, 2026-10-12
CODE = Path(os.environ.get("LOOPVL_CODE", B / "src/loopvl" / REVISION))
MODEL = B / "assets/loopvl-1b"
DEFAULT = "H2L3"


def parse_schedule(name):
    """'H2L3' -> (2, 3)."""
    m = re.fullmatch(r"H(\d+)L(\d+)", name)
    if not m or int(m.group(1)) < 1 or int(m.group(2)) < 1:
        raise ValueError(f"Not a schedule name: {name!r} (expected e.g. H2L3)")
    return int(m.group(1)), int(m.group(2))


def depth(name):
    """Layer applications per forward: 16 * H * (L + 1) (H2L3 128, H1L3 64, H1L1 32)."""
    h, l = parse_schedule(name)
    return 16 * h * (l + 1)


def use_runtime(code=None):
    """Put the LoopVL checkout's runtime/ first on sys.path (its modules are imported by name)."""
    runtime = str(Path(code or CODE) / "runtime")
    if runtime not in sys.path:
        sys.path.insert(0, runtime)


def load(model_dir=MODEL, device="cuda:0", code=None):
    """(model, tokenizer, processor, config) with the release's loader."""
    use_runtime(code)
    from modeling_loopvl import LoopVLForConditionalGeneration, load_tokenizer_and_processor, read_config
    _, config = read_config(model_dir)
    tok, proc = load_tokenizer_and_processor(model_dir, config)
    model = LoopVLForConditionalGeneration.from_pretrained(model_dir, device=device)
    model.base_anchor_values = model.recurrent_model.visual_anchor.raw_alpha.detach().clone()
    return model, tok, proc, config


def configure(model, schedule):
    """Set the H/L schedule of a loaded model (the release's Runtime.configure). Idempotent."""
    import torch
    use_runtime()
    from hrm_penguin.recurrent.visual_anchor import VisualAnchor
    h, l = parse_schedule(schedule)
    rec = model.recurrent_model
    if not hasattr(model, "base_anchor_values"):
        model.base_anchor_values = rec.visual_anchor.raw_alpha.detach().clone()
    base = model.base_anchor_values
    old = rec.visual_anchor
    new = VisualAnchor(h, max_scale=old.max_scale).to(device=old.raw_alpha.device, dtype=old.raw_alpha.dtype)
    with torch.no_grad():
        for i in range(h):
            new.raw_alpha[i].copy_(base[min(i, len(base) - 1)])
    rec.config.H_cycles, rec.config.L_cycles = h, l
    rec.visual_anchor = new
    return model


def open_image(path):
    """The release's single-image input: EXIF orientation applied, RGB, original size (its processor resizes)."""
    from PIL import Image, ImageOps
    with Image.open(path) as handle:
        return ImageOps.exif_transpose(handle).convert("RGB")


def build_batch(tok, proc, config, image, instruction, device):
    use_runtime()
    import torch
    from hrm_penguin.inference import build_inference_batch
    return build_inference_batch(tok, proc, image, instruction, config, torch.device(device))


def _positions(model, batch, response_length):
    from hrm_penguin.recurrent.positions import build_compact_positions
    import torch
    dev = batch["input_ids"].device
    t = lambda v: torch.tensor([int(v)], device=dev)
    return build_compact_positions(
        t(batch["header_length"]), t(batch["instruction_length"]), t(response_length),
        visual_token_counts=t(batch["visual_token_counts"][0]), grid_heights=t(batch["grid_heights"][0]),
        grid_widths=t(batch["grid_widths"][0]), grid_h=model.config.vision.grid_height,
        grid_w=model.config.vision.grid_width, rope_mode=model.config.recurrent_visual.rope_mode)


def new_cache(model):
    """The prefill's cache. None up to the checkpoint's num_hidden_layers (128) layer applications: the HRM text model
    then makes its own DynamicCache(config) with that many slots, as at H2L3. Deeper schedules (H3L2 144, H2L4 160,
    H3L3 192, H3L4 240 applications) would index past those slots, so they get a cache that adds a full-attention layer
    per application as needed (the checkpoint has no sliding-window layers)."""
    from transformers.cache_utils import DynamicCache
    c = model.recurrent_model.config
    return DynamicCache() if c.num_layers_per_stack * c.H_cycles * (c.L_cycles + 1) > c.num_hidden_layers else None


def greedy_generate_cached(model, batch, max_new_tokens, eos_token_id=None):
    """Same tokens as hrm_penguin.generation.greedy_generate (batch 1), with a cache. Returns a [1, n] tensor of
    the generated ids, the end token included when it was produced (as the release)."""
    import torch
    ids = batch["input_ids"]
    if ids.shape[0] != 1:
        raise ValueError("batch size 1 only")
    rec, lm = model.recurrent_model, model.language_model
    embed = lm.get_input_embeddings()
    prefix = ids.shape[1]
    # Positions of prefix + the whole budget, built once; every leading slice equals what the release builds at
    # that step (sequence positions are an arange, compact RoPE positions continue the text after the image).
    mask_pos, rope_pos, visual_mask, instruction_mask = _positions(model, batch, max_new_tokens)
    with torch.inference_mode():
        visual = model.encode_images(batch["pixel_values"], batch["grid_sizes"], batch["merge_sizes"])
        x = model._replace_visual_tokens(embed(ids), visual, visual_mask[:, :prefix])
        out = rec(inputs_embeds=x, attention_mask=torch.ones_like(ids), token_type_ids=torch.ones_like(ids),
                  position_ids=mask_pos[:, :prefix], rope_position_ids=rope_pos[:, :, :prefix],
                  visual_mask=visual_mask[:, :prefix], instruction_mask=instruction_mask[:, :prefix], past_key_values=new_cache(model), use_cache=True)
        cache = out.past_key_values
        generated = []
        for step in range(max_new_tokens):
            token = lm.lm_head(out.last_hidden_state[:, -1]).argmax(dim=-1)
            generated.append(token)
            if (eos_token_id is not None and bool((token == eos_token_id).all())) or step == max_new_tokens - 1:
                break
            p = prefix + step
            out = rec(inputs_embeds=embed(token[:, None]), attention_mask=torch.ones((1, p + 1), dtype=ids.dtype, device=ids.device),
                      token_type_ids=torch.zeros((1, 1), dtype=ids.dtype, device=ids.device), position_ids=mask_pos[:, p:p + 1],
                      rope_position_ids=rope_pos[:, :, p:p + 1], visual_mask=None, instruction_mask=None,
                      past_key_values=cache, use_cache=True)
    return torch.stack(generated, dim=1) if generated else ids[:, :0]


def greedy_generate_cached_batch(model, batches, max_new_tokens, eos_token_id=None):
    """greedy_generate_cached for several questions at once (a list of single-row build_batch outputs). Prefixes are
    right-padded into one batch: every row keeps its own prefix-LM block, positions and visual tokens (images are
    encoded one by one, as in the single-row path), padded slots are masked as keys, and the new tokens of all rows
    share cache slots after the longest prefix. A row leaves the batch, cache rows included, when it ends. Returns a
    list of id lists in input order (end token included when produced). Equal to the single-row loop in exact
    arithmetic (tests/test_loopvl.py checks identical tokens in float32); in BF16 batched kernels may round
    differently, so batch size is part of the evaluation protocol."""
    import torch
    rec, lm = model.recurrent_model, model.language_model
    embed = lm.get_input_embeddings()
    dev = batches[0]["input_ids"].device
    n, lens = len(batches), [int(b["input_ids"].shape[1]) for b in batches]
    P = max(lens)
    rope_rows, x, valid = [], None, torch.zeros((n, P), dtype=torch.long, device=dev)
    rope = torch.zeros((2, n, P), dtype=torch.long, device=dev)
    vis_mask = torch.zeros((n, P), dtype=torch.bool, device=dev)
    ins_mask = torch.zeros_like(vis_mask)
    with torch.inference_mode():
        for r, batch in enumerate(batches):
            if batch["input_ids"].shape[0] != 1:
                raise ValueError("single-row batches only")
            L = lens[r]
            _, rp, vm, im = _positions(model, batch, max_new_tokens)
            visual = model.encode_images(batch["pixel_values"], batch["grid_sizes"], batch["merge_sizes"])
            row = model._replace_visual_tokens(embed(batch["input_ids"]), visual, vm[:, :L])[0]
            if x is None:
                x = row.new_zeros((n, P, row.shape[-1]))
            x[r, :L] = row
            valid[r, :L] = 1
            rope[:, r, :L] = rp[:, 0, :L]
            vis_mask[r, :L], ins_mask[r, :L] = vm[0, :L], im[0, :L]
            rope_rows.append(rp[:, 0])
        out = rec(inputs_embeds=x, attention_mask=valid, token_type_ids=valid,
                  position_ids=torch.arange(P, device=dev).expand(n, P), rope_position_ids=rope,
                  visual_mask=vis_mask, instruction_mask=ins_mask, past_key_values=new_cache(model), use_cache=True)
        cache = out.past_key_values
        hidden = out.last_hidden_state[torch.arange(n, device=dev), torch.tensor(lens, device=dev) - 1]
        active, generated, attn = list(range(n)), [[] for _ in range(n)], valid
        for step in range(max_new_tokens):
            token = lm.lm_head(hidden).argmax(dim=-1)
            keep = []
            for j, r in enumerate(active):
                t = int(token[j])
                generated[r].append(t)
                if not ((eos_token_id is not None and t == eos_token_id) or step == max_new_tokens - 1):
                    keep.append(j)
            if not keep:
                break
            if len(keep) < len(active):
                idx = torch.tensor(keep, device=dev)
                cache.batch_select_indices(idx)
                attn, token = attn[idx], token[idx]
                active = [active[j] for j in keep]
            b = len(active)
            attn = torch.cat([attn, attn.new_ones((b, 1))], dim=1)
            rp = torch.stack([rope_rows[r][:, lens[r] + step] for r in active], dim=1)[:, :, None]
            out = rec(inputs_embeds=embed(token[:, None]), attention_mask=attn,
                      token_type_ids=torch.zeros((b, 1), dtype=torch.long, device=dev),
                      position_ids=torch.full((b, 1), P + step, dtype=torch.long, device=dev), rope_position_ids=rp,
                      visual_mask=None, instruction_mask=None, past_key_values=cache, use_cache=True)
            hidden = out.last_hidden_state[:, -1]
    return generated


def generate_batch(model, tok, proc, config, images, instructions, max_new_tokens, device):
    """generate() for several questions through greedy_generate_cached_batch; a list of the same 5-tuples."""
    batches = [build_batch(tok, proc, config, im, ins, device) for im, ins in zip(images, instructions)]
    out = []
    for row, batch in zip(greedy_generate_cached_batch(model, batches, max_new_tokens, tok.eos_token_id), batches):
        ended = bool(row) and row[-1] == tok.eos_token_id
        out.append((tok.decode(row, skip_special_tokens=True).strip(), len(row), not ended, row,
                    int(batch["visual_token_counts"][0])))
    return out


def generate(model, tok, proc, config, image, instruction, max_new_tokens, device, cached=True):
    """(text, token count, truncated, token ids, visual token count) for one image question; the count and ids
    include the end token when it was produced; truncated = the budget ran out before it."""
    use_runtime()
    from hrm_penguin.generation import greedy_generate
    batch = build_batch(tok, proc, config, image, instruction, device)
    fn = greedy_generate_cached if cached else greedy_generate
    row = fn(model, batch, max_new_tokens=max_new_tokens, eos_token_id=tok.eos_token_id)[0].tolist()
    ended = bool(row) and row[-1] == tok.eos_token_id
    return tok.decode(row, skip_special_tokens=True).strip(), len(row), not ended, row, int(batch["visual_token_counts"][0])


# ---------------------------------------------------------------------------- direct-answer protocol

BRIEF = "\nAnswer directly and as briefly as possible."  # the release's original-brief prompt policy


def question_body(row):
    """A tasks.py row's question without the answer-format line tasks.py appends."""
    from shallow_training.language.tasks import FORMATS
    fmt = FORMATS[row["task"]]
    q = row["question"]
    return q[:-len(fmt)].rstrip() if fmt and q.endswith(fmt) else q


def ai2d_parts(row):
    """(question, options) of an AI2D row (fetch_ai2d.question_text: question, blank line, "A. option" lines; an option
    may span lines)."""
    text, opts = question_body(row), []
    for k in reversed(range(row["meta"]["options"])):
        text, opt = text.rsplit(f"\n{chr(65 + k)}.", 1)
        opts.insert(0, opt.strip())
    return text.strip(), opts


def direct_instruction(row):
    task = row["task"]
    if task == "chartqa":
        text = f"{question_body(row)}\nAnswer the question using a single word or phrase."
    elif task == "ai2d":
        q, opts = ai2d_parts(row)
        text = f"Question: {q}\nOptions:\n" + "".join(f"{chr(65 + i)}. {o}\n" for i, o in enumerate(opts)) + \
            "Please select the correct answer from the options above. \n"
    elif task == "geo3k":
        text = question_body(row)
    else:
        raise ValueError(f"no direct prompt for {task}")
    return text.strip() + BRIEF


# A direct Geometry3K answer as LoopVL writes it: "$77{}^\\circ$", "144 in.2", "39 in ^2",
# "96.0 \\mathrm{ft}^2", "3√2". The value is kept, the dollar signs, degree marks and trailing units go.
_UNIT = re.compile(r"\s*(?:\\(?:mathrm|text|textrm|mbox)\s*\{[^{}]*\}|\b(?:sq\.?\s*)?(?:units?|inches|inch|in|feet|ft|cm|mm|km|mi|yd|m|"
                   r"meters?|degrees?)\b\.?)\s*(?:\^\s*\{?\s*[23]\s*\}?|\.?[23]\b|²|³)?\s*$", re.I)


def geo_answer(text):
    t = text.strip().strip("$").strip().rstrip(".")
    for a in ("{}^", "^{\\circ}", "^\\circ", "\\circ", "°"):
        t = t.replace(a, "^" if a == "{}^" else "")
    t = re.sub(r"√\s*\{?([0-9.]+)\}?", r"\\sqrt{\1}", t)
    prev = None
    while prev != t:
        prev, t = t, _UNIT.sub("", t).strip().rstrip(".")
    return t


def rounded_exact(pred, gold):
    """A decimal answer (one or more decimal places) for an exact non-decimal gold (a surd, a multiple of pi, a
    fraction), right to the places given: 37.7 for 12 pi, 3.46 for 2 sqrt 3. Integers never count."""
    m = re.fullmatch(r"-?\d+\.(\d+)", pred.strip())
    if not m or re.fullmatch(r"\s*-?\d+(?:\.\d+)?\s*", gold):
        return False
    try:
        from math_verify import parse
        value = float(parse(f"${gold}$")[0].evalf())
    except Exception:
        return False
    return abs(float(pred) - value) <= 0.5 * 10 ** -len(m.group(1)) + 1e-9


def train_reward(task, text, meta):
    """Use exact matches for four-digit years and relaxed ChartQA accuracy elsewhere."""
    if task == "chartqa" and all(re.fullmatch(r"(?:19|20)\d\d", str(g).strip()) for g in meta["answers"]):
        from shallow_training.language.tasks import number
        t = text.strip()
        if "\\boxed{" in t:
            from shallow_training.language.tasks import last_boxed
            t = last_boxed(t) or t
        v = number(t)
        return float(v is not None and any(v == number(g) for g in meta["answers"]))
    return score_direct(task, text, meta)


def score_direct(task, text, meta):
    """1.0 if the bare answer is right (a \\boxed{} answer, if present, is read instead)."""
    from shallow_training.language.tasks import last_boxed, math_equal, relaxed_match
    t = text.strip()
    if "\\boxed{" in t:
        t = last_boxed(t) or t
    if task == "chartqa":
        return float(any(relaxed_match(t, g) for g in meta["answers"]))
    if task == "geo3k":
        t = geo_answer(t)
        return float(math_equal(t, meta["answer"]) or rounded_exact(t, meta["answer"]))
    if task == "ai2d":
        m = re.match(r"\s*\(?([A-H])\)?(?:[.):\s]|$)", t)
        return float(bool(m) and m.group(1) == meta["answer"])
    raise ValueError(f"no direct scorer for {task}")


# ---------------------------------------------------------------------------- GRPO pieces

def lora_targets(model):
    import torch.nn as nn
    rec = model.recurrent_model
    for stack in ("L_module", "H_module"):
        for i, layer in enumerate(getattr(rec, stack).layers):
            for name, module in layer.named_modules():
                if isinstance(module, nn.Linear):
                    yield f"{stack}.{i}.{name}", layer, name


def add_lora(model, state=None, rank=32, alpha=64):
    """LoRA (B = 0 at start) on every linear layer of the two shared stacks; with `state` (lora_state), load it."""
    from shallow_training.language.sensenova_grpo import LoRALinear
    if state is not None:
        rank, alpha = state["rank"], state["alpha"]
    wrapped = {}
    for key, layer, name in list(lora_targets(model)):
        parent = layer.get_submodule(name.rsplit(".", 1)[0]) if "." in name else layer
        child = name.rsplit(".", 1)[-1]
        wrapped[key] = LoRALinear(getattr(parent, child), rank, alpha)
        setattr(parent, child, wrapped[key])
    if state is not None:
        if set(state["weights"]) != set(wrapped):
            raise RuntimeError("LoRA state does not match the model's stacks")
        for key, (a, b) in state["weights"].items():
            wrapped[key].lora_a.data.copy_(a)
            wrapped[key].lora_b.data.copy_(b)
    model._r2l_lora = dict(modules=wrapped, rank=rank, alpha=alpha)
    return wrapped


def lora_state(model):
    info = model._r2l_lora
    return dict(rank=info["rank"], alpha=info["alpha"], targets="L_module and H_module linear layers",
                weights={k: (m.lora_a.detach().cpu(), m.lora_b.detach().cpu()) for k, m in info["modules"].items()})


def sample_group(model, batch, group, max_new_tokens, eos_token_id, temperature, generator=None):
    """`group` completions of one prompt sampled from softmax(logits / temperature): the prompt is encoded once and
    its cache copied per completion; a completion leaves the batch when it ends. Returns (id lists, per-token
    log-prob lists under the sampling distribution)."""
    import torch
    rec, lm = model.recurrent_model, model.language_model
    embed = lm.get_input_embeddings()
    ids = batch["input_ids"]
    prefix, dev = ids.shape[1], ids.device
    mask_pos, rope_pos, visual_mask, instruction_mask = _positions(model, batch, max_new_tokens)
    with torch.inference_mode():
        visual = model.encode_images(batch["pixel_values"], batch["grid_sizes"], batch["merge_sizes"])
        x = model._replace_visual_tokens(embed(ids), visual, visual_mask[:, :prefix])
        out = rec(inputs_embeds=x, attention_mask=torch.ones_like(ids), token_type_ids=torch.ones_like(ids),
                  position_ids=mask_pos[:, :prefix], rope_position_ids=rope_pos[:, :, :prefix],
                  visual_mask=visual_mask[:, :prefix], instruction_mask=instruction_mask[:, :prefix], past_key_values=new_cache(model), use_cache=True)
        cache = out.past_key_values
        cache.batch_repeat_interleave(group)
        hidden = out.last_hidden_state[:, -1].expand(group, -1)
        active, generated, logps = list(range(group)), [[] for _ in range(group)], [[] for _ in range(group)]
        for step in range(max_new_tokens):
            logp = torch.log_softmax(lm.lm_head(hidden).float() / temperature, dim=-1)
            token = torch.multinomial(logp.exp(), 1, generator=generator)[:, 0]
            chosen = logp.gather(1, token[:, None])[:, 0]
            keep = []
            for j, r in enumerate(active):
                t = int(token[j])
                generated[r].append(t)
                logps[r].append(float(chosen[j]))
                if not ((eos_token_id is not None and t == eos_token_id) or step == max_new_tokens - 1):
                    keep.append(j)
            if not keep:
                break
            if len(keep) < len(active):
                idx = torch.tensor(keep, device=dev)
                cache.batch_select_indices(idx)
                token = token[idx]
                active = [active[j] for j in keep]
            b, p = len(active), prefix + step
            out = rec(inputs_embeds=embed(token[:, None]), attention_mask=torch.ones((b, p + 1), dtype=ids.dtype, device=dev),
                      token_type_ids=torch.zeros((b, 1), dtype=ids.dtype, device=dev),
                      position_ids=torch.full((b, 1), p, dtype=ids.dtype, device=dev),
                      rope_position_ids=rope_pos[:, :, p:p + 1].expand(2, b, 1), visual_mask=None, instruction_mask=None,
                      past_key_values=cache, use_cache=True)
            hidden = out.last_hidden_state[:, -1]
    return generated, logps


def completion_logprobs(model, batches, completions, temperature=1.0):
    """Per-token log-probs of each completion after its prompt (single-row build_batch outputs), in one right-padded
    forward with gradients into trainable parameters: each row keeps its own prefix-LM block (token type 1 on its
    prompt), positions and visual tokens (images through the frozen tower without gradients); padded slots are masked.
    Log-probs are under softmax(logits / temperature), the sampling policy."""
    import torch
    rec, lm = model.recurrent_model, model.language_model
    embed = lm.get_input_embeddings()
    dev = batches[0]["input_ids"].device
    n = len(batches)
    plen = [int(b["input_ids"].shape[1]) for b in batches]
    full = [pl + len(c) for pl, c in zip(plen, completions)]
    T = max(full)
    valid = torch.zeros((n, T), dtype=torch.long, device=dev)
    types = torch.zeros_like(valid)
    rope = torch.zeros((2, n, T), dtype=torch.long, device=dev)
    vis = torch.zeros((n, T), dtype=torch.bool, device=dev)
    ins = torch.zeros_like(vis)
    rows = []
    for r, (batch, comp) in enumerate(zip(batches, completions)):
        L, P = full[r], plen[r]
        _, rp, vm, im = _positions(model, batch, len(comp))
        seq = torch.cat([batch["input_ids"][0], torch.tensor(comp, dtype=torch.long, device=dev)])[None]
        with torch.no_grad():
            if "_visual" not in batch:  # the frozen tower's output, reused by every completion of this prompt
                batch["_visual"] = model.encode_images(batch["pixel_values"], batch["grid_sizes"], batch["merge_sizes"])
            rows.append(model._replace_visual_tokens(embed(seq), batch["_visual"], vm[:, :L])[0])
        valid[r, :L], types[r, :P] = 1, 1
        rope[:, r, :L] = rp[:, 0, :L]
        vis[r, :L], ins[r, :L] = vm[0, :L], im[0, :L]
    x = rows[0].new_zeros((n, T, rows[0].shape[-1]))
    for r, row in enumerate(rows):
        x[r, :full[r]] = row
    out = rec(inputs_embeds=x, attention_mask=valid, token_type_ids=types, position_ids=torch.arange(T, device=dev).expand(n, T),
              rope_position_ids=rope, visual_mask=vis, instruction_mask=ins, use_cache=False)
    res = []
    for r, comp in enumerate(completions):
        P = plen[r]
        logits = lm.lm_head(out.last_hidden_state[r, P - 1:P - 1 + len(comp)]).float() / temperature
        target = torch.tensor(comp, dtype=torch.long, device=dev)
        res.append(torch.log_softmax(logits, -1).gather(1, target[:, None])[:, 0])
    return res
