"""SenseNova-Loop-9B-Preview helpers: loop-count control, loading, batched generation.

The model runs decoder layers 0-3, then layers 4-27 `eval_count` times with shared
weights (two-stream mHC inside the loop), then layers 28-31. It was trained at 2 passes.
Its own implementation (modeling_sensenova_loop.py, trust_remote_code) reads the pass
count from config.json `loop_settings`, so, as for Ouro and Dory (shallow_training/language/looped.py),
a directory with every file symlinked and only config.json rewritten fixes the depth.
No vLLM support exists on the host (the implementation is an unmerged vLLM PR), so
generation uses Hugging Face generate.

Image questions (shallow_training/language/tasks.py VISION) go through the model's own processor
(Qwen3VLProcessor); images are first scaled down to at most `MAX_PIXELS` pixels.
"""
import json
from pathlib import Path


def depth_dir(model_dir, passes, out):
    """`out` = `model_dir` with loop_settings set to `passes` passes (idempotent). Returns `out`."""
    model_dir, out = Path(model_dir).resolve(), Path(out)
    config = json.loads((model_dir / "config.json").read_text())
    if config.get("model_type") != "sensenova_loop":
        raise ValueError(f"Not a SenseNova Loop checkpoint: {model_dir}")
    config["loop_settings"] = dict(config["loop_settings"], counts=[int(passes)], eval_count=int(passes))
    out.mkdir(parents=True, exist_ok=True)
    for f in model_dir.iterdir():
        if f.name != "config.json" and not (out / f.name).exists():
            (out / f.name).symlink_to(f)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    return out


def load(model_dir, device, dtype="bfloat16"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, dtype=getattr(torch, dtype),
                                                 device_map={"": device}).eval()
    return model, tok


MAX_PIXELS = 640 * 640


def load_processor(model_dir):
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    proc.tokenizer.padding_side = "left"
    return proc


def chat(tok, question, image=False):
    """User turn with thinking disabled (short answers; the tasks ask for a \\boxed{} answer); with
    `image`, the picture comes before the question."""
    content = [{"type": "image"}, {"type": "text", "text": question}] if image else question
    return tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def open_image(path, max_pixels=MAX_PIXELS):
    from PIL import Image
    image = Image.open(path).convert("RGB")
    scale = (max_pixels / (image.width * image.height)) ** 0.5
    if scale < 1:
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.BICUBIC)
    return image


def generate(model, tok, texts, max_new_tokens, sample=False, temperature=1.0, top_p=1.0):
    """Left-padded batch generation; returns (completion texts, token counts, truncated flags, token ids).
    A completion that ended keeps its end token in its ids and count."""
    import torch
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=sample, temperature=temperature if sample else None,
                             top_p=top_p if sample else None, top_k=None, use_cache=True, pad_token_id=tok.pad_token_id)
    new = out[:, enc["input_ids"].shape[1]:]
    extra = getattr(model.generation_config, "eos_token_id", None)
    eos = {tok.eos_token_id, tok.pad_token_id} | set(extra if isinstance(extra, (list, tuple)) else [extra] if extra is not None else [])
    texts_out, lengths, truncated, ids = [], [], [], []
    for row in new.tolist():
        n = next((i + 1 for i, t in enumerate(row) if t in eos), len(row))
        texts_out.append(tok.decode(row[:n], skip_special_tokens=True))
        lengths.append(n)
        truncated.append(n == len(row) and row[-1] not in eos)
        ids.append(row[:n])
    return texts_out, lengths, truncated, ids


def generate_vl(model, proc, texts, images, max_new_tokens, sample=False, temperature=1.0, top_p=1.0):
    """generate() for prompts with one image each. Also returns each prompt's token ids as the model
    saw them (image placeholders expanded) and its vision inputs (pixel_values, image_grid_thw on the
    CPU), which completion_logprobs needs to score the same sequence."""
    import torch
    tok = proc.tokenizer
    enc = proc(text=texts, images=images, padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=sample, temperature=temperature if sample else None,
                             top_p=top_p if sample else None, top_k=None, use_cache=True, pad_token_id=tok.pad_token_id)
    new = out[:, enc["input_ids"].shape[1]:]
    extra = getattr(model.generation_config, "eos_token_id", None)
    eos = {tok.eos_token_id, tok.pad_token_id} | set(extra if isinstance(extra, (list, tuple)) else [extra] if extra is not None else [])
    texts_out, lengths, truncated, ids = [], [], [], []
    for row in new.tolist():
        n = next((i + 1 for i, t in enumerate(row) if t in eos), len(row))
        texts_out.append(tok.decode(row[:n], skip_special_tokens=True))
        lengths.append(n)
        truncated.append(n == len(row) and row[-1] not in eos)
        ids.append(row[:n])
    prompt_ids = [r[m.bool()].tolist() for r, m in zip(enc["input_ids"].cpu(), enc["attention_mask"].cpu())]
    grid = enc["image_grid_thw"].cpu()
    patches = grid.prod(-1).tolist()
    pixels = enc["pixel_values"].cpu().split(patches)
    vision = [dict(pixel_values=x, image_grid_thw=g[None]) for x, g in zip(pixels, grid)]
    return texts_out, lengths, truncated, ids, prompt_ids, vision
