"""Loop-count control for the looped LLMs, through a per-depth model directory.

Both Hugging Face and vLLM read the loop count from config.json, so a directory
with every model file symlinked and only config.json rewritten fixes the depth
for training, rollouts and evaluation alike.
"""
import json
import re
from pathlib import Path

LOOP_KEYS = {"ouro": "total_ut_steps", "dory": "n_recurrent_loops"}
EXTRA = {"ouro": dict(early_exit_threshold=1.0),           # always run every loop (no adaptive exit)
         "dory": dict(recurrent_kv_cache_mode="per_loop")}


def family(model_dir):
    kind = json.loads((Path(model_dir) / "config.json").read_text())["model_type"]
    if kind not in LOOP_KEYS:
        raise ValueError(f"Not a supported looped model: {kind}")
    return kind


def write_depth_view(model_dir, out, config):
    """Reuse a view only if its links still point to the requested checkpoint."""
    if out.is_symlink() or out.resolve().is_relative_to(model_dir):
        raise ValueError(f"Choose a separate depth directory outside {model_dir}")
    sources = {f.name: f for f in model_dir.iterdir() if f.name != "config.json"}
    out.mkdir(parents=True, exist_ok=True)
    # Validate the entire destination before creating links or replacing its config.
    for entry in out.iterdir():
        if entry.name == "config.json" and entry.is_file() and not entry.is_symlink() and entry.stat().st_nlink == 1:
            continue
        if not entry.is_symlink() or entry.readlink() != sources.get(entry.name):
            raise ValueError(f"Conflicting checkpoint file {entry}; choose a fresh directory")
    for name, source in sources.items():
        if not (out / name).is_symlink():
            (out / name).symlink_to(source)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    return out


def depth_dir(model_dir, loops, out):
    """`out` = `model_dir` with config.json set to `loops` loops (idempotent). Returns `out`."""
    model_dir, out = Path(model_dir).resolve(), Path(out)
    kind = family(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    config.update({LOOP_KEYS[kind]: int(loops)}, **EXTRA[kind])
    return write_depth_view(model_dir, out, config)


def loops_of(model_dir):
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    return int(config[LOOP_KEYS[family(model_dir)]])


_DORY_LAYER = re.compile(r"^model\.layers\.(\d+)\.(self_attn\.|mlp\.|lambda_1$|lambda_2$)(.*)$")


def dory_checkpoint_name(name):
    """Released-checkpoint name (what vLLM's Dory loads) of a transformers Dory parameter.

    The transformers loader merges checkpoint blocks 2i (attention) and 2i+1 (mlp) into
    layer i and renames backbone. -> model., embeddings -> embed_tokens, mixer ->
    self_attn / mlp, attn_alpha / mlp_alpha -> lambda_1 / lambda_2, g_proj -> gate_proj.
    """
    if name == "model.embed_tokens.weight":
        return "backbone.embeddings.weight"
    m = _DORY_LAYER.match(name)
    if m is None:
        return name  # lm_head.weight, lm_head.logit_scale
    i, part, rest = int(m.group(1)), m.group(2), m.group(3)
    if part == "lambda_1":
        return f"backbone.layers.{2 * i}.attn_alpha"
    if part == "lambda_2":
        return f"backbone.layers.{2 * i + 1}.mlp_alpha"
    if part == "self_attn.":
        return f"backbone.layers.{2 * i}.mixer." + re.sub(r"^gate_proj\.", "g_proj.", rest)
    return f"backbone.layers.{2 * i + 1}.mixer.{rest}"


def looped_block(model):
    """Parameters of the block that every loop reuses: all decoder layers for Ouro, the
    recurrent layers (between the input and output layers) for Dory."""
    config = model.config
    if config.model_type == "dory":
        start = config.n_input_layers  # transformers counts (attention, mlp) pairs as one layer
        layers = model.model.layers[start:start + config.n_recurrent_layers]
    else:
        layers = model.model.layers
    return [p for layer in layers for p in layer.parameters()]
