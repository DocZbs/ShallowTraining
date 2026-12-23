"""Generate a GenEval image bank at a fixed inference depth or with per-pass core substitution."""
import argparse
import copy
import json
from pathlib import Path

import torch
from looped_dit.pipeline import TextEncoder, generate

from .backbone import apply_core, load_backbone


def set_core(model, checkpoint, pattern=None):
    original = copy.deepcopy(torch.nn.ModuleList(model.loop_blocks(1))) if pattern else None
    apply_core(model, checkpoint["core"])
    if pattern:
        trained = model.loop_blocks(1)
        model.loop_blocks = lambda position: trained if pattern[position - 1] == "T" else original


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", required=True)
    p.add_argument("--text-encoder", required=True)
    p.add_argument("--checkpoint", help="Core checkpoint from image.train; omit for Base")
    p.add_argument("--prompts", type=Path, required=True, help="GenEval metadata JSONL")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--loops", type=int, default=4)
    p.add_argument("--pattern", help="One B (base) or T (trained) per pass, e.g. BBTT")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if min(a.loops, a.steps, a.samples) < 1:
        p.error("Passes, samples and denoising steps must be positive")
    if a.pattern and (not a.checkpoint or len(a.pattern) != a.loops or set(a.pattern) - set("BT")):
        p.error("--pattern requires a checkpoint and one B/T per pass")
    model, cfg = load_backbone(a.backbone, "cuda")
    if a.checkpoint:
        set_core(model, torch.load(a.checkpoint, weights_only=True, map_location="cpu"), a.pattern)
    encoder = TextEncoder(a.text_encoder, cfg.prompt_length, "cuda")
    model.to(dtype=torch.bfloat16)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rows = [json.loads(line) for line in a.prompts.read_text().splitlines() if line.strip()]
    a.out.mkdir(parents=True, exist_ok=False)
    for index, row in enumerate(rows):
        # Reproduce the upstream four-rank GenEval seed assignment on a single GPU.
        torch.manual_seed(a.seed + index * 1000 + (index % 4) * 1_000_000)
        images = generate(model, encoder, [row["prompt"]] * a.samples, steps=a.steps,
                          cfg_scale=1.0, num_loops=a.loops)
        folder = a.out / f"{index:05d}"
        (folder / "samples").mkdir(parents=True)
        (folder / "metadata.jsonl").write_text(json.dumps(row) + "\n")
        for j, image in enumerate(images):
            image.save(folder / "samples" / f"{j:05d}.png")


if __name__ == "__main__":
    main()
