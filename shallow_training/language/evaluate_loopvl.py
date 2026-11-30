"""Evaluate a LoopVL base model or adapter with the direct-answer protocol."""
import argparse
import json
from pathlib import Path

import torch

from . import loopvl, tasks


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--adapter")
    p.add_argument("--schedule", default="H2L3")
    p.add_argument("--data-root", default="data/llm")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-per-task", type=int, default=600)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    a = p.parse_args()
    model, tok, proc, cfg = loopvl.load(a.model, "cuda:0")
    loopvl.configure(model, a.schedule)
    if a.adapter:
        loopvl.add_lora(model, torch.load(a.adapter, weights_only=True, map_location="cpu"))
    model.eval()
    a.out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for task in ("chartqa", "ai2d"):
        rows = tasks.load(a.data_root, task, "eval")[:a.max_per_task]
        if not rows:
            raise ValueError(f"No evaluation examples for {task}")
        correct = 0
        with (a.out / f"{task}.jsonl").open("w") as out:
            for row in rows:
                image = loopvl.open_image(row["image"])
                answer, tokens, truncated, _, _ = loopvl.generate(
                    model, tok, proc, cfg, image, loopvl.direct_instruction(row), a.max_new_tokens, "cuda:0")
                hit = loopvl.score_direct(task, answer, row["meta"])
                correct += hit
                out.write(json.dumps(dict(id=row["id"], answer=answer, score=hit,
                                          tokens=tokens, truncated=truncated)) + "\n")
        summary[task] = {"count": len(rows), "accuracy": 100 * correct / len(rows)}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
