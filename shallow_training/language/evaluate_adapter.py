"""Evaluate SenseNova or Huginn on held-out prompts with greedy decoding."""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

MODELS = {"sensenova": "assets/sensenova", "huginn": "assets/huginn"}


def worker(a):
    import torch
    from shallow_training.language import huginn
    from shallow_training.language.sensenova import chat, generate, generate_vl, load, load_processor, open_image
    rows = [json.loads(s) for s in Path(a.rows).read_text().splitlines()][a.rank::a.world]
    if a.backend == "huginn":
        model, tok = huginn.load(a.model, "cuda:0")
    else:
        model, tok = load(a.model, "cuda:0")
        proc = load_processor(a.model) if any("image" in r for r in rows) else None
    if a.lora:
        from shallow_training.language.sensenova_grpo import add_lora
        add_lora(model, torch.load(a.lora, map_location="cpu", weights_only=True))

    def run(idx):
        if a.backend == "huginn":
            return huginn.generate(model, tok, [huginn.chat(tok, rows[i]["question"]) for i in idx], a.max_new_tokens, a.passes[0])
        if "image" in rows[idx[0]]:
            return generate_vl(model, proc, [chat(tok, rows[i]["question"], image=True) for i in idx],
                               [open_image(rows[i]["image"]) for i in idx], a.max_new_tokens)[:4]
        return generate(model, tok, [chat(tok, rows[i]["question"]) for i in idx], a.max_new_tokens)

    # Text rows first, then image rows, each by question length, so a batch never mixes the two.
    order = sorted(range(len(rows)), key=lambda i: ("image" in rows[i], len(rows[i]["question"])))
    batches, b = [], 0
    while b < len(order):
        idx = order[b:b + a.batch]
        idx = [i for i in idx if ("image" in rows[i]) == ("image" in rows[idx[0]])]
        batches.append(idx)
        b += len(idx)
    start, done = time.time(), 0
    with open(a.out, "w") as f:
        for idx in batches:
            texts, lengths, cut, _ = run(idx)
            done += len(idx)
            for i, t, n, c in zip(idx, texts, lengths, cut):
                f.write(json.dumps(dict(id=rows[i]["id"], text=t, tokens=n, truncated=c)) + "\n")
            f.flush()
            print(f"[rank {a.rank}] {done}/{len(rows)} {time.time() - start:.0f}s", flush=True)


def main():
    from shallow_training.language.tasks import load, score
    from shallow_training.language.sensenova import depth_dir
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--backend", choices=sorted(MODELS), default="sensenova")
    p.add_argument("--model")
    p.add_argument("--data-root", default="data/llm")
    p.add_argument("--lora")
    p.add_argument("--out", required=True)
    p.add_argument("--passes", type=int, nargs="+")
    p.add_argument("--tasks", nargs="+", default=["gsm8k", "math", "countdown", "knk", "arc"])
    p.add_argument("--max-per-task", type=int, default=200)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--rows")
    p.add_argument("--rank", type=int)
    p.add_argument("--world", type=int, default=4)
    a = p.parse_args()
    a.model = a.model or str(MODELS[a.backend])
    if a.worker:
        return worker(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    data_root = Path(a.data_root)
    rows = [r for t in a.tasks for r in load(data_root, t, "eval")[:a.max_per_task]]
    rows_path = out / "eval_rows.jsonl"
    rows_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "manifest.json").write_text(json.dumps(dict(backend=a.backend, model=str(Path(a.model).resolve()), lora=a.lora, passes=a.passes,
                                                       tasks=a.tasks, init_scale=0.0 if a.backend == "huginn" else None,
                                                       max_per_task=a.max_per_task, max_new_tokens=a.max_new_tokens, decoding="greedy",
                                                       thinking=False, prompts=len(rows), utc=time.time(),
                                                       source=json.loads((Path(a.model) / "source.json").read_text())["revision"]
                                                       if (Path(a.model) / "source.json").exists() else None), indent=2))
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false")
    results = {}
    for k in a.passes:
        start = time.time()
        model_k = a.model if a.backend == "huginn" else depth_dir(a.model, k, out / f"model_pass{k}")
        procs = []
        for rank in range(a.world):
            log = (out / f"pass{k}_gen_{rank}.log").open("w")
            cmd = [sys.executable, "-m", "shallow_training.language.evaluate_adapter", "--worker", "--model", str(model_k), "--rows", str(rows_path),
                   "--rank", str(rank), "--world", str(a.world), "--out", str(out / f"pass{k}_raw_{rank}.jsonl"),
                   "--max-new-tokens", str(a.max_new_tokens), "--batch", str(a.batch), "--backend", a.backend,
                   "--passes", str(k)] + (["--lora", a.lora] if a.lora else [])
            procs.append((subprocess.Popen(cmd, env=dict(env, CUDA_VISIBLE_DEVICES=str(rank)), stdout=log, stderr=subprocess.STDOUT), log))
        codes = [proc.wait() for proc, _ in procs]
        for _, log in procs:
            log.close()
        if any(codes):
            raise RuntimeError(f"Generation failed at {k} passes: {codes}")
        by_id = {r["id"]: r for r in rows}
        raw = [json.loads(s) for rank in range(a.world) for s in (out / f"pass{k}_raw_{rank}.jsonl").read_text().splitlines()]
        if sorted(r["id"] for r in raw) != sorted(by_id):
            raise RuntimeError(f"Missing completions at {k} passes")
        with concurrent.futures.ProcessPoolExecutor(max_workers=6) as pool:
            scores = list(pool.map(score, [by_id[r["id"]]["task"] for r in raw], [r["text"] for r in raw],
                                   [by_id[r["id"]]["meta"] for r in raw], chunksize=8))
        records = [dict(id=r["id"], task=by_id[r["id"]]["task"], score=s, tokens=r["tokens"], truncated=r["truncated"])
                   for r, s in zip(raw, scores)]
        (out / f"loop{k}_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        by = defaultdict(list)
        for r in records:
            by[r["task"]].append(r)
        tasks = {t: dict(n=len(v), accuracy=100 * sum(x["score"] for x in v) / len(v), mean_tokens=sum(x["tokens"] for x in v) / len(v),
                         truncated=100 * sum(x["truncated"] for x in v) / len(v)) for t, v in sorted(by.items())}
        results[k] = dict(tasks=tasks, macro_accuracy=sum(t["accuracy"] for t in tasks.values()) / len(tasks), seconds=time.time() - start)
        (out / "summary.json").write_text(json.dumps(results, indent=2))
    (out / "status.json").write_text(json.dumps(dict(state="complete", utc=time.time()), indent=2))


if __name__ == "__main__":
    main()
