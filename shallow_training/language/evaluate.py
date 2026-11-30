"""Evaluate Ouro or Dory checkpoints at fixed recurrent depths."""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

from shallow_training.language.looped import depth_dir, family
from shallow_training.language.mixed import register_if_mixed
from shallow_training.language.tasks import load, score


def worker(a):
    """One GPU: generate for prompts[rank::world] and write raw completions."""
    from transformers import AutoTokenizer
    register_if_mixed(a.model)  # untied-weights control (shallow_training/language/mixed.py); no-op for every other model
    from vllm import LLM, SamplingParams
    c = json.loads(Path(a.config).read_text())
    rows = [json.loads(s) for s in Path(a.rows).read_text().splitlines()][a.rank::a.world]
    remote = family(a.model) == "ouro"
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=remote)
    llm = LLM(model=a.model, trust_remote_code=remote, dtype="bfloat16", gpu_memory_utilization=c.get("memory", 0.85),
              max_model_len=c["max_prompt_tokens"] + c["max_tokens"], seed=0)
    prompts = [tok.apply_chat_template([{"role": "user", "content": r["question"]}], add_generation_prompt=True, tokenize=False)
               for r in rows]
    params = [SamplingParams(temperature=c["temperature"], top_p=c["top_p"], max_tokens=c["max_tokens"],
                             seed=zlib.crc32(r["id"].encode())) for r in rows]
    outs = llm.generate(prompts, params)
    with open(a.out, "w") as f:
        for r, o in zip(rows, outs):
            g = o.outputs[0]
            f.write(json.dumps(dict(id=r["id"], text=g.text, tokens=len(g.token_ids), truncated=g.finish_reason == "length")) + "\n")


def evaluate_depth(model, loops, out, config, rows_path, world):
    """All GPUs at one loop count -> per-prompt records."""
    at_depth = depth_dir(model, loops, out / f"model_loop{loops}")
    procs = []
    for rank in range(world):
        log = (out / f"loop{loops}_gen_{rank}.log").open("w")
        cmd = [sys.executable, "-m", "shallow_training.language.evaluate", "--worker", "--model", str(at_depth), "--config", str(config),
               "--rows", str(rows_path), "--rank", str(rank), "--world", str(world), "--out", str(out / f"loop{loops}_raw_{rank}.jsonl")]
        procs.append((subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank)), stdout=log, stderr=subprocess.STDOUT), log))
    codes = [p.wait() for p, _ in procs]
    for _, log in procs:
        log.close()
    if any(codes):
        raise RuntimeError(f"Generation failed at loop {loops}: {codes}")
    rows = {json.loads(s)["id"]: json.loads(s) for s in rows_path.read_text().splitlines()}
    raw = [json.loads(s) for rank in range(world) for s in (out / f"loop{loops}_raw_{rank}.jsonl").read_text().splitlines()]
    if sorted(r["id"] for r in raw) != sorted(rows):
        raise RuntimeError(f"Missing completions at loop {loops}")
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as pool:
        scores = list(pool.map(score, [rows[r["id"]]["task"] for r in raw], [r["text"] for r in raw],
                               [rows[r["id"]]["meta"] for r in raw], chunksize=8))
    return [dict(id=r["id"], task=rows[r["id"]]["task"], score=s, tokens=r["tokens"], truncated=r["truncated"])
            for r, s in zip(raw, scores)]


def summarize(records):
    by = defaultdict(list)
    for r in records:
        by[r["task"]].append(r)
    tasks = {t: dict(n=len(v), accuracy=100 * sum(x["score"] for x in v) / len(v),
                     mean_tokens=sum(x["tokens"] for x in v) / len(v),
                     truncated=100 * sum(x["truncated"] for x in v) / len(v)) for t, v in sorted(by.items())}
    return dict(tasks=tasks, macro_accuracy=sum(t["accuracy"] for t in tasks.values()) / len(tasks))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--model", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--loops", type=int, nargs="+")
    p.add_argument("--rows")
    p.add_argument("--rank", type=int)
    p.add_argument("--world", type=int, default=4)
    a = p.parse_args()
    if a.worker:
        return worker(a)
    c = json.loads(Path(a.config).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    # `samples` repeats a task's prompts (ids <id>#<k>, so each draw has its own seed); shallow_training/language/compare.py averages them
    rows = [dict(r, id=f"{r['id']}#{k}") if n > 1 else r for t in c["tasks"] for n in [c.get("samples", {}).get(t, 1)]
            for r in load(c["data_root"], t, "eval")[:c.get("max_per_task", 10**9)] for k in range(n)]
    rows_path = out / "eval_rows.jsonl"
    rows_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "manifest.json").write_text(json.dumps(dict(model=str(Path(a.model).resolve()), loops=a.loops, config=c,
                                                       prompts=len(rows), utc=time.time()), indent=2))
    results = {}
    for loops in a.loops:
        start = time.time()
        records = evaluate_depth(a.model, loops, out, Path(a.config), rows_path, a.world)
        (out / f"loop{loops}_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        results[loops] = dict(summarize(records), seconds=time.time() - start)
        (out / "summary.json").write_text(json.dumps(results, indent=2))
    (out / "status.json").write_text(json.dumps(dict(state="complete", utc=time.time()), indent=2))


if __name__ == "__main__":
    main()
