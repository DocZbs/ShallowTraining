"""Paired comparison of task-level evaluation records."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def records(run, loops):
    path = Path(run) / f"loop{loops}_records.jsonl"
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else None


def paired(ref, new, draws=2000, seed=20261031):
    """Per-task and macro paired differences (percentage points) between two record sets."""
    if sorted(ref) != sorted(new):
        raise ValueError("Runs do not score the same prompts")
    by = defaultdict(lambda: defaultdict(list))
    for i, r in ref.items():
        by[r["task"]][i.split("#")[0]].append(100 * (new[i]["score"] - r["score"]))
    rng = np.random.default_rng(seed)
    tasks, boot = {}, []
    for task, prompts in sorted(by.items()):
        d = np.asarray([np.mean(v) for v in prompts.values()])
        means = d[rng.integers(0, len(d), (draws, len(d)))].mean(1)
        boot.append(means)
        tasks[task] = dict(n=len(d), delta=float(d.mean()), ci95=[float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
                           better=int((d > 0).sum()), worse=int((d < 0).sum()))
    macro = np.mean(boot, 0)
    return dict(tasks=tasks, macro_delta=float(np.mean([t["delta"] for t in tasks.values()])),
                macro_ci95=[float(np.quantile(macro, 0.025)), float(np.quantile(macro, 0.975))])


def accuracy(recs):
    by = defaultdict(list)
    for r in recs.values():
        by[r["task"]].append(100 * r["score"])
    tasks = {t: float(np.mean(v)) for t, v in sorted(by.items())}
    return dict(tasks=tasks, macro=float(np.mean(list(tasks.values()))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--loops", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = dict(ref=a.ref, runs={})
    for run in a.runs:
        per_depth = {}
        for loops in a.loops:
            ref, new = records(a.ref, loops), records(run, loops)
            if ref is None or new is None:
                continue
            per_depth[loops] = dict(ref=accuracy(ref), run=accuracy(new), paired=paired(ref, new))
            d = per_depth[loops]["paired"]
            print(f"{Path(run).name} - {Path(a.ref).name} @ {loops} loops: macro {d['macro_delta']:+.2f} "
                  f"[{d['macro_ci95'][0]:+.2f}, {d['macro_ci95'][1]:+.2f}]  " +
                  "  ".join(f"{t} {v['delta']:+.1f}" for t, v in d["tasks"].items()))
        out["runs"][run] = per_depth
    Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
