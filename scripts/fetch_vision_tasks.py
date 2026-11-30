"""Prepare the published vision tasks splits and images."""
import hashlib
import io
import json
import os
import subprocess
import time
from pathlib import Path

OUT = Path(os.environ.get("SHALLOW_VISION_DATA", "data/vlm")).resolve()
SOURCES = {
    "geo3k": ("hiyouga/geometry3k", "fd21e533e1e50d0662a2bf7b223e60511bd5f8b7",
              {"train": ["data/train-00000-of-00001.parquet"], "test": ["data/test-00000-of-00001.parquet"]}),
    "chartqa": ("HuggingFaceM4/ChartQA", "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5",
                {"train": [f"data/train-0000{i}-of-00003-{h}.parquet" for i, h in
                           ((0, "49492f364babfa44"), (1, "7302bae5e425bbc7"), (2, "194c9400785577a2"))],
                 "test": ["data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet"]}),
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest, attempts=30):
    tmp = dest.with_name(dest.name + ".part")
    for i in range(attempts):
        if subprocess.run(["curl", "-fL", "--retry", "10", "-C", "-", "-o", str(tmp), url]).returncode == 0:
            tmp.rename(dest)
            return
        time.sleep(min(60, 5 * (i + 1)))
    raise SystemExit(f"gave up on {url}")


def image_bytes(value):
    if not isinstance(value, (dict, bytes)):  # a list or numpy array of images
        value = list(value)
        if len(value) != 1:
            raise ValueError(f"expected one image, got {len(value)}")
        value = value[0]
    return value["bytes"] if isinstance(value, dict) else value


def convert(task, split, frames):
    from PIL import Image
    folder = OUT / task / split
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, r in enumerate(r for f in frames for r in f.to_dict("records")):
        rid = f"{task}-{split}-{k:05d}"
        path = folder / f"{rid}.png"
        Image.open(io.BytesIO(image_bytes(r["images"] if task == "geo3k" else r["image"]))).convert("RGB").save(path)
        if task == "geo3k":
            question = r["problem"].replace("<image>", "").strip()
            meta = dict(answer=str(r["answer"]))
        else:
            label = r["label"]
            label = label.tolist() if hasattr(label, "tolist") else label
            question = r["query"].strip()
            meta = dict(answers=[str(x) for x in (label if isinstance(label, (list, tuple)) else [label])],
                        kind=r.get("human_or_machine"))
        rows.append(dict(task=task, id=rid, question=question, image=str(path.relative_to(OUT)), meta=meta))
    (OUT / task / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return len(rows)


def main():
    import pandas as pd
    record = {}
    for task, (repo, rev, splits) in SOURCES.items():
        record[task] = dict(repo=repo, revision=rev, files={})
        for split, names in splits.items():
            frames = []
            for name in names:
                dest = OUT / "raw" / task / Path(name).name
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    fetch(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}", dest)
                record[task]["files"][name] = dict(bytes=dest.stat().st_size, sha256=sha(dest))
                frames.append(pd.read_parquet(dest))
            record[task][f"{split}_rows"] = convert(task, split, frames)
            print(task, split, record[task][f"{split}_rows"], flush=True)
    (OUT / "source.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
