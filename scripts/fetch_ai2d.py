"""Prepare the published ai2d splits and images."""
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

OUT = Path(os.environ.get("SHALLOW_VISION_DATA", "data/vlm")).resolve()
TASK = "ai2d"
REPO, REV = "lmms-lab/ai2d", "c83a9b9692933aff8349157c88a413df9d02c4e5"
FILES = {"data/test-00000-of-00002.parquet": "450ecfa95b0c475ba214cd9a33b7ec5d1d782e7321a54fc652453d8776743702",
         "data/test-00001-of-00002.parquet": "13f5813136e51902cc4048bf48c53104b29dbe7ac7d31b170c0e9c36bceed06b"}
SEED, EVAL_SIZE, NEAR_MAD = 20261106, 600, 5.0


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


def image_key(image):
    """sha256 of an RGB PIL image's size and pixels: equal for the same diagram in any encoding."""
    return hashlib.sha256(f"{image.width}x{image.height}:".encode() + image.tobytes()).hexdigest()


def thumbnail(image):
    """32x32 grayscale thumbnail (bilinear) as 1,024 floats in 0-255."""
    import numpy as np
    from PIL import Image
    return np.asarray(image.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32).reshape(-1)


def near_duplicate_groups(thumbs, threshold=NEAR_MAD):
    """{key: group} for {key: thumbnail}: keys whose thumbnails differ by a mean absolute difference
    below `threshold` share a group (transitively); a group is named by its smallest key.
    Also returns the merged pairs as (mad, key_a, key_b), closest first."""
    import numpy as np
    keys = sorted(thumbs)
    parent = {k: k for k in keys}

    def root(k):
        while parent[k] != k:
            k = parent[k]
        return k

    pairs = []
    F = np.stack([thumbs[k] for k in keys]) if keys else np.zeros((0, 1024), np.float32)
    for i in range(len(keys)):
        d = np.abs(F[i + 1:] - F[i]).mean(1)
        for j in np.nonzero(d < threshold)[0]:
            a, b = root(keys[i]), root(keys[i + 1 + j])
            parent[max(a, b)] = min(a, b)
            pairs.append((round(float(d[j]), 3), keys[i], keys[i + 1 + j]))
    return {k: root(k) for k in keys}, sorted(pairs)


def split_by_image(keys, eval_size=EVAL_SIZE, seed=SEED):
    """Indices of the held-out questions: whole groups of equal `keys`, in sha256(f"{seed}:{key}")
    order, until the next group would take the held-out set past `eval_size` questions."""
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    held = []
    for k in sorted(groups, key=lambda k: hashlib.sha256(f"{seed}:{k}".encode()).hexdigest()):
        if len(held) + len(groups[k]) > eval_size:
            break
        held += groups[k]
    return set(held)


def question_text(question, options):
    """The question, a blank line, then one "A. option" line per option."""
    return f"{question.strip()}\n\n" + "\n".join(f"{chr(65 + i)}. {str(o).strip()}" for i, o in enumerate(options))


def answer_letter(answer, n_options):
    """lmms-lab/ai2d stores the answer as the option index ("0".."3"); returns its letter."""
    i = int(str(answer).strip())
    if not 0 <= i < n_options:
        raise ValueError(f"answer {answer!r} outside {n_options} options")
    return chr(65 + i)


def convert(records, out, eval_size=EVAL_SIZE, seed=SEED, near_mad=NEAR_MAD):
    """records: dicts with question, options, answer, image ({"bytes": ...} or bytes), in file order.
    Writes out/ai2d/{train,test}.jsonl and the PNGs; returns the summary for the source record."""
    import numpy as np
    from PIL import Image

    def decode(r):
        value = r["image"]
        return Image.open(io.BytesIO(value["bytes"] if isinstance(value, dict) else value)).convert("RGB")

    keys, thumbs = [], {}
    for r in records:  # pass 1: keys and thumbnails only, so decoded images are not all held in memory
        image = decode(r)
        keys.append(image_key(image))
        thumbs.setdefault(keys[-1], thumbnail(image))
    group, merged = near_duplicate_groups(thumbs, near_mad)
    held = split_by_image([group[k] for k in keys], eval_size, seed)
    rows = {"train": [], "test": []}
    for k, r in enumerate(records):
        options = [str(o) for o in (r["options"].tolist() if hasattr(r["options"], "tolist") else r["options"])]
        if len(options) < 2 or not str(r["question"]).strip():
            raise ValueError(f"row {k}: malformed question or options")
        split = "test" if k in held else "train"
        rid = f"{TASK}-{k:04d}"
        path = Path(out) / TASK / split / f"{rid}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        decode(r).save(path)
        rows[split].append(dict(task=TASK, id=rid, question=question_text(r["question"], options),
                                image=str(path.relative_to(out)),
                                meta=dict(answer=answer_letter(r["answer"], len(options)), options=len(options), image_sha256=keys[k])))
    first = {}
    for k, key in enumerate(keys):
        first.setdefault(key, f"{TASK}-{k:04d}")
    summary = dict(seed=seed, eval_size=eval_size, near_mad=near_mad,
                   split_rule="group questions by sha256 of the decoded RGB pixels, then merge diagrams whose 32x32 grayscale "
                              "thumbnails differ by mean absolute difference < near_mad (of 255); groups in sha256(f'{seed}:{group}') "
                              "order go to the held-out set until the next would exceed eval_size questions; the rest is the "
                              "training pool",
                   merged_near_duplicates=[dict(mad=m, first_ids=[first[a], first[b]]) for m, a, b in merged])
    for split, part in rows.items():
        f = Path(out) / TASK / f"{split}.jsonl"
        f.write_text("".join(json.dumps(r) + "\n" for r in part))
        summary[f"{split}_rows"] = len(part)
        summary[f"{split}_images"] = len({r["meta"]["image_sha256"] for r in part})
        summary[f"{split}_jsonl_sha256"] = sha(f)
        summary[f"{split}_options"] = {str(n): sum(r["meta"]["options"] == n for r in part) for n in sorted({r["meta"]["options"] for r in part})}
        summary[f"{split}_answers"] = {c: sum(r["meta"]["answer"] == c for r in part) for c in sorted({r["meta"]["answer"] for r in part})}
    test_keys = sorted({keys[i] for i in held})
    train_keys = sorted({keys[i] for i in range(len(records)) if i not in held})
    summary["shared_images"] = len(set(test_keys) & set(train_keys))
    if test_keys and train_keys:
        T = np.stack([thumbs[k] for k in train_keys])
        nearest = [float(np.abs(T - thumbs[k]).mean(1).min()) for k in test_keys]
        summary["closest_train_thumbnail_mad"] = dict(min=round(min(nearest), 3), below_6=sum(x < 6 for x in nearest),
                                                      below_8=sum(x < 8 for x in nearest), held_out_images=len(nearest))
    return summary


def main():
    import pandas as pd
    if (OUT / TASK).exists():
        raise SystemExit(f"{OUT / TASK} exists; it is built once (remove it to rebuild, the downloaded parquet is reused)")
    record = dict(repo=REPO, revision=REV, files={})
    frames = []
    for name, want in FILES.items():
        dest = OUT / "raw" / TASK / Path(name).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            fetch(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{name}", dest)
        got = sha(dest)
        if got != want:
            raise SystemExit(f"{dest}: sha256 {got}, pinned {want}")
        record["files"][name] = dict(bytes=dest.stat().st_size, sha256=got)
        frames.append(pd.read_parquet(dest))
    records = [r for f in frames for r in f.to_dict("records")]
    record.update(convert(records, OUT), utc=time.time(), python=sys.version.split()[0])
    (OUT / f"{TASK}_source.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
