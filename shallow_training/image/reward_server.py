"""Persistent GenEval reward scorer (runs in the GenEval environment, one per GPU).

Loads the official Mask2Former detector and CLIP color classifier once, then
serves a file queue: a trainer writes `<id>.npy` (uint8 RGB, N x H x W x 3) and
then `<id>.req.json` (per-image GenEval metadata); the server writes
`<id>.res.json`. Detection, thresholds and the binary decision are the official
evaluate_images.py code; only the partial-credit term is added.

--selftest DIR compares the official file-path scorer with this array path on
GenEval-layout images and exits nonzero on any mismatch.
"""
import argparse
import copy
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from .geneval_reward import combine, partial_score  # noqa: E402


def load_official(source, detector_config, detector_dir):
    path = source / "looped_dit/eval/geneval/evaluate_images.py"
    spec = importlib.util.spec_from_file_location("geneval_official", path)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    ev.args = SimpleNamespace(options={}, model_config=str(detector_config),
                              model_path=str(detector_dir))
    ev.THRESHOLD, ev.COUNTING_THRESHOLD, ev.MAX_OBJECTS = 0.3, 0.9, 16
    ev.NMS_THRESHOLD, ev.POSITION_THRESHOLD = 1.0, 0.1
    detector, (clip_model, transform, tokenizer), classnames = ev.load_models(ev.args)
    ev.object_detector, ev.clip_model, ev.transform, ev.tokenizer, ev.classnames = (
        detector, clip_model, transform, tokenizer, classnames)
    # Crop classification is deterministic; worker processes per call only add latency.
    loader = torch.utils.data.DataLoader
    def no_workers(*a, **k):
        k["num_workers"] = 0
        return loader(*a, **k)
    ev.torch.utils.data.DataLoader = no_workers
    ev.official_color_classification = ev.color_classification
    return ev


def detect(ev, rgb, metadata):
    """Official evaluate_image(), but from an RGB array instead of a PNG path."""
    # mmdet 2.x rewrites the shared test pipeline for array input (cfg.copy() is shallow);
    # restore it so the official file-path scorer keeps working in the same process.
    test_cfg = ev.object_detector.cfg.data.test
    saved = copy.deepcopy(test_cfg.pipeline)
    try:
        result = ev.inference_detector(ev.object_detector, np.ascontiguousarray(rgb[..., ::-1]))  # mmdet wants BGR
    finally:
        test_cfg.pipeline = saved
    bbox = result[0] if isinstance(result, tuple) else result
    segm = result[1] if isinstance(result, tuple) and len(result) > 1 else None
    threshold = ev.THRESHOLD if metadata["tag"] != "counting" else ev.COUNTING_THRESHOLD
    detected = {}
    for index, classname in enumerate(ev.classnames):
        ordering = np.argsort(bbox[index][:, 4])[::-1]
        ordering = ordering[bbox[index][ordering, 4] > threshold][:ev.MAX_OBJECTS].tolist()
        if ordering:
            detected[classname] = [(bbox[index][i], None if segm is None else segm[index][i]) for i in ordering]
    return detected


def score(ev, rgb, metadata, weights):
    image = Image.fromarray(rgb)
    detected = detect(ev, rgb, metadata)
    cache = {}
    def colors(objects, classname):
        key = (classname, len(objects))
        if key not in cache:
            cache[key] = ev.official_color_classification(image, objects, classname)
        return cache[key]
    ev.color_classification = lambda img, objects, classname: colors(objects, classname)
    try:
        correct, reason = ev.evaluate(image, detected, metadata)
    finally:
        ev.color_classification = ev.official_color_classification
    partial = partial_score(detected, metadata, colors, ev.POSITION_THRESHOLD)
    return dict(reward=combine(correct, partial, weights), correct=bool(correct), partial=partial,
                reason=reason, counts={k: len(v) for k, v in detected.items()})


def selftest(ev, folder, limit):
    """One image from evenly spaced prompt folders, so every GenEval tag is covered."""
    checked = 0
    folders = sorted(p for p in Path(folder).iterdir() if p.is_dir())
    for prompt_dir in folders[::max(1, len(folders) // limit)]:
        metadata = json.loads((prompt_dir / "metadata.jsonl").read_text())
        for png in sorted((prompt_dir / "samples").glob("*.png"))[:1]:
            official = ev.evaluate_image(str(png), metadata)
            mine = score(ev, np.array(Image.open(png).convert("RGB")), metadata, dict(correct=1., partial=0.))
            boxes = json.loads(official["details"])
            if official["correct"] != mine["correct"] or {k: len(v) for k, v in boxes.items()} != mine["counts"]:
                raise SystemExit(f"Array path differs from official scorer on {png}: {official} vs {mine}")
            if mine["correct"] and mine["partial"] != 1.0:
                raise SystemExit(f"Correct image without full partial credit: {png} {mine}")
            checked += 1
            if checked >= limit:
                print(json.dumps(dict(selftest="passed", images=checked)), flush=True)
                return
    raise SystemExit(f"Only {checked} images found for selftest")


def serve(ev, queue, weights):
    (queue / "server.ready").write_text(json.dumps(dict(pid=os.getpid(), utc=time.time())))
    last_beat = 0.
    while not (queue / "stop").exists():
        now = time.time()
        if now - last_beat > 5:
            beat = queue / "server.heartbeat.tmp"; beat.write_text(str(now)); beat.rename(queue / "server.heartbeat"); last_beat = now  # atomic: never an empty file
        requests = sorted(queue.glob("*.req.json"))
        if not requests:
            time.sleep(0.05); continue
        for req_path in requests:
            uid = req_path.name[:-len(".req.json")]
            request = json.loads(req_path.read_text())
            images = np.load(queue / f"{uid}.npy")
            if len(images) != len(request["metadata"]):
                raise RuntimeError(f"{uid}: {len(images)} images for {len(request['metadata'])} metadata rows")
            start = time.time()
            results = [score(ev, images[i], meta, request.get("weights", weights)) for i, meta in enumerate(request["metadata"])]
            tmp = queue / f"{uid}.res.tmp"
            tmp.write_text(json.dumps(dict(id=uid, results=results, seconds=time.time() - start)))
            tmp.rename(queue / f"{uid}.res.json")
            (queue / f"{uid}.npy").unlink(); req_path.unlink()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--detector-config", required=True, type=Path)
    p.add_argument("--detector-dir", required=True, type=Path)
    p.add_argument("--queue")
    p.add_argument("--selftest")
    p.add_argument("--selftest-images", type=int, default=24)
    p.add_argument("--weight-correct", type=float, default=0.5)
    p.add_argument("--weight-partial", type=float, default=0.5)
    a = p.parse_args()
    if not a.queue and not a.selftest:
        p.error("provide --queue or --selftest")
    ev = load_official(a.source, a.detector_config, a.detector_dir)
    if a.selftest:
        selftest(ev, a.selftest, a.selftest_images); return
    queue = Path(a.queue); queue.mkdir(parents=True, exist_ok=True)
    serve(ev, queue, dict(correct=a.weight_correct, partial=a.weight_partial))


if __name__ == "__main__":
    main()
