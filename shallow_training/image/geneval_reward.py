"""Partial-credit reward on top of the official GenEval decision.

Pure Python/NumPy so it runs inside the separate GenEval environment.
`detected` maps class -> [(box, mask), ...] sorted by confidence, exactly as the
official evaluate_images.py builds it. `color_fn(objects, classname)` returns
one color name per object (the official CLIP classifier in production).

reward = w_correct * official_correct + w_partial * partial, so a fully correct
image always beats a partially correct one, while all-wrong groups still rank.
"""
from __future__ import annotations

import numpy as np


def relative_position(obj_a, obj_b, threshold=0.1):
    """Copy of the official GenEval relation test (position of A relative to B)."""
    boxes = np.array([obj_a[0], obj_b[0]])[:, :4].reshape(2, 2, 2)
    center_a, center_b = boxes.mean(axis=-2)
    dim_a, dim_b = np.abs(np.diff(boxes, axis=-2))[..., 0, :]
    offset = center_a - center_b
    revised = np.maximum(np.abs(offset) - threshold * (dim_a + dim_b), 0) * np.sign(offset)
    if np.all(np.abs(revised) < 1e-3):
        return set()
    dx, dy = revised / np.linalg.norm(offset)
    relations = set()
    if dx < -0.5: relations.add("left of")
    if dx > 0.5: relations.add("right of")
    if dy < -0.5: relations.add("above")
    if dy > 0.5: relations.add("below")
    return relations


def partial_score(detected, metadata, color_fn, position_threshold=0.1):
    """Fraction of the prompt's requirements met, in [0, 1].

    Per included object: mean of count, color and position fractions that apply.
    Over-counting (the official `exclude` clause) scales the score down linearly.
    """
    found_by_req, scores = [], []
    for req in metadata.get("include", []):
        cls, want = req["class"], req["count"]
        everything = detected.get(cls, [])
        found = everything[:want]
        parts = [min(len(everything), want) / want]
        if "color" in req:
            colors = color_fn(found, cls) if found else []
            parts.append(colors.count(req["color"]) / want)
        if "position" in req:
            relation, target = req["position"]
            targets = found_by_req[target] if target < len(found_by_req) else []
            pairs = [(o, t) for o in found for t in targets]
            hits = sum(relation in relative_position(o, t, position_threshold) for o, t in pairs)
            parts.append(hits / len(pairs) if pairs else 0.)
        found_by_req.append(found)
        scores.append(sum(parts) / len(parts))
    score = sum(scores) / len(scores) if scores else 0.
    for req in metadata.get("exclude", []):
        n, limit = len(detected.get(req["class"], [])), req["count"]
        if n >= limit:
            intended = max(limit - 1, 1)
            score *= max(0., 1. - (n - limit + 1) / intended)
    return float(score)


def combine(correct, partial, weights):
    return float(weights["correct"] * float(correct) + weights["partial"] * partial)
