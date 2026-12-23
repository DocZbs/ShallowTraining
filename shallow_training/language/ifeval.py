"""IFEval-style instruction following, checked with the official IFEval checkers
(lm-eval's copy of google-research instruction_following_eval).

Evaluation: google/IFEval, prompt-level strict accuracy (every instruction followed).
Training: allenai/RLVR-IFeval prompts whose constraint is one of the IFEval
instruction ids (rows with other constraint types are dropped and counted).
"""
import json
from pathlib import Path


def _registry():
    from lm_eval.tasks.ifeval import instructions_registry
    return instructions_registry.INSTRUCTION_DICT


def check(text, meta):
    """1.0 if `text` follows every instruction in meta (instruction_id_list, kwargs, prompt)."""
    if not text.strip():
        return 0.0
    registry = _registry()
    for iid, kwargs in zip(meta["instruction_id_list"], meta["kwargs"]):
        inst = registry[iid](iid)
        inst.build_description(**{k: v for k, v in (kwargs or {}).items() if v is not None})
        args = inst.get_instruction_args()
        if args and "prompt" in args:
            inst.build_description(prompt=meta["prompt"])
        if not inst.check_following(text):
            return 0.0
    return 1.0


def load_rows(root, split):
    root = Path(root)
    if split == "eval":
        rows = [json.loads(s) for s in (root / "google__IFEval/ifeval_input_data.jsonl").read_text().splitlines() if s.strip()]
        return [dict(task="ifeval", id=f"ifeval/{r['key']}", question=r["prompt"],
                     meta=dict(prompt=r["prompt"], instruction_id_list=r["instruction_id_list"], kwargs=r["kwargs"]))
                for r in rows]
    from shallow_training.language.ifeval_train import rlvr_rows
    return rlvr_rows(root, set(_registry()))
