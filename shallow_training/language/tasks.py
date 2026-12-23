"""Dataset readers and task-specific reward functions."""
import ast
import json
import operator
import os
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

BOX = "Put the final answer within \\boxed{}."
FORMATS = {
    "gsm8k": BOX,
    "math": BOX,
    "countdown": "Give one arithmetic expression that uses each given number exactly once and only + - * / and "
                 "parentheses, and put the expression within \\boxed{}, e.g. \\boxed{(3 + 5) * 2}.",
    "knk": "State whether each person is a knight or a knave, and put the full answer within \\boxed{}, "
           "e.g. \\boxed{Alice is a knight, Bob is a knave}.",
    "arc": "Answer with the letter of the correct option within \\boxed{}, e.g. \\boxed{B}.",
    "code": "Write the complete Python solution in one ```python code block.",
    "ifeval": "",
    "geo3k": BOX,
    "chartqa": "Answer with a single word or number within \\boxed{}.",
    "ai2d": "Answer with the letter of the correct option within \\boxed{}, e.g. \\boxed{B}.",
    "textvqa": "Answer with a single word or short phrase within \\boxed{}.",
}
VISION = ["geo3k", "chartqa", "ai2d", "textvqa"]
SCORED_AS = {"aime24": "math", "aime25": "math", "amc23": "math", "humaneval": "code", "mmlu_pro": "arc"}
HOT = list(SCORED_AS)
FORMATS.update({t: FORMATS[s] for t, s in SCORED_AS.items()})


def after_thinking(text):
    """The part of a completion after its last </think> (the whole text if there is none)."""
    return text.rsplit("</think>", 1)[-1]


def last_boxed(text):
    """Content of the last \\boxed{...} (balanced braces), or None."""
    start = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if start < 0:
        return None
    i = text.index("{", start) + 1
    depth, j = 1, i
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i:j - 1].strip() if depth == 0 else None


def number(text):
    """A plain number (commas, $, % and trailing period removed) as a Fraction, or None."""
    if text is None:
        return None
    t = re.sub(r"\\(text|mathrm)\{[^}]*\}|\\[,!; ]|[$%,]|\\%|\\\$", "", text).strip().rstrip(".")
    t = re.sub(r"^\\?\(|\\?\)$", "", t).strip()
    m = re.fullmatch(r"\\[dt]?frac\{(-?\d+)\}\{(\d+)\}", t)
    if m:
        return Fraction(int(m.group(1)), int(m.group(2)))
    try:
        return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None


def math_equal(pred, gold):
    """Exact numeric match when both are numbers, else math_verify, else normalized strings."""
    if pred is None:
        return False
    a, b = number(pred), number(gold)
    if a is not None and b is not None:
        return a == b
    try:
        from math_verify import parse, verify
        return bool(verify(parse(f"${gold}$"), parse(f"${pred}$")))
    except Exception:
        norm = lambda s: re.sub(r"\s+|\\left|\\right|\\!|\\,", "", s).replace("dfrac", "frac").replace("tfrac", "frac")
        return norm(pred) == norm(gold)


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def countdown_value(expr):
    """(value, numbers used) of an expression with + - * / and parentheses only."""
    def ev(node):
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            used.append(node.value)
            return Fraction(node.value)
        raise ValueError("Disallowed expression")
    used = []
    expr = expr.replace("\\times", "*").replace("\\cdot", "*").replace("\\div", "/").replace("×", "*").replace("÷", "/")
    expr = re.sub(r"=.*$", "", expr)
    return ev(ast.parse(expr.strip(), mode="eval").body), used


def knk_assignment(text, names):
    """{name: True if knight} for every name stated in `text`; later statements win."""
    out = {}
    for name in names:
        for m in re.finditer(rf"\b{re.escape(name)}\b\s+(?:is|was)\s+(?:a\s+)?(knight|knave)", text, re.I):
            out[name] = m.group(1).lower() == "knight"
    return out


def code_block(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else None


def run_tests(program, timeout=10):
    """Delegate candidate programs to an operator-provided isolated code grader."""
    grader = os.environ.get("SHALLOW_CODE_GRADER")
    if not grader:
        raise RuntimeError("Set SHALLOW_CODE_GRADER to an isolated grading service client for the code task")
    result = subprocess.run([grader], input=json.dumps({"program": program, "timeout": timeout}),
                            text=True, capture_output=True, check=True, timeout=timeout + 10)
    passed = json.loads(result.stdout)["passed"]
    if not isinstance(passed, bool):
        raise ValueError("The grader must return a boolean passed field")
    return float(passed)


def score(task, completion, meta):
    text = after_thinking(completion)
    task = SCORED_AS.get(task, task)
    if task == "gsm8k":
        a = number(last_boxed(text))
        return float(a is not None and a == number(meta["answer"]))
    if task == "math":
        return float(math_equal(last_boxed(text), meta["answer"]))
    if task == "countdown":
        expr = last_boxed(text)
        try:
            value, used = countdown_value(expr)
        except Exception:
            return 0.0
        return float(Counter(used) == Counter(meta["nums"]) and value == meta["target"])
    if task == "knk":
        box = last_boxed(text)
        got = knk_assignment(box if box is not None else text, meta["names"])
        return float(got == dict(zip(meta["names"], meta["solution"])))
    if task == "arc":
        box = last_boxed(text)
        m = re.fullmatch(r"\s*\(?([A-Z1-9])\)?[.:]?\s*(.*)", box or "")
        return float(bool(m) and m.group(1) == meta["answer"])
    if task == "code":
        code = code_block(text)
        if code is None:
            return 0.0
        return run_tests(code + "\n\n" + meta["tests"])
    if task == "ifeval":
        from shallow_training.language.ifeval import check
        return check(text, meta)
    if task == "geo3k":
        return float(math_equal(last_boxed(text), meta["answer"]))
    if task == "chartqa":
        return float(any(relaxed_match(last_boxed(text), gold) for gold in meta["answers"]))
    if task == "ai2d":
        return float(option_letter(last_boxed(text)) == meta["answer"])
    if task == "textvqa":
        return float(vqa_match(last_boxed(text), meta["answers"]))
    raise ValueError(f"Unknown task {task}")


def option_letter(box):
    """The letter of a strict multiple-choice answer: one capital letter, alone or as (C), C. or C),
    optionally inside \\text{}, \\textbf{}, \\mathrm{} or \\mathbf{}. Anything else (option text, "C. water",
    several letters, lower case) is None, so a box holding a word that starts with the right
    letter does not count (it does for `arc`)."""
    if box is None:
        return None
    t = box.strip()
    m = re.fullmatch(r"\\(?:text|textbf|mathrm|mathbf)\{(.*)\}", t)
    if m:
        t = m.group(1).strip()
    m = re.fullmatch(r"\(([A-Z])\)|([A-Z])[.)]?", t)
    return (m.group(1) or m.group(2)) if m else None


_VQA_NUMBERS = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
                "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
_VQA_ARTICLES = {"a", "an", "the"}


def vqa_normalize(text):
    """The VQA evaluation normalization, fixed here in full: strip \\text{} wrappers, lower-case, drop commas
    between digits and periods not between digits, turn the other punctuation into spaces, write the number
    words none/zero to ten as digits, drop the articles a/an/the, collapse spaces. None stays None."""
    if text is None:
        return None
    t = re.sub(r"\\(?:text|textbf|mathrm|mathbf)\{([^}]*)\}", r"\1", text).strip().lower()
    t = re.sub(r"(?<=\d),(?=\d)", "", t)
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t)
    t = re.sub(r"[;/\[\]\"{}()=+\\_\-><@`,?!*#$%^&|~:']", " ", t)
    words = [_VQA_NUMBERS.get(w, w) for w in t.split() if w not in _VQA_ARTICLES]
    return " ".join(words)


def vqa_matches(pred, answers):
    """How many of the reference answers equal the prediction after `vqa_normalize` (0 for no box)."""
    p = vqa_normalize(pred)
    if not p:
        return 0
    return sum(vqa_normalize(a) == p for a in answers)


def vqa_match(pred, answers):
    """True when the prediction equals at least one reference answer (the training reward and the metric)."""
    return vqa_matches(pred, answers) > 0


def vqa_soft(pred, answers):
    """The standard VQA accuracy min(matches / 3, 1), reported as a secondary metric only."""
    return min(vqa_matches(pred, answers) / 3.0, 1.0)


def relaxed_match(pred, gold):
    """ChartQA relaxed accuracy: within 5% of a numeric answer, else case-insensitive exact text."""
    if pred is None:
        return False
    a, b = number(pred.replace("%", "")), number(gold.replace("%", ""))
    if a is not None and b is not None:
        return abs(a - b) <= abs(b) * Fraction(5, 100)
    norm = lambda t: re.sub(r"\\text\{([^}]*)\}", r"\1", t).strip().strip(".").lower()
    return norm(pred) == norm(gold)


# ---- loaders: raw files (scripts/fetch_language_data.py layout) -> rows -------------------------

def _parquet(path):
    import pandas as pd
    return pd.read_parquet(path).to_dict("records")


def _jsonl(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def _row(task, rid, question, meta):
    fmt = FORMATS[task]
    return dict(task=task, id=f"{task}/{rid}", question=f"{question}\n\n{fmt}".strip(), meta=meta)


def boxed_solution(solution):
    return last_boxed(solution)


def hot_rows(root, task):
    """Evaluation rows of the popular benchmarks."""
    if task == "aime24":
        return [_row(task, r["id"], r["problem"], dict(answer=str(r["answer"])))
                for r in _parquet(next((root / "HuggingFaceH4__aime_2024").rglob("*.parquet")))]
    if task == "aime25":
        return [_row(task, r["problem_idx"], r["problem"], dict(answer=str(r["answer"])))
                for r in _parquet(next((root / "MathArena__aime_2025").rglob("*.parquet")))]
    if task == "amc23":
        return [_row(task, r["id"], r["question"], dict(answer=str(r["answer"])))
                for r in _parquet(next((root / "math-ai__amc23").rglob("*.parquet")))]
    if task == "humaneval":
        return [_row(task, r["task_id"], f"Complete this Python function:\n```python\n{r['prompt']}```",
                     dict(tests=f"{r['test']}\ncheck({r['entry_point']})")) for r in _parquet(next((root / "openai__openai_humaneval").rglob("*.parquet")))]
    if task == "mmlu_pro":
        rows = _parquet(root / "TIGER-Lab__MMLU-Pro/data/test-00000-of-00001.parquet")
        random.Random(20261102).shuffle(rows)
        return [_row(task, r["question_id"], r["question"] + "\n\n" + "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(r["options"])),
                     dict(answer=str(r["answer"]), category=r["category"])) for r in rows[:500]]
    raise ValueError(f"Unknown benchmark {task}")


def load(root, task, split):
    """Rows of `task` for split 'train' or 'eval' from the downloaded datasets under `root`."""
    root = Path(root)
    rng = random.Random(20261030)
    if task in HOT:
        if split != "eval":
            raise ValueError(f"{task} is evaluation-only")
        return hot_rows(root, task)
    if task == "gsm8k":
        rows = _parquet(root / "openai__gsm8k/main" / f"{'train' if split == 'train' else 'test'}-00000-of-00001.parquet")
        return [_row(task, i, r["question"], dict(answer=r["answer"].split("####")[-1].strip().replace(",", ""))) for i, r in enumerate(rows)]
    if task == "math":
        test = _jsonl(root / "HuggingFaceH4__MATH-500/test.jsonl")
        if split == "eval":
            return [_row(task, r["unique_id"], r["problem"], dict(answer=r["answer"], level=r["level"], subject=r["subject"])) for r in test]
        held = {re.sub(r"\s+", " ", r["problem"]).strip() for r in test}
        rows = []
        for f in sorted((root / "EleutherAI__hendrycks_math").glob("*/train-*.parquet")):
            for i, r in enumerate(_parquet(f)):
                ans = boxed_solution(r["solution"])
                if ans is not None and re.sub(r"\s+", " ", r["problem"]).strip() not in held:
                    rows.append(_row(task, f"{f.parent.name}/{i}", r["problem"], dict(answer=ans, level=r["level"], subject=r["type"])))
        return rows
    if task == "countdown":
        rows = _parquet(next((root / "Jiayi-Pan__Countdown-Tasks-3to4").rglob("*.parquet")))
        idx = list(range(len(rows)))
        rng.shuffle(idx)
        idx = idx[:500] if split == "eval" else idx[500:20500]
        return [_row(task, i, f"Using the numbers {[int(x) for x in rows[i]['nums']]}, create an expression that equals "
                     f"{int(rows[i]['target'])}.", dict(nums=[int(x) for x in rows[i]["nums"]], target=int(rows[i]["target"])))
                for i in idx]
    if task == "knk":
        files = sorted((root / "K-and-K__knights-and-knaves" / ("train" if split == "train" else "test")).glob("*.jsonl"))
        rows = []
        for f in files:
            for i, r in enumerate(_jsonl(f)):
                rows.append(_row(task, f"{f.stem}/{i}", r["quiz"], dict(names=list(r["names"]), solution=[bool(x) for x in r["solution"]])))
        return rows
    if task == "arc":
        name = "train" if split == "train" else "test"
        rows = _parquet(root / "allenai__ai2_arc/ARC-Challenge" / f"{name}-00000-of-00001.parquet")
        out = []
        for r in rows:
            opts = "\n".join(f"{l}. {t}" for l, t in zip(r["choices"]["label"], r["choices"]["text"]))
            out.append(_row(task, r["id"], f"{r['question']}\n\n{opts}", dict(answer=str(r["answerKey"]))))
        return out
    if task == "code":
        if split == "train":
            rows = [r for s in ("train", "validation", "prompt") for r in _parquet(root / f"google-research-datasets__mbpp/full/{s}-00000-of-00001.parquet")]
            return [_row(task, f"mbpp/{r['task_id']}", f"{r['text']}\nYour code should pass these tests:\n" + "\n".join(r["test_list"]),
                         dict(tests="\n".join(r["test_list"]))) for r in rows]
        mbpp = _parquet(root / "google-research-datasets__mbpp/full/test-00000-of-00001.parquet")
        he = _parquet(next((root / "openai__openai_humaneval").rglob("*.parquet")))
        return ([_row(task, f"mbpp/{r['task_id']}", f"{r['text']}\nYour code should pass these tests:\n" + "\n".join(r["test_list"]),
                      dict(tests="\n".join(r["test_list"]), source="mbpp")) for r in mbpp] +
                [_row(task, r["task_id"], f"Complete this Python function:\n```python\n{r['prompt']}```",
                      dict(tests=f"{r['test']}\ncheck({r['entry_point']})", source="humaneval")) for r in he])
    if task == "ifeval":
        from shallow_training.language.ifeval import load_rows
        return load_rows(root, split)
    if task in VISION:
        vroot = root.parent / "vlm"
        rows = _jsonl(vroot / task / f"{'train' if split == 'train' else 'test'}.jsonl")
        if split == "eval":
            random.Random(20261105).shuffle(rows)  # ChartQA's test file lists human questions first
        return [dict(_row(task, r["id"], r["question"], r["meta"]), image=str(vroot / r["image"])) for r in rows]
    raise ValueError(f"Unknown task {task}")


TASKS = ["gsm8k", "math", "countdown", "knk", "arc", "code", "ifeval"]
