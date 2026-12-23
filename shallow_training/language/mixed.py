"""Build Ouro checkpoints with pretrained and trained blocks at selected positions."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from shallow_training.language.looped import depth_dir

ARCH = "OuroMixedForCausalLM"
CHECK_LOOPS = 4


def alt_name(name):
    """model.layers.<i>.<rest> -> model.layers.<i>.alt.<rest>"""
    model, layers, i, rest = name.split(".", 3)
    return ".".join([model, layers, i, "alt", rest])


def build(main, alt, out, patterns, alt_char):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    main, alt, out = Path(main).resolve(), Path(alt).resolve(), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    layers, shared = {}, {}
    with safe_open(main / "model.safetensors", "pt") as m, safe_open(alt / "model.safetensors", "pt") as t:
        if set(m.keys()) != set(t.keys()):
            raise RuntimeError("Main and alt checkpoints hold different weights")
        for k in t.keys():
            if k.startswith("model.layers."):
                layers[alt_name(k)] = t.get_tensor(k).contiguous()
            else:
                x, y = m.get_tensor(k).float(), t.get_tensor(k).float()
                shared[k] = float((x - y).norm() / x.norm().clamp_min(1e-12))
    save_file(layers, str(out / "alt.safetensors"), metadata={"format": "pt"})
    config = json.loads((main / "config.json").read_text())
    for p in patterns:
        d = out / p
        d.mkdir()
        for f in main.iterdir():
            if f.name != "config.json":
                (d / f.name).symlink_to(f)
        (d / "alt.safetensors").symlink_to(out / "alt.safetensors")
        (d / "config.json").write_text(json.dumps(dict(config, architectures=[ARCH], loop_pattern=p, alt_char=alt_char), indent=2))
    (out / "manifest.json").write_text(json.dumps(dict(main=str(main), alt=str(alt), alt_char=alt_char, patterns=patterns,
                                                       alt_tensors=len(layers), shared_relative_change=shared), indent=2))


def register_if_mixed(model_dir):
    """In a vLLM worker, before LLM(): register the mixed Ouro class if model_dir uses it."""
    if json.loads((Path(model_dir) / "config.json").read_text()).get("architectures", [""])[0] != ARCH:
        return False
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # keep the engine in this process, where the class is registered
    from vllm import ModelRegistry
    from shallow_training.language.ouro_mixed import OuroMixedForCausalLM
    ModelRegistry.register_model(ARCH, OuroMixedForCausalLM)
    return True


def logprob_worker(a):
    """One GPU: per-token log-probs of the completions in a.texts under a.model."""
    register_if_mixed(a.model)
    from vllm import LLM, SamplingParams
    texts = [json.loads(s) for s in Path(a.texts).read_text().splitlines()]
    llm = LLM(model=a.model, trust_remote_code=True, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=6144, seed=0)
    outs = llm.generate([dict(prompt_token_ids=t["ids"]) for t in texts], SamplingParams(max_tokens=1, prompt_logprobs=0))
    res = {t["id"]: [o.prompt_logprobs[j][t["ids"][j]].logprob for j in range(t["start"], len(t["ids"]))] for t, o in zip(texts, outs)}
    Path(a.out).write_text(json.dumps(res))


def check(a):
    from transformers import AutoTokenizer
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    tb = AutoTokenizer.from_pretrained(a.base, trust_remote_code=True)
    tt = AutoTokenizer.from_pretrained(a.trained, trust_remote_code=True)
    src = Path(a.eval)
    rows = {r["id"]: r for r in map(json.loads, (src / "eval_rows.jsonl").read_text().splitlines())}
    raw = [r for f in sorted(src.glob(f"loop{CHECK_LOOPS}_raw_*.jsonl")) for r in map(json.loads, f.read_text().splitlines())]
    picked = [r for r in raw if not r["truncated"] and r["tokens"] < 2048][::97][:a.n]
    texts, same_template = [], True
    for r in picked:
        chat = [{"role": "user", "content": rows[r["id"]]["question"]}]
        prompt = tb.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
        same_template &= prompt == tt.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
        ids = tb(prompt, add_special_tokens=False)["input_ids"]
        texts.append(dict(id=r["id"], start=len(ids), ids=ids + tb(r["text"], add_special_tokens=False)["input_ids"]))
    (out / "texts.jsonl").write_text("".join(json.dumps(t) + "\n" for t in texts))
    models = dict(base=a.base, trained=a.trained, TTTT=str(Path(a.mixed) / "TTTT"), TBBB=str(Path(a.mixed) / "TBBB"),
                  base_via_alt=str(Path(a.validate) / "BBBB"))
    pending, running = list(models.items()), []
    while pending or running:
        while pending and len(running) < 4:
            name, m = pending.pop(0)
            gpu = next(g for g in range(4) if g not in [r[2] for r in running])
            log = (out / f"{name}.log").open("w")
            cmd = [sys.executable, "-m", "shallow_training.language.mixed", "logprobs", "--model", str(depth_dir(m, CHECK_LOOPS, out / f"model_{name}")),
                   "--texts", str(out / "texts.jsonl"), "--out", str(out / f"{name}.json")]
            running.append((subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=log, stderr=subprocess.STDOUT), log, gpu, name))
        p, log, gpu, name = running.pop(0)
        if p.wait():
            raise RuntimeError(f"log-prob worker {name} failed; see {out / (name + '.log')}")
        log.close()
    lp = {name: json.loads((out / f"{name}.json").read_text()) for name in models}

    def gap(x, y):
        d = [abs(u - v) for i in lp[x] for u, v in zip(lp[x][i], lp[y][i])]
        return sum(d) / len(d)
    gaps = {f"{x}-{y}": gap(x, y) for x, y in (("base_via_alt", "base"), ("TTTT", "trained"), ("base", "trained"),
                                               ("TBBB", "base"), ("TBBB", "trained"))}
    scale = gaps["base-trained"]
    ok = same_template and gaps["base_via_alt-base"] < min(0.01, 0.1 * scale) and gaps["TTTT-trained"] < min(0.01, 0.1 * scale)
    result = dict(ok=ok, same_chat_template=same_template, mean_abs_logprob_gap=gaps, texts=len(texts),
                  tokens=sum(len(t["ids"]) - t["start"] for t in texts), loops=CHECK_LOOPS)
    (out / "check.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if not ok:
        raise SystemExit("mixed-weight check failed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["build", "check", "logprobs"])
    p.add_argument("--base")
    p.add_argument("--trained")
    p.add_argument("--main")
    p.add_argument("--alt")
    p.add_argument("--alt-char", choices=["T", "B"])
    p.add_argument("--validate")
    p.add_argument("--out", required=True)
    p.add_argument("--patterns", nargs="+", default=["TBBB", "BTTT", "BBBB", "TTTT"])
    p.add_argument("--mixed")
    p.add_argument("--eval")
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--model")
    p.add_argument("--texts")
    a = p.parse_args()
    if a.mode == "build":
        build(a.main, a.alt, a.out, a.patterns, a.alt_char)
    elif a.mode == "check":
        check(a)
    else:
        logprob_worker(a)


if __name__ == "__main__":
    main()
