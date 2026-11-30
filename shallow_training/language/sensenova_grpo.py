"""Train a SenseNova or Huginn adapter at a fixed rollout depth."""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

LORA_SKIP = ("mhc_attn", "mhc_ffn")


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        delta = (x.to(self.lora_a.dtype) @ self.lora_a.T) @ self.lora_b.T
        return self.base(x) + (delta * self.scale).to(x.dtype)


def lora_targets(model, start, end):
    if hasattr(model, "transformer") and hasattr(model.transformer, "core_block"):
        from shallow_training.language.huginn import lora_targets as huginn_targets
        yield from huginn_targets(model)
        return
    layers = model.model.language_model.layers
    for i in range(start, end):
        for name, module in layers[i].named_modules():
            if isinstance(module, nn.Linear) and not any(s in name for s in LORA_SKIP):
                yield f"{i}.{name}", layers[i], name


def add_lora(model, state=None, rank=32, alpha=64, start=4, end=28):
    """Wrap the looped block's linear layers; with `state` (from lora_state), load trained adapters."""
    if state is not None:
        rank, alpha, start, end = state["rank"], state["alpha"], state["start"], state["end"]
    wrapped = {}
    for key, layer, name in list(lora_targets(model, start, end)):
        parent = layer.get_submodule(name.rsplit(".", 1)[0]) if "." in name else layer
        child = name.rsplit(".", 1)[-1]
        lora = LoRALinear(getattr(parent, child), rank, alpha)
        setattr(parent, child, lora)
        wrapped[key] = lora
    if state is not None:
        if set(state["weights"]) != set(wrapped):
            raise RuntimeError("LoRA state does not match the model's looped block")
        for key, (a, b) in state["weights"].items():
            wrapped[key].lora_a.data.copy_(a)
            wrapped[key].lora_b.data.copy_(b)
    model._r2l_lora = dict(modules=wrapped, rank=rank, alpha=alpha, start=start, end=end)
    return wrapped


def lora_state(model):
    info = model._r2l_lora
    return dict(rank=info["rank"], alpha=info["alpha"], start=info["start"], end=info["end"],
                weights={k: (m.lora_a.detach().cpu(), m.lora_b.detach().cpu()) for k, m in info["modules"].items()})


def completion_logprobs(model, prompt_ids, completion_ids, pad_id, temperature=1.0, vision=None, **forward_kwargs):
    """Sum-free per-token log-probs of each completion given its prompt (right-padded batch), under the
    sampling policy softmax(logits / temperature). `vision`: per-row inputs from sensenova.generate_vl;
    `forward_kwargs` go to the model (Huginn: num_steps, init_scale)."""
    seqs = [p + c for p, c in zip(prompt_ids, completion_ids)]
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long, device=model.device)
    mask = torch.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, device=model.device)
        mask[i, :len(s)] = 1
    if vision is not None:
        forward_kwargs = dict(forward_kwargs, pixel_values=torch.cat([v["pixel_values"] for v in vision]).to(model.device),
                              image_grid_thw=torch.cat([v["image_grid_thw"] for v in vision]).to(model.device),
                              mm_token_type_ids=(ids == model.config.image_token_id).int())
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False, **forward_kwargs).logits
    out = []
    for i, (p, c) in enumerate(zip(prompt_ids, completion_ids)):
        lg = logits[i, len(p) - 1:len(p) + len(c) - 1].float() / temperature
        target = torch.tensor(c, device=model.device)
        out.append(torch.log_softmax(lg, -1).gather(1, target[:, None])[:, 0])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--run-dir", required=True)
    a = p.parse_args()
    c = json.loads(Path(a.config).read_text())
    rank, local, world = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    run = Path(a.run_dir)
    from shallow_training.language import huginn
    from shallow_training.language.sensenova import chat, depth_dir, generate, generate_vl, load, load_processor, open_image
    from shallow_training.language.tasks import load as load_task, score
    is_huginn = c.get("backend", "sensenova") == "huginn"
    if rank == 0:
        run.mkdir(parents=True, exist_ok=False)
        (run / "config.json").write_text(json.dumps(c, indent=2))
        if not is_huginn:
            depth_dir(c["model"], c["passes"], run / "model_at_depth")
        rows = []
        rng = random.Random(c["seed"])
        for task in c["tasks"]:
            pool = load_task(c["data_root"], task, "train")
            rng.shuffle(pool)
            rows += pool[:c["prompts_per_task"]]
        rng.shuffle(rows)
        (run / "train_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    dist.barrier()
    rows = [json.loads(s) for s in (run / "train_rows.jsonl").read_text().splitlines()]
    forward_kwargs, proc = {}, None
    if is_huginn:
        model, tok = huginn.load(c["model"], f"cuda:{local}")
        forward_kwargs = dict(num_steps=huginn.train_steps(c["steps"], c.get("grad_steps")), init_scale=huginn.INIT_SCALE)
    else:
        model, tok = load(str(run / "model_at_depth"), f"cuda:{local}")
        if any("image" in r for r in rows):
            proc = load_processor(str(run / "model_at_depth"))
    model.requires_grad_(False)
    add_lora(model, rank=c["lora_rank"], alpha=c["lora_alpha"], start=c.get("loop_start"), end=c.get("loop_end"))
    params = [q for m in model._r2l_lora["modules"].values() for q in (m.lora_a, m.lora_b)]
    for q in params:
        q.requires_grad_(True)
        dist.broadcast(q.data, 0)  # identical adapters on every rank
    if is_huginn:
        model.gradient_checkpointing = True  # the released code checkpoints each recurrence (non-reentrant)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = torch.optim.AdamW(params, lr=c["lr"], betas=(0.9, 0.99), weight_decay=0.0)
    trainable = sum(q.numel() for q in params)
    P, G, mb = c["prompts_per_rank"], c["group_size"], c["microbatch"]
    started, step, cursor = time.time(), 0, 0
    while True:
        t0 = time.time()
        batch = [rows[(cursor + rank * P + i) % len(rows)] for i in range(P)]
        cursor += world * P
        model.eval()
        torch.manual_seed(c["seed"] * 1000003 + step * world + rank)
        vision = None
        if is_huginn:
            texts = [huginn.chat(tok, r["question"]) for r in batch for _ in range(G)]
            outs, lengths, cut, completion_ids = huginn.generate(model, tok, texts, c["max_new_tokens"], c["steps"], sample=True,
                                                                 temperature=c.get("temperature", 1.0), chunk=c.get("generate_chunk"))
        elif proc is not None:
            texts = [chat(tok, r["question"], image=True) for r in batch for _ in range(G)]
            images = [open_image(r["image"]) for r in batch for _ in range(G)]
            outs, lengths, cut, completion_ids, vl_prompts, vision = generate_vl(model, proc, texts, images, c["max_new_tokens"],
                                                                                 sample=True, temperature=c.get("temperature", 1.0))
        else:
            texts = [chat(tok, r["question"]) for r in batch for _ in range(G)]
            outs, lengths, cut, completion_ids = generate(model, tok, texts, c["max_new_tokens"], sample=True,
                                                          temperature=c.get("temperature", 1.0))
        t1 = time.time()
        rewards = torch.tensor([score(r["task"], o, r["meta"]) for r, o in zip([r for r in batch for _ in range(G)], outs)],
                               dtype=torch.float32).view(P, G)
        adv = (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True, unbiased=False) + 1e-4)
        live = (rewards.max(1).values - rewards.min(1).values) > 1e-6
        # The sampled token ids themselves (ended completions keep their end token, so the update also
        # teaches when to stop); prompts tokenized exactly as generate() did.
        prompt_ids = vl_prompts if vision is not None else [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
        items = [(i, adv.view(-1)[i].item()) for i in range(P * G) if live[i // G] and completion_ids[i]]
        tokens = torch.tensor([float(sum(len(completion_ids[i]) for i, _ in items))], device=model.device)
        dist.all_reduce(tokens)
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.
        for s in range(0, len(items), mb):
            part = items[s:s + mb]
            logps = completion_logprobs(model, [prompt_ids[i] for i, _ in part], [completion_ids[i] for i, _ in part], tok.pad_token_id,
                                        c.get("temperature", 1.0), vision=None if vision is None else [vision[i] for i, _ in part],
                                        **forward_kwargs)
            loss = -sum(A * lp.sum() for (_, A), lp in zip(part, logps)) * world / tokens.clamp_min(1).item()
            loss.backward()
            loss_sum += loss.item()
        for q in params:
            if q.grad is None:
                q.grad = torch.zeros_like(q)
            dist.all_reduce(q.grad)
            q.grad /= world
        grad = torch.nn.utils.clip_grad_norm_(params, c["max_grad_norm"])
        opt.step()
        step += 1
        stats = torch.tensor([rewards.mean().item(), float(live.float().mean()), sum(lengths) / len(lengths),
                              sum(cut) / len(cut), loss_sum], device=model.device)
        dist.all_reduce(stats)
        stats /= world
        elapsed = torch.tensor([time.time() - started], device=model.device)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        by_task = {}
        for r, x in zip([r for r in batch for _ in range(G)], rewards.view(-1).tolist()):
            by_task.setdefault(r["task"], []).append(x)
        gathered = [None] * world
        dist.all_gather_object(gathered, by_task)
        if rank == 0:
            merged = {}
            for part in gathered:
                for k, v in part.items():
                    merged.setdefault(k, []).extend(v)
            record = dict(step=step, reward=stats[0].item(), live_groups=stats[1].item(), mean_tokens=stats[2].item(),
                          truncated=stats[3].item(), loss=stats[4].item(), grad_norm=grad.item(),
                          reward_by_task={k: sum(v) / len(v) for k, v in sorted(merged.items())},
                          seconds=dict(generate=t1 - t0, step=time.time() - t0), hours=elapsed.item() / 3600,
                          peak_gb=torch.cuda.max_memory_allocated() / 2**30)
            with (run / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            (run / "status.json").write_text(json.dumps(dict(state="running", step=step, hours=elapsed.item() / 3600,
                                                             budget_hours=c["hours"], trainable_params=trainable, utc=time.time())))
            print("GRPO", json.dumps(record), flush=True)
        if elapsed.item() >= c["hours"] * 3600 or step >= c.get("max_steps", 10**9):
            break
    if rank == 0:
        torch.save(lora_state(model), run / "lora_final.pt")
        (run / "status.json").write_text(json.dumps(dict(state="complete", steps=step, hours=(time.time() - started) / 3600,
                                                         budget_hours=c["hours"], trainable_params=trainable, utc=time.time()), indent=2))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
