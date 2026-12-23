"""Train a LoopVL adapter with direct-answer rewards."""
import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist


def dev_eval(loopvl, model, tok, proc, config, dev, rank, world, dev_tokens, device, run, step):
    """Greedy direct-protocol accuracy on the held-in dev rows (training split), gathered on rank 0."""
    model.eval()
    mine = []
    for r in dev[rank::world]:
        b = loopvl.build_batch(tok, proc, config, loopvl.open_image(r["image"]), loopvl.direct_instruction(r), device)
        ids = loopvl.greedy_generate_cached(model, b, dev_tokens, tok.eos_token_id)[0].tolist()
        text = tok.decode(ids, skip_special_tokens=True)
        mine.append(dict(id=r["id"], task=r["task"], text=text, hit=loopvl.score_direct(r["task"], text, r["meta"])))
    gathered = [None] * world
    dist.all_gather_object(gathered, mine)
    if rank == 0:
        items = sorted((x for part in gathered for x in part), key=lambda x: x["id"])
        tasks = sorted({x["task"] for x in items})
        acc = {t: 100 * sum(x["hit"] for x in items if x["task"] == t) / sum(x["task"] == t for x in items) for t in tasks}
        res = dict(step=step, n=len(items), accuracy=acc, macro=sum(acc.values()) / len(acc), items=items)
        (run / f"dev_{step:04d}.json").write_text(json.dumps(res, indent=1))
        print("DEV", json.dumps({k: res[k] for k in ("step", "n", "accuracy", "macro")}), flush=True)


def build_rows(c, load_task, path):
    """The training rows in order (rank 0 writes them to train_rows.jsonl; the last `dev_rows` are the dev set)."""
    rows, rng = [], random.Random(c["seed"])
    for task in c["tasks"]:
        pool = load_task(path(c["data_root"]), task, "train")
        rng.shuffle(pool)
        rows += pool[:c["prompts_per_task"]]
    rng.shuffle(rows)
    return rows


def dry_run(c, a):
    import hashlib
    from collections import Counter
    from shallow_training.language import loopvl
    from shallow_training.language.tasks import load as load_task
    path = lambda x: Path(x) if Path(x).is_absolute() else loopvl.B / x
    loopvl.parse_schedule(c["schedule"])
    rows = build_rows(c, load_task, path)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    n_dev = int(c.get("dev_rows", 0))
    dev, train = (rows[-n_dev:], rows[:-n_dev]) if n_dev else ([], rows)
    model = path(c["model"])
    for r in rows:
        loopvl.direct_instruction(r)
    print(json.dumps(dict(dry_run=True, config=a.config, run_dir=a.run_dir, run_dir_exists=Path(a.run_dir).exists(), schedule=c["schedule"],
                          tasks=c["tasks"], train_rows=len(train), dev_rows=len(dev), by_task=dict(Counter(r["task"] for r in rows)),
                          train_rows_sha256=hashlib.sha256(text.encode()).hexdigest(), first_train=train[0]["id"], first_dev=dev[0]["id"] if dev else None,
                          missing_images=sum(not Path(r["image"]).exists() for r in rows),
                          model_files={f: (model / f).exists() for f in ("config.json", "model.safetensors")},
                          recipe={k: c.get(k) for k in ("temperature", "group_size", "prompts_per_rank", "lr", "dynamic_sampling", "max_draws_per_rank",
                                                        "max_steps", "hours", "max_new_tokens", "lora_rank", "lora_alpha", "microbatch")}), indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--dry-run", action="store_true", help="CPU only, no torchrun: build and check the training and dev rows, "
                   "the images and the model files, print a summary and exit; nothing is written")
    a = p.parse_args()
    c = json.loads(Path(a.config).read_text())
    if a.dry_run:
        return dry_run(c, a)
    rank, local, world = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    from shallow_training.language import loopvl
    from shallow_training.language.tasks import load as load_task
    root = loopvl.B
    path = lambda x: Path(x) if Path(x).is_absolute() else root / x
    run = Path(a.run_dir)
    if rank == 0:
        run.mkdir(parents=True, exist_ok=False)
        (run / "config.json").write_text(json.dumps(c, indent=2))
        rows = build_rows(c, load_task, path)
        (run / "train_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    dist.barrier()
    rows = [json.loads(s) for s in (run / "train_rows.jsonl").read_text().splitlines()]
    n_dev = int(c.get("dev_rows", 0))
    dev_rows, rows = (rows[-n_dev:], rows[:-n_dev]) if n_dev else ([], rows)
    dev = f"cuda:{local}"
    model, tok, proc, config = loopvl.load(path(c["model"]), dev)
    loopvl.configure(model, c["schedule"])
    model.requires_grad_(False)
    mods = loopvl.add_lora(model, rank=c["lora_rank"], alpha=c["lora_alpha"])
    params = [q for m in mods.values() for q in (m.lora_a, m.lora_b)]
    for q in params:
        q.requires_grad_(True)
        dist.broadcast(q.data, 0)  # identical adapters on every rank
    model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = torch.optim.AdamW(params, lr=c["lr"], betas=(0.9, 0.99), weight_decay=0.0)
    trainable = sum(q.numel() for q in params)
    P, G, mb, T = c["prompts_per_rank"], c["group_size"], c["microbatch"], c["temperature"]
    gen = torch.Generator(device=dev)
    dyn, max_draws = bool(c.get("dynamic_sampling", False)), int(c.get("max_draws_per_rank", 3 * c["prompts_per_rank"]))
    dev_tokens = int(c.get("dev_max_new_tokens", 64))
    if dev_rows:
        dev_eval(loopvl, model, tok, proc, config, dev_rows, rank, world, dev_tokens, dev, run, 0)
    started, step, cursor, drawn = time.time(), 0, 0, 0
    while True:
        t0 = time.time()
        if dyn:
            batch = []
        else:
            batch = [rows[(cursor + rank * P + i) % len(rows)] for i in range(P)]
            cursor += world * P
        model.eval()
        gen.manual_seed(c.get("sample_seed", c["seed"]) * 1000003 + step * world + rank)  # sample_seed: other samples, same rows
        prompts, completions, rewards, lengths, cut = [], [], [], [], []
        n_live, k = 0, 0
        while (n_live < P and k < max_draws) if dyn else k < len(batch):
            if dyn:  # each rank's own stream: rows rank, rank + world, rank + 2 world, ...
                r = rows[(rank + world * drawn) % len(rows)]
                drawn += 1
                batch.append(r)
            else:
                r = batch[k]
            k += 1
            b = loopvl.build_batch(tok, proc, config, loopvl.open_image(r["image"]), loopvl.direct_instruction(r), dev)
            ids, _ = loopvl.sample_group(model, b, G, c["max_new_tokens"], tok.eos_token_id, T, generator=gen)
            g = [loopvl.train_reward(r["task"], tok.decode(x, skip_special_tokens=True), r["meta"]) for x in ids]
            n_live += max(g) - min(g) > 1e-6
            for x, y in zip(ids, g):
                prompts.append(b)
                completions.append(x)
                rewards.append(y)
                lengths.append(len(x))
                cut.append(not (x and x[-1] == tok.eos_token_id))
        t1 = time.time()
        rw = torch.tensor(rewards, dtype=torch.float32).view(-1, G)
        adv = (rw - rw.mean(1, keepdim=True)) / (rw.std(1, keepdim=True, unbiased=False) + 1e-4)
        live = (rw.max(1).values - rw.min(1).values) > 1e-6
        items = [(i, adv.view(-1)[i].item()) for i in range(len(rewards)) if live[i // G] and completions[i]]
        tokens = torch.tensor([float(sum(len(completions[i]) for i, _ in items))], device=dev)
        dist.all_reduce(tokens)
        model.language_model.train()
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.
        for s in range(0, len(items), mb):
            part = items[s:s + mb]
            logps = loopvl.completion_logprobs(model, [prompts[i] for i, _ in part], [completions[i] for i, _ in part], T)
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
        stats = torch.tensor([rw.mean().item(), float(live.float().mean()), sum(lengths) / len(lengths), sum(cut) / len(cut), loss_sum,
                              float(len(items)), float(len(batch))], device=dev)
        dist.all_reduce(stats)
        stats /= world
        elapsed = torch.tensor([time.time() - started], device=dev)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        by_task = {}
        for r, x in zip([r for r in batch for _ in range(G)], rewards):
            by_task.setdefault(r["task"], []).append(x)
        gathered = [None] * world
        dist.all_gather_object(gathered, by_task)
        if rank == 0:
            merged = {}
            for part in gathered:
                for k, v in part.items():
                    merged.setdefault(k, []).extend(v)
            record = dict(step=step, reward=stats[0].item(), live_groups=stats[1].item(), mean_tokens=stats[2].item(),
                          truncated=stats[3].item(), loss=stats[4].item(), trained_completions_per_rank=stats[5].item(), prompts_drawn_per_rank=stats[6].item(),
                          grad_norm=grad.item(), reward_by_task={k: sum(v) / len(v) for k, v in sorted(merged.items())},
                          seconds=dict(generate=t1 - t0, step=time.time() - t0), hours=elapsed.item() / 3600,
                          peak_gb=torch.cuda.max_memory_allocated() / 2**30)
            with (run / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            (run / "status.json").write_text(json.dumps(dict(state="running", step=step, hours=elapsed.item() / 3600,
                                                             budget_hours=c["hours"], trainable_params=trainable, utc=time.time())))
            print("GRPO", json.dumps(record), flush=True)
        if elapsed.item() >= c["hours"] * 3600 or step >= c.get("max_steps", 10**9):
            break
    if dev_rows:
        dev_eval(loopvl, model, tok, proc, config, dev_rows, rank, world, dev_tokens, dev, run, step)
    if rank == 0:
        torch.save(loopvl.lora_state(model), run / "lora_final.pt")
        (run / "status.json").write_text(json.dumps(dict(state="complete", steps=step, hours=(time.time() - started) / 3600,
                                                         budget_hours=c["hours"], trainable_params=trainable, utc=time.time()), indent=2))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
