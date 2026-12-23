"""Train a shared Looped-DiT core at a fixed rollout depth with DiffusionNFT."""
import argparse
import contextlib
import copy
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint

from looped_dit.pipeline import TextEncoder
from .backbone import load_backbone
from .geneval_prompts import TAGS, sample_prompt
from .nft import group_probabilities, nft_x0_loss
from .backbone import core_state, state_digest
from .reward_client import RewardClient, to_uint8

METADATA_KEYS = ("tag", "include", "exclude", "prompt")


def seeded(*keys):
    return int(np.random.SeedSequence([int(k) for k in keys]).generate_state(1)[0])


def noise(device, n, *keys):
    """Per-image noise, independent of how images are batched."""
    return torch.cat([torch.randn(1, 3, 512, 512, device=device,
                                  generator=torch.Generator(device=device).manual_seed(seeded(*keys, i))) * 2
                      for i in range(n)])


class DepthLoop(nn.Module):
    """Official forward up to `depth` loops, decoding only the final state.
    Non-reentrant checkpointing per block; loop state is never detached."""
    def __init__(self, model, checkpointing=True):
        super().__init__()
        self.model, self.checkpointing = model, checkpointing

    def call(self, fn, *args):
        if self.checkpointing and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def forward(self, x, text, mask, depth):
        m = self.model
        text = torch.where(mask.bool()[:, :, None], text, m.mask_token.to(text.dtype))
        img = m.img_embed(x) + m.pos_embed.to(x.dtype)
        txt = m.txt_embed(text)
        for block in m.txt_blocks:
            txt = block(txt)
        for block in m.blocks[:m.pre]:
            img, txt = block(img, txt)
        for r in range(1, int(depth) + 1):  # same blocks every pass when tied; pass r's copy when untied
            for block in m.loop_blocks(r):
                img, txt = self.call(block, img, txt)
        return self.call(m.decode, img, txt)


@torch.no_grad()
def sample(model, text, mask, x, steps, depth):
    """Upstream Euler sampler at CFG 1 (the NFT policy is CFG-free)."""
    ts = torch.linspace(0, 1, steps + 1, device=x.device)
    x = x.float()
    for i in range(steps):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x, text, mask, num_loops=depth).float()
        x = x + (pred - x) / (1 - ts[i]).clamp_min(.05) * (ts[i + 1] - ts[i])
    return x.clamp(-1, 1)


def gather(obj):
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return [x for part in out for x in part]


def summarize(items):
    """items: dicts with reward/correct/tag/depth."""
    out = dict(n=len(items), reward=float(np.mean([x["reward"] for x in items])),
               correct=float(np.mean([x["correct"] for x in items])))
    for key in ("tag", "depth"):
        groups = defaultdict(list)
        for x in items:
            groups[str(x[key])].append(x["correct"])
        out[f"correct_by_{key}"] = {k: float(np.mean(v)) for k, v in sorted(groups.items())}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--backbone", required=True)
    p.add_argument("--text-encoder", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--probe", help="Optional disjoint JSONL for monitoring")
    p.add_argument("--queue-root", required=True)
    p.add_argument("--loops", type=int, help="Override the training depth")
    p.add_argument("--train-hours", type=float, help="Stop after this many measured training hours")
    p.add_argument("--iterations", type=int, help="Maximum number of updates")
    a = p.parse_args()
    c = json.loads(Path(a.config).read_text())
    for key in ("loops", "train_hours", "iterations"):
        if getattr(a, key) is not None:
            c[key] = getattr(a, key)
    if c["cfg"] != 1 or c["updates_per_iteration"] != 1:
        raise ValueError("Phase 0 is CFG-free, one NFT update per fresh rollout batch")
    rank, local, world = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run = Path(a.run_dir)
    if rank == 0:
        run.mkdir(parents=True, exist_ok=False)
        (run / "config.json").write_text(json.dumps(c, indent=2))
        (run / "samples").mkdir()
    dist.barrier()

    def write(name, obj):
        if rank == 0:
            tmp = run / f"{name}.tmp"
            tmp.write_text(json.dumps(obj, indent=2))
            tmp.rename(run / name)

    def append(name, obj):
        if rank == 0:
            with (run / name).open("a") as f:
                f.write(json.dumps(obj) + "\n")

    model, mc = load_backbone(a.backbone, dev)
    model.eval()
    base_core = [p.detach().clone() for p in model.parameters() if p.requires_grad]
    base_norm = torch.sqrt(sum(p.float().square().sum() for p in base_core)).item()
    reference = None
    if c["reference_velocity_coefficient"] > 0:
        reference = copy.deepcopy(model).requires_grad_(False)
    enc = TextEncoder(a.text_encoder, mc.prompt_length, dev)
    enc.model.to(dtype=torch.bfloat16)

    def encode(prompt):
        tokens, mask = enc.tokenize([prompt])
        return enc.encode(tokens, mask).to(torch.bfloat16), mask

    rows = [json.loads(s) for s in Path(a.prompts).read_text().splitlines() if s.strip()]
    pools = {t: [r for r in rows if r["tag"] == t] for t in TAGS}
    sampling = c.get("prompt_sampling", "tags")
    if sampling not in ("tags", "uniform"):
        raise ValueError(f"prompt_sampling must be tags or uniform, not {sampling}")
    probe_rows = [json.loads(s) for s in Path(a.probe).read_text().splitlines() if s.strip()] if a.probe else []
    if not rows or not all(isinstance(row.get("prompt"), str) for row in rows):
        raise ValueError("Expected nonempty GenEval training metadata")
    if sampling == "tags" and any(not pools.get(tag) for tag, weight in c["tag_weights"].items() if weight > 0):
        raise ValueError("The training pool is missing a category with positive sampling weight")
    probe_text = {i: encode(r["prompt"]) for i, r in enumerate(probe_rows) if i % world == rank}
    client = RewardClient(Path(a.queue_root) / f"queue_{rank}")
    net = DDP(DepthLoop(model, True), device_ids=[local], broadcast_buffers=False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=c["lr"], betas=tuple(c.get("betas", (0.9, 0.999))), weight_decay=0.)
    G, P, mb = c["group_size"], c["prompts_per_rank"], c["microbatch"]
    if G % mb:
        raise ValueError("group_size must be a multiple of microbatch")

    def drift():
        d = sum((p.detach() - b).float().square().sum() for p, b in zip(params, base_core))
        return torch.sqrt(d).item() / base_norm

    def probe(it, final=False):
        start = time.time()
        results = {}
        for depth in c["probe_depths"]:
            mine, k = [], c["probe_samples"]
            idx = sorted(probe_text)
            for chunk in range(0, len(idx), max(1, 16 // k)):
                ids = idx[chunk:chunk + max(1, 16 // k)]
                text = torch.cat([probe_text[i][0].expand(k, -1, -1) for i in ids])
                mask = torch.cat([probe_text[i][1].expand(k, -1) for i in ids])
                x = torch.cat([noise(dev, k, c["probe_seed"], i) for i in ids])
                images = sample(model, text, mask, x, c["probe_steps"], depth)
                pixels = to_uint8(images)
                meta = [{key: probe_rows[i][key] for key in METADATA_KEYS if key in probe_rows[i]} for i in ids for _ in range(k)]
                scored = client.score(pixels, meta)["results"]
                for j, r in enumerate(scored):
                    i = ids[j // k]
                    mine.append(dict(probe_index=i, sample=j % k, tag=probe_rows[i]["tag"], depth=depth,
                                     reward=r["reward"], correct=r["correct"], partial=r["partial"]))
                if it in c["probe_save_images_at"] or final:
                    folder = run / "probe_images" / f"it{it:05d}_loop{depth}"
                    folder.mkdir(parents=True, exist_ok=True)
                    for j in range(len(pixels)):
                        Image.fromarray(pixels[j]).save(folder / f"{ids[j // k]:03d}_{j % k}.png")
            everything = gather(mine)
            results[str(depth)] = summarize(everything)
            if rank == 0:
                with (run / "probe_items.jsonl").open("a") as f:
                    for x in everything:
                        f.write(json.dumps(dict(iteration=it, **x)) + "\n")
        append("probe.jsonl", dict(iteration=it, steps=c["probe_steps"], seconds=time.time() - start, by_depth=results))
        return results

    def save_checkpoint(it):
        digests = gather([state_digest(model, True)])
        if len(set(digests)) != 1:
            raise RuntimeError("Core weights differ across ranks")
        if rank == 0:
            path = run / f"checkpoint_{it:05d}.pt"
            torch.save(dict(core=core_state(model), optimizer=opt.state_dict(), iteration=it, config=c,
                            core_sha256=digests[0]), path)
            kept = sorted(run.glob("checkpoint_*.pt"))
            for old in kept[:-c["keep_checkpoints"]]:
                old.unlink()
        dist.barrier()

    started = time.time()
    last_probe = None
    budget = c.get("train_hours")
    train_seconds, done = 0., 0
    for it in range(c["iterations"]):
        if probe_rows and it % c["probe_every"] == 0:
            last_probe = probe(it)
        t0 = time.time()
        rng = random.Random(seeded(c["seed"], 3, it, rank))
        groups = []
        for g in range(P):
            row = sample_prompt(pools, c["tag_weights"], rng) if sampling == "tags" else rng.choice(rows)
            depth = rng.choice(c["depth_choices"]) if c["loops"] == "random" else int(c["loops"])
            text, mask = encode(row["prompt"])
            x = noise(dev, G, c["seed"], 1, it, rank, g)
            endpoints = sample(model, text.expand(G, -1, -1), mask.expand(G, -1), x, c["rollout_steps"], depth)
            groups.append(dict(row=row, depth=depth, text=text, mask=mask, endpoints=endpoints))
        t1 = time.time()
        pixels = np.concatenate([to_uint8(g["endpoints"]) for g in groups])
        meta = [{k: g["row"][k] for k in METADATA_KEYS if k in g["row"]} for g in groups for _ in range(G)]
        scored = client.score(pixels, meta)["results"]
        rewards = torch.tensor([r["reward"] for r in scored], device=dev, dtype=torch.float32).view(P, G)
        probs = group_probabilities(rewards, c["advantage_clip"])
        if it % c["save_samples_every"] == 0 and rank == 0:
            for j in range(min(4, G)):
                Image.fromarray(pixels[j]).save(run / "samples" / f"it{it:05d}_{j}_r{scored[j]['reward']:.2f}.png")
        t2 = time.time()

        opt.zero_grad(set_to_none=True)
        batches = [(g, s0) for g in range(P) for s0 in range(0, G, mb)]
        stats = torch.zeros(3, device=dev)
        for bi, (g, s0) in enumerate(batches):
            grp = groups[g]
            e = grp["endpoints"][s0:s0 + mb]
            gen = torch.Generator(device=dev).manual_seed(seeded(c["seed"], 2, it, rank, g, s0))
            s = torch.randn(len(e), 1, 1, 1, device=dev, generator=gen).sigmoid().clamp(.02, .98)
            x = s * e + (1 - s) * torch.randn(e.shape, device=dev, generator=gen) * 2
            text, mask = grp["text"].expand(len(e), -1, -1), grp["mask"].expand(len(e), -1)
            sync = contextlib.nullcontext() if bi == len(batches) - 1 else net.no_sync()
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = net(x, text, mask, grp["depth"]).float()
                # One update per fresh rollout: the old (sampling) policy equals the current weights.
                loss = nft_x0_loss(pred, pred.detach(), e, probs[g, s0:s0 + len(e)], c["beta"], c["advantage_clip"])
                reg = torch.zeros((), device=dev)
                if reference is not None:
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        rp = reference(x, text, mask, num_loops=grp["depth"]).float()
                    reg = ((pred - rp) / (1 - s)).square().mean()
                total = loss + c["reference_velocity_coefficient"] * reg
                if not torch.isfinite(total):
                    raise RuntimeError("Nonfinite loss")
                (total * len(e) / (P * G)).backward()
                stats += torch.stack([loss.detach(), reg.detach(), total.detach()]) * len(e) / (P * G)
        grad = torch.nn.utils.clip_grad_norm_(params, c["max_grad_norm"], error_if_nonfinite=True)
        opt.step()
        dist.all_reduce(stats)
        stats /= world
        t3 = time.time()

        items = [dict(reward=r["reward"], correct=r["correct"], partial=r["partial"], tag=groups[i // G]["row"]["tag"],
                      depth=groups[i // G]["depth"]) for i, r in enumerate(scored)]
        group_rows = [dict(prompt_id=g["row"]["id"], tag=g["row"]["tag"], depth=g["depth"],
                           rewards=[round(x["reward"], 4) for x in items[i * G:(i + 1) * G]],
                           correct=[bool(x["correct"]) for x in items[i * G:(i + 1) * G]]) for i, g in enumerate(groups)]
        everything, all_groups = gather(items), gather(group_rows)
        timing = gather([dict(rollout=t1 - t0, reward=t2 - t1, update=t3 - t2)])
        if rank == 0:
            with (run / "rollouts.jsonl").open("a") as f:
                for row in all_groups:
                    f.write(json.dumps(dict(iteration=it, **row)) + "\n")
        # Iteration time agreed by all ranks (max), so every rank stops on the same iteration.
        took = torch.tensor([time.time() - t0], device=dev, dtype=torch.float64)
        dist.all_reduce(took, op=dist.ReduceOp.MAX)
        train_seconds += took.item()
        done = it + 1
        if rank == 0:
            tied = float(np.mean([max(r["rewards"]) - min(r["rewards"]) < 1e-6 for r in all_groups]))
            record = dict(iteration=it, **summarize(everything), tied_group_fraction=tied,
                          nft_loss=stats[0].item(), reference_loss=stats[1].item(), total_loss=stats[2].item(),
                          grad_norm=grad.item(), relative_core_drift=drift(), lr=c["lr"],
                          seconds=dict(rollout=max(x["rollout"] for x in timing), reward=max(x["reward"] for x in timing),
                                       update=max(x["update"] for x in timing), iteration=took.item()),
                          train_hours=train_seconds / 3600, peak_gb=torch.cuda.max_memory_allocated() / 2**30)
            append("metrics.jsonl", record)
            elapsed = time.time() - started
            write("status.json", dict(state="running", iteration=done, iterations=c["iterations"], utc=time.time(),
                                      train_hours=train_seconds / 3600, budget_hours=budget,
                                      eta_hours=elapsed / done * (c["iterations"] - done) / 3600,
                                      last=record, last_probe=last_probe))
            print("TRAIN", json.dumps(record), flush=True)
        if done % c["checkpoint_every"] == 0:
            save_checkpoint(done)
        if budget is not None and train_seconds >= budget * 3600:
            break

    final_probe = probe(done, final=True) if probe_rows else None
    if done % c["checkpoint_every"]:
        save_checkpoint(done)
    write("status.json", dict(state="complete", iteration=done, iterations=c["iterations"], utc=time.time(),
                              hours=(time.time() - started) / 3600, train_hours=train_seconds / 3600, budget_hours=budget,
                              stopped_by="budget" if done < c["iterations"] else "iterations", final_probe=final_probe))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
