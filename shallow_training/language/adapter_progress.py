"""Shared rank synchronization, metrics and stopping rules for adapter GRPO."""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist


@dataclass
class AdapterProgress:
    run: Path
    trainable: int
    hours: float
    max_steps: int = 10**9
    started: float = field(default_factory=time.monotonic, init=False)

    def _status(self, state, hours, **counts):
        status = dict(state=state, **counts, hours=hours, budget_hours=self.hours,
                      trainable_params=self.trainable, utc=time.time())
        tmp = self.run / "status.json.tmp"
        tmp.write_text(json.dumps(status, indent=2))
        tmp.replace(self.run / "status.json")

    def complete(self, step):
        """Called by rank zero after saving the final adapter."""
        self._status("complete", (time.monotonic() - self.started) / 3600, steps=step)

    def finish_step(self, step, *, batch, rewards, group_size, metrics, device, grad, start, generated):
        """All ranks participate and stop together based on the slowest clock."""
        world = dist.get_world_size()
        stats = torch.tensor(list(metrics.values()), device=device, dtype=torch.float32)
        dist.all_reduce(stats)
        stats /= world
        elapsed = torch.tensor([time.monotonic() - self.started], device=device)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)

        by_task = {}
        for index, row in enumerate(batch):
            offset = index * group_size
            by_task.setdefault(row["task"], []).extend(rewards[offset:offset + group_size])
        gathered = [None] * world
        dist.all_gather_object(gathered, by_task)
        seconds = elapsed.item()
        if dist.get_rank() == 0:
            merged = {}
            for part in gathered:
                for task, values in part.items():
                    merged.setdefault(task, []).extend(values)
            record = dict(step=step, **dict(zip(metrics, stats.tolist())), grad_norm=grad.item(),
                          reward_by_task={k: sum(v) / len(v) for k, v in sorted(merged.items())},
                          seconds=dict(generate=generated - start, step=time.monotonic() - start),
                          hours=seconds / 3600, peak_gb=torch.cuda.max_memory_allocated() / 2**30)
            with (self.run / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            self._status("running", seconds / 3600, step=step)
            print("GRPO", json.dumps(record), flush=True)
        return seconds >= self.hours * 3600 or step >= self.max_steps
