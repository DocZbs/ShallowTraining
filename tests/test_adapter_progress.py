import json
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from shallow_training.language.adapter_progress import AdapterProgress


def worker(rank, run):
    dist.init_process_group("gloo", init_method=(run / "sync").as_uri(),
                            rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        progress = AdapterProgress(run, trainable=42, hours=1, max_steps=3)
        args = dict(batch=[{"task": "math"}], rewards=[rank, rank], group_size=2,
                    metrics={"reward": float(rank)}, device="cpu", grad=torch.tensor(2.),
                    start=progress.started, generated=progress.started + 0.5)
        assert not progress.finish_step(1, **args)
        if rank == 1:
            progress.started -= 3601
        assert progress.finish_step(2, **args)
        if rank == 0:
            status = json.loads((run / "status.json").read_text())
            assert status["step"] == 2 and status["hours"] >= 1
        progress.started = args["start"]
        assert progress.finish_step(3, **args)
        if rank == 0:
            progress.complete(3)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the Gloo CPU backend")
def test_distributed_progress(tmp_path):
    mp.spawn(worker, args=(tmp_path,), nprocs=2)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [1, 2, 3]
    assert rows[0]["reward"] == 0.5
    assert rows[0]["reward_by_task"] == {"math": 0.5}
    assert rows[0]["seconds"]["generate"] == 0.5
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["state"] == "complete" and status["steps"] == 3
