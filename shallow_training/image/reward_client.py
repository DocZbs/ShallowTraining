"""Exchange one batch of RGB images with a local GenEval worker."""
import json
import time
import uuid
from pathlib import Path

import numpy as np


def to_uint8(images):
    return (images.detach().float().clamp(-1, 1).mul(127.5).add(128)
            .clamp(0, 255).byte().permute(0, 2, 3, 1).contiguous().cpu().numpy())


class RewardClient:
    def __init__(self, queue, timeout=1800):
        self.queue = Path(queue)
        self.queue.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout

    def score(self, images, metadata):
        if len(images) != len(metadata):
            raise ValueError("Each image needs one prompt record")
        key = uuid.uuid4().hex
        prefix = self.queue / key
        np.save(prefix.with_suffix(".npy"), images, allow_pickle=False)
        tmp = prefix.with_suffix(".tmp")
        tmp.write_text(json.dumps({"metadata": metadata}))
        tmp.rename(prefix.with_suffix(".req.json"))
        result = prefix.with_suffix(".res.json")
        deadline = time.monotonic() + self.timeout
        while not result.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"No response from reward worker in {self.queue} for {key}")
            time.sleep(0.05)
        scores = json.loads(result.read_text())
        result.unlink()
        if scores["id"] != key or len(scores["results"]) != len(metadata):
            raise ValueError("Incomplete reward response")
        return scores
