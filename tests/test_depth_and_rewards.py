import json
from pathlib import Path

import numpy as np
import pytest
import torch

from shallow_training.image.geneval_reward import partial_score
from shallow_training.image.nft import group_probabilities, nft_x0_loss
from shallow_training.language.looped import depth_dir, loops_of
from shallow_training.language.loopvl import parse_schedule
from shallow_training.language.tasks import score


def test_terminal_reward_update():
    pred = torch.tensor([[1.0], [1.0]], requires_grad=True)
    rewards = torch.tensor([[0.0, 1.0]])
    probabilities = group_probabilities(rewards)[0]
    loss = nft_x0_loss(pred, pred.detach(), torch.zeros_like(pred), probabilities)
    loss.backward()
    assert pred.grad[0].item() < 0 < pred.grad[1].item()
    assert torch.equal(group_probabilities(torch.ones(1, 2)), torch.full((1, 2), 0.5))


def test_count_and_position_credit():
    record = {"include": [{"class": "chair", "count": 1},
                          {"class": "phone", "count": 1, "position": ["right of", 0]}]}
    box = lambda x: [(np.array([x, 0, x + 1, 1]), None)]
    assert partial_score({"chair": box(0), "phone": box(10)}, record, None) == 1
    assert partial_score({"chair": box(10), "phone": box(0)}, record, None) == .75


@pytest.mark.parametrize("family,key", [("ouro", "total_ut_steps"), ("dory", "n_recurrent_loops")])
def test_depth_view(tmp_path, family, key):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"model_type": family, key: 4}))
    (base / "weights").write_bytes(b"test")
    shallow = depth_dir(base, 1, tmp_path / "shallow")
    assert loops_of(shallow) == 1 and loops_of(base) == 4
    assert (shallow / "weights").resolve() == base / "weights"


def test_loopvl_and_chart_verifier():
    assert tuple(parse_schedule("H2L3")) == (2, 3)
    assert score("chartqa", r"\boxed{100}", {"answers": ["102"]}) == 1
    assert score("chartqa", r"\boxed{70}", {"answers": ["102"]}) == 0


def test_training_pool():
    source = Path(__file__).resolve().parents[1] / "data/geneval/train.jsonl"
    rows = [json.loads(s) for s in source.read_text().splitlines()]
    assert len({r["id"] for r in rows}) == len(rows) == 8842
    assert all(r["tag"] != "single_object" and r["include"] for r in rows)


def test_trained_core_at_deeper_inference():
    from looped_dit.model import LoopedMMDiT
    from shallow_training.image.backbone import core_state
    from shallow_training.image.generate import set_core
    from shallow_training.image.train import DepthLoop

    torch.manual_seed(0)
    model = LoopedMMDiT(image_size=8, patch_size=4, hidden_size=16, num_heads=2,
                        head_dim=8, text_dim=8, pca_channels=8, text_preamble_depth=1,
                        loop_split=(1, 1, 1), num_loops=4).eval().requires_grad_(False)
    for block in model.loop_blocks(1):
        block.requires_grad_(True)
    # The pretrained output head is nonzero; initialize the tiny test model accordingly.
    for tensor in model.parameters():
        if tensor.ndim >= 2 and torch.count_nonzero(tensor) == 0:
            torch.nn.init.normal_(tensor, std=0.04)
    images = torch.randn(2, 3, 8, 8)
    text = torch.randn(2, 3, 8)
    mask = torch.ones(2, 3)
    import copy
    base = copy.deepcopy(model)
    net = DepthLoop(model, checkpointing=False)
    pred = net(images, text, mask, 1)
    probabilities = group_probabilities(torch.tensor([[0., 1.]]))[0]
    nft_x0_loss(pred, pred.detach(), images, probabilities).backward()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    opt.step()
    trained = {"core": core_state(model)}
    assert any(not torch.equal(value, core_state(base)[key]) for key, value in trained["core"].items())
    with torch.no_grad():
        for pattern, expected in [("BBBB", base), ("TTTT", model)]:
            routed = copy.deepcopy(base)
            set_core(routed, trained, pattern)
            torch.testing.assert_close(routed(images, text, mask, num_loops=4),
                                       expected(images, text, mask, num_loops=4))
        routed = copy.deepcopy(base)
        set_core(routed, trained, "BBTT")
        torch.testing.assert_close(next(routed.loop_blocks(1).parameters()), next(base.loop_blocks(1).parameters()))
        torch.testing.assert_close(next(routed.loop_blocks(3).parameters()), next(model.loop_blocks(1).parameters()))
