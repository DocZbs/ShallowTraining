import json
import sys

import pytest

from shallow_training.language import compare, looped, sensenova


def write_records(run, depth, *scores):
    run.mkdir(exist_ok=True)
    path = run / f"loop{depth}_records.jsonl"
    path.write_text("".join(json.dumps(dict(id=f"q#{i}", task="math", score=s)) + "\n"
                            for i, s in enumerate(scores)))
    return path


def test_comparison(tmp_path, monkeypatch):
    ref, new, out = tmp_path / "ref", tmp_path / "new", tmp_path / "out.json"
    write_records(ref, 2, 0, 0)
    write_records(new, 2, 0, 1)
    write_records(ref, 4, 1)
    args = ["compare", "--ref", str(ref), "--runs", str(new), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(FileNotFoundError, match="loop4_records"):
        compare.main()
    assert not out.exists()
    monkeypatch.setattr(sys, "argv", args + ["--loops", "2"])
    compare.main()
    result = json.loads(out.read_text())["runs"][str(new)]["2"]["paired"]
    assert result["macro_delta"] == 50
    assert result["tasks"]["math"]["n"] == 1


def test_invalid_records(tmp_path):
    with pytest.raises(ValueError, match="No depth"):
        compare.reference_depths(tmp_path)
    path = write_records(tmp_path, 1)
    with pytest.raises(ValueError, match="No evaluation"):
        compare.records(tmp_path, 1)
    write_records(tmp_path, 1, float("nan"))
    with pytest.raises(ValueError, match="finite score"):
        compare.records(tmp_path, 1)
    write_records(tmp_path, 1, 1)
    path.write_text(path.read_text() * 2)
    with pytest.raises(ValueError, match="jsonl:2: duplicate"):
        compare.records(tmp_path, 1)


def test_task_mismatch():
    with pytest.raises(ValueError, match="Task mismatch"):
        compare.paired({"x": {"task": "math"}}, {"x": {"task": "arc"}})


@pytest.mark.parametrize("module,kind", [(looped, "ouro"), (looped, "dory"), (sensenova, "sensenova_loop")])
def test_reuse_view(tmp_path, module, kind):
    out = tmp_path / "view"
    a, b = tmp_path / "a", tmp_path / "b"
    for model in (a, b):
        model.mkdir()
        (model / "config.json").write_text(json.dumps(dict(model_type=kind, loop_settings={})))
        (model / "weights").write_text(model.name)
    module.depth_dir(a, 1, out)
    module.depth_dir(a, 2, out)
    config = (out / "config.json").read_text()
    with pytest.raises(ValueError, match="Conflicting"):
        module.depth_dir(b, 3, out)
    assert (out / "config.json").read_text() == config
    assert (out / "weights").read_text() == "a"
    with pytest.raises(ValueError):
        module.depth_dir(a, 1, a)
    (out / "config.json").unlink()
    (out / "config.json").symlink_to(a / "config.json")
    with pytest.raises(ValueError):
        module.depth_dir(a, 1, out)


def test_incomplete_reference(tmp_path):
    write_records(tmp_path, 2, 1)
    (tmp_path / "manifest.json").write_text('{"loops": [2, 4]}')
    assert compare.reference_depths(tmp_path) == [2, 4]
    with pytest.raises(FileNotFoundError):
        compare.records(tmp_path, 4)
