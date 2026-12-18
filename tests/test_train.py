import importlib.util
from pathlib import Path

import numpy as np
import torch
from PIL import Image

spec = importlib.util.spec_from_file_location("train", Path(__file__).parents[1] / "scripts" / "train.py")
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)


def make_crops(folder, photos=3, per=3):
    rng = np.random.default_rng(0)
    for p in range(1, photos + 1):
        for k in range(per):
            Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(folder / f"{p:04d}_{k:03d}.png")


def test_split_holds_out_whole_photos(tmp_path):
    make_crops(tmp_path)
    tr, val = train.split(tmp_path, 1)
    assert [p.name for p in val] == ["0003_000.png"]
    assert len(tr) == 6 and not any(p.name.startswith("0003") for p in tr)


def test_killed_run_resumes_without_repeating_steps(tmp_path):
    crops, out = tmp_path / "crops", tmp_path / "run"
    crops.mkdir()
    make_crops(crops)
    common = ["--crops", str(crops), "--out", str(out), "--batch", "2", "--val-photos", "1",
              "--log-every", "1", "--workers", "0"]
    train.main(common + ["--steps", "4"])
    state = torch.load(out / "last.pt")
    assert state["step"] == 4
    state["step"] = 2  # as if killed after a checkpoint at step 2, with rows 3-4 already logged
    torch.save(state, out / "last.pt")

    train.main(common + ["--steps", "6", "--resume", str(out / "last.pt")])
    steps = [int(r.split(",")[0]) for r in (out / "log.csv").read_text().splitlines()[1:]]
    assert steps == [1, 2, 3, 4, 5, 6]
    assert torch.load(out / "last.pt")["step"] == 6
    assert (out / "train_batch.png").exists() and (out / "val_0000006.png").exists()


def test_init_loads_weights_and_starts_at_step_zero(tmp_path):
    crops, anchor, tuned = tmp_path / "crops", tmp_path / "anchor", tmp_path / "tuned"
    crops.mkdir()
    make_crops(crops)
    common = ["--crops", str(crops), "--batch", "2", "--val-photos", "1", "--log-every", "1", "--workers", "0"]
    train.main(common + ["--out", str(anchor), "--steps", "3"])

    train.main(common + ["--out", str(tuned), "--steps", "0", "--init", str(anchor / "last.pt")])
    a, t = torch.load(anchor / "last.pt"), torch.load(tuned / "last.pt")
    assert t["step"] == 0 and t["opt"]["state"] == {}  # fresh optimiser
    assert all(torch.equal(a["model"][k], t["model"][k]) for k in a["model"])
