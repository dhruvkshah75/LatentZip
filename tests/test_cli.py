from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from latentzip.cli import build_parser, main
from latentzip.weights import find_weights

needs_weights = pytest.mark.skipif(find_weights(1) is None, reason="needs the weights (scripts/export_weights.py)")


def test_arguments():
    args = build_parser().parse_args(["compress", "a.png", "-q", "2", "-o", "b.lz", "--device", "cpu"])
    assert (args.input, args.quality, args.output, args.device) == (Path("a.png"), 2, Path("b.lz"), "cpu")
    args = build_parser().parse_args(["decompress", "a.lz"])
    assert args.output is None and args.device == "auto"
    for bad in (["compress", "a.png", "-q", "5"], ["compress"], []):
        with pytest.raises(SystemExit):
            build_parser().parse_args(bad)


def test_errors_are_one_line_messages(tmp_path):
    (tmp_path / "note.txt").write_text("hello")
    with pytest.raises(SystemExit, match="not an image"):
        main(["compress", str(tmp_path / "note.txt"), "--device", "cpu"])
    with pytest.raises(SystemExit, match="not a LatentZip file"):
        main(["decompress", str(tmp_path / "note.txt"), "--device", "cpu"])
    with pytest.raises(SystemExit, match="No such file"):
        main(["eval", str(tmp_path / "missing.png"), "--device", "cpu"])


@needs_weights
def test_round_trip_with_default_names(tmp_path, capsys):
    ramp = np.linspace(0, 255, 200, dtype=np.uint8)
    photo = np.stack([np.tile(ramp, (180, 1))] * 3, axis=-1)
    Image.fromarray(photo).save(tmp_path / "a.png")
    main(["compress", str(tmp_path / "a.png"), "-q", "1", "--device", "cpu"])
    assert (tmp_path / "a.lz").stat().st_size < 1000
    main(["decompress", str(tmp_path / "a.lz"), "-o", str(tmp_path / "b.png"), "--device", "cpu"])
    with Image.open(tmp_path / "b.png") as out:
        assert out.size == (200, 180)
        assert np.abs(np.asarray(out, dtype=int) - photo).mean() < 5
    main(["eval", str(tmp_path / "a.png"), "-q", "1", "--device", "cpu"])
    assert "PSNR" in capsys.readouterr().out
