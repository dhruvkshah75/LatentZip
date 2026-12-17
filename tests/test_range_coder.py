import shutil
import subprocess
from pathlib import Path

import pytest

CODER = Path(__file__).resolve().parents[1] / "coder"


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_range_coder_round_trip(tmp_path):
    exe = tmp_path / "test_range_coder"
    subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-Werror", CODER / "range_coder.cpp",
                    CODER / "test_range_coder.cpp", "-o", exe], check=True)
    result = subprocess.run([exe], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout
