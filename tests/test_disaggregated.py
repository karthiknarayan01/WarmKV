import subprocess
import sys

from multi_process import WORKERS


def test_two_workers_give_the_same_output_as_one_engine():
    result = subprocess.run(
        [sys.executable, WORKERS / "disaggregated.py"], capture_output=True, text=True, timeout=120
    )
    assert result.stdout.strip() == "ok", result.stderr
