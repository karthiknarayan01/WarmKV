"""Start a worker script in several processes."""

import subprocess
import sys
from pathlib import Path

WORKERS = Path(__file__).parent / "workers"


def run_processes(script: str, count: int) -> list[str]:
    """Run the script in `count` connected processes. Returns the lines they print."""
    launcher = Path(sys.executable).parent / "mlx.launch"
    command = [launcher, "-n", str(count), "--backend", "ring", sys.executable, WORKERS / script]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert "Traceback" not in result.stdout + result.stderr, result.stdout + result.stderr
    return result.stdout.splitlines()
