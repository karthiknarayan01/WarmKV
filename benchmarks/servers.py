"""Start and stop the servers we compare. All of them get the same KV cache size."""

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from warmkv.model.config import ModelConfig

PORT = 8123
SECONDS_TO_START = 600
BLOCK_SIZE = 16


@dataclass(frozen=True)
class MemoryPlan:
    """How much memory the KV cache may use and how long a request can get."""

    kv_gigabytes: float
    longest_request: int
    max_batch_tokens: int = 512
    max_running: int = 16
    ssd_gigabytes: int = 30


@dataclass(frozen=True)
class ServerSpec:
    name: str
    command: list[str]
    understands_sessions: bool = False
    environment: dict[str, str] = field(default_factory=dict)


def warmkv_server(
    approach: str, model: str, config: ModelConfig, plan: MemoryPlan, *more_flags: str
) -> ServerSpec:
    num_blocks = int(plan.kv_gigabytes * 1e9 / (_kv_bytes_per_token(config) * BLOCK_SIZE))
    flags = {
        "--model": model,
        "--port": PORT,
        "--num-blocks": num_blocks,
        "--block-size": BLOCK_SIZE,
        "--max-batch-tokens": plan.max_batch_tokens,
        "--max-running": plan.max_running,
        "--pause-approach": approach,
        "--ssd-limit-gb": plan.ssd_gigabytes,
    }
    command = [sys.executable, "-m", "warmkv.server", *_as_arguments(flags), *more_flags]
    return ServerSpec(f"WarmKV {approach}", command, understands_sessions=True)


def vllm_servers(
    model: str, config: ModelConfig, plan: MemoryPlan, ssd_folder: Path
) -> list[ServerSpec]:
    """vLLM with its defaults and vLLM with SSD offloading. Empty if it is not installed."""
    program = find_vllm()
    if program is None:
        return []

    # Everything on its way to or from the SSD passes through a waiting area in memory. The vLLM
    # docs advise room for two of the longest requests. With less than that vLLM gets several
    # times slower. So it comes on top of the KV memory.
    pool_gigabytes = 2.2 * plan.longest_request * _kv_bytes_per_token(config) / 1e9
    tiers = [{"type": "fs", "root_dir": str(ssd_folder), "max_size_gib": plan.ssd_gigabytes}]
    offload_flags = [
        "--kv-offloading-size",
        f"{pool_gigabytes * 1e9 / 2**30:.2f}",
        "--kv-transfer-config",
        json.dumps({"kv_connector_extra_config": {"secondary_tiers": tiers}}),
    ]
    return [
        vllm_server(program, "vLLM", model, plan),
        vllm_server(program, "vLLM with SSD", model, plan, *offload_flags),
    ]


def vllm_server(
    program: str, name: str, model: str, plan: MemoryPlan, *more_flags: str
) -> ServerSpec:
    flags = {
        "--port": PORT,
        "--served-model-name": model,
        "--max-model-len": plan.longest_request,
        "--max-num-batched-tokens": plan.max_batch_tokens,
        "--max-num-seqs": plan.max_running,
        "--block-size": BLOCK_SIZE,
        "--kv-cache-memory-bytes": int(plan.kv_gigabytes * 1e9),
    }
    return ServerSpec(name, [program, "serve", model, *_as_arguments(flags), *more_flags])


def find_vllm() -> str | None:
    """Look where the official install script puts it. Then look at the PATH."""
    default = Path.home() / ".venv-vllm-metal" / "bin" / "vllm"
    return str(default) if default.exists() else shutil.which("vllm")


@contextlib.contextmanager
def running(spec: ServerSpec, log_folder: Path) -> Iterator[str]:
    """Start the server, wait until it answers and stop it at the end. Yields its address."""
    log_path = log_folder / f"{spec.name.replace(' ', '-').lower()}.log"
    url = f"http://127.0.0.1:{PORT}"
    with log_path.open("w") as log:
        process = subprocess.Popen(
            spec.command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=os.environ | spec.environment,
            start_new_session=True,
        )
        try:
            _wait_until_ready(process, url, log_path)
            yield url
        finally:
            _stop(process)


def _wait_until_ready(process: subprocess.Popen, url: str, log_path: Path) -> None:
    deadline = time.monotonic() + SECONDS_TO_START
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"The server did not start. Its log is in {log_path}")
        with contextlib.suppress(httpx.TransportError):
            if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                return
        time.sleep(0.5)
    raise TimeoutError(f"The server took too long to start. Its log is in {log_path}")


def _stop(process: subprocess.Popen) -> None:
    """Stop the server and every process it started."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def temporary_ssd_folder() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(prefix="vllm-kv-")


def _kv_bytes_per_token(config: ModelConfig) -> int:
    """Both servers keep keys and values in 16 bits."""
    return 2 * config.num_layers * config.num_kv_heads * config.head_dim * 2


def _as_arguments(flags: dict) -> list[str]:
    return [str(part) for pair in flags.items() for part in pair]
