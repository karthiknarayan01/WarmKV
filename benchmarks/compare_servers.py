"""Compare all pause approaches and vLLM on the same agents and the same memory."""

import asyncio
import json
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

import httpx

from benchmarks.agent_trace import TraceSettings, Turn, build_trace
from benchmarks.replay import replay, summarize
from benchmarks.servers import (
    MemoryPlan,
    ServerSpec,
    running,
    temporary_ssd_folder,
    vllm_servers,
    warmkv_server,
)
from warmkv.model.config import ModelConfig
from warmkv.model.loader import find_checkpoint
from warmkv.pause.factory import APPROACHES
from warmkv.tokenizer import Tokenizer


def compare_servers(
    model: str,
    settings: TraceSettings,
    kv_gigabytes: float,
    results_folder: Path,
    approaches: Iterable[str] = APPROACHES,
) -> dict[str, dict]:
    """Run the trace on every pause approach and on vLLM. Returns one summary per server."""
    trace = build_trace(settings, Tokenizer(model).encode)
    config, plan = plan_for(model, settings, kv_gigabytes)
    with temporary_ssd_folder() as ssd_folder:
        servers = [warmkv_server(name, model, config, plan) for name in approaches]
        servers += vllm_servers(model, config, plan, Path(ssd_folder))
        return measure_servers(servers, model, trace, results_folder)


def plan_for(
    model: str, settings: TraceSettings, kv_gigabytes: float
) -> tuple[ModelConfig, MemoryPlan]:
    config = ModelConfig.from_hf(json.loads((find_checkpoint(model) / "config.json").read_text()))
    return config, MemoryPlan(kv_gigabytes, longest_request=settings.longest_history + 16)


def measure_servers(
    servers: list[ServerSpec], model: str, trace: dict[str, list[Turn]], results_folder: Path
) -> dict[str, dict]:
    """Run the trace on one server after the other.

    One server that fails does not stop the others. Its entry then holds the error.
    """
    results_folder.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for server in servers:
        print(f"  {server.name} ...", flush=True)
        try:
            summaries[server.name] = _measure(server, model, trace, results_folder)
        except Exception as error:
            print(f"    failed: {error}", flush=True)
            summaries[server.name] = {"error": str(error)}
    return summaries


def _measure(
    server: ServerSpec, model: str, trace: dict[str, list[Turn]], results_folder: Path
) -> dict:
    with running(server, results_folder) as url:
        results = asyncio.run(_replay(url, model, trace, server.understands_sessions))
    name = server.name.replace(" ", "-").lower()
    details = [asdict(result) for result in results]
    (results_folder / f"{name}.json").write_text(json.dumps(details, indent=1))
    return summarize(results)


async def _replay(url: str, model: str, trace, send_session_id: bool):
    async with httpx.AsyncClient(base_url=url) as client:
        # The first request is always slow because the GPU programs are not loaded yet.
        warm_up = Turn([1] * 600, reply_tokens=8, tool_name="none", tool_seconds=0)
        await replay({"warm-up": [warm_up]}, client, model, False)
        return await replay(trace, client, model, send_session_id)
