"""Guess ahead with WarmKV and with vLLM. Both run as real servers and edit the same code."""

import asyncio
import json
import random
import time
from dataclasses import replace
from pathlib import Path

import httpx

from benchmarks.guessing import THINGS, ask_for_an_edit, summarize_speeds
from benchmarks.servers import (
    MemoryPlan,
    ServerSpec,
    find_vllm,
    running,
    vllm_server,
    warmkv_server,
)
from warmkv.model.config import ModelConfig
from warmkv.model.loader import find_checkpoint
from warmkv.tokenizer import Tokenizer

MAX_REPLY_TOKENS = 300
REQUEST_COUNTS = (1, 4, 8, 16, 32)


def compare_guessing(
    model: str,
    kv_gigabytes: float,
    results_folder: Path,
    reply_counts: tuple[int, ...] = REQUEST_COUNTS,
    rounds: int = 3,
) -> dict[str, dict]:
    """Measure reply tokens per second for every server and every number of replies.

    One server that fails does not stop the others. Its entries then hold the error.
    """
    results_folder.mkdir(parents=True, exist_ok=True)
    plan = MemoryPlan(kv_gigabytes, longest_request=2048, max_running=max(REQUEST_COUNTS))
    servers = _servers(model, plan)
    encode_chat = Tokenizer(model).encode_chat
    speeds = {(count, server.name): [] for count in reply_counts for server in servers}
    errors: dict[str, str] = {}
    for _ in range(rounds):
        # A laptop gets slower as it heats up. A new order each time spreads that evenly.
        for server in random.sample(servers, len(servers)):
            if server.name in errors:
                continue
            print(f"  {server.name} ...", flush=True)
            try:
                with running(server, results_folder) as url:
                    measured = asyncio.run(_measure(url, model, encode_chat, reply_counts))
                for count, speed in measured.items():
                    speeds[count, server.name].append(speed)
            except Exception as error:
                print(f"    failed: {error}", flush=True)
                errors[server.name] = str(error)
    return {
        f"{count} at once, {name}": {"error": errors[name]}
        if name in errors
        else summarize_speeds(values)
        for (count, name), values in speeds.items()
    }


def _servers(model: str, plan: MemoryPlan) -> list[ServerSpec]:
    config = ModelConfig.from_hf(json.loads((find_checkpoint(model) / "config.json").read_text()))

    def ours(name: str, *flags: str) -> ServerSpec:
        return replace(warmkv_server("adaptive", model, config, plan, *flags), name=name)

    servers = [
        ours("WarmKV"),
        ours("WarmKV with fitted guesses", "--max-guesses", "7", "--fit-guesses"),
    ]
    program = find_vllm()
    if program:
        servers.append(vllm_server(program, "vLLM", model, plan))
        for count in (3, 7):
            name = f"vLLM with {count} guesses each"
            servers.append(vllm_server(program, name, model, plan, *_vllm_guess_flags(count)))
    return servers


def _vllm_guess_flags(num_guesses: int) -> list[str]:
    """The flags from the vLLM docs for Macs. Like WarmKV it copies from earlier text."""
    settings = {
        "method": "ngram",
        "num_speculative_tokens": num_guesses,
        "prompt_lookup_min": 2,
        "prompt_lookup_max": 3,
    }
    return ["--no-async-scheduling", "--speculative-config", json.dumps(settings)]


async def _measure(
    url: str, model: str, encode_chat, reply_counts: tuple[int, ...]
) -> dict[int, float]:
    async with httpx.AsyncClient(base_url=url, timeout=None) as client:

        async def ask(thing: str) -> int:
            """Send one request and return how many tokens the reply has."""
            body = {
                "model": model,
                "prompt": encode_chat(ask_for_an_edit(thing)),
                "max_tokens": MAX_REPLY_TOKENS,
                "temperature": 0,
            }
            response = await client.post("/v1/completions", json=body)
            response.raise_for_status()
            return response.json()["usage"]["completion_tokens"]

        # The first request is always slow because the GPU programs are not loaded yet.
        await ask("warm_up")
        speeds = {}
        for count in random.sample(reply_counts, len(reply_counts)):
            started = time.perf_counter()
            # A new name every time. Otherwise the server still remembers the prompt.
            sizes = await asyncio.gather(*(ask(f"{thing}{count}") for thing in THINGS[:count]))
            speeds[count] = sum(sizes) / (time.perf_counter() - started)
        return speeds
