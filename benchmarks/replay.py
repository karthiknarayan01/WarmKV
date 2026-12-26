"""Play an agent trace against a server and measure how long everything takes."""

import asyncio
import json
import time
from dataclasses import dataclass

import httpx
import numpy as np

from benchmarks.agent_trace import Turn


@dataclass(frozen=True)
class TurnResult:
    """All times are in seconds since the start of the run."""

    agent: str
    turn: int
    prompt_tokens: int
    reply_tokens: int
    sent_at: float
    first_token_at: float
    done_at: float

    @property
    def wait_for_first_token(self) -> float:
        return self.first_token_at - self.sent_at


async def replay(
    trace: dict[str, list[Turn]],
    client: httpx.AsyncClient,
    model_name: str,
    send_session_id: bool,
) -> list[TurnResult]:
    """Run all agents at the same time. Only WarmKV understands session ids."""
    started = time.perf_counter()

    async def run_agent(agent: str, turns: list[Turn]) -> list[TurnResult]:
        results = []
        for number, turn in enumerate(turns):
            body = {
                "model": model_name,
                "prompt": turn.prompt,
                "max_tokens": turn.reply_tokens,
                "temperature": 0,
                "ignore_eos": True,
                "stream": True,
            }
            if send_session_id:
                body |= {"session_id": agent, "tool_name": turn.tool_name}
            sent_at = time.perf_counter()
            first_token_at = await _stream(client, body)
            times = [t - started for t in (sent_at, first_token_at, time.perf_counter())]
            sizes = (len(turn.prompt), turn.reply_tokens)
            results.append(TurnResult(agent, number, *sizes, *times))
            await asyncio.sleep(turn.tool_seconds)
        return results

    per_agent = await asyncio.gather(*(run_agent(a, turns) for a, turns in trace.items()))
    return [result for results in per_agent for result in results]


async def _stream(client: httpx.AsyncClient, body: dict) -> float:
    """Read the whole reply. Returns the time when the first token arrived."""
    first_token_at = None
    async with client.stream("POST", "/v1/completions", json=body, timeout=None) as response:
        if response.status_code != 200:
            raise RuntimeError(f"The server said {response.status_code}: {await response.aread()}")
        async for line in response.aiter_lines():
            data = line.removeprefix("data: ")
            if not data or data == "[DONE]":
                continue
            if "error" in json.loads(data):
                raise RuntimeError(f"The server failed in the middle of a reply: {data}")
            first_token_at = first_token_at or time.perf_counter()
    if first_token_at is None:
        raise RuntimeError("The server sent an empty reply")
    return first_token_at


def summarize(results: list[TurnResult]) -> dict[str, float]:
    """The numbers we compare. "Resume" means any turn after an agent's first one."""
    resumes = [r.wait_for_first_token for r in results if r.turn > 0] or [float("nan")]
    first_turns = [r.wait_for_first_token for r in results if r.turn == 0]
    total = max(r.done_at for r in results)
    return {
        "resume_wait_p50": float(np.percentile(resumes, 50)),
        "resume_wait_p95": float(np.percentile(resumes, 95)),
        "resume_wait_mean": float(np.mean(resumes)),
        "first_wait_p50": float(np.percentile(first_turns, 50)),
        "total_seconds": total,
        "reply_tokens_per_second": sum(r.reply_tokens for r in results) / total,
    }
