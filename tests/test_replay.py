import asyncio

import httpx
import pytest
from checkpoints import save_checkpoint
from conftest import tiny_config

from benchmarks.agent_trace import TraceSettings, build_trace
from benchmarks.replay import TurnResult, replay, summarize
from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.model import Llama
from warmkv.model.loader import load_model
from warmkv.server.app import create_app
from warmkv.tokenizer import Tokenizer


def test_replays_every_turn_against_our_server(tmp_path, monkeypatch):
    monkeypatch.setattr("benchmarks.agent_trace.TOOL_SECONDS", {"search": 0.01})
    save_checkpoint(Llama(tiny_config(vocab_size=256)), tmp_path)
    engine = Engine(load_model(str(tmp_path)), EngineConfig(num_blocks=64))
    tokenizer = Tokenizer(str(tmp_path))
    app = create_app(engine, tokenizer, "tiny")
    settings = TraceSettings(
        num_agents=3,
        num_turns=3,
        system_prompt_tokens=40,
        first_prompt_tokens=(50, 90),
        tool_result_tokens=(5, 20),
        reply_tokens=(2, 6),
    )

    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await replay(build_trace(settings, tokenizer.encode), client, "tiny", True)

    results = asyncio.run(run())
    assert len(results) == 9
    assert all(r.sent_at < r.first_token_at <= r.done_at for r in results)
    assert engine.stats()["paused_sessions"] == 3
    assert engine.stats()["reused_tokens"] > 0


def test_a_failing_server_stops_the_benchmark():
    transport = httpx.MockTransport(lambda request: httpx.Response(500, text="broken"))
    trace = build_trace(TraceSettings(num_agents=1, num_turns=1), lambda text: list(text.encode()))

    async def run():
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            await replay(trace, client, "tiny", False)

    with pytest.raises(RuntimeError, match="500"):
        asyncio.run(run())


def test_summary_only_counts_later_turns_as_resumes():
    results = [
        TurnResult("a", 0, 100, 10, sent_at=0, first_token_at=5, done_at=6),
        TurnResult("a", 1, 200, 30, sent_at=7, first_token_at=8, done_at=10),
    ]
    summary = summarize(results)
    assert summary["resume_wait_p50"] == 1
    assert summary["first_wait_p50"] == 5
    assert summary["reply_tokens_per_second"] == 4
