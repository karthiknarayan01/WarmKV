import asyncio
import json

import pytest
from checkpoints import save_checkpoint
from conftest import tiny_config
from fastapi.testclient import TestClient

from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.model import Llama
from warmkv.model.loader import load_model
from warmkv.sampling import SamplingParams
from warmkv.server.app import create_app
from warmkv.server.async_engine import AsyncEngine
from warmkv.tokenizer import Tokenizer


@pytest.fixture
def engine_and_client(tmp_path):
    save_checkpoint(Llama(tiny_config(vocab_size=256)), tmp_path)
    engine = Engine(load_model(str(tmp_path)), EngineConfig(num_blocks=64))
    with TestClient(create_app(engine, Tokenizer(str(tmp_path)), "tiny")) as client:
        yield engine, client


def test_stream_and_full_reply_have_the_same_text(engine_and_client):
    _, client = engine_and_client
    body = {"prompt": "hello", "max_tokens": 12}
    full = client.post("/v1/completions", json=body).json()

    events = _read_events(client, "/v1/completions", body | {"stream": True})
    assert "".join(e["choices"][0]["text"] for e in events) == full["choices"][0]["text"]
    assert events[-1]["choices"][0]["finish_reason"] == "length"
    assert full["usage"] == {"prompt_tokens": 5, "completion_tokens": 12, "total_tokens": 17}


def test_chat_with_random_sampling(engine_and_client):
    _, client = engine_and_client
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "temperature": 0.8}
    reply = client.post("/v1/chat/completions", json=body).json()
    assert reply["choices"][0]["message"]["role"] == "assistant"
    assert reply["usage"]["completion_tokens"] == 4


@pytest.mark.parametrize("bad", [{"prompt": ""}, {"max_tokens": 100000}, {"top_p": 7}])
def test_a_bad_request_gets_a_400_and_the_server_lives_on(engine_and_client, bad):
    _, client = engine_and_client
    good = {"prompt": "hello", "max_tokens": 2}
    assert client.post("/v1/completions", json=good | bad).status_code == 400
    assert client.post("/v1/completions", json=good).status_code == 200


def test_an_agent_is_remembered_between_requests(engine_and_client):
    engine, client = engine_and_client
    body = {"prompt": "x" * 40, "max_tokens": 6, "session_id": "agent", "tool_name": "search"}
    client.post("/v1/completions", json=body)
    assert client.get("/stats").json()["paused_sessions"] == 1
    assert engine._sessions._sessions["agent"].tool_name == "search"

    client.post("/v1/completions", json=body | {"prompt": "x" * 60})
    assert client.get("/stats").json()["reused_tokens"] >= 40


def test_a_client_that_leaves_frees_its_memory(model):
    engine = Engine(model, EngineConfig(num_blocks=64))
    runner = AsyncEngine(engine)

    async def leave_after_three_tokens():
        tokens = runner.generate("r", [1, 2, 3], SamplingParams(max_tokens=900))
        for _ in range(3):
            await anext(tokens)
        await tokens.aclose()
        await asyncio.to_thread(runner.close)

    asyncio.run(leave_after_three_tokens())
    assert engine._scheduler.running == []
    assert engine._allocator.num_available == 64


def _read_events(client, url: str, body: dict) -> list[dict]:
    with client.stream("POST", url, json=body) as response:
        lines = [line.removeprefix("data: ") for line in response.iter_lines() if line]
    assert lines[-1] == "[DONE]"
    return [json.loads(line) for line in lines[:-1]]
