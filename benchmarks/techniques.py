"""Measure what each technique adds. Turns them on one after the other."""

import time
from collections import defaultdict

import mlx.core as mx
import numpy as np

from benchmarks.agent_trace import TraceSettings, build_trace
from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.model import Llama
from warmkv.sampling import SamplingParams
from warmkv.simple_generator import generate_tokens

# Everything off except batching. The huge step size means prompts are never split.
BATCHING_ONLY = dict(
    num_blocks=1536,
    max_batch_tokens=1_000_000,
    max_running=16,
    prefix_caching=False,
    overlap_steps=False,
)

# Each row keeps the settings of the rows above it.
TECHNIQUES = [
    ("Continuous batching", {}),
    ("+ chunked prefill", {"max_batch_tokens": 512}),
    ("+ overlapping steps", {"overlap_steps": True}),
    ("+ prefix caching", {"prefix_caching": True}),
]


def measure_techniques(model: Llama, encode, num_requests: int = 16) -> dict[str, dict]:
    """Serve the same requests with more and more techniques turned on."""
    requests = _build_requests(encode, num_requests)
    results = {"One request at a time": _measure_simple(model, requests)}
    settings = dict(BATCHING_ONLY)
    for name, change in TECHNIQUES:
        settings |= change
        results[name] = _measure_engine(model, requests, EngineConfig(**settings))
        # Give the KV pool back before the next engine creates its own.
        mx.clear_cache()
    return results


def measure_guessing(model: Llama, encode_chat) -> dict[str, dict]:
    """Guessing helps when the reply repeats the prompt. So we ask for a small code edit."""
    code = "\n".join(
        f"def load_{name}(path):\n    with open(path) as file:\n        return parse_{name}(file)\n"
        for name in ("users", "orders", "invoices", "payments", "products", "reviews")
    )
    question = f"Add a one line docstring to every function. Reply with only the code.\n\n{code}"
    prompt = encode_chat([{"role": "user", "content": question}])
    requests = [(prompt, SamplingParams(max_tokens=300))]
    return {
        name: _measure_engine(model, requests, EngineConfig(num_blocks=256, max_guesses=guesses))
        for name, guesses in (("One reply without guessing", 0), ("One reply with guessing", 6))
    }


def _build_requests(encode, count: int) -> list[tuple[list[int], SamplingParams]]:
    """Medium prompts that all start with the same system prompt."""
    settings = TraceSettings(num_agents=count, num_turns=1, first_prompt_tokens=(200, 1200))
    trace = build_trace(settings, encode)
    params = SamplingParams(max_tokens=100, ignore_eos=True)
    return [(turns[0].prompt, params) for turns in trace.values()]


def _measure_simple(model: Llama, requests) -> dict:
    started = time.perf_counter()
    times = defaultdict(list)
    for number, (prompt, params) in enumerate(requests):
        for _ in generate_tokens(model, prompt, params):
            times[number].append(time.perf_counter() - started)
    return _summarize(times)


def _measure_engine(model: Llama, requests, config: EngineConfig) -> dict:
    engine = Engine(model, config)
    # The first steps on a GPU are slow. Run something small that doesn't count.
    engine.generate([[1, 2, 3]], SamplingParams(max_tokens=8))

    started = time.perf_counter()
    times = defaultdict(list)
    for prompt, params in requests:
        engine.add_request(prompt, params)
    while engine.has_work:
        for new in engine.step():
            times[new.request_id].append(time.perf_counter() - started)
    return _summarize(times)


def _summarize(times: dict[object, list[float]]) -> dict:
    """`longest_gap` is the longest time a user sees no new text in the middle of a reply."""
    gaps = [gap for t in times.values() for gap in np.diff(t)]
    total = max(t[-1] for t in times.values())
    return {
        "reply_tokens_per_second": sum(len(t) for t in times.values()) / total,
        "mean_first_wait": float(np.mean([t[0] for t in times.values()])),
        "longest_gap": float(max(gaps)),
    }
