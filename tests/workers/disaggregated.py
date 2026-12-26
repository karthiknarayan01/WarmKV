"""Run the prompt worker and the reply worker in two processes."""

import multiprocessing
import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parents[1]))

from conftest import tiny_config
from helpers import expected_outputs, random_prompts

from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.model import Llama
from warmkv.parallel.disaggregated import PipeConnector, PromptWorker, ReplyWorker
from warmkv.sampling import SamplingParams


def build_model() -> Llama:
    mx.random.seed(0)
    model = Llama(tiny_config())
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    return model


def build_requests() -> dict:
    lengths = (9, 1, 14, 5, 2)
    return {
        f"request-{i}": (prompt, SamplingParams(max_tokens=length))
        for i, (prompt, length) in enumerate(zip(random_prompts(5), lengths, strict=True))
    }


def read_prompts(connection) -> None:
    engine = Engine(build_model(), EngineConfig(pause_approach="keep"))
    PromptWorker(engine, PipeConnector(connection)).run(build_requests())


def main() -> None:
    context = multiprocessing.get_context("spawn")
    receiving, sending = context.Pipe(duplex=False)
    process = context.Process(target=read_prompts, args=(sending,))
    process.start()
    sending.close()

    model = build_model()
    engine = Engine(model, EngineConfig(pause_approach="keep"))
    outputs = ReplyWorker(engine, PipeConnector(receiving)).run()
    process.join()

    prompts, params = zip(*build_requests().values(), strict=True)
    expected = expected_outputs(model, prompts, list(params))
    assert [outputs[f"request-{i}"] for i in range(5)] == expected
    # The reply worker must never read a prompt itself.
    unfinished = [p for p, setting in zip(prompts, params, strict=True) if setting.max_tokens > 1]
    assert engine.stats()["reused_tokens"] == sum(len(prompt) for prompt in unfinished)
    print("ok")


if __name__ == "__main__":
    main()
