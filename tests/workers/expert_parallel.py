"""Compare a model with split experts to the full one."""

import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parents[1]))

from conftest import tiny_config
from helpers import expected_outputs, random_prompts

from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.model import Llama
from warmkv.parallel.experts import split_experts
from warmkv.parallel.tensor import join_group
from warmkv.sampling import SamplingParams


def build_model() -> Llama:
    mx.random.seed(0)
    model = Llama(tiny_config(num_experts=4, num_experts_per_token=2))
    mx.eval(model.parameters())
    return model


group = join_group()
prompts, params = random_prompts(5), SamplingParams(max_tokens=8)
full, split = build_model(), build_model()
split_experts(split, group)

assert split.layers[0].mlp.full.experts.up_proj.shape[0] == 4 // group.size()
engine = Engine(split, EngineConfig(overlap_steps=False))
assert engine.generate(prompts, params) == expected_outputs(full, prompts, params)
print(f"rank {group.rank()} ok", flush=True)
