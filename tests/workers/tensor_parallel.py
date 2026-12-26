"""Compare a split model with the full one. Every process checks its own result."""

import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parents[1]))

from conftest import tiny_config
from helpers import expected_outputs, random_prompts
from mlx.utils import tree_flatten

from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.model import Llama
from warmkv.model.quantization import quantize_weights
from warmkv.parallel.tensor import join_group, split_model
from warmkv.sampling import SamplingParams


def build_model() -> Llama:
    mx.random.seed(0)
    model = Llama(tiny_config(hidden_size=128, intermediate_size=256))
    mx.eval(model.parameters())
    return model


def layer_size(model: Llama) -> int:
    return sum(value.nbytes for _, value in tree_flatten(model.layers[0].parameters()))


group = join_group()
prompts, params = random_prompts(5), SamplingParams(max_tokens=10)
full, split = build_model(), build_model()
split_model(split, group)

assert layer_size(split) < 0.55 * layer_size(full)
engine = Engine(split, EngineConfig(max_batch_tokens=32))
assert engine.generate(prompts, params) == expected_outputs(full, prompts, params)

quantize_weights(split, 8)
random_params = SamplingParams(max_tokens=10, temperature=1.0)
mx.random.seed(1)
outputs = mx.array(Engine(split).generate(prompts, random_params))
# If the processes disagree then the sum is not twice what each of them has.
total = mx.distributed.all_sum(outputs, group=group)
assert mx.array_equal(total, outputs * group.size()).item()
print(f"rank {group.rank()} ok", flush=True)
