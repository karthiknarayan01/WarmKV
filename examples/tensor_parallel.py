"""Run one model split over several processes.

mlx.launch -n 2 --backend ring python examples/tensor_parallel.py --model <name or folder>

On a single Mac both processes share one GPU. So this shows how it works but it is not faster.
"""

import argparse

from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.model.loader import load_model
from warmkv.model.quantization import quantize_weights
from warmkv.parallel.tensor import join_group, split_model
from warmkv.sampling import SamplingParams
from warmkv.tokenizer import Tokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--prompt", default="Explain what a KV cache is in two sentences.")
args = parser.parse_args()

group = join_group()
model = load_model(args.model)
split_model(model, group)
quantize_weights(model, 4)

tokenizer = Tokenizer(args.model)
prompt = tokenizer.encode_chat([{"role": "user", "content": args.prompt}])
output = Engine(model, EngineConfig(num_blocks=256)).generate([prompt], SamplingParams())[0]
if group.rank() == 0:
    print(tokenizer.decode(output))
