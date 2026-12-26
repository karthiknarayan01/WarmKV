"""How much time does the right number format save on this chip?

Every server gets the same checkpoint saved in bfloat16. M1 and M2 chips have no hardware
for that format. So a server that converts the weights should be faster there. On newer
chips the rows should be about the same.
"""

import json
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import mlx.core as mx

from benchmarks.agent_trace import TraceSettings, build_trace
from benchmarks.compare_servers import measure_servers, plan_for
from benchmarks.servers import ServerSpec, find_vllm, vllm_server, warmkv_server
from warmkv.model.loader import find_checkpoint
from warmkv.tokenizer import Tokenizer

# Long prompts and short replies. Reading prompts is mostly math so the format matters most.
PROMPTS = TraceSettings(num_agents=8, num_turns=1, first_prompt_tokens=(1500, 3000))
QUICK_PROMPTS = TraceSettings(num_agents=2, num_turns=1, first_prompt_tokens=(500, 800))


def compare_formats(
    model: str, settings: TraceSettings, kv_gigabytes: float, results_folder: Path
) -> dict[str, dict]:
    with bfloat16_copy(model, results_folder) as folder:
        trace = build_trace(settings, Tokenizer(folder).encode)
        servers = _servers(folder, settings, kv_gigabytes)
        return measure_servers(servers, folder, trace, results_folder)


def _servers(model: str, settings: TraceSettings, kv_gigabytes: float) -> list[ServerSpec]:
    """Two pairs. Inside a pair only the format setting is different."""
    config, plan = plan_for(model, settings, kv_gigabytes)
    ours = warmkv_server("adaptive", model, config, plan)
    ours_bfloat16 = warmkv_server("adaptive", model, config, plan, "--dtype", "bfloat16")
    servers = [
        replace(ours, name="WarmKV"),
        replace(ours_bfloat16, name="WarmKV forced to bfloat16"),
    ]
    if find_vllm():
        servers += [
            vllm_server("vLLM", model, plan),
            vllm_server("vLLM with dtype float16", model, plan, "--dtype", "float16"),
        ]
    return servers


@contextmanager
def bfloat16_copy(model: str, parent: Path) -> Iterator[str]:
    """Save a copy of the checkpoint with all its 16-bit numbers in bfloat16.

    The copy is as big as the original. It is deleted at the end.
    """
    parent.mkdir(parents=True, exist_ok=True)
    source = find_checkpoint(model)
    with tempfile.TemporaryDirectory(prefix="bfloat16-", dir=parent) as folder:
        target = Path(folder)
        for file in source.iterdir():
            if file.suffix == ".safetensors":
                _convert(file, target / file.name)
            elif file.is_file():
                shutil.copy(file, target / file.name)
        config = json.loads((source / "config.json").read_text())
        config.pop("dtype", None)
        (target / "config.json").write_text(json.dumps(config | {"torch_dtype": "bfloat16"}))
        yield str(target)


def _convert(source: Path, target: Path) -> None:
    weights = {
        # Quantized weights are whole numbers. They stay as they are.
        name: value.astype(mx.bfloat16) if mx.issubdtype(value.dtype, mx.floating) else value
        for name, value in mx.load(str(source)).items()
    }
    mx.save_safetensors(str(target), weights, metadata={"format": "mlx"})
