"""Run every benchmark and write one report.

    python -m benchmarks.run_all --model mlx-community/Llama-3.2-3B-Instruct-4bit

Close other apps first and plug in the laptop. Add --quick to check that everything works.
"""

import argparse
import json
import platform
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx

import warmkv
from benchmarks.agent_trace import TraceSettings
from benchmarks.compare_servers import compare_servers
from benchmarks.compression_quality import measure_compression
from benchmarks.guessing import REPLY_COUNTS, measure_guessing
from benchmarks.guessing_servers import REQUEST_COUNTS, compare_guessing
from benchmarks.report import write_report
from benchmarks.row_cost import measure_row_cost
from benchmarks.servers import find_vllm
from benchmarks.techniques import measure_techniques
from warmkv.model.loader import load_model
from warmkv.tokenizer import Tokenizer

# Room for the files of the "ssd" approach plus some air.
FREE_DISK_GIGABYTES = 10

AGENTS = TraceSettings()
QUICK_AGENTS = TraceSettings(num_agents=4, num_turns=2, first_prompt_tokens=(500, 1500))
# Many short requests at once and no pauses. This is a plain speed test.
RUSH = TraceSettings(num_agents=32, num_turns=1, first_prompt_tokens=(100, 1000))
QUICK_RUSH = TraceSettings(num_agents=8, num_turns=1, first_prompt_tokens=(100, 500))


def main() -> None:
    args = _parse_args()
    folder = args.results
    folder.mkdir(parents=True, exist_ok=True)
    _check_machine(folder)
    agents, rush = (QUICK_AGENTS, QUICK_RUSH) if args.quick else (AGENTS, RUSH)

    results = _earlier_results(folder) if args.only else {}
    results |= {
        "machine": _describe_machine(),
        "settings": {
            "model": args.model,
            "kv_gigabytes": args.kv_gb,
            "agents": asdict(agents),
            "rush": asdict(rush),
        },
    }
    parts: dict[str, Callable[[], dict]] = {
        "agents": lambda: compare_servers(args.model, agents, args.kv_gb, folder / "agents"),
        "rush": lambda: compare_servers(
            args.model, rush, args.kv_gb, folder / "rush", approaches=["adaptive"]
        ),
        "techniques": lambda: _measure_in_this_process(args.model, args.quick),
        "guessing": lambda: measure_guessing(
            load_model(args.model),
            Tokenizer(args.model).encode_chat,
            reply_counts=(3,) if args.quick else REPLY_COUNTS,
            rounds=1 if args.quick else 5,
        ),
        "guessing-vllm": lambda: compare_guessing(
            args.model,
            args.kv_gb,
            folder / "guessing",
            reply_counts=(4,) if args.quick else REQUEST_COUNTS,
            rounds=1 if args.quick else 3,
        ),
        "rows": lambda: measure_row_cost(load_model(args.model), rounds=2 if args.quick else 20),
    }
    for name, measure in parts.items():
        if args.only and name != args.only:
            continue
        print(f"\n{name}", flush=True)
        started = time.monotonic()
        results |= {name: measure()}
        print(f"  took {(time.monotonic() - started) / 60:.1f} minutes", flush=True)
        # Save after every part. Then a crash later on doesn't cost us the earlier ones.
        (folder / "results.json").write_text(json.dumps(results, indent=2))
        write_report(results, folder / "report.md")
    print(f"\nDone. The report is in {folder / 'report.md'}")


def _earlier_results(folder: Path) -> dict:
    """Running a single part again must not throw away the others."""
    file = folder / "results.json"
    return json.loads(file.read_text()) if file.exists() else {}


def _measure_in_this_process(model_name: str, quick: bool) -> dict:
    """These don't need a server. So the model is loaded only once."""
    model, tokenizer = load_model(model_name), Tokenizer(model_name)
    return {
        "speed": measure_techniques(model, tokenizer.encode, num_requests=4 if quick else 16),
        "compression": measure_compression(model, tokenizer.encode, num_texts=2 if quick else 8),
    }


def _check_machine(folder: Path) -> None:
    free = shutil.disk_usage(folder).free / 1e9
    if free < FREE_DISK_GIGABYTES:
        raise SystemExit(f"Only {free:.1f} GB of disk are free. We need {FREE_DISK_GIGABYTES} GB.")
    if find_vllm() is None:
        print("vLLM is not installed. Its rows will be missing from the report.")


def _describe_machine() -> dict:
    device = mx.device_info()
    return {
        "chip": device.get("device_name", platform.processor()),
        "memory_gigabytes": round(device.get("memory_size", 0) / 2**30),
        "system": platform.platform(),
        "python": platform.python_version(),
        "mlx": mx.__version__,
        "warmkv": warmkv.__version__,
        "vllm": _vllm_version(),
        "date": time.strftime("%Y-%m-%d"),
    }


def _vllm_version() -> str | None:
    program = find_vllm()
    if program is None:
        return None
    result = subprocess.run([program, "--version"], capture_output=True, text=True)
    lines = result.stdout.split()
    return lines[-1] if lines else "unknown"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run every benchmark and write a report.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--kv-gb", type=float, default=3.0, help="KV memory for each server")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument(
        "--only",
        choices=["agents", "rush", "techniques", "guessing", "guessing-vllm", "rows"],
        help="Run a single part",
    )
    parser.add_argument("--quick", action="store_true", help="A short run to test the setup")
    return parser.parse_args()


if __name__ == "__main__":
    main()
