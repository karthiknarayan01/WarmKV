import json
import sys

import pytest
from checkpoints import save_checkpoint
from conftest import tiny_config

from benchmarks import guessing_servers, run_all, servers
from benchmarks.agent_trace import TraceSettings
from benchmarks.report import write_report
from warmkv.model import Llama

TINY = TraceSettings(3, 2, 40, (50, 90), (5, 20), (2, 6))


def test_one_command_writes_a_full_report(tmp_path, monkeypatch):
    monkeypatch.setattr(servers, "find_vllm", lambda: None)
    monkeypatch.setattr(run_all, "find_vllm", lambda: None)
    monkeypatch.setattr(guessing_servers, "find_vllm", lambda: None)
    monkeypatch.setattr(run_all, "QUICK_AGENTS", TINY)
    monkeypatch.setattr(run_all, "QUICK_RUSH", TINY)
    monkeypatch.setattr("benchmarks.agent_trace.TOOL_SECONDS", {"search": 0.05})
    save_checkpoint(Llama(tiny_config(vocab_size=256)), tmp_path / "model")
    arguments = ["--model", str(tmp_path / "model"), "--results", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", ["run_all", *arguments, "--kv-gb", "0.01", "--quick"])
    run_all.main()

    results = json.loads((tmp_path / "out" / "results.json").read_text())
    assert "error" not in str(results), results
    report = (tmp_path / "out" / "report.md").read_text()
    names = ("WarmKV adaptive", "WarmKV ssd", "+ prefix caching", "4 bits")
    names += ("Time per step", "fitted guesses")
    for expected in names:
        assert expected in report


def test_running_one_part_again_keeps_the_others(tmp_path, monkeypatch):
    (tmp_path / "results.json").write_text('{"rush": {"vLLM": {"error": "old result"}}}')
    monkeypatch.setattr(run_all, "load_model", lambda _: None)
    monkeypatch.setattr(run_all, "measure_row_cost", lambda *_, **__: {"1": 0.02})
    arguments = ["--model", "tiny", "--results", str(tmp_path), "--only", "rows"]
    monkeypatch.setattr(sys, "argv", ["run_all", *arguments])
    run_all.main()
    results = json.loads((tmp_path / "results.json").read_text())
    assert "rush" in results and "rows" in results


def test_a_failed_server_still_shows_up_in_the_report(tmp_path):
    results = {
        "machine": {"chip": "M1", "memory_gigabytes": 32, "date": "-", "mlx": "1", "vllm": None},
        "settings": {"model": "tiny", "kv_gigabytes": 1},
        "agents": {"vLLM": {"error": "it crashed"}},
    }
    write_report(results, tmp_path / "report.md")
    assert "| vLLM | failed |" in (tmp_path / "report.md").read_text()


def test_stops_early_if_the_disk_is_almost_full(tmp_path, monkeypatch):
    monkeypatch.setattr(run_all, "FREE_DISK_GIGABYTES", 1e9)
    with pytest.raises(SystemExit, match="disk"):
        run_all._check_machine(tmp_path)
