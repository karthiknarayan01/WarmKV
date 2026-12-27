import json

from checkpoints import save_checkpoint
from conftest import tiny_config

from benchmarks import guessing_servers
from benchmarks.guessing_servers import compare_guessing
from benchmarks.report import _guessing_table
from benchmarks.servers import MemoryPlan, ServerSpec
from warmkv.model import Llama


def _save_model(folder) -> str:
    save_checkpoint(Llama(tiny_config(vocab_size=256)), folder)
    return str(folder)


def test_measures_real_servers(tmp_path, monkeypatch):
    monkeypatch.setattr(guessing_servers, "find_vllm", lambda: None)
    monkeypatch.setattr(guessing_servers, "MAX_REPLY_TOKENS", 20)
    model = _save_model(tmp_path / "model")
    results = compare_guessing(model, 0.01, tmp_path, reply_counts=(1, 2), rounds=1)
    assert len(results) == 4
    assert all(row["lowest"] > 0 for row in results.values()), results


def test_vllm_gets_the_same_memory_and_the_guess_flags(tmp_path, monkeypatch):
    monkeypatch.setattr(guessing_servers, "find_vllm", lambda: "vllm")
    plan = MemoryPlan(kv_gigabytes=0.01, longest_request=2048)
    specs = guessing_servers._servers(_save_model(tmp_path / "model"), plan)
    with_guesses = [s.command for s in specs if s.name.startswith("vLLM with")]
    assert len(with_guesses) == 2
    for command, count in zip(with_guesses, (3, 7), strict=True):
        assert command[command.index("--kv-cache-memory-bytes") + 1] == str(10**7)
        settings = json.loads(command[command.index("--speculative-config") + 1])
        assert settings["num_speculative_tokens"] == count


def test_a_server_that_fails_does_not_stop_the_others(tmp_path, monkeypatch):
    monkeypatch.setattr(guessing_servers, "MAX_REPLY_TOKENS", 5)
    monkeypatch.setattr(guessing_servers, "find_vllm", lambda: None)
    model = _save_model(tmp_path / "model")
    working = guessing_servers._servers(model, MemoryPlan(0.01, 2048))[0]
    broken = ServerSpec("broken", ["false"])
    monkeypatch.setattr(guessing_servers, "_servers", lambda *_: [broken, working])
    results = compare_guessing(model, 0.01, tmp_path, reply_counts=(1,), rounds=1)
    assert results["1 at once, WarmKV"]["middle"] > 0
    assert "| 1 at once, broken | failed |" in "\n".join(_guessing_table(results))


def test_every_server_may_run_all_requests_at_once(tmp_path, monkeypatch):
    monkeypatch.setattr(guessing_servers, "find_vllm", lambda: "vllm")
    seen = []
    monkeypatch.setattr(guessing_servers, "running", lambda spec, _: seen.append(spec.command))
    compare_guessing(_save_model(tmp_path / "model"), 0.01, tmp_path, rounds=1)
    limits = {
        command[command.index(flag) + 1]
        for command in seen
        for flag in ("--max-running", "--max-num-seqs")
        if flag in command
    }
    assert len(seen) == 5 and limits == {"32"}
