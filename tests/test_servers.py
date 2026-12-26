import json

import httpx
import pytest
from checkpoints import save_checkpoint
from conftest import tiny_config

from benchmarks import servers
from benchmarks.agent_trace import TraceSettings
from benchmarks.compare_servers import compare_servers
from benchmarks.servers import MemoryPlan, ServerSpec, running, vllm_servers, warmkv_server
from warmkv.model import Llama
from warmkv.pause.factory import APPROACHES

CONFIG = tiny_config(num_layers=28, num_kv_heads=8, head_dim=128)  # Same KV size as Llama 3.2 3B
PLAN = MemoryPlan(kv_gigabytes=3.0, longest_request=9000)


def _flag(spec: ServerSpec, name: str) -> str:
    return spec.command[spec.command.index(name) + 1]


def test_vllm_never_gets_more_memory_than_we_do(monkeypatch, tmp_path):
    monkeypatch.setattr(servers, "find_vllm", lambda: "vllm")
    ours = warmkv_server("adaptive", "model", CONFIG, PLAN)
    plain, with_ssd = vllm_servers("model", CONFIG, PLAN, tmp_path)

    our_bytes = int(_flag(ours, "--num-blocks")) * 16 * 114688
    pool_bytes = float(_flag(with_ssd, "--kv-offloading-size")) * 2**30
    ssd_bytes = int(_flag(with_ssd, "--kv-cache-memory-bytes")) + pool_bytes
    assert our_bytes == pytest.approx(3e9, rel=0.01)
    assert int(_flag(plain, "--kv-cache-memory-bytes")) == 3e9
    assert ssd_bytes == pytest.approx(3e9, rel=0.01)
    assert json.loads(_flag(with_ssd, "--kv-transfer-config"))


def test_vllm_is_skipped_if_it_is_not_installed(monkeypatch, tmp_path):
    monkeypatch.setattr(servers, "find_vllm", lambda: None)
    assert vllm_servers("model", CONFIG, PLAN, tmp_path) == []


def test_a_server_that_crashes_is_reported(tmp_path):
    with pytest.raises(RuntimeError, match="did not start"):
        with running(ServerSpec("broken", ["false"]), tmp_path):
            pass


def test_compares_all_approaches_with_real_servers(tmp_path, monkeypatch):
    monkeypatch.setattr(servers, "find_vllm", lambda: None)
    monkeypatch.setattr("benchmarks.agent_trace.TOOL_SECONDS", {"search": 0.05})
    save_checkpoint(Llama(tiny_config(vocab_size=256)), tmp_path / "model")
    settings = TraceSettings(8, 3, 40, (50, 90), (5, 20), (2, 6))

    summaries = compare_servers(str(tmp_path / "model"), settings, 0.0004, tmp_path)
    assert list(summaries) == [f"WarmKV {name}" for name in APPROACHES]
    assert all(summary["total_seconds"] > 0 for summary in summaries.values()), summaries
    with pytest.raises(httpx.ConnectError):
        httpx.get(f"http://127.0.0.1:{servers.PORT}/health")
