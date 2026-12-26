import pytest
from conftest import tiny_config
from multi_process import run_processes

from warmkv.model import Llama
from warmkv.parallel.tensor import split_model


def test_two_processes_give_the_same_output_as_one():
    lines = run_processes("tensor_parallel.py", count=2)
    assert sorted(line for line in lines if line.endswith("ok")) == ["rank 0 ok", "rank 1 ok"]


def test_heads_must_divide_evenly():
    class ThreeProcesses:
        def rank(self):
            return 0

        def size(self):
            return 3

    with pytest.raises(ValueError, match="cannot be split evenly"):
        split_model(Llama(tiny_config()), ThreeProcesses())
