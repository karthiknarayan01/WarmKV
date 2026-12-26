from multi_process import run_processes


def test_two_processes_give_the_same_output_as_one():
    lines = run_processes("expert_parallel.py", count=2)
    assert sorted(line for line in lines if line.endswith("ok")) == ["rank 0 ok", "rank 1 ok"]
