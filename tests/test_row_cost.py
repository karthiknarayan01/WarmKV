from benchmarks.report import write_report
from benchmarks.row_cost import measure_row_cost


def test_measures_every_number_of_rows(model):
    seconds = measure_row_cost(model, rounds=1, context=20)
    assert list(seconds) == [str(rows) for rows in range(1, 33)]
    assert all(value > 0 for value in seconds.values())


def test_report_shows_the_jump_between_two_groups(tmp_path):
    results = {
        "machine": {"chip": "M1", "memory_gigabytes": 32, "date": "-", "mlx": "1", "vllm": None},
        "settings": {"model": "tiny", "kv_gigabytes": 1},
        "rows": {"8": 0.020, "9": 0.030},
    }
    write_report(results, tmp_path / "report.md")
    report = (tmp_path / "report.md").read_text()
    assert "| 8 | 20.0 ms | 2.50 ms |" in report
    assert "| 9 | 30.0 ms | 3.33 ms |" in report
