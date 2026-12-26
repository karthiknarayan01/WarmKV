from benchmarks.techniques import TECHNIQUES, measure_guessing, measure_techniques


def _encode(text: str) -> list[int]:
    return [byte % 97 for byte in text.encode()]


def test_measures_every_technique(model):
    results = measure_techniques(model, _encode, num_requests=2)
    assert list(results) == ["One request at a time", *(name for name, _ in TECHNIQUES)]
    for row in results.values():
        assert row["reply_tokens_per_second"] > 0
        assert 0 < row["mean_first_wait"]
        assert row["longest_gap"] > 0


def test_measures_guessing(model):
    results = measure_guessing(model, lambda messages: _encode(messages[0]["content"]))
    assert len(results) == 2
