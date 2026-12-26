import pytest

from benchmarks.compression_quality import measure_compression


def test_more_bits_stay_closer_to_the_exact_cache(model):
    results = measure_compression(
        model, lambda text: [byte % 97 for byte in text.encode()], 2, context=300, scored=60
    )
    exact, eight, four = results["exact"], results["8 bits"], results["4 bits"]
    assert exact["same_best_token"] == 1
    assert eight["same_best_token"] >= four["same_best_token"]
    assert eight["perplexity"] == pytest.approx(exact["perplexity"], rel=0.02)
