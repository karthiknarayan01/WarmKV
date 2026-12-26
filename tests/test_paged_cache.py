import mlx.core as mx
import pytest

from warmkv.kv.paged import PagedKVCache, Span
from warmkv.model.attention import NoCache

LONG = [5, 17, 42, 8, 23, 61, 2, 90, 11]
SHORT = [3, 3, 70]


@pytest.fixture
def cache(model):
    return PagedKVCache(model.config, num_blocks=8, block_size=4, dtype=mx.float32)


def test_scattered_blocks_give_the_same_result(model, cache):
    hidden = _run(model, cache, [(LONG, Span(blocks=[6, 1, 4], start=0, count=9))])
    assert mx.allclose(hidden, _reference(model, LONG), atol=1e-5).item()


def test_side_by_side_blocks_are_read_in_place(model, cache):
    assert cache.read_slots([2, 3, 4], num_tokens=9) == slice(8, 17)
    hidden = _run(model, cache, [(LONG, Span(blocks=[2, 3, 4], start=0, count=9))])
    assert mx.allclose(hidden, _reference(model, LONG), atol=1e-5).item()


def test_sequences_in_one_batch_do_not_see_each_other(model, cache):
    batch = [(LONG, Span([6, 1, 4], 0, 9)), (SHORT, Span([2], 0, 3))]
    hidden = _run(model, cache, batch)
    assert mx.allclose(hidden[:9], _reference(model, LONG), atol=1e-5).item()
    assert mx.allclose(hidden[9:], _reference(model, SHORT), atol=1e-5).item()


def test_one_pass_can_mix_a_new_prompt_and_a_single_token(model, cache):
    _run(model, cache, [(LONG, Span([6, 1, 4], 0, 8))])
    hidden = _run(model, cache, [(LONG, Span([6, 1, 4], 8, 1)), (SHORT, Span([2], 0, 3))])
    assert mx.allclose(hidden[:1], _reference(model, LONG)[8:], atol=1e-5).item()
    assert mx.allclose(hidden[1:], _reference(model, SHORT), atol=1e-5).item()


def _run(model, cache, batch: list[tuple[list[int], Span]]) -> mx.array:
    tokens, positions = [], []
    for sequence, span in batch:
        tokens += sequence[span.start : span.start + span.count]
        positions += range(span.start, span.start + span.count)
    spans = [span for _, span in batch]
    hidden = model(mx.array(tokens), mx.array(positions), cache.for_step(spans))
    mx.eval(hidden)
    return hidden


def _reference(model, tokens: list[int]) -> mx.array:
    return model(mx.array(tokens), mx.arange(len(tokens)), NoCache())
