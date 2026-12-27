import mlx.core as mx
import pytest

from warmkv.kv import paged
from warmkv.kv.paged import PagedKVCache, SingleAttention, Span
from warmkv.kv.shared_attention import SharedAttention, is_available

# Two replies and one reply with two guesses. No sequence has its blocks side by side.
SPANS = [Span([3, 0], start=5, count=1), Span([7, 2, 9], start=8, count=3), Span([5], 0, 1)]


def test_every_row_knows_its_blocks_and_how_many_tokens_it_can_see():
    blocks, first_block, num_tokens = SharedAttention(SPANS, block_size=4)._table
    # The zeros at the end only fill the arrays up to 8 numbers.
    assert blocks.tolist() == [3, 0, 7, 2, 9, 5, 0, 0]
    assert first_block.tolist() == [0, 2, 2, 2, 5, 0, 0, 0]
    assert num_tokens.tolist() == [6, 9, 10, 11, 1, 0, 0, 0]


def test_long_prompts_do_not_join_the_shared_job(model, monkeypatch):
    monkeypatch.setattr(paged, "is_available", lambda: True)
    cache = PagedKVCache(model.config, num_blocks=20, block_size=4, dtype=mx.float32)
    prompt = Span(list(range(10, 15)), start=0, count=20)
    parts = paged._split_into_parts(cache, [*SPANS, prompt])
    assert [type(part) for part in parts] == [SharedAttention, SingleAttention]
    assert [part.num_rows for part in parts] == [5, 20]


@pytest.mark.skipif(not is_available(), reason="Needs a Mac with a GPU")
@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
@pytest.mark.parametrize("num_tokens", [1, 31, 33, 700, 3000])
def test_gives_the_same_result_as_mlx(dtype, num_tokens):
    mx.random.seed(0)
    num_blocks = 400
    keys = mx.random.normal((8, num_blocks * 16, 128)).astype(dtype)
    values = mx.random.normal((8, num_blocks * 16, 128)).astype(dtype)
    blocks = mx.random.permutation(num_blocks).tolist()
    spans = [
        Span(blocks[:200], start=num_tokens - 1, count=1),
        Span(blocks[200:], start=max(0, num_tokens - 4), count=4),
    ]
    q = mx.random.normal((5, 24, 128)).astype(dtype)
    shared = SharedAttention(spans, block_size=16)(q, keys, values)

    class Cache:
        block_size = 16
        slots = PagedKVCache.slots
        read_slots = PagedKVCache.read_slots

    first = SingleAttention(Cache(), spans[0])(q[:1], keys, values)
    second = SingleAttention(Cache(), spans[1])(q[1:], keys, values)
    assert mx.allclose(shared, mx.concatenate([first, second]), atol=5e-3).item()
