import mlx.core as mx
import pytest

from warmkv.kv.paged import PagedKVCache


@pytest.fixture
def cache(model):
    cache = PagedKVCache(model.config, num_blocks=8, block_size=4, dtype=mx.float16)
    for layer in range(2):
        cache.keys[layer] = mx.random.normal(cache.keys[layer].shape).astype(mx.float16)
        cache.values[layer] = mx.random.normal(cache.values[layer].shape).astype(mx.float16)
    return cache


def test_a_copy_survives_when_its_blocks_are_overwritten(cache):
    saved = cache.copy_out([5, 2, 7], start=2, end=11)
    expected = [mx.array(k) for k in saved.keys]
    for layer in range(2):
        cache.keys[layer][:] = 0

    cache.copy_in(saved, blocks=[1, 6, 3], start=2)
    restored = cache.copy_out([1, 6, 3], start=2, end=11)
    for before, after in zip(expected, restored.keys, strict=True):
        assert mx.array_equal(before, after).item()


def test_a_part_can_be_cut_out(cache):
    whole = cache.copy_out([5, 2, 7], start=0, end=12)
    part = cache.copy_out([5, 2, 7], start=3, end=9)
    assert mx.array_equal(whole.between(3, 9).values[1], part.values[1]).item()
    assert part.num_tokens == 6
    assert part.num_bytes == 2 * 2 * (2 * 6 * 32) * 2  # layers, K and V, numbers, bytes


def test_copying_out_does_not_make_the_next_write_copy_the_pool(model):
    cache = PagedKVCache(model.config, num_blocks=20000, block_size=16, dtype=mx.float16)
    saved = cache.copy_out([1, 2], start=0, end=32)
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    cache.copy_in(saved, blocks=[8, 9], start=0)
    mx.eval(cache.keys, cache.values)
    assert mx.get_peak_memory() - before < cache.keys[0].nbytes / 10
