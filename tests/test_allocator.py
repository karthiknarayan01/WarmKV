import pytest

from warmkv.kv.allocator import BlockAllocator, blocks_needed


def test_gives_out_different_blocks():
    allocator = BlockAllocator(4)
    blocks = allocator.allocate(3) + allocator.allocate(1)
    assert sorted(blocks) == [0, 1, 2, 3]
    assert allocator.num_available == 0


def test_too_few_blocks_takes_nothing():
    allocator = BlockAllocator(2)
    assert allocator.allocate(3) is None
    assert allocator.num_available == 2


def test_released_blocks_can_be_used_again():
    allocator = BlockAllocator(2)
    blocks = allocator.allocate(2)
    allocator.release(blocks)
    assert sorted(allocator.allocate(2)) == sorted(blocks)


def test_releasing_twice_is_an_error():
    allocator = BlockAllocator(2)
    blocks = allocator.allocate(1)
    allocator.release(blocks)
    with pytest.raises(ValueError):
        allocator.release(blocks)


@pytest.mark.parametrize("tokens, blocks", [(0, 0), (1, 1), (16, 1), (17, 2)])
def test_blocks_needed(tokens, blocks):
    assert blocks_needed(tokens, block_size=16) == blocks
