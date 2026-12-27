import pytest

from warmkv.kv.allocator import BlockAllocator, are_side_by_side, blocks_needed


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


def test_a_sequence_continues_right_behind_its_last_block():
    allocator = BlockAllocator(16)
    blocks = allocator.allocate(3)
    blocks += allocator.allocate(2, after=blocks[-1])
    assert are_side_by_side(blocks)


def test_small_gaps_are_used_when_nothing_else_is_left():
    allocator = BlockAllocator(6)
    everything = allocator.allocate(6)
    allocator.release([everything[0], everything[2], everything[5]])
    assert sorted(allocator.allocate(3)) == [0, 2, 5]


def test_new_sequences_leave_room_for_others_to_grow():
    allocator = BlockAllocator(40)
    sequences = [allocator.allocate(2, room=8) for _ in range(4)]
    for _ in range(8):
        for blocks in sequences:
            blocks += allocator.allocate(1, after=blocks[-1])
    assert all(are_side_by_side(blocks) for blocks in sequences)
    assert allocator.num_available == 0
