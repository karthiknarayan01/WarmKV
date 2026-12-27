"""Keep the blocks of each sequence side by side.

The model can read such blocks in place. Scattered blocks have to be copied together in every
layer of every step. This happens a lot because requests that start with the same words share
their first blocks:

    A owns   [0 1 2 3 4]
    B owns   [0 1] and [8 9]        shares two blocks with A

    B moves to [7 8 9 10]           copies two blocks once and can then read in place
"""

from warmkv.kv.allocator import BlockAllocator, are_side_by_side
from warmkv.kv.paged import PagedKVCache
from warmkv.sequence import Sequence


class BlockMover:
    def __init__(self, cache: PagedKVCache, allocator: BlockAllocator):
        self._cache = cache
        self._allocator = allocator
        self.num_moves = 0

    def tidy(self, sequence: Sequence, room: int = 0) -> None:
        """Move the sequence to one stretch of blocks if it is scattered.

        `room` is how many more blocks it may need later. The stretch can hold prompts that
        nobody uses right now. The oldest ones go first. The sequence stays where it is if
        blocks in use leave no stretch that is long enough.
        """
        old_blocks = sequence.blocks
        if not old_blocks or are_side_by_side(old_blocks):
            return
        new_blocks = self._allocator.allocate_side_by_side(len(old_blocks), room)
        if new_blocks is None:
            return
        if sequence.num_computed:
            snapshot = self._cache.copy_out(old_blocks, 0, sequence.num_computed)
            self._cache.copy_in(snapshot, new_blocks, 0)
        sequence.blocks = new_blocks
        self._allocator.release_moved(old_blocks, new_blocks)
        self.num_moves += 1
