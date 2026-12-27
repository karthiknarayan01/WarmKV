"""Hands out blocks of KV cache memory and takes them back."""

import numpy as np


class BlockAllocator:
    """Tracks which blocks are free. It never touches the KV data itself.

    A block can have several owners. This happens when requests share the same prefix. The
    block becomes free when the last owner releases it.

    The allocator tries to give each sequence blocks that sit side by side. The model can
    read those in place. Scattered blocks have to be copied together first.
    """

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self._is_free = np.ones(num_blocks, dtype=bool)
        self._num_free = num_blocks
        self._num_owners = [0] * num_blocks

    @property
    def num_available(self) -> int:
        return self._num_free

    def allocate(self, count: int, after: int | None = None) -> list[int] | None:
        """Return `count` blocks. Returns None and takes nothing if there are too few.

        Pass the last block of a sequence as `after` to continue right behind it.
        """
        if count > self.num_available:
            return None
        self._free_up(count)
        blocks = self._take_following(after, count) if after is not None else []
        while len(blocks) < count:
            blocks += self._take_from_largest_gap(count - len(blocks))
        self.share(blocks)
        return blocks

    def allocate_side_by_side(self, count: int) -> list[int] | None:
        """Return `count` blocks that sit side by side. Returns None if no free gap is that big."""
        _, size = self._largest_gap()
        if size < count:
            return None
        blocks = self._take_from_largest_gap(count)
        self.share(blocks)
        return blocks

    def is_shared(self, block: int) -> bool:
        return self._num_owners[block] > 1

    def share(self, blocks: list[int]) -> None:
        """Add one more owner to each block."""
        for block in blocks:
            self._num_owners[block] += 1

    def release(self, blocks: list[int]) -> None:
        """Remove one owner from each block.

        The last block goes first. If blocks are reused later the start of a sequence is
        worth more than its end.
        """
        for block in reversed(blocks):
            if self._num_owners[block] == 0:
                raise ValueError(f"Block {block} is already free")
            self._num_owners[block] -= 1
            if self._num_owners[block] == 0:
                self._recycle(block)

    def _free_up(self, count: int) -> None:
        """Make sure at least `count` blocks are really free. Always true here."""

    def _take_following(self, block: int, count: int) -> list[int]:
        """Take free blocks directly behind `block`. Stops at the first one in use."""
        end = block + 1
        while end < self.num_blocks and end - block <= count and self._is_free[end]:
            end += 1
        return self._take(block + 1, end - block - 1)

    def _take_from_largest_gap(self, count: int) -> list[int]:
        """Take blocks from the middle of the largest gap.

        The middle leaves room on both sides. The sequence before the gap can keep growing
        and so can the new one.
        """
        start, size = self._largest_gap()
        if size <= count:
            return self._take(start, size)
        return self._take(start + (size - count) // 2, count)

    def _largest_gap(self) -> tuple[int, int]:
        """Return the first block and the size of the longest run of free blocks."""
        if self._num_free == 0:
            return 0, 0
        edges = np.flatnonzero(np.diff(self._is_free, prepend=False, append=False))
        starts, ends = edges[::2], edges[1::2]
        largest = int(np.argmax(ends - starts))
        return int(starts[largest]), int(ends[largest] - starts[largest])

    def _take(self, start: int, count: int) -> list[int]:
        self._is_free[start : start + count] = False
        self._num_free -= count
        return list(range(start, start + count))

    def _recycle(self, block: int) -> None:
        self._is_free[block] = True
        self._num_free += 1


def blocks_needed(num_tokens: int, block_size: int) -> int:
    """How many blocks hold `num_tokens` tokens. The last one may be partly empty."""
    return (num_tokens + block_size - 1) // block_size


def are_side_by_side(blocks: list[int]) -> bool:
    return blocks == list(range(blocks[0], blocks[0] + len(blocks)))
