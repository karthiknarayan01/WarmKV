"""Hands out blocks of KV cache memory and takes them back."""

import numpy as np


class BlockAllocator:
    """Tracks who uses which block. It never touches the KV data itself.

    A block can have several owners. This happens when requests share the same prefix. The
    block becomes available when the last owner releases it.

    The model can read blocks in place if they sit side by side. Scattered blocks have to be
    copied together first. So each sequence gets one stretch of blocks and some room behind it
    to grow. If there is a choice we take the stretch that nobody needed for the longest time.
    """

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self.num_available = num_blocks
        self._num_owners = np.zeros(num_blocks, dtype=np.int64)
        # A counter value from when each block was last useful. 0 means it holds nothing.
        self._last_used = np.zeros(num_blocks, dtype=np.int64)
        self._clock = 0

    def allocate(self, count: int, after: int | None = None, room: int = 0) -> list[int] | None:
        """Return `count` blocks. Returns None and takes nothing if there are too few.

        Pass the last block of a sequence as `after` to continue right behind it. A new
        sequence can say with `room` how many more blocks it may need later.
        """
        if count > self.num_available:
            return None
        blocks = self._take_following(after, count) if after is not None else []
        missing = count - len(blocks)
        if missing:
            stretch = self.allocate_side_by_side(missing, room if after is None else 0)
            blocks += stretch or self._take(self._longest_unused(missing))
        return blocks

    def allocate_side_by_side(self, count: int, room: int = 0) -> list[int] | None:
        """Return `count` blocks in one stretch. Returns None if there is no such stretch."""
        for size in (count + room, count):
            start = self._find_stretch(size)
            if start is not None:
                # The room is not taken. It only looks useful so that others avoid it.
                self._last_used[start + count : start + size] = self._tick()
                return self._take(range(start, start + count))
        return None

    def is_shared(self, block: int) -> bool:
        return bool(self._num_owners[block] > 1)

    def share(self, blocks: list[int]) -> None:
        """Add one more owner to each block."""
        for block in blocks:
            if self._num_owners[block] == 0:
                self.num_available -= 1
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
                self.num_available += 1
                self._last_used[block] = self._tick() if self._is_worth_keeping(block) else 0

    def release_moved(self, old_blocks: list[int], new_blocks: list[int]) -> None:
        """Release blocks whose content was copied to `new_blocks`."""
        self.release(old_blocks)

    def _take_following(self, block: int, count: int) -> list[int]:
        """Take available blocks directly behind `block`. Stops at the first one in use."""
        behind = self._num_owners[block + 1 : block + 1 + count]
        in_use = np.flatnonzero(behind)
        num_free = int(in_use[0]) if len(in_use) else len(behind)
        return self._take(range(block + 1, block + 1 + num_free))

    def _find_stretch(self, size: int) -> int | None:
        """Return the start of the available stretch that was useful the longest time ago."""
        if size > self.num_blocks:
            return None
        in_use = np.iinfo(np.int64).max
        last_used = np.where(self._num_owners > 0, in_use, self._last_used)
        # A stretch counts as useful as its most useful block.
        newest = np.lib.stride_tricks.sliding_window_view(last_used, size).max(axis=1)
        start = int(np.argmin(newest))
        return None if newest[start] == in_use else start

    def _longest_unused(self, count: int) -> list[int]:
        available = np.flatnonzero(self._num_owners == 0)
        oldest_first = np.argsort(self._last_used[available], kind="stable")
        return available[oldest_first[:count]].tolist()

    def _take(self, blocks) -> list[int]:
        blocks = list(blocks)
        for block in blocks:
            self._forget(block)
        self.share(blocks)
        return blocks

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def _is_worth_keeping(self, block: int) -> bool:
        """Can the content of this block be used again after everyone released it?"""
        return False

    def _forget(self, block: int) -> None:
        """The content of this block is about to be overwritten."""


def blocks_needed(num_tokens: int, block_size: int) -> int:
    """How many blocks hold `num_tokens` tokens. The last one may be partly empty."""
    return (num_tokens + block_size - 1) // block_size


def are_side_by_side(blocks: list[int]) -> bool:
    return blocks == list(range(blocks[0], blocks[0] + len(blocks)))
