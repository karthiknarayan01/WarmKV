"""Hands out blocks of KV cache memory and takes them back."""


class BlockAllocator:
    """Tracks which blocks are free. It never touches the KV data itself.

    A block can have several owners. This happens when requests share the same prefix. The
    block becomes free when the last owner releases it.
    """

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        # Taking from the end is cheap. Reversed so block 0 goes out first.
        self._free = list(reversed(range(num_blocks)))
        self._num_owners = [0] * num_blocks

    @property
    def num_available(self) -> int:
        return len(self._free)

    def allocate(self, count: int) -> list[int] | None:
        """Return `count` blocks. Returns None and takes nothing if there are too few."""
        if count > self.num_available:
            return None
        blocks = [self._take() for _ in range(count)]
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

    def _take(self) -> int:
        return self._free.pop()

    def _recycle(self, block: int) -> None:
        self._free.append(block)


def blocks_needed(num_tokens: int, block_size: int) -> int:
    """How many blocks hold `num_tokens` tokens. The last one may be partly empty."""
    return (num_tokens + block_size - 1) // block_size
