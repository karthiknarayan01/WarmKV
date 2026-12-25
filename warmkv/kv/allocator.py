"""Hands out blocks of KV cache memory and takes them back."""


class BlockAllocator:
    """Tracks which blocks are free. It never touches the KV data itself."""

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        # Taking from the end is cheap. Reversed so block 0 goes out first.
        self._free = list(reversed(range(num_blocks)))
        self._is_used = [False] * num_blocks

    @property
    def num_available(self) -> int:
        return len(self._free)

    def allocate(self, count: int) -> list[int] | None:
        """Return `count` blocks. Returns None and takes nothing if there are too few."""
        if count > self.num_available:
            return None
        blocks = [self._free.pop() for _ in range(count)]
        for block in blocks:
            self._is_used[block] = True
        return blocks

    def release(self, blocks: list[int]) -> None:
        for block in blocks:
            if not self._is_used[block]:
                raise ValueError(f"Block {block} is already free")
            self._is_used[block] = False
            self._free.append(block)


def blocks_needed(num_tokens: int, block_size: int) -> int:
    """How many blocks hold `num_tokens` tokens. The last one may be partly empty."""
    return (num_tokens + block_size - 1) // block_size
