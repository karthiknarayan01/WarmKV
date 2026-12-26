"""Reuse KV blocks between requests that start with the same tokens."""

import hashlib
from array import array
from collections import OrderedDict

from warmkv.kv.allocator import BlockAllocator


class PrefixCachingAllocator(BlockAllocator):
    """An allocator that remembers what is inside each full block.

    A block nobody owns anymore is not wiped. It stays idle in case a later request needs
    the same tokens. Idle blocks are given away only when there are no free ones left. The
    one that was unused for the longest time goes first.
    """

    def __init__(self, num_blocks: int):
        super().__init__(num_blocks)
        self._block_with: dict[bytes, int] = {}
        self._hash_of: dict[int, bytes] = {}
        self._idle: OrderedDict[int, None] = OrderedDict()

    @property
    def num_available(self) -> int:
        return self._num_free + len(self._idle)

    def find_prefix(self, hashes: list[bytes]) -> list[int]:
        """Return the blocks that match. Stops at the first miss. The caller now owns them."""
        found = []
        for block_hash in hashes:
            if block_hash not in self._block_with:
                break
            found.append(self._block_with[block_hash])
        self.share(found)
        return found

    def remember(self, blocks: list[int], hashes: list[bytes]) -> None:
        """Note the content of these blocks so that `find_prefix` can return them."""
        for block, block_hash in zip(blocks, hashes, strict=False):
            if block not in self._hash_of and block_hash not in self._block_with:
                self._block_with[block_hash] = block
                self._hash_of[block] = block_hash

    def share(self, blocks: list[int]) -> None:
        super().share(blocks)
        for block in blocks:
            self._idle.pop(block, None)

    def _free_up(self, count: int) -> None:
        """Forget the oldest idle blocks until `count` blocks are free."""
        while self._num_free < count:
            block, _ = self._idle.popitem(last=False)
            del self._block_with[self._hash_of.pop(block)]
            super()._recycle(block)

    def _recycle(self, block: int) -> None:
        if block in self._hash_of:
            self._idle[block] = None
        else:
            super()._recycle(block)


def hash_blocks(
    tokens: list[int], block_size: int, known: list[bytes] | None = None
) -> list[bytes]:
    """Return one hash per full block. Pass the hashes you already have to skip that work.

    Each hash also covers everything before the block. The same 16 tokens after a different
    beginning have different keys and values. So they must get a different hash.
    """
    hashes = list(known or [])
    for start in range(len(hashes) * block_size, len(tokens) - block_size + 1, block_size):
        parent = hashes[-1] if hashes else b""
        content = array("q", tokens[start : start + block_size]).tobytes()
        hashes.append(hashlib.sha256(parent + content).digest())
    return hashes
