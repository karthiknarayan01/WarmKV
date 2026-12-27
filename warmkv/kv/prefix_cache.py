"""Reuse KV blocks between requests that start with the same tokens."""

import hashlib
from array import array

from warmkv.kv.allocator import BlockAllocator


class PrefixCachingAllocator(BlockAllocator):
    """An allocator that remembers what is inside each full block.

    A block nobody owns anymore is not wiped. It keeps its content in case a later request
    needs the same tokens. It is forgotten when someone else gets the block.
    """

    def __init__(self, num_blocks: int):
        super().__init__(num_blocks)
        self._block_with: dict[bytes, int] = {}
        self._hash_of: dict[int, bytes] = {}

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

    def release_moved(self, old_blocks: list[int], new_blocks: list[int]) -> None:
        """Release the old blocks. If nobody else has them then remember the new ones instead."""
        self.release(old_blocks)
        for old, new in zip(old_blocks, new_blocks, strict=True):
            if self._num_owners[old] == 0 and old in self._hash_of:
                block_hash = self._hash_of.pop(old)
                self._block_with[block_hash] = new
                self._hash_of[new] = block_hash
                self._last_used[old] = 0

    def _is_worth_keeping(self, block: int) -> bool:
        return block in self._hash_of

    def _forget(self, block: int) -> None:
        if block in self._hash_of:
            del self._block_with[self._hash_of.pop(block)]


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
