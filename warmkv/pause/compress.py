"""Approach 3: squeeze the KV cache into fewer bits and keep it in memory."""

import time

import mlx.core as mx

from warmkv.kv.allocator import BlockAllocator, blocks_needed
from warmkv.kv.paged import PagedKVCache
from warmkv.kv.snapshot import KVSnapshot
from warmkv.pause.approach import PauseApproach
from warmkv.pause.costs import PauseCosts
from warmkv.pause.session import KVStash, PausedSession


class CompressInMemory(PauseApproach):
    """Uses about a quarter of the memory with 4 bits. The values come back slightly off."""

    def move_out(self, session: PausedSession) -> None:
        if session.stash:
            # Already compressed and we still need memory. Let the rest go too.
            self.drop(session)
            return
        snapshot = self.take_private_blocks(session)
        if snapshot is None:
            return
        # The compressed form goes back into the same pool. So this approach never uses more
        # memory than the user allowed.
        packed = PackedKV.pack(snapshot, self._config.compress_bits)
        blocks = self._allocator.allocate(blocks_needed(packed.num_slots, self._cache.block_size))
        if len(blocks) * self._cache.block_size >= snapshot.num_tokens:
            # A very short cache does not get any smaller.
            self._allocator.release(blocks)
            self.drop(session)
            return
        self._cache.copy_in(packed.as_snapshot, blocks, start=0)
        session.stash = CompressedStash(packed, blocks, self._cache, self._allocator, self._costs)

    def blocks_after(self, num_tokens: int) -> int:
        """How many blocks `num_tokens` tokens need once they are compressed."""
        head_dim, dtype = self._cache.keys[0].shape[-1], self._cache.keys[0].dtype
        per_token = _numbers_per_token(head_dim, self._config.compress_bits, dtype)
        num_slots = blocks_needed(num_tokens * per_token, head_dim)
        return blocks_needed(num_slots, self._cache.block_size)


class CompressedStash(KVStash):
    """Compressed keys and values that live in blocks of the normal pool."""

    def __init__(
        self,
        packed: "PackedKV",
        blocks: list[int],
        cache: PagedKVCache,
        allocator: BlockAllocator,
        costs: PauseCosts,
    ):
        self.blocks = blocks
        self._costs = costs
        self._num_slots = packed.num_slots
        self._num_tokens = packed.num_tokens
        self._bits = packed.bits
        self._cache = cache
        self._allocator = allocator

    def load(self) -> KVSnapshot:
        started = time.perf_counter()
        raw = self._cache.copy_out(self.blocks, 0, self._num_slots)
        snapshot = PackedKV(raw, self._num_tokens, self._bits).unpack()
        mx.eval(snapshot.keys, snapshot.values)
        self._costs.record_unpack(snapshot.num_bytes, time.perf_counter() - started)
        return snapshot

    def discard(self) -> None:
        self._allocator.release(self.blocks)
        self.blocks = []


class PackedKV:
    """Compressed keys and values that pretend to be normal ones.

    The pool stores one vector of `head_dim` numbers per slot. We take the compressed bits of
    all tokens and cut them into pieces of exactly that size. The pool can hold them without
    knowing what they mean.
    """

    def __init__(self, as_snapshot: KVSnapshot, num_tokens: int, bits: int):
        self.as_snapshot = as_snapshot
        self.num_tokens = num_tokens
        self.bits = bits

    @property
    def num_slots(self) -> int:
        return self.as_snapshot.num_tokens

    @classmethod
    def pack(cls, snapshot: KVSnapshot, bits: int) -> "PackedKV":
        packed = KVSnapshot(
            [_pack_array(keys, bits) for keys in snapshot.keys],
            [_pack_array(values, bits) for values in snapshot.values],
        )
        mx.eval(packed.keys, packed.values)
        return cls(packed, snapshot.num_tokens, bits)

    def unpack(self) -> KVSnapshot:
        return KVSnapshot(
            [_unpack_array(keys, self.num_tokens, self.bits) for keys in self.as_snapshot.keys],
            [_unpack_array(v, self.num_tokens, self.bits) for v in self.as_snapshot.values],
        )


def _pack_array(x: mx.array, bits: int) -> mx.array:
    """Turn (heads, tokens, head_dim) numbers into (heads, fewer slots, head_dim)."""
    num_heads, _, head_dim = x.shape
    small, scales, biases = mx.quantize(x, group_size=_group_size(head_dim), bits=bits)
    # `view` keeps the bits as they are. It only changes how they are labelled.
    pieces = [small.view(x.dtype), scales.astype(x.dtype), biases.astype(x.dtype)]
    flat = mx.concatenate(pieces, axis=-1).reshape(num_heads, -1)
    padding = -flat.shape[1] % head_dim
    return mx.pad(flat, [(0, 0), (0, padding)]).reshape(num_heads, -1, head_dim)


def _unpack_array(packed: mx.array, num_tokens: int, bits: int) -> mx.array:
    num_heads, _, head_dim = packed.shape
    group_size = _group_size(head_dim)
    num_groups = head_dim // group_size
    per_token = _numbers_per_token(head_dim, bits, packed.dtype)
    small_size = per_token - 2 * num_groups

    flat = packed.reshape(num_heads, -1)[:, : num_tokens * per_token]
    rows = flat.reshape(num_heads, num_tokens, per_token)
    small, scales, biases = mx.split(rows, [small_size, small_size + num_groups], axis=-1)
    return mx.dequantize(
        mx.contiguous(small).view(mx.uint32), scales, biases, group_size=group_size, bits=bits
    )


def _numbers_per_token(head_dim: int, bits: int, dtype: mx.Dtype) -> int:
    """How many numbers of the pool's type one compressed token takes up per head."""
    small_size = head_dim * bits // (8 * dtype.size)
    scales_and_biases = 2 * (head_dim // _group_size(head_dim))
    return small_size + scales_and_biases


def _group_size(head_dim: int) -> int:
    """How many numbers share one scale and bias."""
    return min(64, head_dim)
