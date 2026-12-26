"""Write KV snapshots to disk and read them back."""

import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

from warmkv.kv.snapshot import KVSnapshot

# numpy does not know every MLX number type. So we save the raw bits.
RAW_TYPES = {2: (mx.uint16, np.uint16), 4: (mx.uint32, np.uint32)}


class RawKV:
    """A snapshot as plain numpy arrays. Other threads can use these safely."""

    def __init__(self, arrays: list[np.ndarray], dtype: mx.Dtype):
        self.arrays = arrays
        self.dtype = dtype

    @property
    def num_bytes(self) -> int:
        return sum(array.nbytes for array in self.arrays)

    @classmethod
    def from_snapshot(cls, snapshot: KVSnapshot) -> "RawKV":
        dtype = snapshot.keys[0].dtype
        raw_type, _ = RAW_TYPES[dtype.size]
        layers = [*snapshot.keys, *snapshot.values]
        return cls([np.asarray(array.view(raw_type)) for array in layers], dtype)

    def to_snapshot(self) -> KVSnapshot:
        layers = [mx.array(array).view(self.dtype) for array in self.arrays]
        half = len(layers) // 2
        return KVSnapshot(layers[:half], layers[half:])


def write_file(path: Path, raw: RawKV) -> None:
    with _open_without_cache(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, "wb") as file:
        for array in raw.arrays:
            file.write(memoryview(array).cast("B"))


def read_file(path: Path, shape: tuple[int, ...], num_arrays: int, dtype: mx.Dtype) -> RawKV:
    """Read `num_arrays` arrays that all have the same shape."""
    _, numpy_type = RAW_TYPES[dtype.size]
    arrays = [np.empty(shape, numpy_type) for _ in range(num_arrays)]
    with _open_without_cache(path, os.O_RDONLY, "rb") as file:
        for array in arrays:
            if file.readinto(memoryview(array).cast("B")) != array.nbytes:
                raise OSError(f"{path} is shorter than expected")
    return RawKV(arrays, dtype)


def _open_without_cache(path: Path, flags: int, mode: str):
    """Open a file and tell macOS not to keep a copy of it in memory.

    Without this our "disk" would really be spare memory. It would look much faster than it
    is and use far more memory than the user allowed.
    """
    descriptor = os.open(path, flags, 0o600)
    if sys.platform == "darwin":
        import fcntl

        fcntl.fcntl(descriptor, fcntl.F_NOCACHE, 1)
    return open(descriptor, mode, buffering=0)
