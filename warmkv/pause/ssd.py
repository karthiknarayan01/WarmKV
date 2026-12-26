"""Approach 4: save the KV cache to the SSD."""

import tempfile
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from warmkv.config import EngineConfig
from warmkv.kv.allocator import BlockAllocator
from warmkv.kv.disk import RawKV, read_file, write_file
from warmkv.kv.paged import PagedKVCache
from warmkv.kv.snapshot import KVSnapshot
from warmkv.pause.approach import PauseApproach
from warmkv.pause.costs import PauseCosts
from warmkv.pause.session import KVStash, PausedSession

# Data waits in memory until it is written. This keeps a slow disk from filling the memory.
MOST_PENDING_WRITES = 2


class SaveToSsd(PauseApproach):
    """Uses no memory and nothing is lost. The agent waits for one file to be read.

    A Mac has a single memory that the CPU and the GPU share. Moving the cache to "CPU memory"
    would free nothing. So the SSD is the next place to go.
    """

    def __init__(
        self,
        config: EngineConfig,
        cache: PagedKVCache,
        allocator: BlockAllocator,
        costs: PauseCosts,
    ):
        super().__init__(config, cache, allocator, costs)
        # The folder deletes itself when the engine goes away.
        self._folder = tempfile.TemporaryDirectory(prefix="warmkv-", dir=config.ssd_folder)
        # One thread keeps reads and writes in order. A read can never overtake its write.
        self._disk_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ssd")
        self._stashes: list[SsdStash] = []
        self._num_files = 0

    def move_out(self, session: PausedSession) -> None:
        if session.stash:
            return  # Already on disk.
        snapshot = self.take_private_blocks(session)
        if snapshot:
            session.stash = self.save(snapshot)

    def save(self, snapshot: KVSnapshot) -> "SsdStash":
        self._wait_for_slow_disk()
        raw = RawKV.from_snapshot(snapshot)
        self._delete_oldest_until_it_fits(raw.num_bytes)
        self._num_files += 1
        path = Path(self._folder.name) / f"{self._num_files}.kv"
        stash = SsdStash(raw, path, self._disk_thread, self._costs)
        self._stashes.append(stash)
        return stash

    def _wait_for_slow_disk(self) -> None:
        pending = [stash for stash in self._stashes if stash.is_being_written]
        if len(pending) >= MOST_PENDING_WRITES:
            pending[0].wait_until_written()

    def _delete_oldest_until_it_fits(self, num_bytes: int) -> None:
        limit = self._config.ssd_limit_gb * 1e9
        self._stashes = [stash for stash in self._stashes if not stash.is_lost]
        while self._stashes and self._used_bytes() + num_bytes > limit:
            self._stashes.pop(0).discard()

    def _used_bytes(self) -> int:
        return sum(stash.num_bytes for stash in self._stashes)


class SsdStash(KVStash):
    """Keys and values in one file."""

    def __init__(self, raw: RawKV, path: Path, disk_thread: ThreadPoolExecutor, costs: PauseCosts):
        self.num_bytes = raw.num_bytes
        self.is_lost = False
        self._path = path
        self._shape = raw.arrays[0].shape
        self._num_arrays = len(raw.arrays)
        self._dtype = raw.dtype
        self._disk_thread = disk_thread
        self._costs = costs
        self._write: Future = disk_thread.submit(self._write_file, raw)
        self._read: Future | None = None
        self._loaded: KVSnapshot | None = None

    @property
    def is_being_written(self) -> bool:
        return not self._write.done()

    def wait_until_written(self) -> None:
        self._write.exception()

    def start_loading(self) -> None:
        if self._read is None and not self.is_lost:
            self._read = self._disk_thread.submit(self._read_file)

    def is_ready(self) -> bool:
        return self.is_lost or (self._read is not None and self._read.done())

    def load(self) -> KVSnapshot | None:
        """Return the data. Returns None if the file is gone or the disk failed."""
        self.start_loading()
        if self.is_lost or self._write.exception() or self._read.exception():
            return None
        if self._loaded is None:
            self._loaded = self._read.result().to_snapshot()
        return self._loaded

    def discard(self) -> None:
        self.is_lost = True
        self._read = self._loaded = None
        self._disk_thread.submit(self._path.unlink, missing_ok=True)

    # These two run in the disk thread.

    def _write_file(self, raw: RawKV) -> None:
        started = time.perf_counter()
        write_file(self._path, raw)
        self._costs.record_save(self.num_bytes, time.perf_counter() - started)

    def _read_file(self) -> RawKV:
        started = time.perf_counter()
        raw = read_file(self._path, self._shape, self._num_arrays, self._dtype)
        self._costs.record_load(self.num_bytes, time.perf_counter() - started)
        return raw
