"""Creates the approach that the user picked."""

from warmkv.config import EngineConfig
from warmkv.kv.allocator import BlockAllocator
from warmkv.kv.paged import PagedKVCache
from warmkv.pause.adaptive import Adaptive
from warmkv.pause.approach import PauseApproach
from warmkv.pause.compress import CompressInMemory
from warmkv.pause.costs import PauseCosts
from warmkv.pause.drop import Drop
from warmkv.pause.keep import KeepInMemory
from warmkv.pause.ssd import SaveToSsd

APPROACHES: dict[str, type[PauseApproach]] = {
    "keep": KeepInMemory,
    "drop": Drop,
    "compress": CompressInMemory,
    "ssd": SaveToSsd,
    "adaptive": Adaptive,
}


def create_approach(
    config: EngineConfig, cache: PagedKVCache, allocator: BlockAllocator, costs: PauseCosts
) -> PauseApproach:
    if config.pause_approach not in APPROACHES:
        known = ", ".join(APPROACHES)
        raise ValueError(f"Unknown pause approach {config.pause_approach!r}. Pick from: {known}")
    return APPROACHES[config.pause_approach](config, cache, allocator, costs)
