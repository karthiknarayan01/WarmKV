import time

import mlx.core as mx
import pytest

from warmkv.config import EngineConfig
from warmkv.kv.allocator import BlockAllocator
from warmkv.kv.paged import PagedKVCache
from warmkv.pause.adaptive import Adaptive
from warmkv.pause.compress import CompressedStash
from warmkv.pause.costs import PauseCosts
from warmkv.pause.session import PausedSession
from warmkv.pause.ssd import SsdStash


class FixedCosts(PauseCosts):
    """Costs we choose ourselves. All of them are in seconds."""

    def __init__(self, drop=1.0, load=1.0, save=0.0, unpack=1.0, tool=10.0):
        super().__init__()
        self.seconds_to_read_again = lambda tokens: drop
        self.seconds_to_load = lambda num_bytes: load
        self.seconds_to_save = lambda num_bytes: save
        self.seconds_to_unpack = lambda num_bytes: unpack
        self._any_tool_seconds.add(tool)


class Setup:
    def __init__(self, model, costs: PauseCosts, **settings):
        self.allocator = BlockAllocator(100)
        self.costs = costs
        config = EngineConfig(num_blocks=100, block_size=4, **settings)
        cache = PagedKVCache(model.config, 100, 4, mx.float16)
        self.approach = Adaptive(config, cache, self.allocator, costs)

    def pause(self, name: str, num_blocks: int, tool_name: str | None = None) -> PausedSession:
        tokens = list(range(num_blocks * 4))
        blocks = self.allocator.allocate(num_blocks)
        return PausedSession(name, tokens, blocks, time.monotonic(), tool_name)


@pytest.mark.parametrize(
    "costs, expected",
    [
        (dict(drop=0.001), type(None)),
        (dict(load=0.001), SsdStash),
        (dict(unpack=0.001), CompressedStash),
    ],
)
def test_takes_the_cheapest_option(model, costs, expected):
    setup = Setup(model, FixedCosts(**costs))
    session = setup.pause("agent", num_blocks=40)
    setup.approach.make_room([session], num_blocks=70)
    assert isinstance(session.stash, expected)
    assert setup.allocator.num_available >= 70


def test_a_short_pause_makes_the_disk_less_attractive(model):
    # The file takes 5 seconds to write but the tool is done after 1.
    setup = Setup(model, FixedCosts(drop=2, load=0.5, save=5, unpack=99, tool=1))
    session = setup.pause("agent", num_blocks=40)
    setup.approach.move_out(session)
    assert session.stash is None and session.tokens == []


def test_moves_the_agent_that_stays_away_the_longest(model):
    costs = FixedCosts(tool=1)
    costs.record_tool("run_tests", 600)
    setup = Setup(model, costs)
    quick = setup.pause("quick", 20, "search")
    slow = setup.pause("slow", 20, "run_tests")

    setup.approach.make_room([quick, slow], num_blocks=70)
    assert len(quick.blocks) == 20
    assert len(slow.blocks) < 20


def test_a_compressed_agent_moves_to_disk_if_memory_is_still_short(model):
    setup = Setup(model, FixedCosts(drop=5, load=1, unpack=0.001))
    session = setup.pause("agent", num_blocks=40)
    setup.approach.make_room([session], num_blocks=70)
    assert isinstance(session.stash, CompressedStash)
    setup.approach.make_room([session], num_blocks=100)
    assert isinstance(session.stash, SsdStash)
    assert setup.allocator.num_available == 100


def test_compression_can_be_turned_off(model):
    setup = Setup(model, FixedCosts(unpack=0.001), adaptive_may_compress=False)
    session = setup.pause("agent", num_blocks=40)
    setup.approach.make_room([session], num_blocks=70)
    assert not isinstance(session.stash, CompressedStash)
