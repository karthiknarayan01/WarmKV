"""The inference engine. It runs many requests at once, one step at a time."""

import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass

from warmkv.config import EngineConfig
from warmkv.kv.allocator import BlockAllocator
from warmkv.kv.block_mover import BlockMover
from warmkv.kv.paged import PagedKVCache
from warmkv.kv.prefix_cache import PrefixCachingAllocator
from warmkv.model import Llama
from warmkv.model_runner import ModelRunner, ModelStep
from warmkv.pause.costs import PauseCosts
from warmkv.pause.factory import create_approach
from warmkv.pause.paused_sessions import PausedSessions
from warmkv.sampling import SamplingParams
from warmkv.scheduler import Scheduler
from warmkv.sequence import PENDING, Sequence
from warmkv.step_times import measure_step_times


@dataclass(frozen=True)
class NewToken:
    """A token one request just received."""

    request_id: str
    token: int
    finish_reason: str | None


class Engine:
    def __init__(
        self,
        model: Llama,
        config: EngineConfig | None = None,
        find_tool: Callable[[list[int]], str | None] | None = None,
    ):
        """`find_tool` gets the tokens of a reply and returns the tool the agent will call."""
        self.config = config or EngineConfig()
        self._stop_tokens = set(model.config.eos_token_ids)
        self._allocator = _create_allocator(self.config)
        dtype = model.norm.weight.dtype
        cache = PagedKVCache(model.config, self.config.num_blocks, self.config.block_size, dtype)
        self._costs = PauseCosts()
        approach = create_approach(self.config, cache, self._allocator, self._costs)
        self._sessions = PausedSessions(approach, cache, self._allocator, self._costs)
        self._runner = ModelRunner(model, cache)
        self._mover = BlockMover(cache, self._allocator)
        step_times = _time_steps(self.config, self._runner)
        self._scheduler = Scheduler(
            self.config, self._allocator, self._sessions, self._mover, step_times
        )
        self._find_tool = find_tool
        self._in_flight: ModelStep | None = None
        self.num_accepted_guesses = 0
        self._ids = itertools.count()

    @property
    def has_work(self) -> bool:
        return self._scheduler.has_work or self._in_flight is not None

    def generate(
        self, prompts: list[list[int]], params: SamplingParams | list[SamplingParams]
    ) -> list[list[int]]:
        """Run a list of prompts to the end and return their output tokens."""
        if isinstance(params, SamplingParams):
            params = [params] * len(prompts)
        ids = [self.add_request(prompt, p) for prompt, p in zip(prompts, params, strict=True)]

        outputs = {request_id: [] for request_id in ids}
        while self.has_work:
            for new in self.step():
                outputs[new.request_id].append(new.token)
        return [outputs[request_id] for request_id in ids]

    def add_request(
        self,
        prompt: list[int],
        params: SamplingParams,
        request_id: str | None = None,
        session_id: str | None = None,
        tool_name: str | None = None,
    ) -> str:
        """Queue a request. It joins the batch as soon as there is room.

        Pass a `session_id` for agents. The engine then expects the agent to come back with
        a longer prompt and looks after its KV cache until then.
        """
        if not prompt:
            raise ValueError("The prompt is empty")
        request_id = request_id or f"request-{next(self._ids)}"
        self._scheduler.add(Sequence(request_id, list(prompt), params, session_id, tool_name))
        if session_id:
            self._sessions.note_return(session_id)
        return request_id

    def abort(self, request_id: str) -> None:
        """Stop a request and free its memory. Does nothing if it already finished."""
        sequence = self._scheduler.find(request_id)
        if sequence:
            sequence.finish_reason = "aborted"
            self._scheduler.finish(sequence)

    def step(self) -> list[NewToken]:
        """Move every running request forward and return the tokens that are ready.

        With `overlap_steps` the tokens come from the step before. The work looks like this:

            GPU:  | step 1       | step 2       | step 3
            CPU:  | build step 2 | build step 3 | ...

        A step is built without knowing the tokens of the one before it. That is fine since
        the GPU can feed its own output into the next step.
        """
        previous, self._in_flight = self._in_flight, self._build_next_step()
        if previous:
            seconds = previous.wait()
            self._costs.record_model_step(previous.num_tokens, seconds)
        if self._in_flight:
            self._in_flight.start()
        if not self.config.overlap_steps:
            previous, self._in_flight = self._in_flight, None
        return self._collect(previous) if previous else []

    def stats(self) -> dict[str, int]:
        """Counters that show how well the KV cache is used."""
        return {
            "reused_tokens": self._scheduler.num_reused_tokens,
            "moved_sequences": self._mover.num_moves,
            "preemptions": self._scheduler.num_preemptions,
            "accepted_guesses": self.num_accepted_guesses,
            "paused_sessions": len(self._sessions),
            "available_blocks": self._allocator.num_available,
        }

    def _build_next_step(self) -> ModelStep | None:
        batch = self._scheduler.schedule()
        if not batch:
            if self._scheduler.is_loading:
                # We can only wait for the disk. Rest a moment instead of asking nonstop.
                time.sleep(0.0005)
            return None
        step = self._runner.build(batch, self._in_flight)
        for chunk in batch:
            chunk.sequence.num_computed += chunk.count
            self._remember_full_blocks(chunk.sequence)
        for sequence in step.sequences:
            sequence.tokens.append(PENDING)
        return step

    def _remember_full_blocks(self, sequence: Sequence) -> None:
        """Let later requests reuse this sequence's blocks.

        The blocks may not be written yet. That is fine because any step that reads them
        runs after this one.
        """
        if self.config.prefix_caching:
            num_full = sequence.hash_full_blocks(self.config.block_size)
            self._allocator.remember(sequence.blocks[:num_full], sequence.block_hashes[:num_full])

    def _collect(self, step: ModelStep) -> list[NewToken]:
        """Read the finished tokens and hand them out."""
        new_tokens = []
        for sequence, index, tokens in step.results():
            if sequence.is_finished:
                # We found out too late that it was done and ran it once more. Ignore that.
                continue
            # Accepted guesses already have their keys and values in the cache.
            num_right = len(tokens) - 1
            sequence.num_computed += num_right
            sequence.learn_from(tokens)
            self.num_accepted_guesses += num_right
            new_tokens += self._append_tokens(sequence, index, tokens)
        return new_tokens

    def _append_tokens(self, sequence: Sequence, index: int, tokens: list[int]) -> list[NewToken]:
        """Put tokens in the sequence. The first one replaces the placeholder at `index`."""
        added = []
        for position, token in enumerate(tokens, start=index):
            sequence.tokens[position : position + 1] = [token]
            sequence.finish_reason = self._finish_reason(sequence, position)
            added.append(NewToken(sequence.request_id, token, sequence.finish_reason))
            if sequence.is_finished:
                self._close(sequence, num_tokens=position + 1)
                break
        return added

    def _close(self, sequence: Sequence, num_tokens: int) -> None:
        """Drop anything after the final token and give the memory back."""
        del sequence.tokens[num_tokens:]
        sequence.num_computed = min(sequence.num_computed, num_tokens)
        self._remember_full_blocks(sequence)
        if sequence.session_id:
            if sequence.tool_name is None and self._find_tool:
                sequence.tool_name = self._find_tool(sequence.tokens[sequence.prompt_length :])
            self._sessions.pause(sequence)
        self._scheduler.finish(sequence)

    def _finish_reason(self, sequence: Sequence, index: int) -> str | None:
        """Decide if the token at `index` ends the request."""
        params, token = sequence.params, sequence.tokens[index]
        if token in params.stop_token_ids:
            return "stop"
        if token in self._stop_tokens and not params.ignore_eos:
            return "stop"
        if index + 1 - sequence.prompt_length >= params.max_tokens:
            return "length"
        return None


def _time_steps(config: EngineConfig, runner: ModelRunner) -> list[float] | None:
    if config.max_guesses and config.fit_guesses:
        return measure_step_times(runner, config.num_blocks, config.block_size)
    return None


def _create_allocator(config: EngineConfig) -> BlockAllocator:
    if config.prefix_caching:
        return PrefixCachingAllocator(config.num_blocks)
    return BlockAllocator(config.num_blocks)
