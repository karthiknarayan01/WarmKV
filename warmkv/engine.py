"""The inference engine. It runs many requests at once, one step at a time."""

import itertools
from dataclasses import dataclass

from warmkv.config import EngineConfig
from warmkv.kv.allocator import BlockAllocator
from warmkv.kv.paged import PagedKVCache
from warmkv.kv.prefix_cache import PrefixCachingAllocator
from warmkv.model import Llama
from warmkv.model_runner import ModelRunner, ModelStep
from warmkv.sampling import SamplingParams
from warmkv.scheduler import Scheduler
from warmkv.sequence import PENDING, Sequence


@dataclass(frozen=True)
class NewToken:
    """A token one request just received."""

    request_id: str
    token: int
    finish_reason: str | None


class Engine:
    def __init__(self, model: Llama, config: EngineConfig | None = None):
        self.config = config or EngineConfig()
        self._stop_tokens = set(model.config.eos_token_ids)
        self._allocator = _create_allocator(self.config)
        self._scheduler = Scheduler(self.config, self._allocator)
        dtype = model.norm.weight.dtype
        cache = PagedKVCache(model.config, self.config.num_blocks, self.config.block_size, dtype)
        self._runner = ModelRunner(model, cache)
        self._in_flight: ModelStep | None = None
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
        self, prompt: list[int], params: SamplingParams, request_id: str | None = None
    ) -> str:
        """Queue a request. It joins the batch as soon as there is room."""
        if not prompt:
            raise ValueError("The prompt is empty")
        request_id = request_id or f"request-{next(self._ids)}"
        self._scheduler.add(Sequence(request_id, list(prompt), params))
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
            previous.wait()
        if self._in_flight:
            self._in_flight.start()
        if not self.config.overlap_steps:
            previous, self._in_flight = self._in_flight, None
        return self._collect(previous) if previous else []

    def _build_next_step(self) -> ModelStep | None:
        batch = self._scheduler.schedule()
        if not batch:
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
        """Read the finished tokens and replace the placeholders with them."""
        new_tokens = []
        for sequence, index, token in step.results():
            if sequence.is_finished:
                # We found out too late that it was done and ran it once more. Ignore that.
                continue
            sequence.tokens[index] = token
            sequence.finish_reason = self._finish_reason(sequence, index)
            if sequence.is_finished:
                del sequence.tokens[index + 1 :]
                self._remember_full_blocks(sequence)
                self._scheduler.finish(sequence)
            new_tokens.append(NewToken(sequence.request_id, token, sequence.finish_reason))
        return new_tokens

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


def _create_allocator(config: EngineConfig) -> BlockAllocator:
    if config.prefix_caching:
        return PrefixCachingAllocator(config.num_blocks)
    return BlockAllocator(config.num_blocks)
