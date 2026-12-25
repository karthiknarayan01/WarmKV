"""The inference engine. It runs many requests at once, one step at a time."""

import itertools
from dataclasses import dataclass

from warmkv.config import EngineConfig
from warmkv.kv.allocator import BlockAllocator
from warmkv.kv.paged import PagedKVCache
from warmkv.model import Llama
from warmkv.model_runner import ModelRunner
from warmkv.sampling import SamplingParams
from warmkv.scheduler import Scheduler
from warmkv.sequence import Sequence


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
        self._allocator = BlockAllocator(self.config.num_blocks)
        self._scheduler = Scheduler(self.config, self._allocator)
        dtype = model.norm.weight.dtype
        cache = PagedKVCache(model.config, self.config.num_blocks, self.config.block_size, dtype)
        self._runner = ModelRunner(model, cache)
        self._ids = itertools.count()

    @property
    def has_work(self) -> bool:
        return self._scheduler.has_work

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

    def step(self) -> list[NewToken]:
        """Run the model once and return the tokens it produced."""
        batch = self._scheduler.schedule()
        if not batch:
            return []
        tokens = self._runner.run(batch)

        at_the_end = [chunk.sequence for chunk in batch if chunk.reaches_the_end]
        for chunk in batch:
            chunk.sequence.num_computed += chunk.count
        return [self._record(s, token) for s, token in zip(at_the_end, tokens, strict=True)]

    def _record(self, sequence: Sequence, token: int) -> NewToken:
        sequence.tokens.append(token)
        sequence.finish_reason = self._finish_reason(sequence)
        if sequence.is_finished:
            self._scheduler.finish(sequence)
        return NewToken(sequence.request_id, token, sequence.finish_reason)

    def _finish_reason(self, sequence: Sequence) -> str | None:
        params, token = sequence.params, sequence.tokens[-1]
        if token in params.stop_token_ids:
            return "stop"
        if token in self._stop_tokens and not params.ignore_eos:
            return "stop"
        if sequence.num_generated >= params.max_tokens:
            return "length"
        return None
