"""Runs one batch through the model."""

import mlx.core as mx

from warmkv.kv.paged import PagedKVCache, Span
from warmkv.model import Llama
from warmkv.sampling import sample
from warmkv.scheduler import ScheduledChunk


class ModelRunner:
    def __init__(self, model: Llama, cache: PagedKVCache):
        self._model = model
        self._cache = cache

    def run(self, batch: list[ScheduledChunk]) -> list[int]:
        """Return the next token for every chunk that reaches the end of its sequence."""
        tokens, positions, spans, last_rows = [], [], [], []
        for chunk in batch:
            end = chunk.start + chunk.count
            tokens += chunk.sequence.tokens[chunk.start : end]
            positions += range(chunk.start, end)
            spans.append(Span(chunk.sequence.blocks, chunk.start, chunk.count))
            if chunk.reaches_the_end:
                last_rows.append(len(tokens) - 1)

        attend = self._cache.for_step(spans)
        hidden = self._model(mx.array(tokens), mx.array(positions), attend)
        if not last_rows:
            # Only pieces of long prompts. Nothing to pick yet but the cache must fill up.
            mx.eval(hidden)
            return []
        # Scoring the vocabulary is expensive. Only the last token of a sequence needs it.
        logits = self._model.logits(hidden[mx.array(last_rows)])
        params = [chunk.sequence.params for chunk in batch if chunk.reaches_the_end]
        return sample(logits, params).tolist()
