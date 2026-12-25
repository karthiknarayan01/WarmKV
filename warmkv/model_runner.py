"""Runs batches through the model."""

import mlx.core as mx

from warmkv.kv.paged import PagedKVCache, Span
from warmkv.model import Llama
from warmkv.sampling import sample
from warmkv.scheduler import ScheduledChunk
from warmkv.sequence import PENDING, Sequence


class ModelRunner:
    def __init__(self, model: Llama, cache: PagedKVCache):
        self._model = model
        self._cache = cache

    def build(self, batch: list[ScheduledChunk], previous: "ModelStep | None") -> "ModelStep":
        """Describe one model pass. Nothing runs until `ModelStep.start` is called."""
        positions, spans, last_rows, finishing = [], [], [], []
        for chunk in batch:
            positions += range(chunk.start, chunk.start + chunk.count)
            spans.append(Span(chunk.sequence.blocks, chunk.start, chunk.count))
            if chunk.reaches_the_end:
                last_rows.append(len(positions) - 1)
                finishing.append(chunk.sequence)

        attend = self._cache.for_step(spans)
        hidden = self._model(_input_tokens(batch, previous), mx.array(positions), attend)
        if not finishing:
            # Only pieces of long prompts. Nothing to pick yet but the cache must fill up.
            return ModelStep([], hidden, self._cache)
        # Scoring the vocabulary is expensive. Only the last token of a sequence needs it.
        logits = self._model.logits(hidden[mx.array(last_rows)])
        tokens = sample(logits, [sequence.params for sequence in finishing])
        return ModelStep(finishing, tokens, self._cache)


class ModelStep:
    """One model pass and the tokens it will produce."""

    def __init__(self, sequences: list[Sequence], output: mx.array, cache: PagedKVCache):
        self.sequences = sequences
        self.output = output
        self._cache = cache
        # Where each new token goes in its sequence.
        self._indexes = [len(sequence.tokens) for sequence in sequences]

    def start(self) -> None:
        """Send the work to the GPU and return right away.

        The step before must be done by now. MLX cannot write into an array while a running
        step still reads from it. It would copy the entire KV pool instead.
        """
        mx.async_eval(self.output, *self._cache.keys, *self._cache.values)

    def wait(self) -> None:
        mx.synchronize()

    def results(self) -> list[tuple[Sequence, int, int]]:
        """Return (sequence, index, token) for every new token. Waits if needed."""
        if not self.sequences:
            return []
        return list(zip(self.sequences, self._indexes, self.output.tolist(), strict=True))


def _input_tokens(batch: list[ScheduledChunk], previous: ModelStep | None) -> mx.array:
    """Collect the input tokens. Fill the pending ones from the step that is still running."""
    tokens, pending_rows, sources = [], [], []
    for chunk in batch:
        tokens += chunk.sequence.tokens[chunk.start : chunk.start + chunk.count]
        if tokens[-1] == PENDING:
            tokens[-1] = 0
            pending_rows.append(len(tokens) - 1)
            sources.append(previous.sequences.index(chunk.sequence))

    inputs = mx.array(tokens)
    if pending_rows:
        ready_soon = previous.output[mx.array(sources)].astype(inputs.dtype)
        inputs[mx.array(pending_rows)] = ready_soon
    return inputs
