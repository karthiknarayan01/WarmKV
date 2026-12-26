"""Runs batches through the model."""

import time

import mlx.core as mx

from warmkv.kv.paged import PagedKVCache, Span
from warmkv.model import Llama
from warmkv.sampling import sample
from warmkv.scheduler import ScheduledChunk
from warmkv.sequence import PENDING, Sequence
from warmkv.speculation import check_guesses


class ModelRunner:
    def __init__(self, model: Llama, cache: PagedKVCache):
        self._model = model
        self._cache = cache

    def build(self, batch: list[ScheduledChunk], previous: "ModelStep | None") -> "ModelStep":
        """Describe one model pass. Nothing runs until `ModelStep.start` is called."""
        positions, spans, finishing = [], [], []
        scored_rows, params = [], []
        for chunk in batch:
            count = chunk.count + len(chunk.guesses)
            positions += range(chunk.start, chunk.start + count)
            spans.append(Span(chunk.sequence.blocks, chunk.start, count))
            if chunk.reaches_the_end:
                # The last known token and every guess after it predict one token each.
                first = len(positions) - 1 - len(chunk.guesses)
                scored_rows += range(first, len(positions))
                params += [chunk.sequence.params] * (1 + len(chunk.guesses))
                finishing.append(chunk)

        attend = self._cache.for_step(spans)
        hidden = self._model(_input_tokens(batch, previous), mx.array(positions), attend)
        if not finishing:
            # Only pieces of long prompts. Nothing to pick yet but the cache must fill up.
            return ModelStep(len(positions), [], hidden, self._cache)
        # Scoring the vocabulary is expensive. Only the rows that predict something need it.
        logits = self._model.logits(hidden[mx.array(scored_rows)])
        if any(chunk.guesses for chunk in finishing):
            output = _check_all_guesses(logits, finishing, params)
        else:
            output = sample(logits, params)
        return ModelStep(len(positions), finishing, output, self._cache)


class ModelStep:
    """One model pass and the tokens it will produce."""

    def __init__(
        self,
        num_tokens: int,
        finishing: list[ScheduledChunk],
        output: mx.array,
        cache: PagedKVCache,
    ):
        self.num_tokens = num_tokens
        self.sequences = [chunk.sequence for chunk in finishing]
        self.output = output
        self._num_guesses = [len(chunk.guesses) for chunk in finishing]
        self._cache = cache
        self._started = 0.0
        # Where each new token goes in its sequence.
        self._indexes = [len(sequence.tokens) for sequence in self.sequences]

    def start(self) -> None:
        """Send the work to the GPU and return right away.

        The step before must be done by now. MLX cannot write into an array while a running
        step still reads from it. It would copy the entire KV pool instead.
        """
        self._started = time.perf_counter()
        mx.async_eval(self.output, *self._cache.keys, *self._cache.values)

    def wait(self) -> float:
        """Wait until the step is done. Returns how many seconds it took."""
        mx.synchronize()
        return time.perf_counter() - self._started

    def results(self) -> list[tuple[Sequence, int, list[int], int]]:
        """Return (sequence, index, new tokens, number of guesses). Waits if needed.

        There is one new token plus one for every accepted guess.
        """
        if not self.sequences:
            return []
        rows = iter(self.output.tolist())
        found = []
        for sequence, index, num_guesses in zip(
            self.sequences, self._indexes, self._num_guesses, strict=True
        ):
            candidates = [next(rows) for _ in range(1 + num_guesses)]
            found.append((sequence, index, _keep_accepted(candidates), num_guesses))
        return found


def _check_all_guesses(logits: mx.array, chunks: list[ScheduledChunk], params) -> mx.array:
    """Return a (token, was the guess right) pair for every row."""
    # The last row of a chunk has nothing to check. Any number works as its guess because
    # the token that comes out is a normal sample no matter what was guessed.
    guesses = mx.array([guess for chunk in chunks for guess in [*chunk.guesses, 0]])
    accepted, replacement = check_guesses(logits, guesses, params)
    tokens = mx.where(accepted, guesses, replacement)
    return mx.stack([tokens, accepted.astype(tokens.dtype)], axis=1)


def _keep_accepted(candidates: list) -> list[int]:
    """Keep tokens up to the first wrong guess. Everything after it was built on a mistake."""
    if not isinstance(candidates[0], list):
        return candidates
    tokens = []
    for token, was_right in candidates:
        tokens.append(token)
        if not was_right:
            break
    return tokens


def _input_tokens(batch: list[ScheduledChunk], previous: ModelStep | None) -> mx.array:
    """Collect the input tokens. Fill the pending ones from the step that is still running."""
    tokens, pending_rows, sources = [], [], []
    for chunk in batch:
        tokens += chunk.sequence.tokens[chunk.start : chunk.start + chunk.count]
        if tokens[-1] == PENDING:
            tokens[-1] = 0
            pending_rows.append(len(tokens) - 1)
            sources.append(previous.sequences.index(chunk.sequence))
        tokens += chunk.guesses

    inputs = mx.array(tokens)
    if pending_rows:
        ready_soon = previous.output[mx.array(sources)].astype(inputs.dtype)
        inputs[mx.array(pending_rows)] = ready_soon
    return inputs
