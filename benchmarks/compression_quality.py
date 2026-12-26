"""How much worse does the model get when its KV cache was compressed?"""

import math

import mlx.core as mx

from benchmarks.agent_trace import TraceSettings, build_trace
from warmkv.kv.allocator import blocks_needed
from warmkv.kv.paged import PagedKVCache, Span
from warmkv.model import Llama
from warmkv.pause.compress import PackedKV

BLOCK_SIZE = 16


def measure_compression(
    model: Llama, encode, num_texts: int = 8, context: int = 2000, scored: int = 200
) -> dict[str, dict]:
    """Compare the exact cache with 8-bit and 4-bit ones.

    The model reads `context` tokens of real text. Then we compress its cache like a pause
    would do. After that we let it predict the next `scored` tokens of the same text.
    """
    settings = TraceSettings(
        num_agents=num_texts,
        num_turns=1,
        system_prompt_tokens=0,
        first_prompt_tokens=(context + scored,) * 2,
    )
    texts = [turns[0].prompt for turns in build_trace(settings, encode).values()]
    scores = {"exact": [], "8 bits": [], "4 bits": []}
    for text in texts:
        for name, bits in (("exact", None), ("8 bits", 8), ("4 bits", 4)):
            scores[name].append(_score_text(model, text, context, bits))
    return {name: _compare(rows, scores["exact"]) for name, rows in scores.items()}


def _score_text(model, text: list[int], context: int, bits: int | None):
    """Return (loss, best token) for every token after the context."""
    num_blocks = blocks_needed(len(text), BLOCK_SIZE)
    blocks = list(range(num_blocks))
    cache = PagedKVCache(model.config, num_blocks, BLOCK_SIZE, model.norm.weight.dtype)
    for start in range(0, context, 512):
        mx.eval(_run(model, cache, text, blocks, start, min(start + 512, context)))
    if bits:
        packed = PackedKV.pack(cache.copy_out(blocks, 0, context), bits)
        cache.copy_in(packed.unpack(), blocks, start=0)

    logits = model.logits(_run(model, cache, text, blocks, context, len(text) - 1))
    log_probs = logits.astype(mx.float32) - mx.logsumexp(
        logits.astype(mx.float32), axis=-1, keepdims=True
    )
    correct = mx.array(text[context + 1 :])[:, None]
    loss = -mx.take_along_axis(log_probs, correct, axis=-1)[:, 0]
    best = mx.argmax(logits, axis=-1)
    mx.eval(loss, best)
    return loss, best


def _run(model, cache, text: list[int], blocks: list[int], start: int, end: int) -> mx.array:
    attend = cache.for_step([Span(blocks, start, end - start)])
    return model(mx.array(text[start:end]), mx.arange(start, end), attend)


def _compare(rows: list, exact: list) -> dict:
    """Perplexity: lower is better. It is about how many words the model hesitates between."""
    loss = mx.concatenate([loss for loss, _ in rows]).mean().item()
    same = mx.concatenate([a == b for (_, a), (_, b) in zip(rows, exact, strict=True)])
    return {"perplexity": math.exp(loss), "same_best_token": same.mean().item()}
