# WarmKV

An LLM inference engine for Apple Silicon that is built for agents.

An agent calls a tool and waits. Its KV cache sits in memory and does nothing. When memory runs out many engines throw that cache away. The agent comes back and the model has to read its whole history again.

WarmKV looks at every paused agent and picks the cheapest way to keep its cache:

| Approach | Memory while paused | Cost when the agent returns |
|---|---|---|
| `keep` | all of it | none |
| `compress` | about 28% | a quick unpack and a small loss in precision |
| `ssd` | none | one file read |
| `drop` | none | read the whole history again |
| `adaptive` (default) | depends | picks the best of the others from measured speeds |

## Quick start

```bash
pip install -e .
python -m warmkv.server --model mlx-community/Llama-3.2-3B-Instruct-4bit
```

The server speaks the OpenAI format. Agents add a `session_id` to each request:

```bash
curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hi"}], "session_id": "agent-1"}'
```

## What's inside

- **Batching:** continuous batching, chunked prefill, overlapping steps
- **KV cache:** paged blocks, prefix caching, reads without copies
- **Speed:** 4-bit and 8-bit weights, speculative decoding
- **Scaling out:** tensor, expert and data parallelism, separate prompt and reply workers

## Benchmarks

```bash
python -m benchmarks.run_all --model mlx-community/Llama-3.2-3B-Instruct-4bit
```

This compares all approaches with vLLM on the same agents and the same memory.
