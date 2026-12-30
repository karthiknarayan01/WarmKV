# WarmKV

An LLM inference engine for Apple Silicon, written from scratch in Python, MLX and Metal. It is built for agents that stop to call tools.

While a tool runs, the agent's KV cache sits in memory and does nothing. If it gets thrown away, the model must read the whole history again. WarmKV looks at every waiting agent and picks the cheapest option: keep the cache, compress it, move it to the SSD or drop it.

## Quick start

```bash
pip install -e .
python -m warmkv.server --model mlx-community/Llama-3.2-3B-Instruct-4bit --max-guesses 7 --fit-guesses
```

The server speaks the OpenAI format. An agent adds its own `session_id`:

```bash
curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hi"}], "session_id": "agent-1"}'
```

## What's inside

- **Batching:** continuous batching, chunked prefill, and the CPU prepares the next step while the GPU works
- **KV cache:** paged blocks and prefix caching
- **Attention:** a Metal kernel that handles all replies of a layer in one GPU job
- **Guessing ahead:** speculative decoding that times the machine at startup and only makes guesses that are worth their time
- **Waiting agents:** the choice above, based on speeds measured while the server runs
- **Weights:** 4-bit and 8-bit

[How it works](docs/architecture.md)

## Results

Llama 3.2 3B with 4 bits on an M1 Pro with 32 GB. Each engine has a 3 GB KV cache.

**Waiting agents.** Ten agents with five tool calls each. Their caches don't fit in memory. This is the median time until a returning agent gets its first token, in two runs:

| | Wait |
|---|---|
| WarmKV that always drops the cache | 57 s (one run) |
| **WarmKV** | **9 s and 11 s** |
| vLLM 0.36.0 | 71 s and 59 s |
| vLLM 0.36.0 with SSD offloading | 12 s and 12 s |

vLLM with SSD offloading got another 2.6 GB as a waiting area, as its docs advise. WarmKV also uses some extra memory while it moves data. We did not measure how much.

**Many requests at once.** Small code edits, in reply tokens per second. Each number is the middle of three runs with the best guess setting of that engine:

| Requests | WarmKV | vLLM 0.35.0 |
|---|---|---|
| 1 | 82 | 83 |
| 4 | **136** | 120 |
| 8 | 179 | 172 |
| 16 | 196 | 196 |
| 32 | 207 | **216** |

Code edits are easy to guess. Other text gains less.

```bash
python -m benchmarks.run_all --model mlx-community/Llama-3.2-3B-Instruct-4bit
```
