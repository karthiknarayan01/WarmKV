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
- **KV cache:** paged blocks, prefix caching, attention for all requests in one GPU job
- **Speed:** 4-bit and 8-bit weights, speculative decoding that fits the machine

## Guesses that fit the machine

The GPU computes rows in groups. On an M1 Pro a step with 8 tokens takes 38 ms but one with 9 tokens takes 53 ms. WarmKV times this when it starts. Then it only guesses ahead when the extra tokens are worth the time.

```bash
python -m warmkv.server --model mlx-community/Llama-3.2-3B-Instruct-4bit --max-guesses 7 --fit-guesses
```

## Benchmarks

Reply tokens per second on an M1 Pro with 32 GB. Every request is a small code edit. Both engines get 3 GB of KV memory.

| Requests at once | WarmKV | vLLM 0.35.0 | |
|---|---|---|---|
| 1 | **89** | 83 | 7% faster |
| 4 | **147** | 121 | 22% faster |
| 8 | 173 | **181** | 4% slower |
| 16 | 195 | **208** | 6% slower |
| 32 | 207 | **224** | 8% slower |

Each number is the middle of three runs with the best setting of that engine. We tried vLLM with 0, 3 and 7 guesses and WarmKV with and without guesses. Code edits are easy to guess. Other text gains less.

```bash
python -m benchmarks.run_all --model mlx-community/Llama-3.2-3B-Instruct-4bit
```

This runs all benchmarks. Add `--only guessing-vllm` to get just the table above.
