# How WarmKV works

This document starts with the process and its memory. Then it follows one request through the engine.

## 1. Words we use

- **Token:** a piece of text, about three quarters of a word. The model reads and writes tokens.
- **Keys and values (KV):** numbers the model computes for each token it reads. It needs them again for every later token. For Llama 3.2 3B they take about 115 KB per token.
- **KV cache:** the memory that holds them.
- **Step:** one run of the model on the GPU. It can handle tokens from many requests.
- **Row:** one token in a step.

## 2. One process, three threads

```
 clients
    |  HTTP
    v
+-------------------------- server process ---------------------------+
|                                                                     |
|  web thread            engine thread               disk thread      |
|  server/app.py         engine.py                   pause/ssd.py     |
|                                                                     |
|  reads requests  --->  plans a step                writes caches    |
|  sends tokens    <---  starts it on the GPU  <-->  reads them back  |
|                                                                     |
+---------------------------------------------------------------------+
                Figure 1: threads and who talks to whom
```

- The **web thread** never calls the engine. A step would block all other connections. It leaves a message and the engine reads it between two steps.
- The **engine thread** owns the model, the KV cache and all requests. So none of them needs a lock.
- The **disk thread** does all reads and writes in order. A read can never overtake its own write.

## 3. Memory

A Mac has one memory for the CPU and the GPU. It holds the weights and the KV pool. The pool is reserved at the start and cut into blocks of 16 tokens.

```
 pool:       | block 0 | block 1 | block 2 | block 3 | block 4 | ...
 request A:      ^                              ^          ^
                 1st                           2nd        3rd

                Figure 2: the blocks of a request can be anywhere
```

Token 20 of request A is in its second block, at place 4. The second block is block 3. So the token sits in slot 3 × 16 + 4 = 52.

Requests with the same beginning share blocks (`kv/prefix_cache.py`). Every full block gets a hash that covers its tokens and all tokens before it. A finished request leaves its blocks readable until someone else needs the space.

## 4. One step

```
 1. Scheduler     picks the tokens for the step          scheduler.py
 2. ModelRunner   turns them into one batch              model_runner.py
 3. GPU           runs the 28 layers                     model/, kv/paged.py
 4. Engine        hands out the new tokens               engine.py

                Figure 3: the life of a step
```

**Picking tokens.** A step has room for 512 tokens. Requests that write a reply need one each, so they go first. The rest goes to prompts. A long prompt is read in pieces and nobody's reply stalls. If memory runs out, waiting agents give up theirs first. After that the newest request goes back to the queue.

**No waiting for the CPU.** While the GPU runs step 1, the CPU prepares step 2. It doesn't know the new tokens yet. The GPU feeds its own output into the next step.

**Attention.** MLX can run attention for one sequence at a time, and it wants its keys side by side. With scattered blocks that means a copy and a job per request in every layer. Our kernel (`kv/shared_attention.metal`) handles all replies of a layer in one job and finds each token itself:

```
slot = blocks[first_block[row] + token / BLOCK_SIZE] * BLOCK_SIZE + token % BLOCK_SIZE
```

It goes through the cache once per row. So requests with more than 8 new tokens still use the attention from MLX.

## 5. Guessing ahead

Often the next words already appeared earlier, for example when the model edits code. WarmKV looks up the last few tokens in the text so far and guesses that the same words follow. The model checks all guesses in one step and keeps them up to the first wrong one.

A guess adds a row. A row is not always cheap:

| Rows in the step | Time on an M1 Pro |
|---|---|
| 5 | 42 ms |
| 8 | 43 ms |
| 9 | 61 ms |
| 16 | 70 ms |
| 17 | 108 ms |

It's like a van with 8 seats. Three more people ride for almost nothing. The ninth person needs a bigger van.

So the engine times 1 to 32 rows when it starts (`step_times.py`). It also tracks how often the guesses of each request are right. For each step it adds the most promising guess first and keeps the number with the best speed (`guess_budget.py`):

```
speed = tokens we expect / time of the step
```

Guessing needs the real tokens of the last step. So the CPU can't prepare the next step early while guessing is on.

## 6. Agents that wait

A request with a `session_id` belongs to an agent. When its reply ends, the engine keeps its KV cache as a paused session. Nothing moves until someone needs the memory.

```
 reply ends --> paused --> memory is needed --> compress / SSD / drop
                  |                                    |
                  +----------> agent is back <---------+

                Figure 4: a paused agent
```

Then every option of every paused agent gets a price (`pause/adaptive.py`):

```
price = extra wait for the agent / (blocks we free * seconds we can use them)
```

The cheapest one wins, again and again until there is enough room.

| Option | Memory while paused | Extra wait |
|---|---|---|
| compress to 4 bits | about 28% | unpacking |
| SSD | none | reading one file |
| drop | none | reading the whole history again |

- **Speeds** are measured while the server runs: reading prompts, reading and writing the SSD, unpacking.
- **The pause length** comes from the tool's name. The engine learns how long each tool usually takes.
- **Compression** loses a little precision. `--no-adaptive-may-compress` turns it off.
- **SSD files** are read without the cache of macOS. Otherwise the "disk" would secretly be memory.
- When the agent comes back and its file is still loading, other requests go first.

`--pause-approach` picks a single option for all agents. The benchmarks use that to compare them.

## 7. Limits

- It runs Llama models on one Mac.
- Data on its way to the SSD waits in normal memory outside the KV pool. At most two caches wait there at a time.
- Prompts with more than 8 new tokens per step still copy their scattered blocks.
