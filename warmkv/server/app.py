"""An HTTP server that speaks the OpenAI format."""

import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from warmkv.engine import Engine
from warmkv.sampling import SamplingParams
from warmkv.server.async_engine import AsyncEngine
from warmkv.tokenizer import StreamingDecoder, Tokenizer


class GenerationRequest(BaseModel):
    model: str = ""
    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    stream: bool = False
    ignore_eos: bool = False
    # Agents send the same id with every request. See `Engine.add_request`.
    session_id: str | None = None
    # The tool the agent will call next. If it is missing we look for it in the reply.
    tool_name: str | None = None

    def sampling_params(self) -> SamplingParams:
        return SamplingParams(
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            ignore_eos=self.ignore_eos,
        )


class CompletionRequest(GenerationRequest):
    # Text or a list of token numbers.
    prompt: str | list[int]


class ChatRequest(GenerationRequest):
    messages: list[dict]


def create_app(engine: Engine, tokenizer: Tokenizer, model_name: str) -> FastAPI:
    runner = AsyncEngine(engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        runner.close()

    app = FastAPI(title="WarmKV", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/stats")
    async def stats():
        return runner.stats()

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model"}]}

    @app.post("/v1/completions")
    async def completions(request: CompletionRequest):
        prompt = request.prompt
        if isinstance(prompt, str):
            prompt = tokenizer.encode(prompt)
        return await respond(request, prompt, TextFormat(model_name))

    @app.post("/v1/chat/completions")
    async def chat(request: ChatRequest):
        prompt = tokenizer.encode_chat(request.messages)
        return await respond(request, prompt, ChatFormat(model_name))

    async def respond(request: GenerationRequest, prompt: list[int], reply_format: "TextFormat"):
        try:
            pieces = _generate_text(runner, tokenizer, reply_format.id, prompt, request)
            # Wait for the first piece here. A bad request can still get a proper error code.
            first = await anext(pieces)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error

        pieces = _put_back(first, pieces)
        if request.stream:
            events = _as_events(pieces, reply_format)
            return StreamingResponse(events, media_type="text/event-stream")
        return await _as_one_reply(pieces, reply_format, len(prompt))

    return app


class TextFormat:
    """Builds the JSON for /v1/completions."""

    kind, chunk_kind = "text_completion", "text_completion"

    def __init__(self, model_name: str):
        self.id = f"warmkv-{uuid.uuid4().hex}"
        self._base = {"id": self.id, "model": model_name, "created": int(time.time())}

    def chunk(self, text: str, finish_reason: str | None) -> dict:
        return self._wrap(self.chunk_kind, self._piece(text), finish_reason)

    def full(self, text: str, finish_reason: str, usage: dict) -> dict:
        return self._wrap(self.kind, self._whole(text), finish_reason) | {"usage": usage}

    def _wrap(self, kind: str, content: dict, finish_reason: str | None) -> dict:
        choice = {"index": 0, **content, "finish_reason": finish_reason}
        return self._base | {"object": kind, "choices": [choice]}

    def _piece(self, text: str) -> dict:
        return {"text": text}

    def _whole(self, text: str) -> dict:
        return {"text": text}


class ChatFormat(TextFormat):
    """Builds the JSON for /v1/chat/completions."""

    kind, chunk_kind = "chat.completion", "chat.completion.chunk"

    def _piece(self, text: str) -> dict:
        return {"delta": {"role": "assistant", "content": text}}

    def _whole(self, text: str) -> dict:
        return {"message": {"role": "assistant", "content": text}}


async def _generate_text(
    runner: AsyncEngine,
    tokenizer: Tokenizer,
    request_id: str,
    prompt: list[int],
    request: GenerationRequest,
) -> AsyncIterator[tuple[str, str | None]]:
    """Yield (text, finish_reason) for each token."""
    decoder = StreamingDecoder(tokenizer)
    params = request.sampling_params()
    async for new in runner.generate(
        request_id, prompt, params, request.session_id, request.tool_name
    ):
        yield decoder.add(new.token), new.finish_reason


async def _put_back(first, rest: AsyncIterator) -> AsyncIterator:
    yield first
    async for item in rest:
        yield item


async def _as_events(pieces: AsyncIterator, reply_format: TextFormat) -> AsyncIterator[str]:
    async for text, finish_reason in pieces:
        yield f"data: {json.dumps(reply_format.chunk(text, finish_reason))}\n\n"
    yield "data: [DONE]\n\n"


async def _as_one_reply(pieces: AsyncIterator, reply_format: TextFormat, prompt_tokens: int):
    texts, finish_reason = [], None
    async for text, finish_reason in pieces:  # noqa: B007
        texts.append(text)
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": len(texts),
        "total_tokens": prompt_tokens + len(texts),
    }
    return reply_format.full("".join(texts), finish_reason, usage)
