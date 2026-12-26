"""A small HTTP proxy in front of several servers."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from warmkv.router.strategies import RoutingStrategy, Worker


def create_router(
    worker_urls: list[str],
    strategy: RoutingStrategy,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    workers = [Worker(url) for url in worker_urls]
    # A long reply can take minutes. Only connecting has to be quick.
    client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5), transport=transport)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        await client.aclose()

    app = FastAPI(title="WarmKV router", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"workers": {worker.url: worker.num_active for worker in workers}}

    @app.post("/v1/{path:path}")
    async def forward(path: str, request: Request):
        body = await request.body()
        for worker in strategy.rank(workers, json.loads(body)):
            try:
                return await _send(client, worker, f"/v1/{path}", body)
            except httpx.ConnectError:
                continue  # This one is down. Nothing was sent yet so it is safe to retry.
        raise HTTPException(503, "No worker is reachable")

    return app


async def _send(client, worker: Worker, path: str, body: bytes) -> StreamingResponse:
    """Pass the request on and stream the reply back as it comes in."""
    request = client.build_request(
        "POST", worker.url + path, content=body, headers={"content-type": "application/json"}
    )
    worker.num_active += 1
    try:
        response = await client.send(request, stream=True)
    except BaseException:
        worker.num_active -= 1
        raise
    return StreamingResponse(
        _read_until_done(response, worker),
        status_code=response.status_code,
        media_type=response.headers.get("content-type"),
    )


async def _read_until_done(response: httpx.Response, worker: Worker) -> AsyncIterator[bytes]:
    try:
        async for piece in response.aiter_bytes():
            yield piece
    finally:
        # Also runs when the client leaves early. Closing tells the worker to stop as well.
        worker.num_active -= 1
        await response.aclose()
