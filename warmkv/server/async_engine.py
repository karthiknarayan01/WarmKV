"""Lets async web handlers talk to the engine.

The engine runs in its own thread. A web handler never calls the engine directly because a
model step would freeze every other connection. It leaves a message instead. The engine
thread picks messages up between steps.
"""

import asyncio
import queue
import threading
from collections.abc import AsyncIterator, Callable

from warmkv.engine import Engine, NewToken
from warmkv.sampling import SamplingParams


class AsyncEngine:
    def __init__(self, engine: Engine):
        self._engine = engine
        self._messages: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._listeners: dict[str, Callable[[NewToken | Exception], None]] = {}
        self._is_running = True
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)
        self._thread.start()

    async def generate(
        self,
        request_id: str,
        prompt: list[int],
        params: SamplingParams,
        session_id: str | None = None,
        tool_name: str | None = None,
    ) -> AsyncIterator[NewToken]:
        """Yield tokens as they are made. Leaving the loop early cancels the request."""
        if not self._thread.is_alive():
            raise RuntimeError("The engine has stopped")
        loop = asyncio.get_running_loop()
        tokens: asyncio.Queue[NewToken | Exception] = asyncio.Queue()

        def listener(item: NewToken | Exception) -> None:
            loop.call_soon_threadsafe(tokens.put_nowait, item)

        request = (prompt, params, request_id, session_id, tool_name)
        self._messages.put(lambda: self._start_request(request, listener))
        try:
            while True:
                item = await tokens.get()
                if isinstance(item, Exception):
                    raise item
                yield item
                if item.finish_reason:
                    return
        finally:
            self._messages.put(lambda: self._cancel_request(request_id))

    def stats(self) -> dict[str, int]:
        return self._engine.stats()

    def close(self) -> None:
        """Handle the messages that are already waiting. Then stop the thread."""
        self._messages.put(self._stop)
        self._thread.join()

    # Everything below runs in the engine thread.

    def _run(self) -> None:
        while self._is_running:
            self._read_messages()
            if not self._engine.has_work:
                continue
            try:
                new_tokens = self._engine.step()
            except Exception as error:
                # The engine is broken now. Tell every client instead of leaving them waiting.
                for listener in self._listeners.values():
                    listener(error)
                raise
            for new in new_tokens:
                if new.request_id in self._listeners:
                    self._listeners[new.request_id](new)

    def _read_messages(self) -> None:
        """Handle all messages. Sleeps until one arrives if there is nothing else to do."""
        if not self._engine.has_work:
            self._messages.get()()
        while not self._messages.empty():
            self._messages.get()()

    def _stop(self) -> None:
        self._is_running = False

    def _start_request(self, request: tuple, listener) -> None:
        try:
            request_id = self._engine.add_request(*request)
            self._listeners[request_id] = listener
        except ValueError as error:
            listener(error)

    def _cancel_request(self, request_id: str) -> None:
        self._engine.abort(request_id)
        self._listeners.pop(request_id, None)
