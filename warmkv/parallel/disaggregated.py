"""Read prompts in one process and write replies in another.

Reading a prompt keeps the chip's math units busy. Writing a reply mostly waits for memory.
When both share a machine they slow each other down. Here they are kept apart. The prompt
worker sends the finished keys and values to the reply worker.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from multiprocessing.connection import Connection

import mlx.core as mx
import numpy as np

from warmkv.engine import Engine
from warmkv.kv.disk import RawKV
from warmkv.sampling import SamplingParams


@dataclass(frozen=True)
class Handoff:
    """Everything the reply worker needs to continue a request.

    `arrays` is empty if the first token already ended the request.
    """

    request_id: str
    prompt: list[int]
    first_token: int
    params: SamplingParams
    arrays: list[np.ndarray]
    dtype_name: str


class KVConnector(ABC):
    """Carries handoffs from one worker to the other. It could use a pipe or a network."""

    @abstractmethod
    def send(self, handoff: Handoff) -> None: ...

    @abstractmethod
    def has_news(self) -> bool:
        """True if `receive` can return without waiting."""

    @abstractmethod
    def receive(self) -> Handoff | None:
        """Wait for the next handoff. Returns None when there will be no more."""

    @abstractmethod
    def close(self) -> None: ...


class PipeConnector(KVConnector):
    """Connects two processes on the same machine."""

    def __init__(self, connection: Connection):
        self._connection = connection

    def send(self, handoff: Handoff) -> None:
        self._connection.send(handoff)

    def has_news(self) -> bool:
        return self._connection.poll()

    def receive(self) -> Handoff | None:
        try:
            return self._connection.recv()
        except EOFError:
            return None

    def close(self) -> None:
        self._connection.close()


class PromptWorker:
    """Reads prompts and picks the first token of each reply."""

    def __init__(self, engine: Engine, connector: KVConnector):
        self._engine = engine
        self._connector = connector

    def run(self, requests: dict[str, tuple[list[int], SamplingParams]]) -> None:
        for request_id, (prompt, params) in requests.items():
            only_one = replace(params, max_tokens=1)
            # The engine keeps the KV cache of a session after it is done. We use that here.
            self._engine.add_request(prompt, only_one, request_id, session_id=request_id)
        while self._engine.has_work:
            for new in self._engine.step():
                prompt, params = requests[new.request_id]
                is_done = new.finish_reason == "stop" or params.max_tokens == 1
                self._hand_off(new.request_id, prompt, new.token, params, is_done)
        self._connector.close()

    def _hand_off(self, request_id, prompt, token, params, is_done: bool) -> None:
        snapshot = self._engine.take_session(request_id)
        raw = RawKV.from_snapshot(snapshot)
        dtype_name = str(raw.dtype).removeprefix("mlx.core.")
        arrays = [] if is_done else raw.arrays
        self._connector.send(Handoff(request_id, prompt, token, params, arrays, dtype_name))


class ReplyWorker:
    """Continues requests whose prompt was read somewhere else."""

    def __init__(self, engine: Engine, connector: KVConnector):
        self._engine = engine
        self._connector = connector

    def run(self) -> dict[str, list[int]]:
        """Finish all requests and return their output tokens."""
        outputs = {}
        more_to_come = True
        while more_to_come or self._engine.has_work:
            # Only stand still for the next handoff if there is no reply to work on.
            if more_to_come and (self._connector.has_news() or not self._engine.has_work):
                handoff = self._connector.receive()
                more_to_come = handoff is not None
                if handoff:
                    outputs[handoff.request_id] = [handoff.first_token]
                    if handoff.arrays:
                        self._start(handoff)
            self._step(outputs)
        return outputs

    def _start(self, handoff: Handoff) -> None:
        dtype = getattr(mx, handoff.dtype_name)
        snapshot = RawKV(handoff.arrays, dtype).to_snapshot()
        self._engine.add_session(handoff.request_id, handoff.prompt, snapshot)
        self._engine.add_request(
            [*handoff.prompt, handoff.first_token],
            replace(handoff.params, max_tokens=handoff.params.max_tokens - 1),
            handoff.request_id,
            session_id=handoff.request_id,
        )

    def _step(self, outputs: dict[str, list[int]]) -> None:
        for new in self._engine.step():
            outputs[new.request_id].append(new.token)
            if new.finish_reason:
                self._engine.forget_session(new.request_id)
