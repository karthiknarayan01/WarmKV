"""Ways to pick a worker for a request. A worker is one running server."""

import hashlib
import itertools
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass

# How much of the prompt decides which worker gets it.
PREFIX_LENGTH = 512
# A worker is overloaded if it has this many more requests than the least busy one.
MOST_EXTRA_REQUESTS = 4


@dataclass(eq=False)
class Worker:
    url: str
    num_active: int = 0


class RoutingStrategy(ABC):
    @abstractmethod
    def rank(self, workers: list[Worker], request: dict) -> list[Worker]:
        """Sort the workers. The best one comes first. The others are used if it is down."""


class RoundRobin(RoutingStrategy):
    """Everyone gets a turn. Fine if all requests are about the same size."""

    def __init__(self):
        self._turn = itertools.count()

    def rank(self, workers: list[Worker], request: dict) -> list[Worker]:
        first = next(self._turn) % len(workers)
        return workers[first:] + workers[:first]


class LeastBusy(RoutingStrategy):
    """The worker with the fewest running requests goes first."""

    def rank(self, workers: list[Worker], request: dict) -> list[Worker]:
        return sorted(workers, key=lambda worker: worker.num_active)


class CacheAware(RoutingStrategy):
    """Send requests to the worker that most likely has their KV cache.

    Requests of the same agent always go to the same worker. So do requests that start with
    the same prompt. If that worker is overloaded we pick the least busy one. Reading a
    prompt again is better than standing in a long line.
    """

    def rank(self, workers: list[Worker], request: dict) -> list[Worker]:
        key = _cache_key(request)
        by_affinity = sorted(workers, key=lambda worker: _affinity(key, worker), reverse=True)
        fewest = min(worker.num_active for worker in workers)
        if by_affinity[0].num_active > fewest + MOST_EXTRA_REQUESTS:
            return sorted(workers, key=lambda worker: worker.num_active)
        return by_affinity


STRATEGIES: dict[str, type[RoutingStrategy]] = {
    "round-robin": RoundRobin,
    "least-busy": LeastBusy,
    "cache-aware": CacheAware,
}


def _cache_key(request: dict) -> str:
    """Requests with the same key can share a KV cache."""
    if request.get("session_id"):
        return request["session_id"]
    start = request.get("messages") or request.get("prompt") or ""
    return json.dumps(start)[:PREFIX_LENGTH]


def _affinity(key: str, worker: Worker) -> bytes:
    """Score how well a key and a worker fit together. Always the same for the same pair.

    Each key goes to the worker with the highest score. If a worker is added or removed then
    only its own keys move. A plain `hash % number of workers` would move almost all of them.
    """
    return hashlib.sha256(f"{key}|{worker.url}".encode()).digest()
