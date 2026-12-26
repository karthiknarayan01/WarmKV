from collections import Counter

import httpx
import pytest
from fastapi.testclient import TestClient

from warmkv.router.app import create_router
from warmkv.router.strategies import CacheAware, LeastBusy, RoundRobin, Worker

URLS = ["http://a", "http://b", "http://c"]


def _workers(*num_active: int) -> list[Worker]:
    return [Worker(url, n) for url, n in zip(URLS, num_active, strict=True)]


def test_round_robin_gives_everyone_a_turn():
    strategy, workers = RoundRobin(), _workers(0, 0, 0)
    picks = [strategy.rank(workers, {})[0].url for _ in range(6)]
    assert Counter(picks) == {url: 2 for url in URLS}


def test_least_busy_picks_the_shortest_line():
    assert LeastBusy().rank(_workers(3, 1, 2), {})[0].url == "http://b"


def test_an_agent_always_goes_to_the_same_worker():
    strategy, workers = CacheAware(), _workers(0, 0, 0)
    first = {"session_id": "agent-1", "prompt": "hello"}
    later = {"session_id": "agent-1", "prompt": "hello and much more"}
    assert strategy.rank(workers, first)[0] is strategy.rank(workers, later)[0]


def test_an_overloaded_worker_is_skipped():
    strategy, workers = CacheAware(), _workers(0, 0, 0)
    request = {"session_id": "agent-1"}
    favourite = strategy.rank(workers, request)[0]
    favourite.num_active = 10
    assert strategy.rank(workers, request)[0] is not favourite


def test_only_the_agents_of_a_lost_worker_move():
    strategy, workers = CacheAware(), _workers(0, 0, 0)
    requests = [{"session_id": f"agent-{i}"} for i in range(300)]
    before = [strategy.rank(workers, r)[0] for r in requests]
    after = [strategy.rank(workers[:2], r)[0] for r in requests]

    stayed = [old is new for old, new in zip(before, after, strict=True) if old is not workers[2]]
    assert all(stayed)
    assert all(count > 60 for count in Counter(w.url for w in before).values())


@pytest.fixture
def client():
    """Three fake servers. The first one is down."""

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.host == "a":
            raise httpx.ConnectError("down")
        return httpx.Response(200, json={"from": request.url.host, "path": request.url.path})

    app = create_router(URLS, RoundRobin(), transport=httpx.MockTransport(answer))
    with TestClient(app) as client:
        yield client


def test_requests_go_around_a_worker_that_is_down(client):
    replies = [client.post("/v1/completions", json={"prompt": "hi"}).json() for _ in range(3)]
    assert [reply["from"] for reply in replies] == ["b", "b", "c"]
    assert replies[0]["path"] == "/v1/completions"


def test_finished_requests_are_no_longer_counted(client):
    client.post("/v1/completions", json={"prompt": "hi"})
    assert set(client.get("/health").json()["workers"].values()) == {0}
