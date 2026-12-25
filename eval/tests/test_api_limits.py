"""The API's limits for a public demo: daily question cap, bounded input, one retrieval at a time."""
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sentence_transformers")

from fastapi.testclient import TestClient  # noqa: E402

from ask_parliament import api  # noqa: E402


class StubSearcher:
    def __init__(self):
        self.active = self.most_active = 0
        self.last_timings, self.last_trace = {}, {}

    def search(self, question, **_):
        self.active += 1
        self.most_active = max(self.most_active, self.active)
        time.sleep(0.02)
        self.last_trace = {"question": question}
        self.active -= 1
        return []


@pytest.fixture
def client(monkeypatch):
    searcher = StubSearcher()
    api.app.state.agentic = api.app.state.retriever = searcher
    monkeypatch.setattr(api, "usage", {"day": None, "count": 0})
    monkeypatch.setattr(api, "generate_answer", lambda q, hits, model: SimpleNamespace(
        answer=q, sources=[], model=model, input_tokens=0, output_tokens=0, latency_s=0.0))
    c = TestClient(api.app)   # no `with`: the lifespan that loads the models does not run
    c.searcher = searcher
    return c


def ask(client, question="q", **extra):
    return client.post("/ask", json={"question": question, **extra})


def test_daily_limit(client, monkeypatch):
    monkeypatch.setattr(api, "DAILY_LIMIT", 2)
    assert [ask(client).status_code for _ in range(3)] == [200, 200, 429]
    api.usage["day"] = None   # a new day starts a new count
    assert ask(client).status_code == 200


def test_no_limit_by_default(client, monkeypatch):
    monkeypatch.setattr(api, "DAILY_LIMIT", 0)
    assert all(ask(client).status_code == 200 for _ in range(5))


@pytest.mark.parametrize("extra", [{"question": "x" * 1001}, {"k": 500}, {"model": "claude-opus-5-6"}])
def test_rejects_oversized_or_unlisted_input(client, extra):
    assert client.post("/ask", json={"question": "q", **extra}).status_code == 422


def test_concurrent_questions_keep_their_own_trace(client):
    out = {}
    def go(i):
        out[i] = ask(client, f"q{i}").json()["trace"]["question"]
    threads = [threading.Thread(target=go, args=(i,)) for i in range(6)]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert out == {i: f"q{i}" for i in range(6)}
    assert client.searcher.most_active == 1
