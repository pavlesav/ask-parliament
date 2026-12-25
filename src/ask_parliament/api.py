"""FastAPI backend for Ask Parliament.

Owns the heavy machinery — the Qdrant client, the BGE-m3 embedder, the cross-encoder
reranker, and the Anthropic generation call — behind a small HTTP API so the Streamlit
frontend can stay a thin, model-free client. The retrievers are built once at startup
and warmed so the first user request isn't penalised by model loading.

Endpoints:
  GET  /health  — liveness/readiness
  GET  /meta    — filter facets + model choices (everything the sidebar needs)
  POST /ask     — retrieve (plain or agentic) + grounded generation

Optional prompt-injection guard between retrieval and generation: ASK_PARLIAMENT_GUARD=strip
(or mark, block; default off). See ask_parliament/guard.py.

Run:  uvicorn ask_parliament.api:app --host 0.0.0.0 --port 8000
Env:  QDRANT_URL (Qdrant server), ANTHROPIC_API_KEY (.env or environment),
      ASK_PARLIAMENT_DAILY_LIMIT (questions per day, for a public demo; default unlimited).
"""
from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ask_parliament.agentic import AgenticRetriever
from ask_parliament import guard
from ask_parliament.config import (
    DAILY_LIMIT,
    GENERATION_MODEL,
    GENERATION_MODEL_QUALITY,
    GUARD_MODE,
)
from ask_parliament.generation import generate_answer
from ask_parliament.retrieval import Retriever

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
log = logging.getLogger("api")


# One retrieval at a time: requests run in threads but share one GPU, and the retrievers keep
# their timings and trace on the instance, so two at once would mix up each other's results.
retrieval_lock = threading.Lock()
usage_lock = threading.Lock()
usage = {"day": None, "count": 0}


def count_question() -> None:
    """Count one question against DAILY_LIMIT; 429 once the day's budget is spent."""
    if not DAILY_LIMIT:
        return
    today = datetime.now(timezone.utc).date()
    with usage_lock:
        if usage["day"] != today:
            usage.update(day=today, count=0)
        if usage["count"] >= DAILY_LIMIT:
            raise HTTPException(429, "This demo has reached its question limit for today. "
                                     "Please try again tomorrow.")
        usage["count"] += 1


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(8, ge=1, le=20)
    countries: list[str] | None = None
    year_from: int | None = None
    year_to: int | None = None
    cap_domains: list[str] | None = None
    party: str | None = None
    model: Literal[GENERATION_MODEL, GENERATION_MODEL_QUALITY] = GENERATION_MODEL
    agentic: bool = True


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build retrievers once and warm the models so the first request is fast."""
    log.info("Loading retriever + reranker …")
    if GUARD_MODE != "off":
        log.info("Loading prompt-injection guard (mode %s) …", GUARD_MODE)
        guard.warm()            # fails at boot, not mid-request, if the guard cannot load
    app.state.retriever = Retriever()
    app.state.agentic = AgenticRetriever(app.state.retriever)
    try:
        app.state.agentic.search("warmup", k=1)  # loads embedder + reranker
        log.info("Warmup complete — models loaded.")
    except Exception as err:  # noqa: BLE001 — warmup is best-effort; serve anyway
        log.warning("Warmup skipped (%s); models will load on first request.", err)
    yield


app = FastAPI(title="Ask Parliament API", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/meta")
def meta() -> dict:
    """Filter facets + model choices — one call populates the whole sidebar."""
    f = app.state.retriever.facets()
    return {
        "countries": f.countries,
        "cap_domains": f.cap_domains,
        "parties": f.parties,
        "year_min": f.year_min,
        "year_max": f.year_max,
        "models": [GENERATION_MODEL, GENERATION_MODEL_QUALITY],
        "guard": GUARD_MODE,
    }


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    """Retrieve (plain or agentic) and generate a grounded, cited answer."""
    count_question()
    searcher = app.state.agentic if req.agentic else app.state.retriever
    with retrieval_lock:
        hits = searcher.search(
            req.question, k=req.k, countries=req.countries, year_from=req.year_from,
            year_to=req.year_to, cap_domains=req.cap_domains, party=req.party,
        )
        retrieval_s = sum(searcher.last_timings.values())
        trace = searcher.last_trace if req.agentic else None
    hits, guard_report = guard.apply_guard(hits)
    result = generate_answer(req.question, hits, model=req.model)
    return {
        "answer": result.answer,
        "sources": [asdict(s) for s in result.sources],
        "model": result.model,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "latency_s": result.latency_s,
        "retrieval_s": retrieval_s,
        "trace": trace,
        "guard": {"mode": GUARD_MODE, "flagged": guard_report},
    }
