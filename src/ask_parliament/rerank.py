"""Cross-encoder reranking.

Dense retrieval scores a query and a speech independently (bi-encoder): fast over
millions of vectors, but it never looks at the pair together. A cross-encoder reads
the query and one speech *jointly* and outputs a single relevance score — far more
accurate, but too slow to run over the whole corpus. So we use it the standard way:
over-fetch cheap candidates with the bi-encoder, then rerank just those.

BAAI/bge-reranker-v2-m3 is the reranker that pairs with bge-m3 — multilingual, so it
scores the native-language speeches directly. Scores are squashed to [0,1] with a
sigmoid so they read as a relevance probability and give a stable threshold for the
agentic loop's self-correction decision.
"""
from __future__ import annotations

import torch
from sentence_transformers import CrossEncoder

from ask_parliament.config import RERANK_MAX_LENGTH, RERANK_MODEL, resolve_device
from ask_parliament.models import RetrievedSpeech


class Reranker:
    """Lazy cross-encoder. Loading the model (~2 GB) is deferred to first use."""

    def __init__(self) -> None:
        self._model: CrossEncoder | None = None

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            self._model = CrossEncoder(RERANK_MODEL, max_length=RERANK_MAX_LENGTH, device=resolve_device())
        return self._model

    def rerank(self, query: str, hits: list[RetrievedSpeech]) -> list[RetrievedSpeech]:
        """Score each hit against the query and return them sorted best-first.

        Sets `rerank_score` (sigmoid of the cross-encoder logit) on every hit in
        place; the original cosine `similarity` is left untouched so both signals
        stay visible.
        """
        if not hits:
            return hits
        pairs = [(query, h.text) for h in hits]
        # predict() applies the sigmoid itself. Applying another one on top squeezes every score
        # into [0.5, 0.73], so the self-correction floor could never be reached.
        scores = self.model.predict(pairs, activation_fn=torch.nn.Sigmoid(), convert_to_numpy=True)
        for h, score in zip(hits, scores):
            h.rerank_score = float(score)
        return sorted(hits, key=lambda h: h.rerank_score, reverse=True)
