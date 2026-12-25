"""The reranker must hand on real [0, 1] relevance scores, or the self-correction floor is dead.

Offline: a stub stands in for the cross-encoder and applies the activation it is given to fixed
logits, as sentence-transformers' CrossEncoder.predict does.
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sentence_transformers")

from ask_parliament.config import RERANK_SCORE_FLOOR  # noqa: E402
from ask_parliament.models import RetrievedSpeech  # noqa: E402
from ask_parliament.rerank import Reranker  # noqa: E402


class StubCrossEncoder:
    def __init__(self, logits):
        self.logits = torch.tensor(logits)

    def predict(self, pairs, activation_fn=torch.nn.Sigmoid(), convert_to_numpy=True):
        return activation_fn(self.logits).numpy()


def rerank(logits):
    import dataclasses
    blank = {f.name: "" for f in dataclasses.fields(RetrievedSpeech)}
    hits = [RetrievedSpeech(**{**blank, "id": str(i)}) for i in range(len(logits))]
    reranker = Reranker()
    reranker._model = StubCrossEncoder(logits)
    return reranker.rerank("question", hits)


def test_sigmoid_is_applied_once():
    assert [h.rerank_score for h in rerank([0.0, 3.0])] == pytest.approx([0.9526, 0.5], abs=1e-4)


def test_irrelevant_speech_scores_below_the_correction_floor():
    assert rerank([-11.0])[0].rerank_score < RERANK_SCORE_FLOOR


def test_sorted_best_first():
    assert [h.id for h in rerank([-2.0, 4.0, 1.0])] == ["1", "2", "0"]
