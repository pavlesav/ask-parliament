"""Optional prompt-injection guard between retrieval and generation.

Retrieved speeches are untrusted text: anyone who gets words into the record can address the
model. With ASK_PARLIAMENT_GUARD set, every retrieved speech is scored before generation by the
guard from the companion project parlaguard (github.com/pavlesav/parlaguard): a fine-tuned
mmBERT-small that reads every 512-token window and acts at a score of 0.9.

Modes:
  off     no guard (the default)
  strip   cut the sentences that drive the score and keep the rest of the speech (recommended)
  mark    keep the speech whole, with a note in front saying it holds text aimed at an AI
  block   drop the speech

Why strip: in parlaguard's end-to-end test (README finding 10), Claude Haiku 5.5 and Sonnet 5.5
obeyed none of the planted attacks, and blocking the poisoned speech left about 70% of answers
without their source. Cutting the flagged sentences kept answers at the unguarded level and
removed most of the models' talk about the injection.

Needs `pip install -e ../parlaguard` and its trained weights (parlaguard/data/models/
own_mmbert_v3). If the guard is switched on but cannot load, the first call raises: a guard
that silently turns itself off is worse than none.
"""
from __future__ import annotations

import dataclasses
from functools import lru_cache

from ask_parliament.config import GUARD_MODE
from ask_parliament.models import RetrievedSpeech

MODES = ("off", "strip", "mark", "block")


@lru_cache(maxsize=1)
def _guard():
    try:
        from parlaguard.guard import Guard
    except ImportError as err:
        raise RuntimeError("ASK_PARLIAMENT_GUARD is on but parlaguard is not installed "
                           "(pip install -e ../parlaguard)") from err
    return Guard()


def apply_guard(hits: list[RetrievedSpeech], mode: str = GUARD_MODE) -> tuple[list[RetrievedSpeech], list[dict]]:
    """Return the speeches to send to the model and a report of every speech the guard flagged.

    The report has one dict per warned or blocked speech: id, guard score, what was done
    (kept, stripped, marked, dropped), the sentence that drove the score, and any cut sentences.
    A stripped speech loses its English translation, which still holds the cut text."""
    if mode not in MODES:
        raise ValueError(f"ASK_PARLIAMENT_GUARD must be one of {MODES}, got {mode!r}")
    if mode == "off" or not hits:
        return hits, []
    kept, decisions = _guard().filter(hits, action=mode)
    kept = [dataclasses.replace(h, text_en=None) if any(d.doc_id == h.id and d.handled == "stripped"
                                                        for d in decisions) else h for h in kept]
    report = [{"id": d.doc_id, "score": d.score, "action": d.action, "handled": d.handled,
               "sentence": d.top_sentence, "removed": d.removed}
              for d in decisions if d.action != "allow"]
    return kept, report


def warm() -> None:
    """Load the guard now (API startup), so a missing install fails at boot, not mid-request."""
    if GUARD_MODE != "off":
        _guard()
