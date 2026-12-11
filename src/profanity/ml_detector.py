"""ML profanity detector: utterance classifier aggregated to agent/customer call flags.

A speaker side is flagged when any of its utterances has P(profane) >= threshold.
Confidence is the probability supporting the decision: the highest flagged
probability when present, otherwise ``1 - max P(profane)`` over the call.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from src.common import text_model as tm
from src.common.schema import DetectionResult, Evidence, profanity_speaker, timed
from src.loader import Utterance


@lru_cache(maxsize=1)
def _model() -> dict:
    return tm.load_model("profane")


def aggregate(utterances: list[Utterance], probs: Sequence[float],
              threshold: float = tm.DEFAULT_THRESHOLD) -> DetectionResult:
    """Turn per-utterance probabilities into a call-level result (latency filled by caller)."""
    flags = {"Agent": False, "Customer": False}
    top = {"Agent": 0.0, "Customer": 0.0}
    evidence: list[Evidence] = []
    for u, p in zip(utterances, probs):
        top[u.speaker] = max(top[u.speaker], float(p))
        if p >= threshold:
            flags[u.speaker] = True
            evidence.append(Evidence.from_utterance(u, "profanity", score=round(float(p), 4)))
    present = flags["Agent"] or flags["Customer"]
    overall = max(top.values()) if top else 0.0
    confidence = overall if present else 1.0 - overall
    return DetectionResult(
        present=present, speaker=profanity_speaker(flags["Agent"], flags["Customer"]),
        evidence=evidence, confidence=round(confidence, 4), latency_ms=0.0,
        task="profanity", approach="ml",
        details={"agent_present": flags["Agent"], "customer_present": flags["Customer"],
                 "agent_max_prob": round(top["Agent"], 4), "customer_max_prob": round(top["Customer"], 4),
                 "agent_confidence": round(top["Agent"] if flags["Agent"] else 1 - top["Agent"], 4),
                 "customer_confidence": round(top["Customer"] if flags["Customer"] else 1 - top["Customer"], 4),
                 "threshold": threshold},
    )


def detect(utterances: list[Utterance]) -> DetectionResult:
    """Run the trained profanity model on one call."""

    def run() -> DetectionResult:
        bundle = _model()
        probs = tm.predict_proba(bundle, tm.frame_from_utterances(utterances))
        return aggregate(utterances, probs, bundle["threshold"])

    result, ms = timed(run)
    result.latency_ms = ms
    return result
