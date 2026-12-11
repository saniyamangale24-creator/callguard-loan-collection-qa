"""ML privacy detector: disclosure + verification utterance classifiers + ordering rule.

Turns with P >= threshold are taken as disclosures (Agent turns only) or verification
turns; the shared ordering rule then decides the violation. Confidence:

* violation: ``P(disclosure) at the first disclosure x (1 - max P(verification answer))``
  over Customer turns before it (how sure we are it was disclosed *and* not verified yet);
* no violation with a disclosure: ``P(verification) of the completing turn``;
* no disclosure at all: ``1 - max P(disclosure)`` over Agent turns.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from src.common import text_model as tm
from src.common.schema import DetectionResult, Evidence, timed
from src.loader import Utterance
from src.privacy.ordering import decide


@lru_cache(maxsize=1)
def _models() -> tuple[dict, dict]:
    return tm.load_model("disclosure"), tm.load_model("verification")


def aggregate(utterances: list[Utterance], p_disc: Sequence[float], p_verif: Sequence[float],
              threshold: float = tm.DEFAULT_THRESHOLD) -> DetectionResult:
    """Apply thresholds and the ordering rule to per-turn probabilities."""
    speakers = [u.speaker for u in utterances]
    disc = [p >= threshold and s == "Agent" for p, s in zip(p_disc, speakers)]
    verif = [p >= threshold for p in p_verif]
    d = decide(speakers, disc, verif)

    agent_disc = [float(p) for p, s in zip(p_disc, speakers) if s == "Agent"]
    if d.violation:
        before = [float(p_verif[i]) for i in range(d.first_disclosure_turn) if speakers[i] == "Customer"]
        conf = float(p_disc[d.first_disclosure_turn]) * (1.0 - max(before, default=0.0))
    elif d.first_disclosure_turn is not None and d.verification_completed_turn is not None:
        conf = float(p_verif[d.verification_completed_turn])
    else:
        conf = 1.0 - max(agent_disc, default=0.0)

    evidence: list[Evidence] = []
    if d.first_disclosure_turn is not None:
        u = utterances[d.first_disclosure_turn]
        evidence.append(Evidence.from_utterance(u, "disclosure", score=round(float(p_disc[u.turn]), 4)))
    for u in utterances:
        if verif[u.turn]:
            evidence.append(Evidence.from_utterance(u, "verification", score=round(float(p_verif[u.turn]), 4)))
    evidence.sort(key=lambda e: e.turn)
    return DetectionResult(
        present=d.violation, speaker="Agent" if d.violation else None, evidence=evidence,
        confidence=round(conf, 4), latency_ms=0.0, task="privacy", approach="ml",
        details={"first_disclosure_turn": d.first_disclosure_turn,
                 "verification_completed_turn": d.verification_completed_turn,
                 "disclosure_turns": [i for i, x in enumerate(disc) if x],
                 "verification_turns": [i for i, x in enumerate(verif) if x],
                 "threshold": threshold},
    )


def detect(utterances: list[Utterance]) -> DetectionResult:
    """Run the trained disclosure/verification models on one call."""

    def run() -> DetectionResult:
        m_disc, m_verif = _models()
        frame = tm.frame_from_utterances(utterances)
        return aggregate(utterances, tm.predict_proba(m_disc, frame), tm.predict_proba(m_verif, frame),
                         m_disc["threshold"])

    result, ms = timed(run)
    result.latency_ms = ms
    return result
