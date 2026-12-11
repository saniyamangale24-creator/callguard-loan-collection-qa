"""One result format shared by every detector (3 approaches x 2 tasks)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Literal, Optional, TypeVar

from src.loader import Utterance

Speaker = Optional[Literal["Agent", "Customer", "Both"]]
T = TypeVar("T")


@dataclass
class Evidence:
    """A supporting snippet: one turn of the call."""

    turn: int
    speaker: str
    text: str
    stime: float
    label: str = ""  # e.g. "profanity", "disclosure", "verification"
    terms: list[str] = field(default_factory=list)  # matched terms to highlight (regex only)
    score: Optional[float] = None  # model probability for this turn (ML only)

    @classmethod
    def from_utterance(cls, u: Utterance, label: str = "", terms: list[str] | None = None,
                       score: float | None = None) -> "Evidence":
        """Build evidence from an utterance."""
        return cls(u.turn, u.speaker, u.text, u.stime, label, list(terms or []), score)


@dataclass
class DetectionResult:
    """Uniform output of every detector.

    Attributes:
        present: Whether the issue (profanity / privacy violation) is present.
        speaker: Who is responsible: "Agent", "Customer", "Both" or None.
        evidence: Supporting turns.
        confidence: Probability-like score of the decision, or None (rule-based).
        latency_ms: Wall-clock time of the detection.
        task: "profanity" or "privacy".
        approach: "regex", "ml" or "llm".
        details: Task-specific extras (per-speaker flags, ordering turns, tokens...).
    """

    present: bool
    speaker: Speaker
    evidence: list[Evidence]
    confidence: Optional[float]
    latency_ms: float
    task: str
    approach: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable form."""
        return asdict(self)


def profanity_speaker(agent: bool, customer: bool) -> Speaker:
    """Map per-speaker flags to the shared speaker field."""
    if agent and customer:
        return "Both"
    if agent:
        return "Agent"
    if customer:
        return "Customer"
    return None


def timed(fn: Callable[[], T]) -> tuple[T, float]:
    """Run ``fn`` and return ``(result, elapsed_ms)``."""
    start = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - start) * 1000.0
