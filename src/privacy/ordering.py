"""Turn-ordering rule shared by every privacy detector and by the ground-truth builder.

A violation happens when the Agent discloses customer-specific financial
information *before* identity verification has been completed. Verification is
complete at the first Customer turn that answers a verification request, i.e. a
Customer verification turn preceded by at least one Agent verification turn.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class OrderingDecision:
    """Outcome of the ordering rule for one call."""

    violation: bool
    first_disclosure_turn: int | None
    verification_completed_turn: int | None


def first_completed_verification(
    speakers: Sequence[str], is_verification: Sequence[bool]
) -> int | None:
    """Return the turn at which verification completes, or ``None`` if it never does."""
    agent_asked = False
    for turn, (speaker, verif) in enumerate(zip(speakers, is_verification)):
        if not verif:
            continue
        if speaker == "Agent":
            agent_asked = True
        elif speaker == "Customer" and agent_asked:
            return turn
    return None


def first_agent_disclosure(speakers: Sequence[str], is_disclosure: Sequence[bool]) -> int | None:
    """Return the first Agent turn flagged as a disclosure, or ``None``."""
    for turn, (speaker, disc) in enumerate(zip(speakers, is_disclosure)):
        if disc and speaker == "Agent":
            return turn
    return None


def decide(
    speakers: Sequence[str], is_disclosure: Sequence[bool], is_verification: Sequence[bool]
) -> OrderingDecision:
    """Apply the ordering rule: violation iff a disclosure precedes completed verification."""
    disc = first_agent_disclosure(speakers, is_disclosure)
    verif = first_completed_verification(speakers, is_verification)
    violation = disc is not None and (verif is None or disc < verif)
    return OrderingDecision(violation, disc, verif)
