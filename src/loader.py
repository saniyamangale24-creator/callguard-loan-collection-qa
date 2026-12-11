"""Load and validate call transcripts.

A call is a JSON array of utterances ``{speaker, text, stime, etime}`` where
``speaker`` is ``"Agent"`` or ``"Customer"``. Validation errors are raised as
:class:`CallValidationError` with messages that are safe to show to end users.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

VALID_SPEAKERS = ("Agent", "Customer")
REQUIRED_FIELDS = ("speaker", "text", "stime", "etime")


class CallValidationError(ValueError):
    """Raised when a transcript does not follow the expected schema."""


@dataclass(frozen=True)
class Utterance:
    """One turn of a call. ``turn`` is the 0-based position in the call."""

    turn: int
    speaker: str
    text: str
    stime: float
    etime: float


def parse_call(data: Any) -> list[Utterance]:
    """Validate already-decoded JSON and return its utterances.

    Args:
        data: The decoded JSON value (expected: a non-empty list of dicts).

    Raises:
        CallValidationError: If the structure, fields or values are invalid.
    """
    if not isinstance(data, list):
        raise CallValidationError(
            f"Expected a JSON array of utterances, got {type(data).__name__}."
        )
    if not data:
        raise CallValidationError("The call contains no utterances.")

    utterances: list[Utterance] = []
    for i, item in enumerate(data):
        where = f"Utterance #{i}"
        if not isinstance(item, dict):
            raise CallValidationError(f"{where} is not a JSON object.")
        missing = [f for f in REQUIRED_FIELDS if f not in item]
        if missing:
            raise CallValidationError(f"{where} is missing field(s): {', '.join(missing)}.")
        speaker = item["speaker"]
        if speaker not in VALID_SPEAKERS:
            raise CallValidationError(
                f"{where} has speaker {speaker!r}; expected 'Agent' or 'Customer'."
            )
        if not isinstance(item["text"], str):
            raise CallValidationError(f"{where}: 'text' must be a string.")
        try:
            stime, etime = float(item["stime"]), float(item["etime"])
        except (TypeError, ValueError):
            raise CallValidationError(f"{where}: 'stime' and 'etime' must be numbers.") from None
        if isinstance(item["stime"], bool) or isinstance(item["etime"], bool):
            raise CallValidationError(f"{where}: 'stime' and 'etime' must be numbers.")
        if etime < stime:
            raise CallValidationError(f"{where}: 'etime' ({etime}) is before 'stime' ({stime}).")
        utterances.append(Utterance(i, speaker, item["text"], stime, etime))
    return utterances


def loads_call(raw: str | bytes) -> list[Utterance]:
    """Decode a JSON string/bytes and validate it as a call."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise CallValidationError(f"The file is not valid JSON: {exc}") from None
    return parse_call(data)


def load_call(path: str | Path) -> list[Utterance]:
    """Load and validate one call JSON file."""
    return loads_call(Path(path).read_bytes())


def call_id_from_path(path: str | Path) -> str:
    """The call ID is the file name without extension, e.g. ``CALL_0001``."""
    return Path(path).stem


def iter_calls(raw_dir: str | Path) -> Iterable[tuple[str, list[Utterance]]]:
    """Yield ``(call_id, utterances)`` for every ``*.json`` in ``raw_dir``, sorted by ID."""
    for path in sorted(Path(raw_dir).glob("*.json")):
        yield call_id_from_path(path), load_call(path)


def format_transcript(utterances: list[Utterance]) -> str:
    """Render a call as numbered lines: ``[turn] Speaker (stime s): text``."""
    return "\n".join(
        f"[{u.turn}] {u.speaker} ({u.stime:.1f}s): {u.text}" for u in utterances
    )
