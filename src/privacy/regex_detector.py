"""Rule-based privacy/compliance detector.

Turn-level rules:

* **Disclosure** (Agent turns): a money amount (``₹``, ``Rs``, ``INR``, ``rupees``,
  ``lakh``) or a customer-specific status / balance term (outstanding, overdue, unpaid,
  pending, dues, owe, bounced, in default, EMI ... failed, balance, arrears, "no payment
  received"), or an account/card number read out.
* **Verification request** (Agent turns): mentions an identity factor (DOB, address,
  customer ID, account digits, Aadhaar, PAN, SSN...) or "verify your identity".
* **Verification answer** (Customer turns): the next Customer turn after a pending
  request that looks like an answer (a date, digits, an ID, an affirmation, or a short
  non-refusal reply).

The call-level decision uses the shared ordering rule in :mod:`src.privacy.ordering`.
"""

from __future__ import annotations

import re

from src.common.schema import DetectionResult, Evidence, timed
from src.loader import Utterance
from src.privacy.ordering import decide

_I = re.IGNORECASE

AMOUNT = re.compile(
    r"(?:₹|\brs\.?|\binr)\s*\d[\d,]*(?:\.\d+)?"
    r"|\b\d[\d,]*(?:\.\d+)?\s*(?:rupees|rs\b|inr\b|lakhs?\b|crores?\b)",
    _I,
)
STATUS_TERMS: list[tuple[str, re.Pattern[str]]] = [
    ("outstanding", re.compile(r"\boutstanding\b", _I)),
    ("overdue", re.compile(r"\boverdue\b|\bpast\s+due\b", _I)),
    ("unpaid", re.compile(r"\bunpaid\b", _I)),
    ("pending", re.compile(r"\bpending\b", _I)),
    ("dues", re.compile(r"\bdues\b|\bdue\s+(?:amount|date)\b|\bis\s+due\b", _I)),
    ("owe", re.compile(r"\bowe[sd]?\b", _I)),
    ("bounced", re.compile(r"\bbounced?\b", _I)),
    ("default", re.compile(r"\bin\s+default\b|\bdefaulted\b", _I)),
    ("failed payment", re.compile(r"\b(?:emi|payment|instal+ment|auto-?debit|mandate)s?\b[^.?!]{0,40}\bfailed\b", _I)),
    ("balance", re.compile(r"\bbalance\b", _I)),
    ("arrears", re.compile(r"\barrears\b", _I)),
    ("no payment received", re.compile(
        r"\b(?:do\s+not|don't|did\s+not|didn't|have\s+not|haven't)\s+(?:see|seen|receive[d]?)\s+(?:a|any|the|your)?\s*payment", _I)),
    ("account number", re.compile(
        r"\b(?:account|a/c|card|loan)\s*(?:number|no\.?)?\s*(?:is|ending\s+(?:with|in))\s*[x*\d]{3,}", _I)),
]

ID_FACTORS = re.compile(
    r"\b(?:date\s+of\s+birth|d\.?o\.?b|birth\s*date|registered\s+address|address|pin\s*code|"
    r"customer\s+id|account\s+number|last\s+(?:four|4)\s+digits|aadh?aar|pan(?:\s+card|\s+number)?|"
    r"ssn|social\s+security|mother'?s\s+maiden|verify\s+your\s+identity|for\s+verification|"
    r"security\s+question)\b",
    _I,
)
ANSWER = re.compile(
    r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?,?\s+\d{2,4}\b"
    r"|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{3,}\b|\b[A-Z]{2,}\d{2,}\b|\b[A-Z]{5}\d{4}[A-Z]\b"
    r"|\b(?:yes|yeah|yep|correct|right|that'?s\s+(?:me|mine|right|correct)|that\s+is\s+(?:me|mine|correct))\b",
    _I,
)
REFUSAL = re.compile(r"\b(?:no|not|won't|will\s+not|why|who|don't|refuse|never)\b|\?", _I)


def disclosure_terms(text: str) -> list[str]:
    """Return the disclosure cues found in an (Agent) utterance."""
    terms = [m.group(0) for m in AMOUNT.finditer(text)]
    terms += [name for name, pat in STATUS_TERMS if pat.search(text)]
    return terms


def verification_request_terms(text: str) -> list[str]:
    """Return identity-factor cues found in an (Agent) utterance."""
    return [m.group(0) for m in ID_FACTORS.finditer(text)]


def looks_like_answer(text: str) -> bool:
    """Whether a Customer reply to a verification request looks like it supplies the factor."""
    if ANSWER.search(text):
        return True
    words = re.findall(r"[A-Za-z0-9']+", text)
    return 0 < len(words) <= 6 and not REFUSAL.search(text)


def label_turns(utterances: list[Utterance]) -> tuple[list[bool], list[bool], dict[int, list[str]]]:
    """Label every turn as disclosure / verification and collect matched terms per turn."""
    disc, verif = [], []
    terms: dict[int, list[str]] = {}
    pending_request = False
    for u in utterances:
        d = v = False
        if u.speaker == "Agent":
            dt = disclosure_terms(u.text)
            vt = verification_request_terms(u.text)
            d, v = bool(dt), bool(vt)
            if v:
                pending_request = True
            if dt or vt:
                terms[u.turn] = dt + vt
        elif pending_request and looks_like_answer(u.text):
            v = True
            pending_request = False
            terms[u.turn] = ["answer"]
        disc.append(d)
        verif.append(v)
    return disc, verif, terms


def detect(utterances: list[Utterance]) -> DetectionResult:
    """Flag calls where the agent discloses financial details before verification completes."""

    def run() -> DetectionResult:
        disc, verif, terms = label_turns(utterances)
        decision = decide([u.speaker for u in utterances], disc, verif)
        evidence: list[Evidence] = []
        if decision.first_disclosure_turn is not None:
            u = utterances[decision.first_disclosure_turn]
            evidence.append(Evidence.from_utterance(u, "disclosure", terms.get(u.turn)))
        for u in utterances:
            if verif[u.turn]:
                evidence.append(Evidence.from_utterance(u, "verification", terms.get(u.turn)))
        evidence.sort(key=lambda e: e.turn)
        return DetectionResult(
            present=decision.violation, speaker="Agent" if decision.violation else None,
            evidence=evidence, confidence=None, latency_ms=0.0, task="privacy", approach="regex",
            details={"first_disclosure_turn": decision.first_disclosure_turn,
                     "verification_completed_turn": decision.verification_completed_turn,
                     "disclosure_turns": [i for i, x in enumerate(disc) if x],
                     "verification_turns": [i for i, x in enumerate(verif) if x]},
        )

    result, ms = timed(run)
    result.latency_ms = ms
    return result
