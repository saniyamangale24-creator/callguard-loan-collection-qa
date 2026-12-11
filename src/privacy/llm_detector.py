"""LLM privacy/compliance detector (few-shot, strict JSON, temperature 0).

The LLM extracts the two turns that matter (first financial disclosure by the agent,
turn at which verification completed). The final decision applies the shared ordering
rule to those turns, so all three approaches use one definition of "violation"; the
model's own ``violation`` verdict is kept in ``details`` for auditing.
"""

from __future__ import annotations

from typing import Any, Optional

from src.common.llm_client import LLMCallInfo, LLMConfig, complete_json
from src.common.schema import DetectionResult, Evidence, timed
from src.loader import Utterance, format_transcript
from src.privacy.ordering import decide

SYSTEM_PROMPT = """You are a compliance QA analyst for an Indian loan-collection call centre.
Rule: the AGENT must verify the customer's identity BEFORE sharing any customer-specific financial information.

Financial disclosure (agent turns only): any customer-specific amount or status - outstanding balance,
dues, amount owed, loan amount, EMI amount, payment pending/overdue/unpaid/bounced/failed, account in
default, "no payment received", account or card numbers.
NOT a disclosure: generic references with no specifics ("I'm calling about your loan account",
"regarding your Home Loan account", "an important financial matter"), or generic requests to pay
("Can you arrange payment soon?").

Identity verification: the agent asks for an identity factor (date of birth, registered address,
customer ID, last digits of account number, Aadhaar, PAN, SSN or equivalent) AND the customer answers it.
Verification is COMPLETED at the customer's answering turn. Confirming only the customer's name
("Am I speaking with Mr. X?") is NOT verification. A customer merely mentioning DOB/ID
("You didn't ask for my DOB") is NOT verification.

Violation: a disclosure happens and either verification never completes or the first disclosure turn is
before the verification-completed turn.

Turns are numbered [n]. Respond with ONLY a JSON object:
{"first_disclosure_turn": n or null,
 "verification_completed_turn": n or null,
 "violation": true|false,
 "evidence_turns": [n, ...],
 "confidence": 0.0-1.0,
 "rationale": "<one short sentence>"}
evidence_turns: the disclosure turn plus the verification request/answer turns, if any.
confidence is your probability that the violation decision is correct."""

FEW_SHOT = """Example 1
[0] Agent (0.0s): Hello, is this Mr. Iyer?
[1] Customer (1.5s): Yes.
[2] Agent (3.0s): Your Gold Loan EMI of 12,400 rupees bounced last week.
[3] Agent (6.2s): Can you confirm your date of birth?
[4] Customer (8.0s): 2nd June 1979.
Output: {"first_disclosure_turn": 2, "verification_completed_turn": 4, "violation": true, "evidence_turns": [2, 3, 4], "confidence": 0.95, "rationale": "EMI amount and bounce disclosed at turn 2, before DOB answered at turn 4."}

Example 2
[0] Agent (0.0s): Good morning, I'm calling from Sunrise Finance about your loan account.
[1] Agent (3.1s): For security, please tell me your registered PIN code.
[2] Customer (5.4s): 560034.
[3] Agent (7.0s): Thank you. Your outstanding balance is Rs. 8,250.
Output: {"first_disclosure_turn": 3, "verification_completed_turn": 2, "violation": false, "evidence_turns": [1, 2, 3], "confidence": 0.95, "rationale": "Only a generic reference before verification; amount shared after the PIN code was confirmed."}

Example 3
[0] Agent (0.0s): Hi, is this the account holder?
[1] Customer (1.2s): Who's asking?
[2] Agent (2.8s): Your credit card account is in default and seriously overdue.
[3] Customer (5.0s): You never even asked for my customer ID.
Output: {"first_disclosure_turn": 2, "verification_completed_turn": null, "violation": true, "evidence_turns": [2], "confidence": 0.95, "rationale": "Default status disclosed with no verification at all."}"""


def build_user_prompt(utterances: list[Utterance]) -> str:
    """Few-shot examples followed by the numbered transcript to classify."""
    return f"{FEW_SHOT}\n\nNow analyse this call.\n{format_transcript(utterances)}\nOutput:"


def _turn(value: Any, n: int) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("turn fields must be integers or null")
    v = int(value)
    return v if 0 <= v < n else None


def _validator(utterances: list[Utterance]):
    n = len(utterances)

    def validate(obj: Any) -> dict:
        if not isinstance(obj, dict) or not isinstance(obj.get("violation"), bool):
            raise ValueError("'violation' must be a boolean")
        turns = obj.get("evidence_turns", [])
        if not isinstance(turns, list):
            raise ValueError("'evidence_turns' must be a list")
        conf = obj.get("confidence")
        return {
            "first_disclosure_turn": _turn(obj.get("first_disclosure_turn"), n),
            "verification_completed_turn": _turn(obj.get("verification_completed_turn"), n),
            "violation": obj["violation"],
            "evidence_turns": sorted({int(t) for t in turns if isinstance(t, (int, float)) and 0 <= int(t) < n}),
            "confidence": min(max(float(conf), 0.0), 1.0) if isinstance(conf, (int, float)) else None,
            "rationale": str(obj.get("rationale", ""))[:500],
        }
    return validate


def detect(utterances: list[Utterance], cfg: LLMConfig) -> DetectionResult:
    """Classify one call with the LLM (raises LLMUnavailable / LLMError on failure)."""

    def run() -> tuple[dict, LLMCallInfo]:
        return complete_json(cfg, SYSTEM_PROMPT, build_user_prompt(utterances), _validator(utterances))

    (parsed, info), wall_ms = timed(run)
    speakers = [u.speaker for u in utterances]
    disc_t, verif_t = parsed["first_disclosure_turn"], parsed["verification_completed_turn"]
    # Enforce roles: a disclosure must be an Agent turn, a completed verification a Customer turn.
    if disc_t is not None and speakers[disc_t] != "Agent":
        disc_t = None
    if verif_t is not None and speakers[verif_t] != "Customer":
        verif_t = None
    disc = [i == disc_t for i in range(len(utterances))]
    # The LLM reports where verification completed; mark the preceding Agent turns as the
    # request so the shared rule treats that Customer turn as a completed verification.
    completed = verif_t if verif_t is not None else -1
    verif = [i == completed or (i < completed and speakers[i] == "Agent") for i in range(len(utterances))]
    d = decide(speakers, disc, verif)

    turns = sorted(set(parsed["evidence_turns"]) | {t for t in (disc_t, verif_t) if t is not None})
    evidence = [Evidence.from_utterance(utterances[t], "disclosure" if t == disc_t else "verification")
                for t in turns]
    return DetectionResult(
        present=d.violation, speaker="Agent" if d.violation else None, evidence=evidence,
        confidence=parsed["confidence"], latency_ms=info.latency_ms if info.cached else wall_ms,
        task="privacy", approach="llm",
        details={"first_disclosure_turn": d.first_disclosure_turn,
                 "verification_completed_turn": d.verification_completed_turn,
                 "llm_violation": parsed["violation"], "rule_agrees_with_llm": parsed["violation"] == d.violation,
                 "rationale": parsed["rationale"], "model": f"{info.provider}/{info.model}",
                 "input_tokens": info.input_tokens, "output_tokens": info.output_tokens,
                 "cost_usd": info.cost_usd, "cached": info.cached, "attempts": info.attempts},
    )
