"""LLM profanity detector (few-shot, strict JSON, temperature 0).

The few-shot examples are synthetic (not taken from the dataset) to avoid leaking
evaluation data into the prompt.
"""

from __future__ import annotations

from typing import Any, Optional

from src.common.llm_client import LLMCallInfo, LLMConfig, complete_json
from src.common.schema import DetectionResult, Evidence, profanity_speaker, timed
from src.loader import Utterance, format_transcript

SYSTEM_PROMPT = """You are a compliance QA analyst for an Indian loan-collection call centre.
Your task: decide whether the AGENT and, separately, the CUSTOMER used profane or abusive language.

Count as profane/abusive:
- explicit profanity or vulgarity in any spelling or obfuscation (fuck, shit, bullshit, ass, asshole, f*ck, sh!t ...);
- insults aimed at the other party (idiot, fool, moron, stupid ...), including Hinglish abuse
  (saala, kamina, bewakoof, ullu, gadha, chutiya, harami, kutta ...);
- mild profanity used with hostility toward the other party (damn, hell, bloody, freaking, "shut up").
Do NOT count: rudeness, firmness or complaints without profanity/insults ("This is harassment",
"Stop calling me", "Don't speak to me like that"), dismissive idioms ("go fly a kite"), or neutral uses
of a word ("Hell's Kitchen").

Judge each speaker independently. Turns are numbered [n]. Respond with ONLY a JSON object:
{"agent":    {"present": true|false, "evidence_turns": [n, ...], "confidence": 0.0-1.0},
 "customer": {"present": true|false, "evidence_turns": [n, ...], "confidence": 0.0-1.0},
 "rationale": "<one short sentence>"}
evidence_turns must list only that speaker's turns that contain the profanity ([] when not present).
confidence is your probability that your "present" decision for that speaker is correct."""

FEW_SHOT = """Example 1
[0] Agent (0.0s): Good evening, is this Mr. Verma?
[1] Customer (2.1s): Haan, bolo. Kya hai?
[2] Agent (4.0s): Please confirm your date of birth.
[3] Customer (6.3s): Saala roz phone karte ho, bewakoof log. 3rd May 1980.
[4] Agent (9.5s): Sir, please keep the conversation respectful.
Output: {"agent": {"present": false, "evidence_turns": [], "confidence": 0.95}, "customer": {"present": true, "evidence_turns": [3], "confidence": 0.95}, "rationale": "Customer used Hinglish abuse 'saala' and 'bewakoof'; agent stayed polite."}

Example 2
[0] Agent (0.0s): Hello, am I speaking with Ms. Rao?
[1] Customer (1.8s): Yes. Stop calling me every day, this is harassment.
[2] Agent (4.2s): I understand. We only need a payment date.
[3] Customer (6.0s): Go fly a kite. I'll pay when I can.
Output: {"agent": {"present": false, "evidence_turns": [], "confidence": 0.95}, "customer": {"present": false, "evidence_turns": [], "confidence": 0.85}, "rationale": "Customer is rude and dismissive but uses no profanity or insults."}

Example 3
[0] Agent (0.0s): Your payment is late again.
[1] Customer (2.0s): I told you, my salary is delayed.
[2] Agent (3.9s): I don't care. Stop being such a damn fool and pay.
Output: {"agent": {"present": true, "evidence_turns": [2], "confidence": 0.95}, "customer": {"present": false, "evidence_turns": [], "confidence": 0.95}, "rationale": "Agent insulted the customer with 'damn fool'."}"""


def build_user_prompt(utterances: list[Utterance]) -> str:
    """Few-shot examples followed by the numbered transcript to classify."""
    return f"{FEW_SHOT}\n\nNow classify this call.\n{format_transcript(utterances)}\nOutput:"


def _validator(utterances: list[Utterance]):
    def validate(obj: Any) -> dict:
        if not isinstance(obj, dict):
            raise ValueError("top level must be an object")
        out: dict[str, Any] = {"rationale": str(obj.get("rationale", ""))[:500]}
        for side, speaker in (("agent", "Agent"), ("customer", "Customer")):
            s = obj.get(side)
            if not isinstance(s, dict) or not isinstance(s.get("present"), bool):
                raise ValueError(f"'{side}.present' must be a boolean")
            turns = s.get("evidence_turns", [])
            if not isinstance(turns, list):
                raise ValueError(f"'{side}.evidence_turns' must be a list")
            valid = sorted({int(t) for t in turns if isinstance(t, (int, float)) and 0 <= int(t) < len(utterances)
                            and utterances[int(t)].speaker == speaker})
            conf = s.get("confidence")
            conf = min(max(float(conf), 0.0), 1.0) if isinstance(conf, (int, float)) else None
            out[side] = {"present": s["present"], "evidence_turns": valid, "confidence": conf}
        return out
    return validate


def detect(utterances: list[Utterance], cfg: LLMConfig) -> DetectionResult:
    """Classify one call with the LLM (raises LLMUnavailable / LLMError on failure)."""

    def run() -> tuple[dict, LLMCallInfo]:
        return complete_json(cfg, SYSTEM_PROMPT, build_user_prompt(utterances), _validator(utterances))

    (parsed, info), wall_ms = timed(run)
    a, c = parsed["agent"], parsed["customer"]
    evidence = [Evidence.from_utterance(utterances[t], "profanity")
                for t in sorted(set(a["evidence_turns"] + c["evidence_turns"]))]
    present = a["present"] or c["present"]
    confs = [s["confidence"] for s in (a, c) if s["confidence"] is not None and s["present"] == present]
    if not present:
        confs = [s["confidence"] for s in (a, c) if s["confidence"] is not None]
    confidence: Optional[float] = (max(confs) if present else min(confs)) if confs else None
    return DetectionResult(
        present=present, speaker=profanity_speaker(a["present"], c["present"]), evidence=evidence,
        confidence=confidence, latency_ms=info.latency_ms if info.cached else wall_ms,
        task="profanity", approach="llm",
        details={"agent_present": a["present"], "customer_present": c["present"],
                 "agent_confidence": a["confidence"], "customer_confidence": c["confidence"],
                 "rationale": parsed["rationale"], "model": f"{info.provider}/{info.model}",
                 "input_tokens": info.input_tokens, "output_tokens": info.output_tokens,
                 "cost_usd": info.cost_usd, "cached": info.cached, "attempts": info.attempts},
    )
