"""LLM plumbing tests with a mocked provider (no network, no API key needed)."""

import json

import pytest

from src.common import llm_client
from src.common.llm_client import LLMConfig, LLMUnavailable, extract_json
from src.loader import Utterance
from src.privacy import llm_detector as privacy_llm
from src.profanity import llm_detector as profanity_llm

CALL = [Utterance(0, "Agent", "Your EMI of 5000 rupees is overdue.", 0.0, 2.0),
        Utterance(1, "Agent", "Please confirm your date of birth.", 2.5, 4.0),
        Utterance(2, "Customer", "1st May 1990. Go to hell.", 4.5, 6.0)]


@pytest.fixture()
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_client, "CACHE_DIR", tmp_path)
    return LLMConfig("gemini", "gemini-2.5-flash", "test-key")


def _mock(monkeypatch, replies):
    calls = []

    def fake(cfg, system, user):
        calls.append(user)
        return replies[len(calls) - 1], 100, 20
    monkeypatch.setattr(llm_client, "_raw_call", fake)
    return calls


def test_extract_json_repairs_fences_prose_and_trailing_commas():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": [1, 2,],} hope this helps') == {"a": [1, 2]}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_profanity_parses_and_caches(cfg, monkeypatch):
    reply = json.dumps({"agent": {"present": False, "evidence_turns": [], "confidence": 0.9},
                        "customer": {"present": True, "evidence_turns": [2, 0, 99], "confidence": 0.8},
                        "rationale": "hell"})
    calls = _mock(monkeypatch, [reply])
    r = profanity_llm.detect(CALL, cfg)
    assert r.present and r.speaker == "Customer" and [e.turn for e in r.evidence] == [2]  # 0/99 dropped
    assert r.details["input_tokens"] == 100 and r.details["cost_usd"] > 0 and not r.details["cached"]
    r2 = profanity_llm.detect(CALL, cfg)  # served from cache, no new request
    assert r2.details["cached"] and len(calls) == 1


def test_invalid_json_is_retried_once(cfg, monkeypatch):
    good = json.dumps({"first_disclosure_turn": 0, "verification_completed_turn": 2, "violation": True,
                       "evidence_turns": [0, 1, 2], "confidence": 0.9, "rationale": "x"})
    calls = _mock(monkeypatch, ["not json", good])
    r = privacy_llm.detect(CALL, cfg)
    assert len(calls) == 2 and "previous reply was invalid" in calls[1]
    assert r.present and r.details["first_disclosure_turn"] == 0 and r.details["attempts"] == 2


def test_privacy_decision_uses_ordering_rule_and_roles(cfg, monkeypatch):
    # LLM says no violation, but its own turns show disclosure (t0) before verification (t2).
    reply = json.dumps({"first_disclosure_turn": 0, "verification_completed_turn": 2, "violation": False,
                        "evidence_turns": [0], "confidence": 0.7, "rationale": "x"})
    _mock(monkeypatch, [reply])
    r = privacy_llm.detect(CALL, cfg)
    assert r.present and r.details["rule_agrees_with_llm"] is False


def test_missing_key_without_cache_raises(cfg, monkeypatch):
    with pytest.raises(LLMUnavailable):
        profanity_llm.detect(CALL, LLMConfig("gemini", "gemini-2.5-flash", None))


def test_config_from_secrets_mapping(monkeypatch):
    for k in ("LLM_PROVIDER", "LLM_MODEL", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    c = llm_client.config_from_env({"GROQ_API_KEY": "g"})
    assert c.provider == "groq" and c.model == "llama-3.3-70b-versatile" and c.available
    assert not llm_client.config_from_env({}).available
