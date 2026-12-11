"""Smoke tests for the shipped ML models and the shared detector registry."""

from src import detectors
from src.loader import load_call


def test_ml_detectors_on_known_calls():
    agent_abuse = load_call("data/raw/CALL_0001.json")
    r = detectors.run("profanity", "ml", agent_abuse)
    assert r.details["agent_present"] and not r.details["customer_present"] and 0 <= r.confidence <= 1

    violation = load_call("data/raw/CALL_0004.json")
    p = detectors.run("privacy", "ml", violation)
    assert p.present and p.speaker == "Agent" and p.details["first_disclosure_turn"] == 2

    clean = load_call("data/raw/CALL_0010.json")
    assert not detectors.run("privacy", "ml", clean).present
    assert not detectors.run("profanity", "ml", clean).present
