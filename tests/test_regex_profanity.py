import pytest

from src.loader import Utterance
from src.profanity.regex_detector import detect, find_terms


@pytest.mark.parametrize("text", [
    "Oh for fuck's sake", "you assholes", "This is bullshit", "you piece of shit",
    "Don't act like a bloody idiot", "Pay the freaking money", "Just shut up and pay",
    "What the hell is wrong with you", "you damn fools",
    # obfuscation
    "f*ck off", "f**k this", "what a sh!t service", "$hit", "f.u.c.k", "fuuuuck you", "a$$hole",
    # Hinglish
    "saala kya bol raha hai", "tu bewakoof hai", "kamina insaan", "chup kar", "ullu ka pattha",
])
def test_profane_texts_hit(text):
    assert find_terms(text), text


@pytest.mark.parametrize("text", [
    "Hello, am I speaking with Mr. Amit?", "Please assess the class schedule", "He'll call you back",
    "This is harassment.", "Stop calling me.", "Maybe you should go fly a kite.",
    "I'll have a bloody mary", "Dinner at Hell's Kitchen", "Shell petrol pump", "Sussex address",
    "Your EMI of 4452 rupees is pending", "The assistant will pass the message",
])
def test_clean_texts_do_not_hit(text):
    assert not find_terms(text), find_terms(text)


def test_longest_match_wins():
    hits = find_terms("total bullshit")
    assert [h.term for h in hits] == ["bullshit"]


def _call(*turns):
    return [Utterance(i, s, t, float(i), float(i) + 0.5) for i, (s, t) in enumerate(turns)]


def test_speakers_kept_separate():
    r = detect(_call(("Agent", "Pay now."), ("Customer", "Go to hell.")))
    assert r.present and r.speaker == "Customer"
    assert r.details == {**r.details, "agent_present": False, "customer_present": True}
    assert r.evidence[0].turn == 1 and r.evidence[0].terms == ["hell"]


def test_both_speakers_and_clean_call():
    both = detect(_call(("Agent", "Shut up, idiot."), ("Customer", "You bastard.")))
    assert both.speaker == "Both"
    clean = detect(_call(("Agent", "Hello."), ("Customer", "Hi.")))
    assert not clean.present and clean.speaker is None and clean.evidence == []
