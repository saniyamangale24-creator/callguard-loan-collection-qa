import pytest

from src.loader import Utterance
from src.privacy.ordering import decide
from src.privacy.regex_detector import detect, disclosure_terms, looks_like_answer, verification_request_terms


def _call(*turns):
    return [Utterance(i, s, t, float(i), float(i) + 0.5) for i, (s, t) in enumerate(turns)]


@pytest.mark.parametrize("text", [
    "Your EMI of 62304 rupees is overdue.", "You owe Rs. 5,000.", "Outstanding: ₹12,500",
    "Your EMI is bounced.", "The account is seriously overdue.", "Your account is in default.",
    "Your auto-debit payment failed yesterday.", "I do not see a payment in the system.",
    "Your loan amount is 2 lakh.", "Your account number is 99812345.",
])
def test_disclosures(text):
    assert disclosure_terms(text), text


@pytest.mark.parametrize("text", [
    "I am calling about your loan account.", "This is regarding your Vehicle Loan account.",
    "Can you arrange payment soon?", "We need the payment today.",
    "This is regarding a very important financial matter.", "Thank you for your time.",
    "Confirm your customer ID ending with 4412.",
])
def test_generic_statements_are_not_disclosures(text):
    assert not disclosure_terms(text), disclosure_terms(text)


@pytest.mark.parametrize("text", [
    "Please confirm your date of birth.", "Can you confirm your registered address city?",
    "Please confirm the last four digits of your Aadhaar card.", "Please confirm your customer ID.",
    "What is your PAN number?", "To discuss your account, I need to verify your identity.",
])
def test_verification_requests(text):
    assert verification_request_terms(text)


@pytest.mark.parametrize("text, expected", [
    ("5th July 1985.", True), ("Pune.", True), ("CID77821, yes.", True), ("Yes, that is mine.", True),
    ("22nd January 1992. Now what?", True), ("Why do you need that?", False),
    ("No, I won't share that.", False), ("Who is this?", False),
])
def test_customer_answers(text, expected):
    assert looks_like_answer(text) is expected


def test_violation_when_disclosure_precedes_verification():
    r = detect(_call(("Agent", "Hi, is this Amit?"), ("Customer", "Yes."),
                     ("Agent", "Your EMI of 5000 rupees is overdue."),
                     ("Agent", "Please confirm your date of birth."), ("Customer", "1st May 1990.")))
    assert r.present and r.speaker == "Agent"
    assert r.details["first_disclosure_turn"] == 2 and r.details["verification_completed_turn"] == 4


def test_no_violation_when_verified_first():
    r = detect(_call(("Agent", "Please confirm your date of birth."), ("Customer", "1st May 1990."),
                     ("Agent", "Your outstanding balance is 5000 rupees.")))
    assert not r.present and r.details["verification_completed_turn"] == 1


def test_customer_mentioning_dob_is_not_verification():
    r = detect(_call(("Agent", "Your EMI of 8000 rupees has failed."),
                     ("Customer", "You didn't ask for my DOB or account number.")))
    assert r.present and r.details["verification_completed_turn"] is None


def test_unanswered_request_does_not_complete_verification():
    r = detect(_call(("Agent", "Please confirm your date of birth."), ("Customer", "Why do you need it?"),
                     ("Agent", "You owe 4000 rupees.")))
    assert r.present


def test_ordering_rule_edge_cases():
    sp = ["Agent", "Customer", "Agent"]
    assert not decide(sp, [False, False, False], [False, False, False]).violation  # nothing disclosed
    assert decide(sp, [False, False, True], [False, True, False]).violation  # customer verif w/o ask
    assert not decide(sp, [False, False, True], [True, True, False]).violation
