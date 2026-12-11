import json

import pytest

from src.loader import CallValidationError, format_transcript, load_call, loads_call


def _u(speaker="Agent", text="hi", stime=0.0, etime=1.0):
    return {"speaker": speaker, "text": text, "stime": stime, "etime": etime}


def test_valid_call_parses():
    utts = loads_call(json.dumps([_u(), _u("Customer", "hello", 1.2, 2.0)]))
    assert [u.turn for u in utts] == [0, 1]
    assert utts[1].speaker == "Customer"
    assert "[1] Customer (1.2s): hello" in format_transcript(utts)


@pytest.mark.parametrize("payload, message", [
    ("not json", "not valid JSON"),
    (json.dumps({"speaker": "Agent"}), "JSON array"),
    (json.dumps([]), "no utterances"),
    (json.dumps(["x"]), "not a JSON object"),
    (json.dumps([{"speaker": "Agent", "text": "x"}]), "missing field"),
    (json.dumps([_u(speaker="Bot")]), "expected 'Agent' or 'Customer'"),
    (json.dumps([_u(text=5)]), "'text' must be a string"),
    (json.dumps([_u(stime="a")]), "must be numbers"),
    (json.dumps([_u(stime=3.0, etime=1.0)]), "before 'stime'"),
])
def test_invalid_calls_raise_friendly_errors(payload, message):
    with pytest.raises(CallValidationError, match=message):
        loads_call(payload)


def test_dataset_file_loads():
    utts = load_call("data/raw/CALL_0001.json")
    assert utts[0].speaker == "Agent" and len(utts) == 9
