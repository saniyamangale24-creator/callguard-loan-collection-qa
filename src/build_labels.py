"""Build ground-truth labels from the manual utterance annotations.

Inputs
    data/raw/*.json                         the 100 calls
    data/labels/utterance_annotations.csv   one manual label per distinct utterance
                                            (names, lenders, products, amounts masked)
Outputs
    data/labels/utterances.csv  turn-level labels (training data for the ML approach)
    data/labels/labels.csv      call-level ground truth

The script fails loudly if any utterance has no annotation, and cross-checks the
derived call-level labels against the call lists written down while reading
every transcript (see ``EXPECTED`` below).

Usage:  python -m src.build_labels
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src.loader import Utterance, iter_calls
from src.privacy.ordering import decide

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
LABEL_DIR = ROOT / "data" / "labels"

_NAMES = r"\b(Suresh|Karan|Priya|Amit|Rohit|Vikram|Meera|Sneha|Pooja|Rahul|Neha|Deepak|Ankit|Sunil)\b"
_LENDERS = (
    r"(Urban Finance|EasyLoan Finance|XYZ Collections|Axis Collections|"
    r"Prime Capital|FinTrust|Capital Recoveries|ABC Finance)"
)
_PRODUCTS = r"(Personal Loan|Home Loan|Vehicle Loan|Business Loan|Credit Card)"

# Human-readable names for the 16 dialogue templates, keyed by first call using them.
TEMPLATE_NAMES = {
    "CALL_0001": "agent_abuse_job_loss",
    "CALL_0002": "customer_abuse_acct_digits",
    "CALL_0003": "agent_abuse_bloody_idiot",
    "CALL_0004": "noverif_looking_for",
    "CALL_0005": "noverif_owe_us_bounced",
    "CALL_0006": "clean_dob_plus_acct",
    "CALL_0007": "noverif_house_owner",
    "CALL_0008": "noverif_person_who_took_loan",
    "CALL_0010": "clean_acct_digits",
    "CALL_0014": "clean_aadhaar",
    "CALL_0017": "clean_dob_security",
    "CALL_0021": "clean_address_city",
    "CALL_0034": "customer_abuse_customer_id",
    "CALL_0044": "noverif_who_wants_to_know",
    "CALL_0062": "agent_abuse_leading_id",
    "CALL_0092": "customer_abuse_dob",
}

TEMPLATE_NOTES = {
    "agent_abuse_job_loss": "Agent profane ('damn', 'freaking', 'hell', 'shut up'); DOB verified before amount.",
    "customer_abuse_acct_digits": "Customer profane ('fuck', 'hell', 'assholes'); account digits verified first.",
    "agent_abuse_bloody_idiot": "Agent profane ('damn', 'bloody idiot'); product named generically before DOB - not a disclosure.",
    "noverif_looking_for": "Dues amount stated with no verification at all; customer points it out.",
    "noverif_owe_us_bounced": "Amount owed + EMI bounced with no verification.",
    "clean_dob_plus_acct": "DOB + account digits verified before EMI amount.",
    "noverif_house_owner": "Outstanding amount told to an unidentified 'owner of the house'. 'go fly a kite' is not profanity.",
    "noverif_person_who_took_loan": "EMI amount + default status with no verification.",
    "clean_acct_digits": "Account digits verified before amount; product named generically earlier.",
    "clean_aadhaar": "Aadhaar digits verified before amount.",
    "clean_dob_security": "DOB verified before amount.",
    "clean_address_city": "Registered city verified before amount.",
    "customer_abuse_customer_id": "Customer profane ('bullshit', 'damn fools', 'ass', 'piece of shit'); customer ID verified first.",
    "noverif_who_wants_to_know": "Outstanding balance stated before any verification.",
    "agent_abuse_leading_id": "Agent profane ('hell', 'bullshit', 'damn'). EDGE: leading verification (agent reads partial ID, customer confirms) - treated as verification, so no violation.",
    "customer_abuse_dob": "Customer profane ('hell', 'idiots', 'damn', 'bloody'); DOB verified first.",
}

# Call lists recorded while reading every transcript; the derived labels must match.
_r = lambda *ids: {f"CALL_{i:04d}" for i in ids}  # noqa: E731
EXPECTED = {
    "agent_profanity": _r(1, 3, 11, 15, 20, 46, 51, 62, 63, 66, 67, 73, 86, 90, 97),
    "customer_profanity": _r(2, 16, 29, 30, 34, 35, 39, 40, 68, 75, 87, 88, 92, 99, 100),
    "privacy_violation": _r(4, 5, 7, 8, 9, 13, 19, 23, 36, 38, 44, 59, 64, 65, 72, 74, 78, 81, 83, 96),
}


def normalize(text: str) -> str:
    """Mask call-specific slots so each distinct utterance is annotated once."""
    t = re.sub(r"\b(Mr|Ms)\. ", "", text)
    t = re.sub(_NAMES, "{name}", t)
    t = re.sub(_LENDERS, "{lender}", t)
    t = re.sub(_PRODUCTS, "{product}", t)
    return re.sub(r"\b\d{4,6} rupees", "{amount} rupees", t)


def _turns(rows: pd.DataFrame, col: str, speaker: str) -> str:
    sel = rows[(rows[col] == 1) & (rows["speaker"] == speaker)]
    return "|".join(str(t) for t in sel["turn"])


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(utterances_df, labels_df)`` built from the annotations."""
    ann = pd.read_csv(LABEL_DIR / "utterance_annotations.csv", keep_default_na=False)
    key = dict(zip(zip(ann["speaker"], ann["normalized_text"]), ann.to_dict("records")))
    if len(key) != len(ann):
        raise ValueError("Duplicate rows in utterance_annotations.csv")

    calls: list[tuple[str, list[Utterance]]] = list(iter_calls(RAW_DIR))
    signatures: dict[tuple, str] = {}
    utt_rows, missing = [], []
    template_of: dict[str, str] = {}
    for call_id, utts in calls:
        sig = tuple((u.speaker, normalize(u.text)) for u in utts)
        template_of[call_id] = signatures.setdefault(sig, TEMPLATE_NAMES.get(call_id, f"unknown_{call_id}"))
        for u in utts:
            a = key.get((u.speaker, normalize(u.text)))
            if a is None:
                missing.append((call_id, u.turn, u.text))
                continue
            utt_rows.append({
                "call_id": call_id, "turn": u.turn, "speaker": u.speaker, "text": u.text,
                "stime": u.stime, "is_profane": int(a["is_profane"]),
                "is_disclosure": int(a["is_disclosure"]), "is_verification": int(a["is_verification"]),
                "template_id": template_of[call_id],
            })
    if missing:
        raise ValueError(f"{len(missing)} utterances have no annotation, e.g. {missing[:3]}")
    unknown = sorted({t for t in template_of.values() if t.startswith("unknown_")})
    if unknown:
        raise ValueError(f"Unnamed templates first seen in: {unknown}")

    utt = pd.DataFrame(utt_rows)
    label_rows = []
    for call_id, rows in utt.groupby("call_id", sort=True):
        d = decide(rows["speaker"].tolist(), rows["is_disclosure"].astype(bool).tolist(),
                   rows["is_verification"].astype(bool).tolist())
        ap, cp = _turns(rows, "is_profane", "Agent"), _turns(rows, "is_profane", "Customer")
        evidence = (f"agent_profanity={ap or '-'}; customer_profanity={cp or '-'}; "
                    f"first_disclosure={d.first_disclosure_turn if d.first_disclosure_turn is not None else '-'}; "
                    f"verification_completed={d.verification_completed_turn if d.verification_completed_turn is not None else '-'}")
        tpl = template_of[call_id]
        label_rows.append({
            "call_id": call_id, "agent_profanity": int(bool(ap)), "customer_profanity": int(bool(cp)),
            "privacy_violation": int(d.violation), "evidence_turns": evidence,
            "notes": TEMPLATE_NOTES[tpl], "template_id": tpl,
        })
    labels = pd.DataFrame(label_rows)

    for col, expected in EXPECTED.items():
        got = set(labels.loc[labels[col] == 1, "call_id"])
        if got != expected:
            raise AssertionError(f"{col}: derived labels differ from manual review. "
                                 f"extra={sorted(got - expected)} missing={sorted(expected - got)}")
    return utt, labels


def main() -> None:
    """Build and write both label files, then print a short summary."""
    utt, labels = build()
    utt.to_csv(LABEL_DIR / "utterances.csv", index=False)
    labels.to_csv(LABEL_DIR / "labels.csv", index=False)
    print(f"utterances.csv: {len(utt)} rows | labels.csv: {len(labels)} calls | "
          f"templates: {labels['template_id'].nunique()}")
    print(labels[["agent_profanity", "customer_profanity", "privacy_violation"]].sum().to_string())
    print(utt[["is_profane", "is_disclosure", "is_verification"]].sum().to_string())


if __name__ == "__main__":
    main()
