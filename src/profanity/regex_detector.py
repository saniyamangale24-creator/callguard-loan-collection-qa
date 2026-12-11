"""Rule-based profanity detector: curated English + Hinglish lexicon.

Each lexicon entry is compiled into an obfuscation-tolerant pattern:

* leetspeak substitutions (``sh!t``, ``$hit``, ``a55``),
* masking characters inside a word (``f*ck``, ``f**k``) - the first letter must be real,
* repeated letters (``fuuuck``, ``saaala``),
* separators between letters (``f.u.c.k``, ``f-u-c-k``),
* word boundaries so ``hello``, ``assess`` or ``class`` never match.

A small allowlist removes known benign phrases (``bloody mary``, ``hell's kitchen``)
before matching. Every hit records its speaker, so agent- and customer-side results
stay separate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from src.common.schema import DetectionResult, Evidence, profanity_speaker, timed
from src.loader import Utterance

# Characters that may stand in for a letter. "*" (masking) is added for non-initial letters.
_LEET: dict[str, str] = {
    "a": "a@4", "b": "b8", "c": "c(", "e": "e3", "g": "g9", "i": "i1!|", "l": "l1|",
    "o": "o0", "s": "s$5", "t": "t7+", "u": "uv", "z": "z2",
}
_SEP = r"[.\-_]?"

# (canonical term, spelling variants, allowed suffixes, category)
LEXICON: list[tuple[str, list[str], list[str], str]] = [
    # explicit profanity
    ("fuck", ["fuck", "fuk", "fck", "phuck"], ["", "s", "ed", "er", "ers", "ing", "in", "face", "wit"], "explicit"),
    ("motherfucker", ["motherfuck"], ["er", "ers", "ing"], "explicit"),
    ("shit", ["shit", "sht"], ["", "s", "ty", "head", "heads", "hole", "ting"], "explicit"),
    ("bullshit", ["bullshit"], ["", "ting"], "explicit"),
    ("asshole", ["asshole", "arsehole"], ["", "s"], "explicit"),
    ("ass", ["ass", "arse"], [""], "explicit"),
    ("dumbass", ["dumbass", "jackass"], ["", "es"], "explicit"),
    ("bitch", ["bitch"], ["", "es", "y", "ing"], "explicit"),
    ("bastard", ["bastard"], ["", "s"], "explicit"),
    ("dick", ["dick"], ["", "head", "heads"], "explicit"),
    ("cunt", ["cunt"], ["", "s"], "explicit"),
    ("prick", ["prick"], ["", "s"], "explicit"),
    ("piss", ["piss"], ["", "ed", "ing"], "explicit"),
    ("wanker", ["wanker", "twat"], ["", "s"], "explicit"),
    ("whore", ["whore", "slut"], ["", "s"], "explicit"),
    # insults aimed at a person
    ("idiot", ["idiot"], ["", "s", "ic"], "insult"),
    ("stupid", ["stupid"], ["", "s"], "insult"),
    ("moron", ["moron"], ["", "s", "ic"], "insult"),
    ("fool", ["fool"], ["", "s"], "insult"),
    ("imbecile", ["imbecile"], ["", "s"], "insult"),
    ("loser", ["loser"], ["", "s"], "insult"),
    ("scum", ["scum"], ["", "bag", "bags"], "insult"),
    ("retard", ["retard"], ["", "s", "ed"], "insult"),
    # mild profanity (counted: in this domain it is used at the other party)
    ("damn", ["damn", "dammit", "goddamn"], ["", "ed", "it", "n"], "mild"),
    ("hell", ["hell"], [""], "mild"),
    ("bloody", ["bloody"], [""], "mild"),
    ("freaking", ["freaking", "frigging", "friggin", "freakin"], [""], "mild"),
    ("crap", ["crap"], ["", "py"], "mild"),
    # Hinglish abuse
    ("saala", ["saala", "sala", "saale", "saali"], [""], "hinglish"),
    ("kamina", ["kamina", "kameena", "kamine", "kameene", "kamini"], [""], "hinglish"),
    ("bewakoof", ["bewakoof", "bewkoof", "bevakoof", "bewakuf"], ["", "on"], "hinglish"),
    ("ullu", ["ullu"], [""], "hinglish"),
    ("gadha", ["gadha", "gadhe", "gadhi"], [""], "hinglish"),
    ("chutiya", ["chutiya", "chutiye", "chutia", "chootiya"], ["", "pa"], "hinglish"),
    ("harami", ["harami", "haraami", "haramkhor", "haramzada", "haramzade"], [""], "hinglish"),
    ("madarchod", ["madarchod", "maderchod"], [""], "hinglish"),
    ("behenchod", ["behenchod", "bhenchod", "benchod", "bhencho"], [""], "hinglish"),
    ("bhosdike", ["bhosdike", "bhosadike", "bhosdi"], ["", "ke"], "hinglish"),
    ("gandu", ["gandu"], [""], "hinglish"),
    ("kutta", ["kutta", "kutte", "kutti", "kuttiya", "kamine kutte"], [""], "hinglish"),
    ("nalayak", ["nalayak", "nalaayak"], [""], "hinglish"),
]

# Multi-word phrases kept as raw regexes.
PHRASES: list[tuple[str, str, str]] = [
    ("shut up", r"\bshut\s+(?:the\s+\w+\s+)?up\b", "mild"),
    ("chup kar", r"\bchup\s+kar\b", "hinglish"),
]

# Benign phrases blanked out before matching.
ALLOWLIST: list[str] = [
    r"hell'?s\s+kitchen", r"hell\s+or\s+high\s+water", r"bloody\s+mary", r"bloody\s+nose",
    r"dick'?s\s+sporting", r"moby\s+dick", r"\bsala\s+(?:mandi|road)",
]

SEVERITY = {"explicit": 1.0, "insult": 0.9, "hinglish": 0.9, "mild": 0.6}


@dataclass(frozen=True)
class TermHit:
    """A lexicon hit inside one utterance."""

    term: str
    category: str
    matched: str
    start: int
    end: int


def _letter_class(ch: str, first: bool) -> str:
    alts = _LEET.get(ch, ch) + ("" if first else "*")
    return "[" + re.escape(alts) + "]+"


def _word_pattern(word: str) -> str:
    """Obfuscation-tolerant pattern for one spelling (letters only; spaces kept literal)."""
    parts = [_letter_class(ch, i == 0) if ch.isalpha() else re.escape(ch) for i, ch in enumerate(word)]
    return _SEP.join(parts)


@lru_cache(maxsize=1)
def _compiled() -> list[tuple[str, str, re.Pattern[str]]]:
    pats: list[tuple[str, str, re.Pattern[str]]] = []
    for term, variants, suffixes, cat in LEXICON:
        body = "|".join(_word_pattern(v) for v in variants)
        suf = "|".join(re.escape(s) for s in suffixes if s)
        regex = rf"(?<![A-Za-z0-9])(?:{body})(?:{suf})?(?![A-Za-z])" if suf else \
            rf"(?<![A-Za-z0-9])(?:{body})(?![A-Za-z])"
        pats.append((term, cat, re.compile(regex, re.IGNORECASE)))
    for term, regex, cat in PHRASES:
        pats.append((term, cat, re.compile(regex, re.IGNORECASE)))
    return pats


_ALLOW = re.compile("|".join(ALLOWLIST), re.IGNORECASE)


def find_terms(text: str) -> list[TermHit]:
    """Return all lexicon hits in ``text`` (allowlisted phrases excluded), ordered by position."""
    clean = _ALLOW.sub(lambda m: " " * len(m.group(0)), text)
    hits: list[TermHit] = []
    taken: list[tuple[int, int]] = []
    # Longer terms first so "bullshit" wins over "shit" and "asshole" over "ass".
    for term, cat, pat in sorted(_compiled(), key=lambda x: -len(x[0])):
        for m in pat.finditer(clean):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            hits.append(TermHit(term, cat, text[m.start():m.end()], m.start(), m.end()))
    return sorted(hits, key=lambda h: h.start)


def detect(utterances: list[Utterance]) -> DetectionResult:
    """Flag agent- and customer-side profanity in one call."""

    def run() -> DetectionResult:
        evidence: list[Evidence] = []
        flags = {"Agent": False, "Customer": False}
        severity = {"Agent": 0.0, "Customer": 0.0}
        for u in utterances:
            hits = find_terms(u.text)
            if not hits:
                continue
            flags[u.speaker] = True
            severity[u.speaker] = max(severity[u.speaker], max(SEVERITY[h.category] for h in hits))
            evidence.append(Evidence.from_utterance(
                u, "profanity", [h.matched for h in hits]))
        return DetectionResult(
            present=flags["Agent"] or flags["Customer"],
            speaker=profanity_speaker(flags["Agent"], flags["Customer"]),
            evidence=evidence, confidence=None, latency_ms=0.0,
            task="profanity", approach="regex",
            details={"agent_present": flags["Agent"], "customer_present": flags["Customer"],
                     "agent_severity": severity["Agent"], "customer_severity": severity["Customer"]},
        )

    result, ms = timed(run)
    result.latency_ms = ms
    return result
