"""HTML/CSS rendering helpers for the Streamlit app (all user text is HTML-escaped)."""

from __future__ import annotations

import html
import re
from typing import Iterable, Optional

from src.common.schema import DetectionResult, Evidence
from src.loader import Utterance

LABEL_STYLE = {  # label -> (text, css class)
    "profanity": ("Profanity", "tag-red"),
    "disclosure": ("Financial disclosure", "tag-orange"),
    "verification": ("Identity verification", "tag-green"),
}

CSS = """
<style>
:root {
  --brand: #4F46E5; --brand-2: #7C3AED; --ink: #111827; --ink-2: #6B7280; --line: #E5E7EB;
  --card: #FFFFFF; --red: #DC3C3D; --red-bg: #FEF2F2; --green: #0A8F1F; --green-bg: #ECFDF3;
  --orange: #C2410C; --orange-bg: #FFF7ED; --agent: #EEF2FF; --customer: #F3F4F6;
}
.block-container { padding-top: 1.6rem; max-width: 1180px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0F172A 0%, #1E1B4B 100%); }
[data-testid="stSidebar"] code { background: rgba(165,180,252,.18); color: #C7D2FE; }
[data-testid="stSidebar"] .side-step { font-size: .72rem; letter-spacing: .12em; text-transform: uppercase;
  color: #A5B4FC; font-weight: 700; margin: 1.1rem 0 .3rem; }
.side-brand { display:flex; align-items:center; gap:.6rem; margin-bottom:.4rem; }
.side-logo { width:38px; height:38px; border-radius:11px; display:grid; place-items:center; font-size:1.25rem;
  background: linear-gradient(135deg, var(--brand), var(--brand-2)); box-shadow: 0 6px 18px rgba(79,70,229,.45); }
.side-title { font-weight: 800; font-size: 1.1rem; line-height: 1.1; }
.side-sub { font-size: .75rem; color: #A5B4FC !important; }

.hero { border-radius: 22px; padding: 1.6rem 1.9rem; color: white; margin-bottom: 1.2rem;
  background: radial-gradient(1200px 300px at 85% -40%, rgba(255,255,255,.25), transparent),
              linear-gradient(120deg, #312E81 0%, #4F46E5 45%, #7C3AED 100%);
  box-shadow: 0 18px 40px -18px rgba(79,70,229,.65); }
.hero h1 { font-size: 1.85rem; margin: 0 0 .25rem; font-weight: 800; letter-spacing: -.02em; color: white; }
.hero p { margin: 0; opacity: .88; font-size: .98rem; }
.chips { margin-top: .9rem; display:flex; gap:.45rem; flex-wrap: wrap; }
.chip { background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28); border-radius: 999px;
  padding: .22rem .7rem; font-size: .78rem; font-weight: 600; backdrop-filter: blur(6px); }

.card { background: var(--card); border: 1px solid var(--line); border-radius: 18px; padding: 1.2rem 1.35rem;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 8px 24px -12px rgba(16,24,40,.12); margin-bottom: 1rem; }
.card-title { font-size: .74rem; text-transform: uppercase; letter-spacing: .1em; color: var(--ink-2);
  font-weight: 700; margin-bottom: .6rem; }

.verdict { display:flex; align-items:center; gap: 1.1rem; flex-wrap: wrap; }
.verdict-icon { width:64px; height:64px; border-radius: 18px; display:grid; place-items:center; font-size:1.9rem; }
.verdict-icon.bad { background: var(--red-bg); color: var(--red); box-shadow: inset 0 0 0 2px #FECACA; }
.verdict-icon.good { background: var(--green-bg); color: var(--green); box-shadow: inset 0 0 0 2px #A7F3D0; }
.verdict-main { flex: 1; min-width: 220px; }
.verdict-label { font-size: 1.65rem; font-weight: 800; letter-spacing: -.02em; line-height: 1.1; }
.verdict-label.bad { color: var(--red); } .verdict-label.good { color: var(--green); }
.verdict-sub { color: var(--ink-2); font-size: .92rem; margin-top: .2rem; }

.kpis { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: .8rem; margin-top: 1.1rem; }
.kpi { background: #F9FAFB; border: 1px solid var(--line); border-radius: 14px; padding: .75rem .9rem; }
.kpi-label { font-size: .72rem; color: var(--ink-2); text-transform: uppercase; letter-spacing: .08em; font-weight: 700; }
.kpi-value { font-size: 1.25rem; font-weight: 800; color: var(--ink); margin-top: .15rem; }
.bar { height: 7px; background: #E5E7EB; border-radius: 99px; margin-top: .45rem; overflow: hidden; }
.bar > div { height: 100%; border-radius: 99px; background: linear-gradient(90deg, var(--brand), var(--brand-2)); }

.speaker-pill { display:inline-flex; align-items:center; gap:.35rem; padding:.2rem .65rem; border-radius:999px;
  font-size:.8rem; font-weight:700; }
.sp-agent { background: var(--agent); color: #3730A3; } .sp-customer { background: #E5E7EB; color: #374151; }
.sp-both { background: #FCE7F3; color: #9D174D; } .sp-none { background: #F3F4F6; color: var(--ink-2); }

.side-flags { display:flex; gap:.6rem; margin-top: .9rem; flex-wrap: wrap; }
.flag { border-radius: 12px; padding: .5rem .8rem; font-size: .85rem; font-weight: 600; border: 1px solid var(--line); }
.flag.on { background: var(--red-bg); color: var(--red); border-color: #FECACA; }
.flag.off { background: var(--green-bg); color: var(--green); border-color: #A7F3D0; }

.ev { border: 1px solid var(--line); border-left: 4px solid var(--brand); border-radius: 14px; padding: .8rem 1rem;
  margin-bottom: .65rem; background: #FFFFFF; }
.ev.tag-red-b { border-left-color: var(--red); } .ev.tag-orange-b { border-left-color: #EA580C; }
.ev.tag-green-b { border-left-color: var(--green); }
.ev-head { display:flex; gap:.5rem; align-items:center; flex-wrap: wrap; font-size: .78rem; color: var(--ink-2);
  margin-bottom: .35rem; font-weight: 600; }
.ev-text { font-size: .98rem; color: var(--ink); line-height: 1.5; }
.tag { border-radius: 999px; padding: .1rem .55rem; font-size: .72rem; font-weight: 700; }
.tag-red { background: var(--red-bg); color: var(--red); } .tag-orange { background: var(--orange-bg); color: var(--orange); }
.tag-green { background: var(--green-bg); color: var(--green); } .tag-gray { background: #F3F4F6; color: var(--ink-2); }
mark { background: #FDE68A; color: #7C2D12; padding: 0 .2rem; border-radius: 5px; font-weight: 700; }

.chat { display:flex; flex-direction: column; gap: .55rem; }
.row { display:flex; } .row.customer { justify-content: flex-end; }
.bubble { max-width: 78%; border-radius: 16px; padding: .6rem .85rem; font-size: .93rem; line-height: 1.45;
  border: 1px solid transparent; position: relative; }
.row.agent .bubble { background: var(--agent); border-top-left-radius: 4px; }
.row.customer .bubble { background: var(--customer); border-top-right-radius: 4px; }
.bubble.flag-red { border-color: #F87171; box-shadow: 0 0 0 3px rgba(248,113,113,.18); background: #FFF5F5; }
.bubble.flag-orange { border-color: #FB923C; box-shadow: 0 0 0 3px rgba(251,146,60,.18); background: #FFF8F1; }
.bubble.flag-green { border-color: #34D399; box-shadow: 0 0 0 3px rgba(52,211,153,.18); background: #F2FDF7; }
.meta { font-size: .72rem; color: var(--ink-2); margin-bottom: .2rem; font-weight: 600; display:flex; gap:.4rem;
  align-items:center; flex-wrap: wrap; }

.timeline { display:flex; align-items:flex-start; gap: 0; overflow-x: auto; padding: .4rem 0 .2rem; }
.tl-step { flex: 1; min-width: 64px; text-align:center; position: relative; }
.tl-step:before { content:""; position:absolute; top: 15px; left: 0; right: 0; height: 3px; background: #E5E7EB; z-index: 0; }
.tl-step:first-child:before { left: 50%; } .tl-step:last-child:before { right: 50%; }
.tl-dot { width: 32px; height: 32px; border-radius: 50%; margin: 0 auto; display:grid; place-items:center; position: relative;
  z-index: 1; font-size: .78rem; font-weight: 800; background: white; border: 2px solid #D1D5DB; color: var(--ink-2); }
.tl-dot.agent { border-color: #A5B4FC; } .tl-dot.disc { background: #EA580C; border-color: #EA580C; color: white; }
.tl-dot.verif { background: var(--green); border-color: var(--green); color: white; }
.tl-dot.viol { box-shadow: 0 0 0 5px rgba(220,60,61,.22); }
.tl-cap { font-size: .68rem; color: var(--ink-2); margin-top: .3rem; font-weight: 600; }
.legend { display:flex; gap: 1rem; flex-wrap: wrap; font-size: .78rem; color: var(--ink-2); margin-top: .5rem; }
.legend span:before { content:""; display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:.35rem;
  vertical-align: -1px; background: var(--c); }

.cmp { border-radius: 16px; padding: 1rem 1.1rem; border: 1px solid var(--line); background: white; height: 100%; }
.cmp-name { font-weight: 800; font-size: .95rem; margin-bottom: .45rem; display:flex; align-items:center; gap:.45rem; }
.cmp-dot { width: 10px; height: 10px; border-radius: 50%; display:inline-block; }
.cmp-res { font-weight: 800; font-size: 1.15rem; }
.cmp-res.bad { color: var(--red); } .cmp-res.good { color: var(--green); }
.cmp-meta { font-size: .8rem; color: var(--ink-2); margin-top: .25rem; }
.locked { border: 1.5px dashed #C7D2FE; background: #F5F7FF; border-radius: 16px; padding: 1.1rem 1.2rem; color: #3730A3; }
.locked code { background: #E0E7FF; color: #312E81; }
.empty { text-align:center; color: var(--ink-2); padding: 1.2rem; }
.footer { color: var(--ink-2); font-size: .78rem; text-align: center; margin-top: 2rem; }
</style>
"""


def esc(text: str) -> str:
    """HTML-escape user-provided text."""
    return html.escape(text, quote=True)


def fmt_time(seconds: float) -> str:
    """Seconds -> ``m:ss.s``."""
    m, s = divmod(max(seconds, 0.0), 60)
    return f"{int(m)}:{s:04.1f}"


def highlight(text: str, terms: Iterable[str]) -> str:
    """Escape ``text`` and wrap each matched term in ``<mark>``."""
    terms = sorted({t for t in terms if t and t != "answer"}, key=len, reverse=True)
    if not terms:
        return esc(text)
    pattern = re.compile("|".join(re.escape(t) for t in terms), re.IGNORECASE)
    out, last = [], 0
    for m in pattern.finditer(text):
        out.append(esc(text[last:m.start()]))
        out.append(f"<mark>{esc(m.group(0))}</mark>")
        last = m.end()
    out.append(esc(text[last:]))
    return "".join(out)


def speaker_pill(speaker: Optional[str]) -> str:
    """Coloured pill for Agent / Customer / Both / None."""
    if speaker is None:
        return '<span class="speaker-pill sp-none">— No speaker</span>'
    icon = {"Agent": "🎧", "Customer": "👤", "Both": "👥"}[speaker]
    return f'<span class="speaker-pill sp-{speaker.lower()}">{icon} {esc(speaker)}</span>'


def hero(n_turns: int, duration: float, source: str) -> str:
    """Gradient page header."""
    return f"""<div class="hero"><h1>CallGuard · Collections QA</h1>
<p>Detect abusive language and privacy-compliance violations in loan-collection calls using rules, ML, or an LLM.</p>
<div class="chips"><span class="chip">📄 {esc(source)}</span><span class="chip">💬 {n_turns} turns</span>
<span class="chip">⏱ {fmt_time(duration)} call length</span></div></div>"""


def verdict_card(r: DetectionResult, task_label: str, approach_label: str) -> str:
    """Main result card: Present / Not Present, speaker, confidence, latency."""
    bad = r.present
    icon = "⚠" if bad else "✓"
    label = "Present" if bad else "Not Present"
    if r.task == "profanity":
        sub = "Profane or abusive language detected" if bad else "No profane or abusive language found"
    else:
        sub = ("Financial details shared before identity verification" if bad
               else "No disclosure before identity verification")
    conf = r.confidence
    conf_html = (f'<div class="kpi-value">{conf:.0%}</div><div class="bar"><div style="width:{conf * 100:.0f}%"></div></div>'
                 if conf is not None else '<div class="kpi-value">n/a</div><div class="cmp-meta">rule-based: deterministic</div>')
    flags = ""
    if r.task == "profanity":
        a, c = r.details.get("agent_present"), r.details.get("customer_present")
        flags = (f'<div class="side-flags"><div class="flag {"on" if a else "off"}">🎧 Agent: {"Profane" if a else "Clean"}</div>'
                 f'<div class="flag {"on" if c else "off"}">👤 Customer: {"Profane" if c else "Clean"}</div></div>')
    return f"""<div class="card"><div class="card-title">{esc(task_label)} · {esc(approach_label)}</div>
<div class="verdict"><div class="verdict-icon {"bad" if bad else "good"}">{icon}</div>
<div class="verdict-main"><div class="verdict-label {"bad" if bad else "good"}">{label}</div>
<div class="verdict-sub">{sub}</div></div><div>{speaker_pill(r.speaker)}</div></div>{flags}
<div class="kpis"><div class="kpi"><div class="kpi-label">Confidence</div>{conf_html}</div>
<div class="kpi"><div class="kpi-label">Latency</div><div class="kpi-value">{_fmt_ms(r.latency_ms)}</div>
<div class="cmp-meta">{"served from cache" if r.details.get("cached") else "per call"}</div></div>
<div class="kpi"><div class="kpi-label">Evidence</div><div class="kpi-value">{len(r.evidence)}</div>
<div class="cmp-meta">supporting turn{"s" if len(r.evidence) != 1 else ""}</div></div></div></div>"""


def _fmt_ms(ms: float) -> str:
    return f"{ms:.1f} ms" if ms < 1000 else f"{ms / 1000:.2f} s"


def evidence_cards(evidence: list[Evidence]) -> str:
    """Supporting snippets with timestamps, speaker, label and highlighted terms."""
    if not evidence:
        return '<div class="empty">No supporting snippets: nothing was flagged in this call.</div>'
    out = []
    for e in evidence:
        text, cls = LABEL_STYLE.get(e.label, (e.label.title() or "Evidence", "tag-gray"))
        score = f'<span class="tag tag-gray">p = {e.score:.2f}</span>' if e.score is not None else ""
        out.append(f"""<div class="ev {cls}-b"><div class="ev-head">{speaker_pill(e.speaker)}
<span>Turn {e.turn}</span><span>· {fmt_time(e.stime)}</span><span class="tag {cls}">{text}</span>{score}</div>
<div class="ev-text">{highlight(e.text, e.terms)}</div></div>""")
    return "".join(out)


def transcript(utterances: list[Utterance], r: Optional[DetectionResult]) -> str:
    """Chat-style transcript; flagged turns are outlined and their terms highlighted."""
    by_turn = {e.turn: e for e in (r.evidence if r else [])}
    rows = []
    for u in utterances:
        e = by_turn.get(u.turn)
        cls, tag = "", ""
        if e is not None:
            text, tcls = LABEL_STYLE.get(e.label, ("Flagged", "tag-gray"))
            cls = {"tag-red": "flag-red", "tag-orange": "flag-orange", "tag-green": "flag-green"}.get(tcls, "")
            tag = f'<span class="tag {tcls}">{text}</span>'
        side = "agent" if u.speaker == "Agent" else "customer"
        icon = "🎧" if side == "agent" else "👤"
        body = highlight(u.text, e.terms if e else [])
        rows.append(f"""<div class="row {side}"><div class="bubble {cls}"><div class="meta">{icon} {esc(u.speaker)}
· #{u.turn} · {fmt_time(u.stime)}–{fmt_time(u.etime)} {tag}</div>{body}</div></div>""")
    return f'<div class="chat">{"".join(rows)}</div>'


def privacy_timeline(utterances: list[Utterance], r: DetectionResult) -> str:
    """Turn-by-turn strip showing where disclosure and verification happened."""
    d = r.details
    disc_turns = set(d.get("disclosure_turns") or ([d["first_disclosure_turn"]] if d.get("first_disclosure_turn") is not None else []))
    verif_turns = set(d.get("verification_turns") or [])
    if d.get("verification_completed_turn") is not None:
        verif_turns.add(d["verification_completed_turn"])
    first = d.get("first_disclosure_turn")
    steps = []
    for u in utterances:
        cls = ["agent"] if u.speaker == "Agent" else []
        cap = "Agent" if u.speaker == "Agent" else "Cust."
        if u.turn in disc_turns:
            cls.append("disc")
            cap = "Disclosure"
        elif u.turn in verif_turns:
            cls.append("verif")
            cap = "Verified ✓" if u.turn == d.get("verification_completed_turn") else "Verify"
        if r.present and u.turn == first:
            cls.append("viol")
            cap = "⚠ Disclosure"
        steps.append(f'<div class="tl-step"><div class="tl-dot {" ".join(cls)}">{u.turn}</div>'
                     f'<div class="tl-cap">{cap}</div></div>')
    legend = ('<div class="legend"><span style="--c:#EA580C">Financial disclosure</span>'
              '<span style="--c:#0A8F1F">Identity verification</span><span style="--c:#A5B4FC">Agent turn</span>'
              '<span style="--c:#D1D5DB">Customer turn</span></div>')
    return f'<div class="timeline">{"".join(steps)}</div>{legend}'


def compare_card(name: str, color: str, r: Optional[DetectionResult], note: str = "") -> str:
    """Compact per-approach card for the side-by-side comparison."""
    if r is None:
        return (f'<div class="cmp"><div class="cmp-name"><span class="cmp-dot" style="background:{color}"></span>'
                f'{esc(name)}</div><div class="cmp-meta">{esc(note)}</div></div>')
    conf = f"{r.confidence:.0%}" if r.confidence is not None else "n/a"
    return (f'<div class="cmp"><div class="cmp-name"><span class="cmp-dot" style="background:{color}"></span>{esc(name)}</div>'
            f'<div class="cmp-res {"bad" if r.present else "good"}">{"⚠ Present" if r.present else "✓ Not Present"}</div>'
            f'<div style="margin-top:.4rem">{speaker_pill(r.speaker)}</div>'
            f'<div class="cmp-meta">Confidence {conf} · {_fmt_ms(r.latency_ms)} · '
            f'evidence turns {", ".join(str(e.turn) for e in r.evidence) or "—"}</div></div>')
