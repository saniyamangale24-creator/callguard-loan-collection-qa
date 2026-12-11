"""HTML/CSS rendering helpers for the Streamlit app (all user text is HTML-escaped).

Visual language: neutral zinc palette, one ink colour for controls, status colours used
only for meaning (red = violation, green = clear / verification, amber = disclosure),
hairline borders, small radii and tabular monospace numbers.
"""

from __future__ import annotations

import html
import re
from typing import Iterable, Optional, Sequence

from src.common.schema import DetectionResult, Evidence
from src.loader import Utterance

LABEL_STYLE = {  # label -> (text, tone)
    "profanity": ("Profanity", "red"),
    "disclosure": ("Financial disclosure", "amber"),
    "verification": ("Identity verification", "green"),
}

SHIELD_SVG = ('<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" '
              'stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l7 3v5c0 4.5-3 8.3-7 10-4-1.7-7-5.5-7-10V6l7-3z"/>'
              '<path d="M9 12l2 2 4-4"/></svg>')

CSS = """
<style>
:root {
  --bg:#FAFAFA; --surface:#FFFFFF; --subtle:#F4F4F5; --line:#E4E4E7; --line-soft:#F0F0F2;
  --ink:#09090B; --ink-2:#52525B; --ink-3:#A1A1AA; --accent:#4F46E5;
  --red:#D92D20; --red-soft:#FEF3F2; --red-line:#FECDCA;
  --green:#067647; --green-soft:#ECFDF3; --green-line:#ABEFC6;
  --amber:#B54708; --amber-soft:#FFFAEB; --amber-line:#FEDF89;
  --mono:'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}
.block-container { padding-top: 4.4rem; padding-bottom: 3rem; max-width: 1160px; }
[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] { padding-top: 1.2rem; }
.mono { font-family: var(--mono); font-feature-settings: "tnum"; }

/* sidebar */
.brand { display:flex; align-items:center; gap:.6rem; padding-bottom: 1rem; margin-bottom: .4rem;
  border-bottom: 1px solid var(--line); }
.brand-mark { width:28px; height:28px; border-radius:7px; background: var(--ink); color:#fff;
  display:grid; place-items:center; }
.brand-name { font-weight: 650; font-size: .95rem; letter-spacing: -.01em; color: var(--ink); line-height: 1.15; }
.brand-sub { font-size: .75rem; color: var(--ink-3); }
.side-label { font-size: .7rem; font-weight: 600; color: var(--ink-3); text-transform: uppercase;
  letter-spacing: .06em; margin: 1.15rem 0 .35rem; }
.status-line { display:flex; gap:.5rem; align-items:flex-start; font-size: .78rem; color: var(--ink-2);
  margin-top: 1.4rem; padding-top: 1rem; border-top: 1px solid var(--line); line-height: 1.45; }
.status-line code { font-family: var(--mono); font-size: .72rem; background: var(--subtle); color: var(--ink);
  padding: .05rem .3rem; border-radius: 4px; }
.dot { width:7px; height:7px; border-radius:50%; flex: none; margin-top: .38rem; }
.dot.on { background: #17B26A; box-shadow: 0 0 0 3px #DCFAE6; } .dot.off { background: var(--ink-3); }

/* page header */
.page-head { padding-bottom: 1.1rem; margin-bottom: .4rem; border-bottom: 1px solid var(--line); }
.crumbs { font-size: .78rem; color: var(--ink-3); font-weight: 500; margin-bottom: .45rem; }
.crumbs b { color: var(--ink-2); font-weight: 500; }
.page-title { font-size: 1.6rem; font-weight: 650; letter-spacing: -.025em; color: var(--ink); margin: 0; line-height: 1.2; }
.page-meta { display:flex; flex-wrap: wrap; gap: .35rem 1.1rem; margin-top: .55rem; font-size: .8rem; color: var(--ink-2); }
.page-meta span b { color: var(--ink); font-weight: 600; }

/* panels */
.panel { background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
  box-shadow: 0 1px 2px rgba(16,24,40,.04); margin-bottom: 1rem; overflow: hidden; }
.panel-head { display:flex; align-items:center; justify-content: space-between; gap: .6rem;
  padding: .7rem 1.1rem; border-bottom: 1px solid var(--line-soft); }
.panel-title { font-size: .78rem; font-weight: 600; color: var(--ink-2); }
.panel-body { padding: 1rem 1.1rem; }
.panel-note { font-size: .75rem; color: var(--ink-3); }

/* verdict */
.badge { display:inline-flex; align-items:center; gap:.4rem; font-size: .75rem; font-weight: 600;
  padding: .18rem .55rem; border-radius: 999px; border: 1px solid; }
.badge i { width:6px; height:6px; border-radius:50%; background: currentColor; display:inline-block; }
.badge.bad { color: var(--red); background: var(--red-soft); border-color: var(--red-line); }
.badge.good { color: var(--green); background: var(--green-soft); border-color: var(--green-line); }
.verdict-title { font-size: 1.3rem; font-weight: 650; letter-spacing: -.02em; color: var(--ink); margin: .6rem 0 .2rem;
  line-height: 1.3; }
.verdict-sub { font-size: .85rem; color: var(--ink-2); }
.who { display:flex; flex-wrap: wrap; gap: .5rem; margin-top: .9rem; }
.who div { display:flex; align-items:center; gap:.45rem; font-size: .8rem; color: var(--ink-2);
  border: 1px solid var(--line); border-radius: 6px; padding: .3rem .6rem; }
.who b { font-weight: 600; } .who .bad b { color: var(--red); } .who .good b { color: var(--green); }
.who i { width:6px; height:6px; border-radius:50%; display:inline-block; }
.who .bad i { background: var(--red); } .who .good i { background: #17B26A; }

.stats { display:grid; grid-template-columns: repeat(var(--n, 3), minmax(0,1fr)); border-top: 1px solid var(--line-soft); }
.stat { padding: .85rem 1.1rem; border-left: 1px solid var(--line-soft); }
.stat:first-child { border-left: none; }
.stat-label { font-size: .72rem; color: var(--ink-3); font-weight: 500; }
.stat-value { font-family: var(--mono); font-size: 1.15rem; font-weight: 500; color: var(--ink); margin-top: .2rem;
  font-feature-settings: "tnum"; letter-spacing: -.02em; }
.stat-sub { font-size: .72rem; color: var(--ink-3); margin-top: .15rem; }
.meter { height: 3px; background: var(--subtle); border-radius: 2px; margin-top: .45rem; overflow: hidden; }
.meter > div { height: 100%; background: var(--ink); }

/* speaker */
.speaker { display:inline-flex; align-items:center; gap:.35rem; font-size: .75rem; font-weight: 500; color: var(--ink-2); }
.speaker i { width:6px; height:6px; border-radius: 2px; display:inline-block; background: var(--ink-3); }
.speaker.agent i { background: var(--accent); } .speaker.both i { background: var(--red); }

/* tags + highlights */
.tag { display:inline-block; font-size: .7rem; font-weight: 600; padding: .05rem .45rem; border-radius: 4px; border: 1px solid; }
.tag.red { color: var(--red); background: var(--red-soft); border-color: var(--red-line); }
.tag.amber { color: var(--amber); background: var(--amber-soft); border-color: var(--amber-line); }
.tag.green { color: var(--green); background: var(--green-soft); border-color: var(--green-line); }
.tag.gray { color: var(--ink-2); background: var(--subtle); border-color: var(--line); }
mark { padding: 0 .15rem; border-radius: 3px; font-weight: 600; background: #FEF0C7; color: #93370D; }
.t-red mark { background: #FEE4E2; color: #B42318; } .t-green mark { background: #DCFAE6; color: #085D3A; }

/* evidence list */
.ev { position: relative; padding: .85rem 1.1rem .9rem 1.3rem; border-top: 1px solid var(--line-soft); }
.ev:first-child { border-top: none; }
.ev:before { content:""; position:absolute; left: 0; top: .9rem; bottom: .9rem; width: 2px; border-radius: 2px; background: var(--ink-3); }
.ev.t-red:before { background: var(--red); } .ev.t-amber:before { background: #F79009; } .ev.t-green:before { background: #17B26A; }
.ev-meta { display:flex; flex-wrap: wrap; align-items:center; gap: .35rem .7rem; font-size: .75rem; color: var(--ink-3); margin-bottom: .35rem; }
.ev-meta .mono { color: var(--ink-2); }
.ev-text { font-size: .92rem; color: var(--ink); line-height: 1.55; }
.empty { padding: 1.4rem 1.1rem; font-size: .85rem; color: var(--ink-3); text-align: center; }

/* transcript log */
.log-row { display:grid; grid-template-columns: 2.2rem 4.2rem 5.8rem minmax(0,1fr); gap: .8rem; align-items: baseline;
  padding: .6rem 1.1rem; border-top: 1px solid var(--line-soft); font-size: .88rem; position: relative; }
.log-row.head { border-top: none; font-size: .7rem; color: var(--ink-3); font-weight: 600; text-transform: uppercase;
  letter-spacing: .05em; padding-top: .55rem; padding-bottom: .5rem; background: #FCFCFD; }
.log-row .n, .log-row .t { font-family: var(--mono); font-size: .75rem; color: var(--ink-3); font-feature-settings: "tnum"; }
.log-row .msg { color: var(--ink); line-height: 1.5; }
.log-row.customer .msg { color: #3F3F46; }
.log-row.flag { background: #FFFCFA; }
.log-row.flag.t-red { background: #FFFBFA; } .log-row.flag.t-green { background: #FAFEFB; }
.log-row.flag:before { content:""; position:absolute; left:0; top:0; bottom:0; width: 2px; background: #F79009; }
.log-row.flag.t-red:before { background: var(--red); } .log-row.flag.t-green:before { background: #17B26A; }
.log-row .tag { margin-left: .45rem; vertical-align: 1px; }

/* timeline */
.timeline { display:flex; align-items:flex-start; overflow-x: auto; padding: .2rem 0 .1rem; }
.tl-step { flex: 1; min-width: 56px; text-align:center; position: relative; }
.tl-step:before { content:""; position:absolute; top: 12px; left: 0; right: 0; height: 1px; background: var(--line); }
.tl-step:first-child:before { left: 50%; } .tl-step:last-child:before { right: 50%; }
.tl-dot { width: 25px; height: 25px; border-radius: 50%; margin: 0 auto; display:grid; place-items:center; position: relative;
  font-family: var(--mono); font-size: .7rem; font-weight: 500; background: var(--surface); border: 1px solid var(--line); color: var(--ink-3); }
.tl-dot.agent { color: var(--ink); border-color: #D4D4D8; }
.tl-dot.disc { background: #F79009; border-color: #F79009; color: #fff; }
.tl-dot.verif { background: #17B26A; border-color: #17B26A; color: #fff; }
.tl-dot.viol { background: var(--red); border-color: var(--red); box-shadow: 0 0 0 4px var(--red-soft); }
.tl-cap { font-size: .68rem; color: var(--ink-3); margin-top: .35rem; font-weight: 500; }
.tl-cap.strong { color: var(--ink); font-weight: 600; }
.legend { display:flex; gap: 1rem; flex-wrap: wrap; font-size: .72rem; color: var(--ink-2); margin-top: .9rem; }
.legend span:before { content:""; display:inline-block; width:8px; height:8px; border-radius:2px; margin-right:.35rem;
  vertical-align: 0; background: var(--c); }

/* comparison table */
.cmp-row { display:grid; grid-template-columns: minmax(150px,1.4fr) 1fr .9fr .8fr .8fr 1fr; gap: .8rem; align-items:center;
  padding: .7rem 1.1rem; border-top: 1px solid var(--line-soft); font-size: .84rem; color: var(--ink-2); }
.cmp-row.head { border-top: none; font-size: .7rem; color: var(--ink-3); font-weight: 600; text-transform: uppercase;
  letter-spacing: .05em; background: #FCFCFD; }
.cmp-name { display:flex; align-items:center; gap:.5rem; color: var(--ink); font-weight: 600; }
.cmp-name i { width:8px; height:8px; border-radius:2px; display:inline-block; }
.cmp-row .mono { color: var(--ink); font-size: .8rem; }

.callout { border: 1px solid var(--line); background: var(--surface); border-radius: 10px; padding: 1rem 1.1rem;
  font-size: .88rem; color: var(--ink-2); line-height: 1.55; margin-bottom: 1rem; }
.callout b { color: var(--ink); }
.callout code, .panel code { font-family: var(--mono); font-size: .76rem; background: var(--subtle); color: var(--ink);
  padding: .05rem .3rem; border-radius: 4px; }
.panel pre, .callout pre { font-family: var(--mono); font-size: .76rem; background: #FCFCFD; border: 1px solid var(--line-soft);
  border-radius: 6px; padding: .75rem .9rem; color: var(--ink); white-space: pre-wrap; margin: .7rem 0 0; }
.rationale { font-size: .9rem; color: var(--ink); line-height: 1.6; }
.section-label { font-size: .78rem; font-weight: 600; color: var(--ink-2); margin: 1.2rem 0 .55rem; }
.footer { color: var(--ink-3); font-size: .75rem; margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid var(--line); }

/* verdict banner */
.banner { display:grid; grid-template-columns: auto minmax(0,1fr) auto; gap: 1.1rem; align-items: center;
  padding: 1.15rem 1.25rem; }
.banner-icon { width: 44px; height: 44px; border-radius: 10px; display:grid; place-items:center; border: 1px solid; }
.banner-icon.bad { color: var(--red); background: var(--red-soft); border-color: var(--red-line); }
.banner-icon.good { color: var(--green); background: var(--green-soft); border-color: var(--green-line); }
.banner-kicker { display:flex; align-items:center; gap:.55rem; flex-wrap: wrap; font-size: .75rem; color: var(--ink-3); }
.banner-title { font-size: 1.22rem; font-weight: 650; letter-spacing: -.02em; color: var(--ink); margin-top: .3rem; line-height: 1.3; }
.banner-sub { font-size: .83rem; color: var(--ink-2); margin-top: .15rem; }
.banner-stats { display:flex; border: 1px solid var(--line-soft); border-radius: 8px; background: #FCFCFD; }
.banner-stats .bs { padding: .55rem .95rem; border-left: 1px solid var(--line-soft); min-width: 92px; }
.banner-stats .bs:first-child { border-left: none; }
.bs-label { font-size: .68rem; color: var(--ink-3); font-weight: 500; }
.bs-value { font-family: var(--mono); font-size: 1.02rem; color: var(--ink); margin-top: .1rem; font-feature-settings: "tnum"; }
.bs-sub { font-size: .66rem; color: var(--ink-3); }

/* speaker breakdown */
.sp-row { display:grid; grid-template-columns: 7rem minmax(0,1fr) auto; gap: .9rem; align-items:center;
  padding: .8rem 1.1rem; border-top: 1px solid var(--line-soft); font-size: .85rem; }
.sp-row:first-child { border-top: none; }
.sp-name { font-weight: 600; color: var(--ink); display:flex; align-items:center; gap:.5rem; }
.sp-desc { color: var(--ink-2); font-size: .8rem; }
.sp-desc .mono { color: var(--ink); }

/* call overview */
.ov-grid { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: .2rem; margin-bottom: 1rem; }
.ov-grid div span { display:block; }
.ov-k { font-size: .7rem; color: var(--ink-3); font-weight: 500; }
.ov-v { font-family: var(--mono); font-size: 1.02rem; color: var(--ink); margin-top: .1rem; }
.split { display:flex; height: 8px; border-radius: 4px; overflow: hidden; background: var(--subtle); gap: 2px; }
.split .a { background: var(--accent); } .split .c { background: #A1A1AA; }
.split-legend { display:flex; justify-content: space-between; font-size: .74rem; color: var(--ink-2); margin-top: .45rem; }
.split-legend i { width:8px; height:8px; border-radius:2px; display:inline-block; margin-right:.35rem; }
.split-legend .mono { color: var(--ink); }
.ov-section { font-size: .7rem; color: var(--ink-3); font-weight: 500; margin-bottom: .45rem; }
.minimap { display:flex; gap: 3px; margin-top: 1rem; }
.minimap span { flex: 1; height: 26px; border-radius: 3px; background: #EEF0FF; border: 1px solid #DEE1FF; }
.minimap span.c { background: var(--subtle); border-color: var(--line); }
.minimap span.f-red { background: #FEE4E2; border-color: #FDA29B; } .minimap span.f-amber { background: #FEF0C7; border-color: #FEC84B; }
.minimap span.f-green { background: #DCFAE6; border-color: #75E0A7; }

/* streamlit chrome */
[data-testid="stHeader"] { background: rgba(250,250,250,.85); backdrop-filter: saturate(180%) blur(6px);
  border-bottom: 1px solid var(--line-soft); }
[data-baseweb="tab-list"] { gap: 1.4rem; border-bottom: 1px solid var(--line); }
[data-baseweb="tab"] { padding-left: 0; padding-right: 0; font-weight: 500; }
[data-baseweb="tab"] p { font-size: .86rem; }
[data-baseweb="tab-highlight"] { height: 2px; }
[data-baseweb="tab-border"] { display: none; }
[data-testid="stImage"] img { border: 1px solid var(--line); border-radius: 10px; background: #fff; }

@media (max-width: 760px) {
  .banner { grid-template-columns: auto minmax(0,1fr); } .banner-stats { grid-column: 1 / -1; }
  .banner-stats .bs { flex: 1; min-width: 0; }
  .block-container { padding-top: 3.8rem; }
  .stats { grid-template-columns: 1fr; } .stat { border-left: none; border-top: 1px solid var(--line-soft); }
  .stat:first-child { border-top: none; }
  .log-row { grid-template-columns: 2rem minmax(0,1fr); } .log-row .t { display:none; }
  .log-row .who { grid-column: 2; } .log-row .msg { grid-column: 1 / -1; }
  .log-row.head { display: none; }
  .cmp-row { grid-template-columns: 1fr 1fr; } .cmp-row.head { display: none; }
}
</style>
"""


def esc(text: str) -> str:
    """HTML-escape user-provided text."""
    return html.escape(text, quote=True)


def fmt_time(seconds: float) -> str:
    """Seconds -> ``m:ss.s``."""
    m, s = divmod(max(seconds, 0.0), 60)
    return f"{int(m)}:{s:04.1f}"


def _fmt_ms(ms: float) -> str:
    return f"{ms:.1f} ms" if ms < 1000 else f"{ms / 1000:.2f} s"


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
    """Small speaker indicator for Agent / Customer / Both / None."""
    if speaker is None:
        return '<span class="speaker">No speaker</span>'
    return f'<span class="speaker {speaker.lower()}"><i></i>{esc(speaker)}</span>'


def brand() -> str:
    """Sidebar wordmark."""
    return (f'<div class="brand"><div class="brand-mark">{SHIELD_SVG}</div><div>'
            '<div class="brand-name">CallGuard</div><div class="brand-sub">Collections QA</div></div></div>')


def side_label(text: str) -> str:
    """Small uppercase section label for the sidebar."""
    return f'<div class="side-label">{esc(text)}</div>'


def llm_status(available: bool, provider: str, model: str) -> str:
    """Connection status line shown at the bottom of the sidebar."""
    if available:
        return (f'<div class="status-line"><span class="dot on"></span><div>LLM connected<br>'
                f'<code>{esc(provider)}/{esc(model)}</code></div></div>')
    return ('<div class="status-line"><span class="dot off"></span><div>LLM offline. Add <code>GEMINI_API_KEY</code> '
            'to Streamlit secrets or <code>.env</code>. Cached results still load for sample calls.</div></div>')


def page_header(n_turns: int, duration: float, source: str, task_label: str = "", approach_label: str = "") -> str:
    """Page title with breadcrumb and call metadata."""
    title = source.rsplit(".", 1)[0] if source.endswith(".json") else source
    meta = []
    if n_turns:
        meta += [f"<span><b>{n_turns}</b> turns</span>", f'<span><b class="mono">{fmt_time(duration)}</b> duration</span>']
    if task_label:
        meta.append(f"<span>Task <b>{esc(task_label)}</b></span>")
    if approach_label:
        meta.append(f"<span>Approach <b>{esc(approach_label)}</b></span>")
    return (f'<div class="page-head"><div class="crumbs">Calls <b>/</b> <b>{esc(source)}</b></div>'
            f'<div class="page-title">{esc(title)}</div><div class="page-meta">{"".join(meta)}</div></div>')


def hero(n_turns: int, duration: float, source: str) -> str:
    """Backwards-compatible alias for :func:`page_header`."""
    return page_header(n_turns, duration, source)


def panel(title: str, body: str, note: str = "", pad: bool = True) -> str:
    """Bordered section with a header row."""
    note_html = f'<span class="panel-note">{note}</span>' if note else ""
    inner = f'<div class="panel-body">{body}</div>' if pad else body
    return (f'<div class="panel"><div class="panel-head"><span class="panel-title">{esc(title)}</span>{note_html}</div>'
            f'{inner}</div>')


def stats(cells: Sequence[tuple[str, str, str]], extra: Sequence[str] = ()) -> str:
    """Row of label / value / sub-caption cells separated by hairlines."""
    out = []
    for i, (label, value, sub) in enumerate(cells):
        more = extra[i] if i < len(extra) else ""
        out.append(f'<div class="stat"><div class="stat-label">{label}</div><div class="stat-value">{value}</div>'
                   f'{more}<div class="stat-sub">{sub}</div></div>')
    return f'<div class="stats" style="--n:{len(cells)}">{"".join(out)}</div>'


def verdict_card(r: DetectionResult, task_label: str, approach_label: str) -> str:
    """Main result panel: status, headline, per-speaker split and key numbers."""
    bad = r.present
    badge = f'<span class="badge {"bad" if bad else "good"}"><i></i>{"Present" if bad else "Not present"}</span>'
    if r.task == "profanity":
        title = "Profane or abusive language detected" if bad else "No profane or abusive language"
        sub = "Agent and customer are assessed separately."
    else:
        title = ("Financial details shared before identity verification" if bad
                 else "No disclosure before identity verification")
        sub = "Compares the first financial disclosure with the turn where verification completed."
    who = ""
    if r.task == "profanity":
        a, c = r.details.get("agent_present"), r.details.get("customer_present")
        who = ('<div class="who">'
               f'<div class="{"bad" if a else "good"}"><i></i>Agent <b>{"Profane" if a else "Clean"}</b></div>'
               f'<div class="{"bad" if c else "good"}"><i></i>Customer <b>{"Profane" if c else "Clean"}</b></div></div>')
    conf = r.confidence
    conf_val = f"{conf:.0%}" if conf is not None else "n/a"
    conf_sub = "model estimate" if conf is not None else "rule-based, deterministic"
    meter = f'<div class="meter"><div style="width:{conf * 100:.0f}%"></div></div>' if conf is not None else ""
    n = len(r.evidence)
    cells = [("Confidence", conf_val, conf_sub),
             ("Latency", _fmt_ms(r.latency_ms), "served from cache" if r.details.get("cached") else "per call"),
             ("Evidence", str(n), f'supporting turn{"s" if n != 1 else ""}')]
    head = (f'<div class="panel-head"><span class="panel-title">{esc(task_label)} · {esc(approach_label)}</span>'
            f'{speaker_pill(r.speaker)}</div>')
    body = f'<div class="panel-body">{badge}<div class="verdict-title">{title}</div><div class="verdict-sub">{sub}</div>{who}</div>'
    return f'<div class="panel">{head}{body}{stats(cells, [meter])}</div>'


def evidence_cards(evidence: list[Evidence]) -> str:
    """Supporting snippets with timestamps, speaker, label and highlighted terms."""
    if not evidence:
        return '<div class="empty">Nothing was flagged in this call.</div>'
    out = []
    for e in evidence:
        text, tone = LABEL_STYLE.get(e.label, (e.label.title() or "Evidence", "gray"))
        score = f'<span class="mono">p {e.score:.2f}</span>' if e.score is not None else ""
        out.append(f'<div class="ev t-{tone}"><div class="ev-meta"><span class="mono">Turn {e.turn}</span>'
                   f'<span class="mono">{fmt_time(e.stime)}</span>{speaker_pill(e.speaker)}'
                   f'<span class="tag {tone}">{text}</span>{score}</div>'
                   f'<div class="ev-text">{highlight(e.text, e.terms)}</div></div>')
    return "".join(out)


def transcript(utterances: list[Utterance], r: Optional[DetectionResult]) -> str:
    """Log-style transcript; flagged turns get a side marker, tag and highlighted terms."""
    by_turn = {e.turn: e for e in (r.evidence if r else [])}
    rows = ['<div class="log-row head"><span>#</span><span>Time</span><span>Speaker</span><span>Message</span></div>']
    for u in utterances:
        e = by_turn.get(u.turn)
        cls, tag = "", ""
        if e is not None:
            text, tone = LABEL_STYLE.get(e.label, ("Flagged", "gray"))
            cls = f" flag t-{tone}"
            tag = f'<span class="tag {tone}">{text}</span>'
        side = "agent" if u.speaker == "Agent" else "customer"
        body = highlight(u.text, e.terms if e else [])
        rows.append(f'<div class="log-row {side}{cls}"><span class="n">{u.turn}</span>'
                    f'<span class="t">{fmt_time(u.stime)}</span><span class="who">{speaker_pill(u.speaker)}</span>'
                    f'<span class="msg">{body}{tag}</span></div>')
    return "".join(rows)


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
        cap, strong = ("Agent" if u.speaker == "Agent" else "Customer"), False
        if u.turn in disc_turns:
            cls.append("disc")
            cap, strong = "Disclosure", True
        elif u.turn in verif_turns:
            cls.append("verif")
            done = u.turn == d.get("verification_completed_turn")
            cap, strong = ("Verified" if done else "Verify"), done
        if r.present and u.turn == first:
            cls.append("viol")
            cap, strong = "Violation", True
        steps.append(f'<div class="tl-step"><div class="tl-dot {" ".join(cls)}">{u.turn}</div>'
                     f'<div class="tl-cap{" strong" if strong else ""}">{cap}</div></div>')
    legend = ('<div class="legend"><span style="--c:#F79009">Financial disclosure</span>'
              '<span style="--c:#17B26A">Identity verification</span><span style="--c:#D92D20">Disclosure before verification</span>'
              '<span style="--c:#D4D4D8">Other turn</span></div>')
    return f'<div class="timeline">{"".join(steps)}</div>{legend}'


def compare_table(rows: Sequence[tuple[str, str, Optional[DetectionResult], str]]) -> str:
    """All approaches on the current call, as one table: (name, colour, result, note)."""
    out = ['<div class="cmp-row head"><span>Approach</span><span>Verdict</span><span>Speaker</span>'
           '<span>Confidence</span><span>Latency</span><span>Evidence turns</span></div>']
    for name, color, r, note in rows:
        name_html = f'<span class="cmp-name"><i style="background:{color}"></i>{esc(name)}</span>'
        if r is None:
            out.append(f'<div class="cmp-row">{name_html}<span style="grid-column: span 5">{esc(note)}</span></div>')
            continue
        badge = f'<span class="badge {"bad" if r.present else "good"}"><i></i>{"Present" if r.present else "Not present"}</span>'
        conf = f"{r.confidence:.0%}" if r.confidence is not None else "n/a"
        turns = ", ".join(str(e.turn) for e in r.evidence) or "-"
        out.append(f'<div class="cmp-row">{name_html}<span>{badge}</span><span>{speaker_pill(r.speaker)}</span>'
                   f'<span class="mono">{conf}</span><span class="mono">{_fmt_ms(r.latency_ms)}</span>'
                   f'<span class="mono">{turns}</span></div>')
    return panel("All approaches on this call", "".join(out), pad=False)


def compare_card(name: str, color: str, r: Optional[DetectionResult], note: str = "") -> str:
    """Single-approach comparison row (kept for compatibility; prefer :func:`compare_table`)."""
    return compare_table([(name, color, r, note)])


ALERT_SVG = ('<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
             'stroke-linecap="round" stroke-linejoin="round"><path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 '
             '1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>')
CHECK_SVG = ('<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
             'stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M8.5 12.5l2.5 2.5 '
             '4.5-5"/></svg>')


def verdict_banner(r: DetectionResult, task_label: str, approach_label: str) -> str:
    """Full-width result banner: icon, status, headline and key numbers."""
    bad = r.present
    if r.task == "profanity":
        title = "Profane or abusive language detected" if bad else "No profane or abusive language"
        sub = "Agent and customer are assessed separately; see the speaker breakdown below."
    else:
        title = ("Financial details shared before identity verification" if bad
                 else "No disclosure before identity verification")
        sub = "Compares the first financial disclosure with the turn where verification completed."
    badge = f'<span class="badge {"bad" if bad else "good"}"><i></i>{"Present" if bad else "Not present"}</span>'
    conf = f"{r.confidence:.0%}" if r.confidence is not None else "n/a"
    conf_sub = "model estimate" if r.confidence is not None else "deterministic"
    n = len(r.evidence)
    cells = [("Confidence", conf, conf_sub),
             ("Latency", _fmt_ms(r.latency_ms), "cached" if r.details.get("cached") else "per call"),
             ("Evidence", str(n), f'turn{"s" if n != 1 else ""}')]
    stats_html = "".join(f'<div class="bs"><div class="bs-label">{k}</div><div class="bs-value">{v}</div>'
                         f'<div class="bs-sub">{sub_}</div></div>' for k, v, sub_ in cells)
    return (f'<div class="panel"><div class="banner"><div class="banner-icon {"bad" if bad else "good"}">'
            f'{ALERT_SVG if bad else CHECK_SVG}</div><div><div class="banner-kicker">{badge}'
            f'<span>{esc(task_label)} · {esc(approach_label)}</span>{speaker_pill(r.speaker)}</div>'
            f'<div class="banner-title">{title}</div><div class="banner-sub">{sub}</div></div>'
            f'<div class="banner-stats">{stats_html}</div></div></div>')


def speaker_breakdown(r: DetectionResult) -> str:
    """Per-speaker profanity outcome with the flagged turns."""
    rows = []
    for spk, key in (("Agent", "agent_present"), ("Customer", "customer_present")):
        hit = bool(r.details.get(key))
        turns = [e.turn for e in r.evidence if e.speaker == spk]
        badge = f'<span class="badge {"bad" if hit else "good"}"><i></i>{"Profane" if hit else "Clean"}</span>'
        desc = (f'Flagged in turn{"s" if len(turns) != 1 else ""} <span class="mono">{", ".join(map(str, turns))}</span>'
                if turns else ("Flagged" if hit else "No profane or abusive turns"))
        note = "compliance risk" if spk == "Agent" else "customer behaviour"
        rows.append(f'<div class="sp-row"><span class="sp-name">{speaker_pill(spk)}</span>'
                    f'<span class="sp-desc">{desc}<br><span style="color:var(--ink-3)">{note}</span></span>{badge}</div>')
    return panel("Speaker breakdown", "".join(rows), pad=False)


def call_overview(utterances: list[Utterance], r: Optional[DetectionResult]) -> str:
    """Talk-time split, turn counts and a turn-by-turn minimap of the call."""
    a_t = [u for u in utterances if u.speaker == "Agent"]
    c_t = [u for u in utterances if u.speaker != "Agent"]
    a_s = sum(max(u.etime - u.stime, 0) for u in a_t)
    c_s = sum(max(u.etime - u.stime, 0) for u in c_t)
    tot = (a_s + c_s) or 1.0
    avg = (a_s + c_s) / max(len(utterances), 1)
    grid = (f'<div class="ov-grid"><div><span class="ov-k">Agent turns</span><span class="ov-v">{len(a_t)}</span></div>'
            f'<div><span class="ov-k">Customer turns</span><span class="ov-v">{len(c_t)}</span></div>'
            f'<div><span class="ov-k">Avg. turn</span><span class="ov-v">{avg:.1f} s</span></div></div>')
    split = (f'<div class="ov-section">Talk time</div><div class="split"><div class="a" style="width:{a_s / tot * 100:.1f}%">'
             f'</div><div class="c" style="width:{c_s / tot * 100:.1f}%"></div></div><div class="split-legend">'
             f'<span><i style="background:var(--accent)"></i>Agent <span class="mono">{a_s / tot:.0%}</span></span>'
             f'<span><i style="background:#A1A1AA"></i>Customer <span class="mono">{c_s / tot:.0%}</span></span></div>')
    tones = {e.turn: LABEL_STYLE.get(e.label, ("", "gray"))[1] for e in (r.evidence if r else [])}
    cells = "".join(f'<span class="{"" if u.speaker == "Agent" else "c"}{" f-" + tones[u.turn] if u.turn in tones else ""}" '
                    f'title="Turn {u.turn} · {esc(u.speaker)}"></span>' for u in utterances)
    minimap = f'<div class="ov-section" style="margin-top:1rem">Turn map</div><div class="minimap" style="margin-top:0">{cells}</div>'
    return panel("Call overview", grid + split + minimap)
