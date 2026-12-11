"""Page-level styling and sidebar pieces for the Streamlit app.

The main workspace is the interactive component in ``src/frontend`` (see ``src/workspace.py``).
This module only styles the Streamlit shell around it: page canvas, sidebar rail, brand mark
and the LLM connection status.
"""

from __future__ import annotations

import html
import re
from typing import Iterable

BRAND_SVG = """<svg width="30" height="30" viewBox="0 0 32 32" fill="none" aria-hidden="true">
<rect x="0.5" y="0.5" width="31" height="31" rx="7" fill="#11151A" stroke="#2A323C"/>
<rect x="7" y="13" width="2.4" height="6" rx="1.2" fill="#5E6874"/>
<rect x="11.2" y="9.5" width="2.4" height="13" rx="1.2" fill="#9AA4B0"/>
<rect x="15.4" y="6.5" width="2.4" height="19" rx="1.2" fill="#3DA5FF"/>
<rect x="19.6" y="10.5" width="2.4" height="11" rx="1.2" fill="#9AA4B0"/>
<rect x="23.8" y="13.5" width="2.4" height="5" rx="1.2" fill="#5E6874"/>
</svg>"""

CSS = """
<style>
:root { --cg-mono: 'JetBrains Mono', ui-monospace, Menlo, Consolas, monospace; }
.stApp { background: #0A0C0F; transition: background .25s; }
body.cg-light .stApp { background: #F6F7F9; }
[data-testid="stHeader"] { background: transparent; }
body.cg-light [data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1320px; }
[data-testid="stMainBlockContainer"] { padding-left: 2.2rem; padding-right: 2.2rem; }

/* sidebar: graphite command rail */
[data-testid="stSidebar"] { background: #0C0E12; border-right: 1px solid #1A1F26; }
[data-testid="stSidebarUserContent"] { padding-top: .6rem; }
.cg-brand { display: flex; align-items: center; gap: .7rem; padding-bottom: 1.1rem; border-bottom: 1px solid #1A1F26; }
.cg-brand-name { font-weight: 650; font-size: 1rem; letter-spacing: -.02em; color: #E8EBEF; line-height: 1.1; }
.cg-brand-sub { font-family: var(--cg-mono); font-size: .62rem; letter-spacing: .14em; text-transform: uppercase; color: #5E6874; margin-top: .2rem; }
.cg-label { display: flex; align-items: center; gap: .5rem; font-family: var(--cg-mono); font-size: .64rem; font-weight: 500;
  letter-spacing: .12em; text-transform: uppercase; color: #5E6874; margin: 1.35rem 0 .45rem; }
.cg-label b { color: #3DA5FF; font-weight: 500; }
.cg-label:after { content: ""; flex: 1; height: 1px; background: #1A1F26; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { font-size: .78rem; color: #9AA4B0; }
[data-testid="stSidebar"] [data-baseweb="select"] > div { background: #11151A; border-color: #222A33; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] { background: #11151A; border: 1px dashed #2A323C; }
[data-testid="stSidebar"] button[kind^="segmented_control"] { background: #11151A; border-color: #222A33; }
.cg-status { display: flex; gap: .65rem; align-items: flex-start; margin-top: 1.6rem; padding: .8rem .85rem; border: 1px solid #1A1F26;
  border-radius: 6px; background: #0F1216; font-size: .76rem; color: #9AA4B0; line-height: 1.45; }
.cg-status code { font-family: var(--cg-mono); font-size: .68rem; color: #E8EBEF; background: #171C22; padding: .05rem .3rem; border-radius: 3px; }
.cg-status b { color: #E8EBEF; font-weight: 600; }
.cg-dot { position: relative; width: 8px; height: 8px; border-radius: 50%; flex: none; margin-top: .35rem; background: #5E6874; }
.cg-dot.on { background: #3DD68C; }
.cg-dot.on:after { content: ""; position: absolute; inset: -4px; border-radius: 50%; border: 1px solid #3DD68C; opacity: 0;
  animation: cg-ping 2.2s cubic-bezier(0,0,.2,1) infinite; }
@keyframes cg-ping { 0% { transform: scale(.6); opacity: .8; } 80%, 100% { transform: scale(1.6); opacity: 0; } }
.cg-foot { font-family: var(--cg-mono); font-size: .62rem; color: #4A535E; margin-top: 1.2rem; letter-spacing: .04em; line-height: 1.6; }
[data-testid="stSpinner"] { font-family: var(--cg-mono); font-size: .75rem; color: #9AA4B0; }
@media (max-width: 760px) {
  .block-container { padding-top: 3.6rem; }
  [data-testid="stMainBlockContainer"] { padding-left: 1rem; padding-right: 1rem; }
}
@media (prefers-reduced-motion: reduce) { .cg-dot.on:after { animation: none; } }
</style>
"""


def esc(text: str) -> str:
    """HTML-escape user-provided text."""
    return html.escape(text, quote=True)


def highlight(text: str, terms: Iterable[str]) -> str:
    """Escape ``text`` and wrap each matched term in ``<mark>`` (kept for reuse in reports/tests)."""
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


def brand() -> str:
    """Sidebar wordmark."""
    return (f'<div class="cg-brand">{BRAND_SVG}<div><div class="cg-brand-name">CallGuard</div>'
            '<div class="cg-brand-sub">Compliance intelligence</div></div></div>')


def side_label(step: str, text: str) -> str:
    """Numbered section label for the sidebar rail."""
    return f'<div class="cg-label"><b>{esc(step)}</b>{esc(text)}</div>'


def llm_status(available: bool, provider: str, model: str) -> str:
    """Animated connection status for the LLM engine."""
    if available:
        return (f'<div class="cg-status"><span class="cg-dot on"></span><div><b>LLM engine online</b><br>'
                f'<code>{esc(provider)}/{esc(model)}</code></div></div>')
    return ('<div class="cg-status"><span class="cg-dot"></span><div><b>LLM engine offline</b><br>Add <code>GEMINI_API_KEY</code> '
            'to Secrets or <code>.env</code>. Cached results still load for sample calls.</div></div>')


def footer() -> str:
    """Small build line under the sidebar controls."""
    return ('<div class="cg-foot">Regex · TF-IDF + LogReg · LLM<br>100 labelled calls · 3 engines · 2 tasks<br>'
            'Press Ctrl K for commands</div>')
