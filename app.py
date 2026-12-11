"""CallGuard - Streamlit app for profanity and privacy-compliance detection in collection calls.

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from src import detectors, ui
from src.common.llm_client import LLMConfig, LLMError, LLMUnavailable, config_from_env
from src.common.schema import DetectionResult
from src.loader import CallValidationError, Utterance, loads_call

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
APPROACH_COLORS = {"regex": "#257de0", "ml": "#f47230", "llm": "#ee7fac"}
SCHEMA_EXAMPLE = '[\n  {"speaker": "Agent", "text": "Hello, am I speaking with Rahul?", "stime": 0.0, "etime": 3.8},\n  {"speaker": "Customer", "text": "Yes, speaking.", "stime": 4.1, "etime": 5.2}\n]'

st.set_page_config(page_title="CallGuard · Collections QA", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(ui.CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- cached helpers
@st.cache_data(show_spinner=False)
def sample_catalog() -> dict[str, str]:
    """call_id -> label hint for the sample picker."""
    hints: dict[str, str] = {}
    labels_path = ROOT / "data" / "labels" / "labels.csv"
    labels = pd.read_csv(labels_path).set_index("call_id") if labels_path.exists() else None
    for p in sorted(RAW_DIR.glob("*.json")):
        hint = ""
        if labels is not None and p.stem in labels.index:
            row = labels.loc[p.stem]
            tags = [t for t, c in (("agent profanity", "agent_profanity"), ("customer profanity", "customer_profanity"),
                                   ("privacy violation", "privacy_violation")) if row[c]]
            hint = " · ".join(tags) if tags else "clean"
        hints[p.stem] = hint
    return hints


@st.cache_data(show_spinner=False, max_entries=256)
def cached_detect(raw: bytes, task: str, approach: str, provider: str, model: str,
                  api_key: Optional[str]) -> DetectionResult:
    """Run one detector (cached per file content / task / approach)."""
    utts = loads_call(raw)
    cfg = LLMConfig(provider, model, api_key) if approach == "llm" else None
    return detectors.run(task, approach, utts, cfg)  # type: ignore[arg-type]


def detect(raw: bytes, task: str, approach: str, cfg: LLMConfig) -> tuple[Optional[DetectionResult], str]:
    """Run a detector and turn known failures into friendly messages."""
    try:
        return cached_detect(raw, task, approach, cfg.provider, cfg.model, cfg.api_key), ""
    except LLMUnavailable:
        return None, "locked"
    except LLMError as exc:
        return None, f"The LLM request failed: {exc}"
    except FileNotFoundError as exc:
        return None, f"Model files are missing ({exc})."


# --------------------------------------------------------------------------- sidebar
llm_cfg = config_from_env(st.secrets)
with st.sidebar:
    st.markdown('<div class="side-brand"><div class="side-logo">🛡️</div><div><div class="side-title">CallGuard</div>'
                '<div class="side-sub">Collections QA toolkit</div></div></div>', unsafe_allow_html=True)

    st.markdown('<div class="side-step">① Conversation</div>', unsafe_allow_html=True)
    source = st.radio("Input", ["Sample call", "Upload JSON"], horizontal=True, label_visibility="collapsed")
    raw: Optional[bytes] = None
    source_name = ""
    if source == "Sample call":
        catalog = sample_catalog()
        if catalog:
            call_id = st.selectbox("Sample call", list(catalog), index=list(catalog).index("CALL_0004")
                                   if "CALL_0004" in catalog else 0,
                                   format_func=lambda c: f"{c}  ·  {catalog[c]}" if catalog[c] else c)
            raw = (RAW_DIR / f"{call_id}.json").read_bytes()
            source_name = f"{call_id}.json"
        else:
            st.warning("No sample calls found in data/raw/.")
    else:
        up = st.file_uploader("Conversation JSON", type=["json"], help="An array of {speaker, text, stime, etime}.")
        if up is not None:
            raw, source_name = up.getvalue(), up.name

    st.markdown('<div class="side-step">② Detection task</div>', unsafe_allow_html=True)
    task = st.segmented_control("Task", list(detectors.TASKS), default="privacy",
                                format_func=lambda t: {"profanity": "🤬 Profanity", "privacy": "🔒 Privacy"}[t],
                                label_visibility="collapsed") or "privacy"

    st.markdown('<div class="side-step">③ Approach</div>', unsafe_allow_html=True)
    approach = st.segmented_control(
        "Approach", list(detectors.APPROACHES), default="regex", label_visibility="collapsed",
        format_func=lambda a: {"regex": "Regex", "ml": "ML", "llm": "LLM" if llm_cfg.available else "LLM 🔒"}[a],
    ) or "regex"
    compare = st.toggle("Compare all approaches", value=False)

    if llm_cfg.available:
        st.caption(f"🤖 LLM ready: `{llm_cfg.provider}/{llm_cfg.model}`")
    else:
        st.caption("🔒 LLM disabled: no API key configured. Add `GEMINI_API_KEY` to Streamlit secrets "
                   "(or `.env`) to enable it. Cached responses still work for sample calls.")


# --------------------------------------------------------------------------- main
if raw is None:
    st.markdown(ui.hero(0, 0.0, "No conversation selected"), unsafe_allow_html=True)
    st.markdown(f'<div class="card"><div class="card-title">Get started</div>Pick a sample call or upload a JSON file '
                f'in the sidebar. Expected schema:<pre>{ui.esc(SCHEMA_EXAMPLE)}</pre></div>', unsafe_allow_html=True)
    st.stop()

try:
    utterances: list[Utterance] = loads_call(raw)
except CallValidationError as exc:
    st.markdown(ui.hero(0, 0.0, source_name), unsafe_allow_html=True)
    st.error(f"**This file can't be analysed.** {exc}")
    st.markdown(f'<div class="card"><div class="card-title">Expected format</div>A JSON array of utterances where '
                f'<code>speaker</code> is "Agent" or "Customer":<pre>{ui.esc(SCHEMA_EXAMPLE)}</pre></div>',
                unsafe_allow_html=True)
    st.stop()

st.markdown(ui.hero(len(utterances), utterances[-1].etime, source_name), unsafe_allow_html=True)

tab_analysis, tab_transcript, tab_bench, tab_json = st.tabs(["🔍 Analysis", "💬 Transcript", "📊 Benchmark", "{ } Raw JSON"])
result, error = detect(raw, task, approach, llm_cfg)

with tab_analysis:
    if error == "locked":
        st.markdown(f"""<div class="locked"><b>🔒 The LLM approach is not available</b><br>
No API key is configured and this call has no cached LLM response. Add <code>GEMINI_API_KEY</code>
(free at Google AI Studio) to <code>.streamlit/secrets.toml</code> or to the app's <i>Secrets</i> on Streamlit
Cloud, or switch to <b>Regex</b> or <b>ML</b>.</div>""", unsafe_allow_html=True)
    elif error:
        st.error(error)
    elif result is not None:
        left, right = st.columns([1.15, 1], gap="large")
        with left:
            st.markdown(ui.verdict_card(result, detectors.TASKS[task], detectors.APPROACHES[approach]),
                        unsafe_allow_html=True)
            if task == "privacy":
                st.markdown('<div class="card"><div class="card-title">Disclosure vs. verification timeline</div>'
                            + ui.privacy_timeline(utterances, result) + "</div>", unsafe_allow_html=True)
            if result.details.get("rationale"):
                st.markdown(f'<div class="card"><div class="card-title">LLM rationale</div>'
                            f'{ui.esc(result.details["rationale"])}<div class="cmp-meta" style="margin-top:.5rem">'
                            f'{ui.esc(str(result.details.get("model")))} · {result.details.get("input_tokens")} in / '
                            f'{result.details.get("output_tokens")} out tokens</div></div>', unsafe_allow_html=True)
        with right:
            st.markdown('<div class="card"><div class="card-title">Supporting snippets</div>'
                        + ui.evidence_cards(result.evidence) + "</div>", unsafe_allow_html=True)

    if compare:
        st.markdown('<div class="card-title" style="margin-top:.6rem">All approaches on this call</div>',
                    unsafe_allow_html=True)
        cols = st.columns(3, gap="medium")
        for col, a in zip(cols, detectors.APPROACHES):
            r, err = detect(raw, task, a, llm_cfg)
            note = "Locked: add an API key to enable." if err == "locked" else err
            col.markdown(ui.compare_card(detectors.APPROACHES[a], APPROACH_COLORS[a], r, note), unsafe_allow_html=True)

with tab_transcript:
    st.markdown('<div class="card"><div class="card-title">Conversation · flagged turns are outlined</div>'
                + ui.transcript(utterances, result) + "</div>", unsafe_allow_html=True)

with tab_bench:
    metrics_path = RESULTS / "metrics.csv"
    if not metrics_path.exists():
        st.info("No evaluation results yet. Run `python -m src.evaluate` to generate them.")
    else:
        m = pd.read_csv(metrics_path)
        st.markdown('<div class="card-title">Evaluation on the 100 labelled calls</div>', unsafe_allow_html=True)
        st.caption("Regex and LLM are scored on all calls. ML is scored out-of-fold: grouped by call, grouped by dialogue "
                   "template (unseen scripts, the strictest test), and on a 30% held-out set.")
        view = m[["target_name", "approach_name", "n", "accuracy", "precision", "recall", "f1", "fp", "fn",
                  "avg_latency_ms", "cost_per_1k_calls_usd"]].rename(columns={
                      "target_name": "Target", "approach_name": "Approach", "accuracy": "Accuracy",
                      "precision": "Precision", "recall": "Recall", "f1": "F1", "fp": "FP", "fn": "FN",
                      "avg_latency_ms": "Latency (ms)", "cost_per_1k_calls_usd": "Cost / 1k calls ($)"})
        st.dataframe(view, hide_index=True, width="stretch", column_config={
            "F1": st.column_config.ProgressColumn("F1", min_value=0, max_value=1, format="%.3f"),
            "Accuracy": st.column_config.NumberColumn(format="%.3f"),
            "Precision": st.column_config.NumberColumn(format="%.3f"),
            "Recall": st.column_config.NumberColumn(format="%.3f"),
            "Latency (ms)": st.column_config.NumberColumn(format="%.2f"),
        })
        c1, c2 = st.columns(2)
        for col, name in ((c1, "f1_comparison.png"), (c2, "latency.png")):
            if (RESULTS / name).exists():
                col.image(str(RESULTS / name), width="stretch")
        if (RESULTS / "confusion_matrices.png").exists():
            with st.expander("Confusion matrices"):
                st.image(str(RESULTS / "confusion_matrices.png"), width="stretch")
        summary = RESULTS / "summary.json"
        if summary.exists():
            st.caption(f"LLM evaluation status: {json.loads(summary.read_text(encoding='utf-8'))['llm_status']}")

with tab_json:
    st.json(json.loads(raw), expanded=False)
    if result is not None:
        st.markdown('<div class="card-title" style="margin-top:1rem">Detector output</div>', unsafe_allow_html=True)
        st.json(result.to_dict(), expanded=False)

st.markdown('<div class="footer">CallGuard · Regex · TF-IDF + Logistic Regression · LLM (Gemini / Groq / OpenAI)</div>',
            unsafe_allow_html=True)
