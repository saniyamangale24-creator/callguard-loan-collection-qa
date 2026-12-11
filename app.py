"""CallGuard - Streamlit app for profanity and privacy-compliance detection in collection calls.

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from src import detectors, ui, workspace
from src.common.llm_client import LLMConfig, LLMError, LLMUnavailable, config_from_env
from src.common.schema import DetectionResult
from src.loader import CallValidationError, loads_call

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
SCHEMA_EXAMPLE = [{"speaker": "Agent", "text": "Hello, am I speaking with Rahul?", "stime": 0.0, "etime": 3.8},
                  {"speaker": "Customer", "text": "Yes, speaking.", "stime": 4.1, "etime": 5.2}]
TASK_SHORT = {"profanity": "Profanity", "privacy": "Privacy"}

st.set_page_config(page_title="CallGuard · Compliance intelligence", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="auto")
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
    st.markdown(ui.brand(), unsafe_allow_html=True)

    st.markdown(ui.side_label("01", "Conversation"), unsafe_allow_html=True)
    source = st.radio("Input", ["Sample call", "Upload JSON"], horizontal=True, label_visibility="collapsed")
    raw: Optional[bytes] = None
    source_name = ""
    if source == "Sample call":
        catalog = sample_catalog()
        if catalog:
            call_id = st.selectbox("Sample call", list(catalog), index=list(catalog).index("CALL_0004")
                                   if "CALL_0004" in catalog else 0,
                                   format_func=lambda c: f"{c} · {catalog[c]}" if catalog[c] else c)
            raw = (RAW_DIR / f"{call_id}.json").read_bytes()
            source_name = f"{call_id}.json"
        else:
            st.warning("No sample calls found in data/raw/.")
    else:
        up = st.file_uploader("Conversation JSON", type=["json"], help="An array of {speaker, text, stime, etime}.")
        if up is not None:
            raw, source_name = up.getvalue(), up.name

    st.markdown(ui.side_label("02", "Detection task"), unsafe_allow_html=True)
    task = st.segmented_control("Task", list(detectors.TASKS), default="privacy", format_func=TASK_SHORT.get,
                                label_visibility="collapsed") or "privacy"

    st.markdown(ui.side_label("03", "Engine"), unsafe_allow_html=True)
    approach = st.segmented_control("Approach", list(detectors.APPROACHES), default="regex", label_visibility="collapsed",
                                    format_func=lambda a: {"regex": "Regex", "ml": "ML", "llm": "LLM"}[a]) or "regex"
    compare = st.toggle("Include LLM in comparison", value=False,
                        help="The Compare view always runs Regex and ML. Turn this on to add the LLM as well.")

    st.markdown(ui.llm_status(llm_cfg.available, llm_cfg.provider, llm_cfg.model), unsafe_allow_html=True)
    st.markdown(ui.footer(), unsafe_allow_html=True)


# --------------------------------------------------------------------------- main
metrics_path = RESULTS / "metrics.csv"
metrics = workspace.load_metrics(str(metrics_path), metrics_path.stat().st_mtime) if metrics_path.exists() else []
llm_info = {"available": llm_cfg.available, "provider": llm_cfg.provider, "model": llm_cfg.model}

if raw is None:
    workspace.render(mode="empty", schema=SCHEMA_EXAMPLE, metrics=metrics, llm=llm_info)
    st.stop()

try:
    utterances = loads_call(raw)
except CallValidationError as exc:
    workspace.render(mode="error", source=source_name, error=str(exc), schema=SCHEMA_EXAMPLE, metrics=metrics, llm=llm_info)
    st.stop()

with st.spinner("Analysing conversation…"):
    result, error = detect(raw, task, approach, llm_cfg)
    rows: list[tuple[str, Optional[DetectionResult], str]] = []
    for a in detectors.APPROACHES:
        if a == approach:
            r, err = result, error
        elif a == "llm" and not compare:
            r, err = None, "Turn on “Include LLM in comparison” in the sidebar."
        else:
            r, err = detect(raw, task, a, llm_cfg)
        rows.append((a, r, "LLM unavailable: no API key and no cached response." if err == "locked" else err))

workspace.render(
    mode="call", source=source_name, task=task, task_label=TASK_SHORT[task], approach=approach,
    approach_label=workspace.APPROACH_META[approach]["name"], utterances=utterances, raw=json.loads(raw),
    result=result, result_error=error, compare=rows, metrics=metrics, llm=llm_info,
)
