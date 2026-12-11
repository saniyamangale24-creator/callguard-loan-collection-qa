"""Bridge between the Streamlit app and the interactive CallGuard workspace component.

The workspace (``src/frontend``) is an ``st.components.v2`` component rendered inline in
the page. Python computes everything (detections, metrics); the component only presents it.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st

from src.common.schema import DetectionResult
from src.loader import Utterance

FRONTEND = Path(__file__).resolve().parent / "frontend"

APPROACH_META = {  # colours match results/*.png charts
    "regex": {"name": "Regex rules", "short": "Regex", "color": "#257DE0"},
    "ml": {"name": "ML · TF-IDF + LogReg", "short": "ML", "color": "#F47230"},
    "ml_call_cv": {"name": "ML · seen templates", "short": "ML", "color": "#F47230"},
    "ml_template_cv": {"name": "ML · unseen templates", "short": "ML unseen", "color": "#00B894"},
    "ml_holdout": {"name": "ML · 30% held-out", "short": "ML hold-out", "color": "#F2A600"},
    "llm": {"name": "LLM · Gemini", "short": "LLM", "color": "#EE7FAC"},
}


@st.cache_resource(show_spinner=False)
def _component():
    """Register the workspace component once per process."""
    return st.components.v2.component(
        "callguard_workspace",
        html="",
        css=(FRONTEND / "workspace.css").read_text(encoding="utf-8"),
        js=(FRONTEND / "workspace.js").read_text(encoding="utf-8"),
        isolate_styles=True,
    )


def _clean(obj: Any) -> Any:
    """Make values strictly JSON-safe (NaN/inf -> None)."""
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else obj
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


@st.cache_data(show_spinner=False)
def load_metrics(path: str, mtime: float) -> list[dict[str, Any]]:
    """Rows of results/metrics.csv (``mtime`` busts the cache when the file changes)."""
    cols = ["target", "task", "target_name", "approach", "approach_name", "n", "accuracy", "precision", "recall", "f1",
            "tp", "fp", "fn", "tn", "avg_latency_ms", "cost_per_1k_calls_usd"]
    df = pd.read_csv(path)
    return _clean(df[[c for c in cols if c in df.columns]].to_dict(orient="records"))


def render(*, mode: str, source: str = "", task: str = "", task_label: str = "", approach: str = "",
           approach_label: str = "", utterances: Optional[list[Utterance]] = None, raw: Any = None,
           result: Optional[DetectionResult] = None, result_error: str = "",
           compare: Optional[list[tuple[str, Optional[DetectionResult], str]]] = None,
           metrics: Optional[list[dict[str, Any]]] = None, llm: Optional[dict[str, Any]] = None,
           error: str = "", schema: Any = None) -> None:
    """Mount the workspace with everything it needs to draw the current call."""
    utts = utterances or []
    payload = {
        "mode": mode, "source": source, "task": task, "task_label": task_label, "approach": approach,
        "approach_label": approach_label, "error": error, "schema": schema, "raw": raw,
        "call": {"turns": [{"turn": u.turn, "speaker": u.speaker, "text": u.text, "stime": u.stime, "etime": u.etime}
                           for u in utts], "duration": utts[-1].etime if utts else 0},
        "result": result.to_dict() if result else None, "result_error": result_error,
        "compare": [{"key": k, **APPROACH_META[k], "result": r.to_dict() if r else None, "note": note}
                    for k, r, note in (compare or [])],
        "metrics": metrics or [], "approaches": APPROACH_META, "llm": llm or {},
    }
    _component()(data=_clean(payload), key="workspace")
