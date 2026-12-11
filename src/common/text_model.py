"""Turn-level TF-IDF + Logistic Regression models used by the ML approach.

Three binary utterance classifiers are trained:

* ``profane``      - is this utterance profane/abusive?           features: text
* ``disclosure``   - does it disclose customer financial details?  features: text + speaker
* ``verification`` - is it part of identity verification?          features: text + speaker
                                                                     + previous turn (context)

Text features are a union of word (1-2)-gram and character (2-5)-gram TF-IDF; the
character n-grams make the profanity model tolerant to spelling variants and
obfuscation (``f*ck``). The previous-turn context lets the verification model tell
an answer ("Pune.") to a verification request from the same words said elsewhere.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.loader import Utterance

Kind = Literal["profane", "disclosure", "verification"]
KINDS: tuple[Kind, ...] = ("profane", "disclosure", "verification")
LABEL_COLUMN = {"profane": "is_profane", "disclosure": "is_disclosure", "verification": "is_verification"}
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DEFAULT_THRESHOLD = 0.5


def turn_frame(texts: Sequence[str], speakers: Sequence[str]) -> pd.DataFrame:
    """Build the model input frame (text, meta tokens, previous turn) for one call."""
    prev_text = [""] + list(texts[:-1])
    prev_spk = ["none"] + list(speakers[:-1])
    meta = [f"spk_{s.lower()} prev_{p.lower()}" for s, p in zip(speakers, prev_spk)]
    return pd.DataFrame({"text": list(texts), "meta": meta, "prev_text": prev_text})


def frame_from_utterances(utterances: list[Utterance]) -> pd.DataFrame:
    """Model input frame for a parsed call."""
    return turn_frame([u.text for u in utterances], [u.speaker for u in utterances])


def frame_from_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Model input frame for many calls from ``utterances.csv`` (context never crosses calls)."""
    parts = []
    for _, g in df.sort_values(["call_id", "turn"]).groupby("call_id", sort=False):
        f = turn_frame(g["text"].tolist(), g["speaker"].tolist())
        f.index = g.index
        parts.append(f)
    return pd.concat(parts).loc[df.index]


def _text_features(prefix: str) -> FeatureUnion:
    return FeatureUnion([
        (f"{prefix}_word", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True,
                                           token_pattern=r"(?u)\b\w+\b")),
        (f"{prefix}_char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True,
                                           sublinear_tf=True, min_df=1)),
    ])


def build_pipeline(kind: Kind) -> Pipeline:
    """Create an untrained pipeline for one utterance classifier."""
    cols: list[tuple[str, object, str]] = [("text", _text_features("text"), "text")]
    if kind in ("disclosure", "verification"):
        cols.append(("meta", CountVectorizer(binary=True), "meta"))
    if kind == "verification":
        cols.append(("prev", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                             token_pattern=r"(?u)\b\w+\b"), "prev_text"))
    return Pipeline([
        ("features", ColumnTransformer(cols)),
        # Default L2 strength (equivalent to C=1); balanced weights counter class imbalance.
        ("clf", LogisticRegression(class_weight="balanced", max_iter=5000)),
    ])


def fit(kind: Kind, frame: pd.DataFrame, y: Sequence[int]) -> Pipeline:
    """Fit a pipeline for ``kind`` on a model input frame."""
    return build_pipeline(kind).fit(frame, np.asarray(y))


def save_model(kind: Kind, pipeline: Pipeline, n_train: int, threshold: float = DEFAULT_THRESHOLD) -> Path:
    """Persist a fitted pipeline with its metadata to ``models/<kind>.joblib``."""
    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / f"{kind}.joblib"
    joblib.dump({"pipeline": pipeline, "threshold": threshold, "n_train": n_train,
                 "sklearn_version": sklearn.__version__}, path, compress=3)
    return path


def load_model(kind: Kind) -> dict:
    """Load ``models/<kind>.joblib`` (raises FileNotFoundError if not trained yet)."""
    path = MODELS_DIR / f"{kind}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python -m src.train` first.")
    return joblib.load(path)


def predict_proba(bundle_or_pipeline: dict | Pipeline, frame: pd.DataFrame) -> np.ndarray:
    """Positive-class probabilities for every row of ``frame``."""
    pipe = bundle_or_pipeline["pipeline"] if isinstance(bundle_or_pipeline, dict) else bundle_or_pipeline
    return pipe.predict_proba(frame)[:, 1]
