"""Single entry point to every detector: ``run(task, approach, utterances)``."""

from __future__ import annotations

from typing import Literal, Optional

from src.common.llm_client import LLMConfig
from src.common.schema import DetectionResult
from src.loader import Utterance
from src.privacy import llm_detector as privacy_llm
from src.privacy import ml_detector as privacy_ml
from src.privacy import regex_detector as privacy_regex
from src.profanity import llm_detector as profanity_llm
from src.profanity import ml_detector as profanity_ml
from src.profanity import regex_detector as profanity_regex

Task = Literal["profanity", "privacy"]
Approach = Literal["regex", "ml", "llm"]
TASKS: dict[str, str] = {"profanity": "Profanity Detection", "privacy": "Privacy & Compliance Violation"}
APPROACHES: dict[str, str] = {"regex": "Rule-Based (Regex)", "ml": "Machine Learning", "llm": "LLM"}


def run(task: Task, approach: Approach, utterances: list[Utterance],
        llm_config: Optional[LLMConfig] = None) -> DetectionResult:
    """Run one detector on a parsed call."""
    if approach == "regex":
        return (profanity_regex if task == "profanity" else privacy_regex).detect(utterances)
    if approach == "ml":
        return (profanity_ml if task == "profanity" else privacy_ml).detect(utterances)
    if approach == "llm":
        if llm_config is None:
            raise ValueError("llm_config is required for the LLM approach")
        return (profanity_llm if task == "profanity" else privacy_llm).detect(utterances, llm_config)
    raise ValueError(f"Unknown approach {approach!r}")
