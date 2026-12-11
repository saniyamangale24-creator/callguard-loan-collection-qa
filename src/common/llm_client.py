"""Provider-agnostic LLM client with JSON output, disk cache, repair and one retry.

Providers (plain HTTPS, no SDKs, so the deployed app stays light):

* ``gemini``  - Google Gemini ``generateContent`` (default; free tier), key ``GEMINI_API_KEY``
* ``groq``    - Groq OpenAI-compatible chat completions, key ``GROQ_API_KEY``
* ``openai``  - OpenAI chat completions, key ``OPENAI_API_KEY``

Configuration comes from environment variables (``.env`` is loaded) or a mapping such
as ``st.secrets``: ``LLM_PROVIDER`` (optional; default: first provider whose key is set,
else gemini), ``LLM_MODEL`` (optional; provider default below).

Every response is cached under ``data/llm_cache/`` keyed by a hash of
(provider, model, system prompt, user prompt), so evaluation is reproducible and can be
re-run for free - even without an API key once the cache is populated.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import requests

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "llm_cache"
KEY_ENV = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY"}
DEFAULT_MODEL = {"gemini": "gemini-3.5-flash-lite", "groq": "llama-3.3-70b-versatile", "openai": "gpt-4o-mini"}

# USD per 1M tokens (input, output): published paid-tier list prices used only for cost
# *estimates*; verify current pricing before relying on them. Gemini's free tier costs $0.
PRICES_PER_M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),  # standard tier, per Google model page / aggregators (Dec 2026)
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
}


class LLMUnavailable(RuntimeError):
    """No API key configured and the response is not cached."""


class LLMError(RuntimeError):
    """The provider failed or kept returning invalid JSON."""


@dataclass
class LLMConfig:
    """Which provider/model to call and with what key (key may be None: cache-only mode)."""

    provider: str
    model: str
    api_key: Optional[str]
    timeout_s: float = 60.0

    @property
    def available(self) -> bool:
        """Whether live calls are possible."""
        return bool(self.api_key)


@dataclass
class LLMCallInfo:
    """Telemetry for one logical request (after cache / retry)."""

    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cached: bool
    attempts: int

    @property
    def cost_usd(self) -> Optional[float]:
        """Estimated paid-tier cost of this request, if the model is in the price table."""
        price = PRICES_PER_M.get(self.model)
        if price is None:
            return None
        return (self.input_tokens * price[0] + self.output_tokens * price[1]) / 1e6


def _lookup(name: str, secrets: Optional[Mapping[str, Any]]) -> Optional[str]:
    if secrets is not None:
        try:
            if name in secrets and secrets[name]:
                return str(secrets[name])
        except Exception:  # st.secrets raises if no secrets file exists
            pass
    return os.environ.get(name) or None


def config_from_env(secrets: Optional[Mapping[str, Any]] = None) -> LLMConfig:
    """Build an :class:`LLMConfig` from ``secrets`` (e.g. ``st.secrets``) or the environment."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    provider = (_lookup("LLM_PROVIDER", secrets) or "").lower()
    if provider not in KEY_ENV:
        provider = next((p for p, env in KEY_ENV.items() if _lookup(env, secrets)), "gemini")
    model = _lookup("LLM_MODEL", secrets) or DEFAULT_MODEL[provider]
    return LLMConfig(provider, model, _lookup(KEY_ENV[provider], secrets))


# --------------------------------------------------------------------------- providers
def _call_gemini(cfg: LLMConfig, system: str, user: str) -> tuple[str, int, int]:
    gen: dict[str, Any] = {"temperature": 0, "responseMimeType": "application/json"}
    # Minimal hidden reasoning: cheaper and faster for a short extraction task.
    if "2.5-flash" in cfg.model:
        gen["thinkingConfig"] = {"thinkingBudget": 0}
    elif cfg.model.startswith("gemini-3"):
        gen["thinkingConfig"] = {"thinkingLevel": "minimal"}
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": gen}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{cfg.model}:generateContent"
    r = requests.post(url, json=body, headers={"x-goog-api-key": cfg.api_key or ""}, timeout=cfg.timeout_s)
    _raise_for(r)
    data = r.json()
    try:
        text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
    except (KeyError, IndexError) as exc:
        raise LLMError(f"Unexpected Gemini response: {str(data)[:300]}") from exc
    usage = data.get("usageMetadata", {})
    out = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
    return text, usage.get("promptTokenCount", 0), out


def _call_openai_compatible(cfg: LLMConfig, system: str, user: str) -> tuple[str, int, int]:
    url = {"groq": "https://api.groq.com/openai/v1/chat/completions",
           "openai": "https://api.openai.com/v1/chat/completions"}[cfg.provider]
    body = {"model": cfg.model, "temperature": 0, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    r = requests.post(url, json=body, headers={"Authorization": f"Bearer {cfg.api_key}"}, timeout=cfg.timeout_s)
    _raise_for(r)
    data = r.json()
    usage = data.get("usage", {})
    return data["choices"][0]["message"]["content"], usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)


class _RateLimited(Exception):
    def __init__(self, wait_s: float):
        super().__init__(f"rate limited, retry in {wait_s:.0f}s")
        self.wait_s = wait_s


def _raise_for(r: requests.Response) -> None:
    if r.status_code == 429:
        m = re.search(r'"retryDelay":\s*"(\d+)', r.text)
        raise _RateLimited(float(m.group(1)) + 1 if m else 20.0)
    if r.status_code in (500, 502, 503, 504):  # transient overload: back off and retry
        raise _RateLimited(15.0)
    if r.status_code >= 400:
        raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")


def _raw_call(cfg: LLMConfig, system: str, user: str, max_rate_retries: int = 4) -> tuple[str, int, int]:
    fn = _call_gemini if cfg.provider == "gemini" else _call_openai_compatible
    for attempt in range(max_rate_retries + 1):
        try:
            return fn(cfg, system, user)
        except _RateLimited as rl:
            if attempt == max_rate_retries:
                raise LLMError(str(rl)) from None
            time.sleep(min(rl.wait_s, 65))
        except (requests.Timeout, requests.ConnectionError) as exc:
            if attempt >= 2:
                raise LLMError(f"Network error calling {cfg.provider}: {exc}") from None
            time.sleep(5)
        except requests.RequestException as exc:
            raise LLMError(f"Network error calling {cfg.provider}: {exc}") from None
    raise LLMError("unreachable")


# --------------------------------------------------------------------------- JSON handling
def extract_json(text: str) -> Any:
    """Parse JSON from a model reply, repairing common issues (code fences, prose, trailing commas)."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.IGNORECASE)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in model output")
    candidate = re.sub(r",\s*([}\]])", r"\1", t[start:end + 1])
    return json.loads(candidate)


def _cache_path(cfg: LLMConfig, system: str, user: str) -> Path:
    h = hashlib.sha256(json.dumps([cfg.provider, cfg.model, system, user]).encode()).hexdigest()[:32]
    return CACHE_DIR / f"{h}.json"


def complete_json(cfg: LLMConfig, system: str, user: str,
                  validate: Callable[[Any], dict], use_cache: bool = True) -> tuple[dict, LLMCallInfo]:
    """Return a validated JSON object for the prompt, using the cache when possible.

    ``validate`` must return the normalized dict or raise ``ValueError``. On an invalid
    reply the request is retried once with the validation error appended.
    """
    path = _cache_path(cfg, system, user)
    if use_cache and path.exists():
        rec = json.loads(path.read_text(encoding="utf-8"))
        info = LLMCallInfo(**{**rec["info"], "cached": True})
        return validate(rec["parsed"]), info

    if not cfg.available:
        raise LLMUnavailable(f"No {KEY_ENV[cfg.provider]} configured and the response is not cached.")

    tokens_in = tokens_out = 0
    start = time.perf_counter()
    prompt, last_err = user, ""
    for attempt in (1, 2):
        text, ti, to = _raw_call(cfg, system, prompt)
        tokens_in += ti
        tokens_out += to
        try:
            parsed = validate(extract_json(text))
            break
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            last_err = str(exc)
            prompt = (f"{user}\n\nYour previous reply was invalid ({last_err}). "
                      "Reply again with ONLY the JSON object in the required schema.")
    else:
        raise LLMError(f"Invalid JSON after retry: {last_err}")

    info = LLMCallInfo(cfg.provider, cfg.model, tokens_in, tokens_out,
                       (time.perf_counter() - start) * 1000.0, False, attempt)
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"info": asdict(info), "parsed": parsed, "raw": text}, indent=1),
                        encoding="utf-8")
    return parsed, info
