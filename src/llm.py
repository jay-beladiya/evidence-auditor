"""Provider-agnostic LLM access via the OpenAI-compatible chat completions API.

Default wiring is Google Gemini's OpenAI-compatible endpoint (free tier).
To switch providers, change LLM_BASE_URL / LLM_API_KEY / model names in
config.py — nothing else in the codebase touches the provider.

Examples:
    Gemini:     base_url=https://generativelanguage.googleapis.com/v1beta/openai/
    Groq:       base_url=https://api.groq.com/openai/v1
    OpenAI:     base_url=https://api.openai.com/v1
    Ollama:     base_url=http://localhost:11434/v1  (api_key can be anything)
"""

from __future__ import annotations

import json
import re
import time

try:
    from openai import OpenAI, RateLimitError
except ImportError:  # lightweight installs (e.g. CI) may omit openai;
    # importing this module must still work for parsing/tests.
    OpenAI = None  # type: ignore[assignment,misc]

    class RateLimitError(Exception):  # type: ignore[no-redef]
        """Placeholder so except clauses work without the SDK."""

from .config import LLM_API_KEY, LLM_BASE_URL

_MAX_RETRIES = 3
_RETRY_IN_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


def _with_rate_limit_retry(fn):
    """Retry on 429, honoring the server-suggested delay when present.

    Helps with per-minute limits. If the DAILY quota is exhausted, retrying
    can't help — we fail fast with a clear message instead of stalling.
    """
    last_error = None
    for attempt in range(_MAX_RETRIES):
        try:
            return fn()
        except RateLimitError as e:
            last_error = e
            message = str(e)
            if "PerDay" in message:
                raise RuntimeError(
                    "Daily free-tier quota exhausted for this model. Switch "
                    "AUDITOR_MODEL/GENERATOR_MODEL in src/config.py to a model with "
                    "remaining quota, or resume the eval run tomorrow (progress is saved)."
                ) from e
            m = _RETRY_IN_RE.search(message)
            delay = min(90.0, float(m.group(1)) + 1 if m else 15.0 * (attempt + 1))
            print(f"  rate limited; retrying in {delay:.0f}s ({attempt + 1}/{_MAX_RETRIES})")
            time.sleep(delay)
    raise last_error


def client():
    if OpenAI is None:
        raise RuntimeError(
            "The openai package is not installed. Install project "
            "dependencies (pip install -e .) to make LLM calls."
        )
    if not LLM_API_KEY:
        raise RuntimeError(
            "No API key found. Set GEMINI_API_KEY in your environment "
            "(get one free at https://aistudio.google.com)."
        )
    return OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)


# Gemini-specific: keep thinking cheap and OUT of the response content.
# (Gemini 3.x can't fully disable thinking; "low" minimizes it and
# include_thoughts=False stops thought summaries leaking into answers.)
_GEMINI_EXTRA_BODY = {
    "google": {
        "thinking_config": {
            "thinking_level": "low",
            "include_thoughts": False,
        }
    }
}

# OpenRouter: reasoning models (Ember, DeepSeek) can spend the whole
# max_tokens budget on reasoning_tokens and return empty content with
# finish_reason="length". Reasoning cannot be disabled on some
# endpoints (400: mandatory), so cap it at low effort and exclude it
# from the response; the raised max_tokens leaves room for the answer.
_OPENROUTER_EXTRA_BODY = {"reasoning": {"effort": "low", "exclude": True}}


def _strip_thoughts(text: str) -> str:
    """Defensive: drop a leaked leading 'thought' block if the provider
    concatenates thought summaries into content anyway."""
    if text.lstrip().lower().startswith("thought"):
        parts = text.lstrip().split("\n\n", 1)
        # Only strip when there's real content after the thought block.
        if len(parts) == 2:
            first, rest = parts
            if first.lower().startswith("thought"):
                return rest.strip()
    return text


def _extra_body_kwargs() -> dict:
    """Provider-specific extra_body: Gemini thinking config for the
    Gemini endpoint, low-effort reasoning for OpenRouter, nothing for
    other providers (they may reject unknown extra_body keys)."""
    base = LLM_BASE_URL or ""
    if "generativelanguage.googleapis.com" in base:
        return {"extra_body": _GEMINI_EXTRA_BODY}
    if "openrouter.ai" in base:
        return {"extra_body": _OPENROUTER_EXTRA_BODY}
    return {}


def chat(model: str, system: str, user: str, max_tokens: int = 800) -> str:
    """Plain text completion."""
    response = _with_rate_limit_retry(
        lambda: client().chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **_extra_body_kwargs(),
        )
    )
    return _strip_thoughts(response.choices[0].message.content or "")


def _parse_json_object(text: str | None) -> dict | None:
    """Best-effort JSON object from model content: raw, fenced, or
    embedded in prose. Returns None when nothing parseable is found."""
    if not text:
        return None
    cleaned = _strip_thoughts(text).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except (json.JSONDecodeError, ValueError):
        pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except (json.JSONDecodeError, ValueError):
            return None
    return None


def _structured_from_response(response) -> dict | None:
    """Tool-call arguments when present, else JSON parsed from content.
    Some providers/models ignore forced tool_choice and reply with
    plain content (tool_calls=None) — that must not crash the run."""
    try:
        message = response.choices[0].message
    except (AttributeError, IndexError, TypeError):
        return None
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        try:
            parsed = json.loads(tool_calls[0].function.arguments)
            if isinstance(parsed, dict):
                return parsed
        except (AttributeError, IndexError, TypeError,
                json.JSONDecodeError, ValueError):
            pass
    return _parse_json_object(getattr(message, "content", None))


def chat_structured(
    model: str, system: str, user: str, tool: dict, max_tokens: int = 4000
) -> dict:
    """Forced function call; returns the parsed arguments dict.

    `tool` is an OpenAI-style function definition:
    {"name": ..., "description": ..., "parameters": {json schema}}

    Falls back to parsing JSON from message content when the provider
    returns no tool_calls, and retries once asking for bare JSON
    matching the schema before giving up with a clear error.
    """
    response = _with_rate_limit_retry(
        lambda: client().chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            tools=[{"type": "function", "function": tool}],
            tool_choice={"type": "function", "function": {"name": tool["name"]}},
            **_extra_body_kwargs(),
        )
    )
    parsed = _structured_from_response(response)
    if parsed is not None:
        return parsed

    schema = json.dumps(tool.get("parameters", {}))
    retry = _with_rate_limit_retry(
        lambda: client().chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {
                    "role": "user",
                    "content": (
                        "Return ONLY a single JSON object matching this "
                        f"JSON schema, no prose, no code fences:\n{schema}"
                    ),
                },
            ],
            **_extra_body_kwargs(),
        )
    )
    parsed = _structured_from_response(retry)
    if parsed is not None:
        return parsed
    raise RuntimeError(
        f"Model {model!r} returned no tool call and no parseable JSON "
        "object, even after a JSON-only retry. Check the model supports "
        "tool calling or structured output on this provider."
    )
