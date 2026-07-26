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

from openai import OpenAI, RateLimitError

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


def client() -> OpenAI:
    if not LLM_API_KEY:
        raise RuntimeError(
            "No API key found. Set GEMINI_API_KEY in your environment "
            "(get one free at https://aistudio.google.com)."
        )
    return OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)


# Gemini-specific: keep thinking cheap and OUT of the response content.
# (Gemini 3.x can't fully disable thinking; "low" minimizes it and
# include_thoughts=False stops thought summaries leaking into answers.)
# Harmless no-op for providers that ignore unknown extra_body keys.
_GEMINI_EXTRA_BODY = {
    "extra_body": {
        "google": {
            "thinking_config": {
                "thinking_level": "low",
                "include_thoughts": False,
            }
        }
    }
}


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
            extra_body=_GEMINI_EXTRA_BODY,
        )
    )
    return _strip_thoughts(response.choices[0].message.content or "")


def chat_structured(
    model: str, system: str, user: str, tool: dict, max_tokens: int = 1500
) -> dict:
    """Forced function call; returns the parsed arguments dict.

    `tool` is an OpenAI-style function definition:
    {"name": ..., "description": ..., "parameters": {json schema}}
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
            extra_body=_GEMINI_EXTRA_BODY,
        )
    )
    call = response.choices[0].message.tool_calls[0]
    return json.loads(call.function.arguments)
