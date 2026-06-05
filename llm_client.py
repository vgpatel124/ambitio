"""Thin, shared wrapper around the Groq chat API.

Three stages (extraction, drafting, feedback learning) all need to call the same
Groq model with the same error handling and configuration. Rather than repeat
client setup and try/except boilerplate in each module, they all go through
:func:`chat`. This is deliberately *not* a LangChain abstraction — it is a couple
of plain functions over the official Groq SDK.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional

from groq import Groq

from config import get_logger, settings

logger = get_logger(__name__)

# Role/format constants kept here so callers never sprinkle raw strings around.
ROLE_SYSTEM = "system"
ROLE_USER = "user"
JSON_RESPONSE_FORMAT = {"type": "json_object"}


class LLMError(RuntimeError):
    """Raised when a Groq call cannot be completed or returns nothing usable."""


@lru_cache(maxsize=1)
def get_client() -> Groq:
    """Return a process-wide Groq client, created lazily on first use.

    Raises:
        LLMError: If no API key is configured.
    """
    if not settings.groq_api_key:
        raise LLMError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return Groq(api_key=settings.groq_api_key, timeout=settings.llm_request_timeout)


def build_messages(system_prompt: str, user_prompt: str) -> List[Dict[str, str]]:
    """Assemble the standard two-message (system + user) chat payload."""
    return [
        {"role": ROLE_SYSTEM, "content": system_prompt},
        {"role": ROLE_USER, "content": user_prompt},
    ]


def chat(
    messages: List[Dict[str, str]],
    *,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    json_mode: bool = False,
) -> str:
    """Send a chat completion to Groq and return the assistant text.

    Args:
        messages: Chat messages (use :func:`build_messages` for the common case).
        temperature: Sampling temperature; defaults to the configured value.
        max_tokens: Max output tokens; defaults to the configured value.
        json_mode: If True, ask Groq to constrain output to a single JSON object.

    Returns:
        The assistant message content as a string.

    Raises:
        LLMError: On any transport/API failure or an empty response.
    """
    client = get_client()
    request = {
        "model": settings.groq_model,
        "messages": messages,
        "temperature": settings.llm_temperature if temperature is None else temperature,
        "max_tokens": settings.llm_max_tokens if max_tokens is None else max_tokens,
    }
    if json_mode:
        request["response_format"] = JSON_RESPONSE_FORMAT

    try:
        response = client.chat.completions.create(**request)
    except Exception as exc:
        logger.error("Groq request failed: %s", exc)
        raise LLMError(f"Groq request failed: {exc}") from exc

    content = (response.choices[0].message.content or "").strip() if response.choices else ""
    if not content:
        raise LLMError("Groq returned an empty response.")
    return content
