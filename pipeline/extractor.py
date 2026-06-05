"""LLM-based structured field extraction from raw document text.

Given the concatenated text of a document, ask Groq to pull the handful of fields
that matter for a legal matter (parties, dates, amounts, identifiers, claims).

Two guarantees the rest of the system relies on:

* The return value is **always** a valid, fully-populated dict — every expected
  key is present. Missing information is an empty list/string, never ``None``.
* A malformed model response never propagates: parse failures are caught and we
  fall back to the empty structure so the UI degrades gracefully.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Union

from config import get_logger, settings
from llm_client import LLMError, build_messages, chat

logger = get_logger(__name__)

# Field groups by shape, so normalisation and the empty fallback stay in sync.
_PAIR_FIELDS = {
    "parties": ("name", "role"),
    "dates": ("date", "event"),
    "amounts": ("value", "description"),
}
_STR_LIST_FIELDS = ("key_claims",)
_SCALAR_FIELDS = ("document_number", "document_type")

EXTRACTION_SYSTEM_PROMPT = (
    "You are a meticulous legal analyst. Extract structured data from the document "
    "text provided by the user. Respond with a SINGLE JSON object and nothing else, "
    "using exactly these keys:\n"
    '  "parties": list of {"name": string, "role": string}\n'
    '  "dates": list of {"date": string, "event": string}\n'
    '  "amounts": list of {"value": string, "description": string}\n'
    '  "document_number": string (case number, reference, or docket id)\n'
    '  "document_type": string (e.g. "Contract Dispute", "Legal Notice")\n'
    '  "key_claims": list of strings (the core allegations or assertions)\n'
    "Rules: Use ONLY facts present in the text. Do not invent values. If a field "
    "is absent, return an empty list (for list fields) or an empty string (for "
    "scalar fields) — never null. Preserve currency symbols and date wording as "
    "written in the document."
)


def empty_structure() -> Dict[str, Any]:
    """Return the canonical empty extraction result with every key present."""
    result: Dict[str, Any] = {field: [] for field in _PAIR_FIELDS}
    for field in _STR_LIST_FIELDS:
        result[field] = []
    for field in _SCALAR_FIELDS:
        result[field] = ""
    return result


def _coerce_str(value: Any) -> str:
    """Best-effort conversion of a value to a clean string."""
    if value is None:
        return ""
    return str(value).strip()


def _normalize_str_list(value: Any) -> List[str]:
    """Coerce a value into a list of non-empty strings."""
    if not isinstance(value, list):
        value = [value] if value not in (None, "") else []
    return [_coerce_str(item) for item in value if _coerce_str(item)]


def _normalize_pairs(value: Any, primary: str, secondary: str) -> List[Dict[str, str]]:
    """Coerce a value into a list of two-key dicts, tolerating bare strings."""
    if not isinstance(value, list):
        return []
    pairs: List[Dict[str, str]] = []
    for item in value:
        if isinstance(item, dict):
            entry = {primary: _coerce_str(item.get(primary)),
                     secondary: _coerce_str(item.get(secondary))}
        else:
            entry = {primary: _coerce_str(item), secondary: ""}
        if entry[primary] or entry[secondary]:
            pairs.append(entry)
    return pairs


def _normalize(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Normalise a parsed model response into the guaranteed schema."""
    result = empty_structure()
    for field, (primary, secondary) in _PAIR_FIELDS.items():
        result[field] = _normalize_pairs(raw.get(field), primary, secondary)
    for field in _STR_LIST_FIELDS:
        result[field] = _normalize_str_list(raw.get(field))
    for field in _SCALAR_FIELDS:
        result[field] = _coerce_str(raw.get(field))
    return result


def _parse_json(raw_text: str) -> Dict[str, Any]:
    """Parse JSON from a model response, stripping accidental code fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        # Drop a leading ```json fence and the trailing fence if present.
        cleaned = cleaned.split("```", 2)[1] if "```" in cleaned else cleaned
        cleaned = cleaned.lstrip("json").strip().strip("`").strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Extraction response was not a JSON object")
    return parsed


def extract_fields(document_text: str) -> Dict[str, Any]:
    """Extract structured legal fields from document text.

    Args:
        document_text: Full (or concatenated) text of the document.

    Returns:
        A dict with all expected keys populated (empty values where unknown).
        On any LLM or parse failure, returns :func:`empty_structure`.
    """
    text = (document_text or "").strip()
    if not text:
        logger.warning("extract_fields called with empty text; returning empty struct")
        return empty_structure()

    truncated = text[: settings.extraction_max_input_chars]
    messages = build_messages(EXTRACTION_SYSTEM_PROMPT, truncated)
    try:
        raw_response = chat(messages, json_mode=True)
        fields = _normalize(_parse_json(raw_response))
        logger.info(
            "Extraction complete: %d parties, %d dates, %d amounts, %d claims",
            len(fields["parties"]), len(fields["dates"]),
            len(fields["amounts"]), len(fields["key_claims"]),
        )
        return fields
    except (LLMError, json.JSONDecodeError, ValueError, KeyError) as exc:
        logger.error("Extraction failed (%s); returning empty structure", exc)
        return empty_structure()
