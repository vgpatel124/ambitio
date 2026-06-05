"""Turn an operator's edit into reusable drafting instructions.

This is the heart of the improvement loop. When an operator edits a draft, we ask
the LLM to compare the two versions and articulate *why* — as 1-3 concrete,
reusable instructions ("Always state the contract value in the Case Overview",
not "the operator made it better"). Those instruction strings are stored verbatim
and later injected into new drafts, so the system measurably drifts toward how
this operator wants drafts written.
"""

from __future__ import annotations

import json
from typing import List

from config import get_logger, settings
from feedback.capture import EditCapture, capture_edit
from feedback.db import insert_instructions, recent_distinct_instructions
from llm_client import LLMError, build_messages, chat

logger = get_logger(__name__)

_LEARNER_SYSTEM_PROMPT = (
    "You analyse how a legal operator edited an AI-generated draft and distil the "
    "edit into reusable drafting guidance. Compare the two versions and identify "
    "what the operator changed and why. Extract 1-3 concise, reusable instructions "
    "that would make the original draft closer to the edited one and would apply to "
    "FUTURE drafts of similar documents — not one-off facts specific to this case. "
    "Each instruction must be a single imperative sentence. Return ONLY a JSON array "
    "of instruction strings, e.g. [\"Use formal section headings\", \"State amounts in "
    "the Case Overview\"]. Return [] if the edit is trivial or purely cosmetic."
)

# Hard ceiling matching the task spec; the model is asked for 1-3 but we enforce it.
_MAX_INSTRUCTIONS = 3


def _build_comparison_prompt(original: str, edited: str) -> str:
    """Frame the original/edited pair for the comparison task."""
    return (
        "Compare these two versions of a legal draft.\n\n"
        f"=== ORIGINAL DRAFT ===\n{original}\n=== END ORIGINAL ===\n\n"
        f"=== EDITED DRAFT ===\n{edited}\n=== END EDITED ===\n\n"
        "What did the operator change? Extract 1-3 reusable instructions as a JSON array."
    )


def _parse_instruction_array(raw: str) -> List[str]:
    """Parse a JSON array of instruction strings from a model response.

    Tolerates code fences and leading/trailing prose by isolating the bracketed
    array before parsing. Non-string and blank entries are dropped.
    """
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end == -1 or end < start:
        raise ValueError("No JSON array found in learner response")
    parsed = json.loads(raw[start : end + 1])
    if not isinstance(parsed, list):
        raise ValueError("Learner response was not a JSON array")
    return [str(item).strip() for item in parsed if str(item).strip()]


def learn_from_edit(doc_id: str, original: str, edited: str) -> List[str]:
    """Capture an edit and learn reusable instructions from it.

    Args:
        doc_id: Document the draft belongs to (usually the filename).
        original: The draft as generated.
        edited: The draft after operator edits.

    Returns:
        The list of instruction strings that were learned and stored (possibly
        empty when the edit is trivial or learning fails).
    """
    capture = capture_edit(doc_id, original, edited)
    if not capture.has_changes:
        return []

    instructions = _extract_instructions(capture)
    if not instructions:
        logger.info("No reusable instructions learned for '%s'", doc_id)
        return []

    insert_instructions(doc_id, instructions)
    return instructions


def _extract_instructions(capture: EditCapture) -> List[str]:
    """Call the LLM to distil instructions from a captured edit."""
    messages = build_messages(
        _LEARNER_SYSTEM_PROMPT,
        _build_comparison_prompt(capture.original, capture.edited),
    )
    try:
        response = chat(messages)
        instructions = _parse_instruction_array(response)
    except (LLMError, json.JSONDecodeError, ValueError) as exc:
        logger.error("Instruction learning failed for '%s': %s", capture.doc_id, exc)
        return []
    return instructions[:_MAX_INSTRUCTIONS]


def get_learned_instructions() -> List[str]:
    """Return the recent distinct instructions to inject into a new draft.

    The count is governed by ``settings.max_injected_instructions``.
    """
    try:
        return recent_distinct_instructions(settings.max_injected_instructions)
    except RuntimeError as exc:
        logger.error("Could not load learned instructions: %s", exc)
        return []
