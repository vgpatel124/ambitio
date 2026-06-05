"""Generate a grounded, cited draft from a retrieval result.

The drafter is the point where evidence becomes prose, so it is deliberately
conservative: the citation map is built from the *actual* retrieved chunks (not
parsed back out of the model's text), and ``evidence_used`` records which of those
citations the model genuinely referenced. That lets the UI show, side by side,
what was available versus what was relied upon.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from config import get_logger, settings
from drafting.prompts import build_system_prompt, build_user_prompt, format_evidence
from llm_client import LLMError, build_messages, chat
from retrieval.retriever import RetrievalResult

logger = get_logger(__name__)

CONFIDENCE_HIGH = "High"
CONFIDENCE_MEDIUM = "Medium"
CONFIDENCE_LOW = "Low"

_CITATION_PATTERN = re.compile(r"\[(C\d+)\]")


@dataclass
class DraftResult:
    """A generated draft plus the grounding metadata around it."""

    draft_text: str
    citation_map: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    confidence_level: str = CONFIDENCE_LOW
    evidence_used: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain dict matching the documented draft contract."""
        return asdict(self)


def _build_citation_map(result: RetrievalResult) -> Dict[str, Dict[str, Any]]:
    """Map each citation label to the provenance of its source chunk."""
    return {label: chunk.to_dict() for label, chunk in result.labelled()}


def _confidence_level(result: RetrievalResult) -> str:
    """Grade overall confidence from how much evidence clears the threshold."""
    if result.low_confidence:
        return CONFIDENCE_LOW
    strong = sum(
        1 for c in result.chunks if c.similarity_score >= settings.similarity_threshold
    )
    # A solid draft needs a quorum of strong passages, not just one lucky hit.
    if strong >= max(1, settings.retrieval_top_k // 2):
        return CONFIDENCE_HIGH
    return CONFIDENCE_MEDIUM


def _citations_referenced(draft_text: str, citation_map: Dict[str, Any]) -> List[str]:
    """Return citation labels that actually appear in the draft, in label order."""
    found = set(_CITATION_PATTERN.findall(draft_text))
    return [label for label in citation_map if label in found]


def generate_draft(
    result: RetrievalResult,
    draft_type: Optional[str] = None,
    learned_instructions: Optional[List[str]] = None,
) -> DraftResult:
    """Generate a grounded draft from retrieved evidence.

    Args:
        result: The retrieval result whose chunks ground the draft.
        draft_type: Draft type; defaults to the configured default.
        learned_instructions: Operator corrections to inject into the prompt.

    Returns:
        A :class:`DraftResult` with the draft, citation map, confidence level and
        the list of citations the draft actually used.
    """
    draft_type = draft_type or settings.default_draft_type
    instructions = learned_instructions or []
    citation_map = _build_citation_map(result)

    evidence_block = format_evidence(result.labelled())
    messages = build_messages(
        build_system_prompt(draft_type, instructions),
        build_user_prompt(draft_type, evidence_block, result.low_confidence),
    )

    try:
        draft_text = chat(messages)
    except LLMError as exc:
        logger.error("Draft generation failed: %s", exc)
        raise

    confidence = _confidence_level(result)
    used = _citations_referenced(draft_text, citation_map)
    logger.info(
        "Generated '%s' draft: confidence=%s, %d/%d citations used, %d corrections applied",
        draft_type, confidence, len(used), len(citation_map), len(instructions),
    )
    return DraftResult(draft_text, citation_map, confidence, used)
