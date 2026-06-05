"""All system/user prompt construction for grounded drafting.

Keeping prompt text in one place makes the grounding contract auditable: the
rules about citing evidence and admitting uncertainty live here, not scattered
through the drafter logic. The functions assemble prompts from configuration
(section list, draft type) plus runtime inputs (evidence, learned corrections).
"""

from __future__ import annotations

from typing import List, Tuple

from config import settings
from retrieval.retriever import RetrievedChunk

# The non-negotiable grounding contract. Phrased imperatively because the model
# follows hard, explicit rules far more reliably than soft suggestions.
_GROUNDING_RULES = (
    "GROUNDING RULES (follow exactly):\n"
    "1. Use ONLY the information in the provided evidence passages. Do not rely on "
    "outside knowledge or assumptions.\n"
    "2. Support every factual statement with a citation to the passage it came "
    "from, written inline as [C1], [C2], etc. You may cite multiple passages.\n"
    "3. If the evidence is insufficient to fill a section, say so explicitly in "
    "that section rather than guessing.\n"
    "4. Never fabricate parties, dates, amounts, or document numbers."
)

_MISSING_SECTION_GUIDANCE = (
    "The final section, 'Missing / Uncertain Information', must NOT be left empty. "
    "List every fact a reader would expect but the evidence does not establish, any "
    "section you could only fill partially, and — if the retrieval was flagged "
    "low-confidence — an explicit warning that the supporting evidence is weak."
)

_CORRECTIONS_HEADER = "Previous operator corrections — apply these:"


def _format_sections() -> str:
    """Render the required section list as a numbered instruction block."""
    lines = [f"  {i + 1}. {name}" for i, name in enumerate(settings.draft_sections)]
    return "Structure the draft with these markdown sections, in order:\n" + "\n".join(lines)


def _format_corrections(instructions: List[str]) -> str:
    """Render learned operator corrections, or empty string if there are none."""
    if not instructions:
        return ""
    bullet_list = "\n".join(f"  - {text}" for text in instructions)
    return f"\n{_CORRECTIONS_HEADER}\n{bullet_list}"


def build_system_prompt(draft_type: str, learned_instructions: List[str]) -> str:
    """Assemble the system prompt for a draft of ``draft_type``.

    Args:
        draft_type: The kind of document being produced (e.g. Case Fact Summary).
        learned_instructions: Reusable corrections from past operator edits; each
            is injected verbatim so future drafts inherit prior feedback.

    Returns:
        The complete system prompt string.
    """
    return (
        f"You are a senior legal associate drafting a '{draft_type}' for an "
        "internal case file. Your output is a first-pass draft a human will review.\n\n"
        f"{_GROUNDING_RULES}\n\n"
        f"{_format_sections()}\n\n"
        f"{_MISSING_SECTION_GUIDANCE}"
        f"{_format_corrections(learned_instructions)}"
    )


def format_evidence(labelled: List[Tuple[str, RetrievedChunk]]) -> str:
    """Render labelled evidence passages into the block shown to the model.

    Each passage is headed by its citation label and provenance so the model can
    reference it precisely and so weak passages are visibly weak.
    """
    if not labelled:
        return "No evidence passages were retrieved for this document."
    blocks: List[str] = []
    for label, chunk in labelled:
        header = (
            f"[{label}] (source: {chunk.source_file}, page {chunk.page_num}, "
            f"similarity {chunk.similarity_score:.2f})"
        )
        blocks.append(f"{header}\n{chunk.chunk_text}")
    return "\n\n".join(blocks)


def build_user_prompt(draft_type: str, evidence_block: str, low_confidence: bool) -> str:
    """Assemble the user prompt carrying the evidence and the drafting request."""
    confidence_note = (
        "\n\nNOTE: Retrieval was flagged LOW CONFIDENCE — the evidence below may be "
        "only weakly relevant. Be especially cautious and reflect this in the "
        "'Missing / Uncertain Information' section."
        if low_confidence else ""
    )
    return (
        f"Produce the {draft_type} using only the evidence passages below."
        f"{confidence_note}\n\n"
        f"=== EVIDENCE PASSAGES ===\n{evidence_block}\n=== END EVIDENCE ==="
    )
