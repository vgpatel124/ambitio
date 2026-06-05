"""Capture what the operator changed between the original and edited draft.

This module is purely mechanical: it computes the textual difference and persists
the raw pair for audit. The *interpretation* of that difference into reusable
instructions is the learner's job — keeping the two separate means we always have
the ground-truth edit on record even if the LLM-based learning step fails.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import List

from config import get_logger
from feedback.db import insert_edit

logger = get_logger(__name__)


@dataclass
class EditCapture:
    """A captured edit: the diff and a few summary stats."""

    doc_id: str
    original: str
    edited: str
    unified_diff: str
    lines_added: int
    lines_removed: int

    @property
    def has_changes(self) -> bool:
        """True if the operator actually changed something."""
        return self.lines_added > 0 or self.lines_removed > 0


def _unified_diff(original: str, edited: str) -> str:
    """Return a unified diff between two draft texts."""
    diff = difflib.unified_diff(
        original.splitlines(), edited.splitlines(),
        fromfile="original", tofile="edited", lineterm="",
    )
    return "\n".join(diff)


def _count_changes(original: str, edited: str) -> tuple[int, int]:
    """Count added and removed lines between two drafts."""
    added = removed = 0
    for line in difflib.ndiff(original.splitlines(), edited.splitlines()):
        if line.startswith("+ "):
            added += 1
        elif line.startswith("- "):
            removed += 1
    return added, removed


def capture_edit(doc_id: str, original: str, edited: str) -> EditCapture:
    """Diff an edit, persist the raw pair, and return a structured capture.

    Args:
        doc_id: Document the draft belongs to (usually the filename).
        original: The draft as generated.
        edited: The draft after the operator's edits.

    Returns:
        An :class:`EditCapture` describing the change.
    """
    added, removed = _count_changes(original, edited)
    capture = EditCapture(
        doc_id=doc_id,
        original=original,
        edited=edited,
        unified_diff=_unified_diff(original, edited),
        lines_added=added,
        lines_removed=removed,
    )

    if capture.has_changes:
        # Only persist genuine edits; a no-op save would pollute the audit trail.
        try:
            insert_edit(doc_id, original, edited)
        except RuntimeError as exc:
            logger.error("Failed to persist edit for '%s': %s", doc_id, exc)
    else:
        logger.info("No changes detected in edit for '%s'", doc_id)
    return capture
