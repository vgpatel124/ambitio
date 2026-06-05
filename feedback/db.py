"""SQLite persistence for learned instructions and raw edit events.

Two tables:

* ``instructions`` — the actual reusable instruction *text* learned from edits,
  each row tagged with the document it came from and when it was learned. This is
  what gets injected back into future drafts.
* ``edits`` — an audit trail of the original/edited draft pairs, so the captured
  feedback is traceable to the change that produced it.

We store the instruction text itself (not category counts) because the whole
point of the loop is to feed concrete corrections back into the next prompt.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Dict, Iterator, List

from config import get_logger, settings

logger = get_logger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS instructions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id      TEXT NOT NULL,
    instruction TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS edits (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id     TEXT NOT NULL,
    original   TEXT NOT NULL,
    edited     TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    """Return the current local time as an ISO-8601 string (second precision)."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with row access, committing on success."""
    settings.feedback_db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.feedback_db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        conn.rollback()
        raise RuntimeError(f"Feedback DB operation failed: {exc}") from exc
    finally:
        conn.close()


def init_db() -> None:
    """Create the feedback tables if they do not already exist (idempotent)."""
    with _connect() as conn:
        conn.executescript(_SCHEMA)
    logger.info("Feedback DB ready at %s", settings.feedback_db_path)


def insert_instructions(doc_id: str, instructions: List[str]) -> int:
    """Persist learned instruction strings for a document.

    Args:
        doc_id: Identifier (usually the filename) the instructions came from.
        instructions: Reusable instruction strings to store.

    Returns:
        The number of rows inserted.
    """
    rows = [(doc_id, text.strip(), _now()) for text in instructions if text.strip()]
    if not rows:
        return 0
    with _connect() as conn:
        conn.executemany(
            "INSERT INTO instructions (doc_id, instruction, created_at) VALUES (?, ?, ?)",
            rows,
        )
    logger.info("Stored %d learned instruction(s) for doc '%s'", len(rows), doc_id)
    return len(rows)


def insert_edit(doc_id: str, original: str, edited: str) -> int:
    """Record an original/edited draft pair for audit; returns its row id."""
    with _connect() as conn:
        cursor = conn.execute(
            "INSERT INTO edits (doc_id, original, edited, created_at) VALUES (?, ?, ?, ?)",
            (doc_id, original, edited, _now()),
        )
        return int(cursor.lastrowid)


def recent_distinct_instructions(limit: int) -> List[str]:
    """Return up to ``limit`` most recently learned, de-duplicated instructions.

    De-duplication is by instruction text; ordering is by the most recent time
    each distinct instruction was seen, newest first.
    """
    with _connect() as conn:
        rows = conn.execute(
            "SELECT instruction, MAX(created_at) AS ts FROM instructions "
            "GROUP BY instruction ORDER BY ts DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [row["instruction"] for row in rows]


def all_instructions() -> List[Dict[str, str]]:
    """Return every stored instruction (newest first) for display in the UI."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, doc_id, instruction, created_at FROM instructions "
            "ORDER BY created_at DESC, id DESC"
        ).fetchall()
    return [dict(row) for row in rows]
