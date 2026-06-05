"""Run the full pipeline on the bundled sample PDFs and save real outputs.

This produces the "sample outputs" deliverable: for each sample document it
writes the extracted structured fields, the retrieved evidence, and the grounded
draft, plus one end-to-end demonstration of the feedback-learning loop.

Run it from the project root (with GROQ_API_KEY configured):

    python samples/generate_outputs.py

Everything lands in ``samples/outputs/`` so a reviewer can see exactly what the
system produces without running the app.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from config import get_logger, settings  # noqa: E402
from drafting.drafter import DraftResult, generate_draft  # noqa: E402
from feedback.db import init_db  # noqa: E402
from feedback.learner import get_learned_instructions, learn_from_edit  # noqa: E402
from pipeline.chunker import chunk_pages  # noqa: E402
from pipeline.embedder import embed_and_store  # noqa: E402
from pipeline.extractor import extract_fields  # noqa: E402
from pipeline.ingestor import ingest_pdf  # noqa: E402
from retrieval.retriever import RetrievalResult, retrieve  # noqa: E402

logger = get_logger("generate_outputs")

SAMPLES_DIR = _ROOT / "samples"
OUTPUT_DIR = SAMPLES_DIR / "outputs"

# A realistic drafting query per document (mirrors what the app builds in-app).
CASES = [
    {
        "file": "contract_dispute.pdf",
        "draft_type": "Case Fact Summary",
        "query": ("Case Fact Summary for this contract dispute: parties involved, "
                  "key facts, important dates, financial amounts, obligations and "
                  "key claims"),
    },
    {
        "file": "property_notice.pdf",
        "draft_type": "Case Fact Summary",
        "query": ("Case Fact Summary for this legal notice: parties involved, key "
                  "facts, important dates, financial amounts, obligations and key "
                  "claims"),
    },
]


def _slug(file_name: str) -> str:
    """Strip the .pdf extension to get a clean output-file stem."""
    return Path(file_name).stem


def _evidence_payload(result: RetrievalResult) -> Dict[str, Any]:
    """Serialise a retrieval result into an inspectable evidence record."""
    return {
        "query": result.query,
        "source_file": result.source_file,
        "low_confidence": result.low_confidence,
        "top_score": result.top_score,
        "evidence": [
            {"label": label, **chunk.to_dict()} for label, chunk in result.labelled()
        ],
    }


def _draft_markdown(draft: DraftResult, draft_type: str, source_file: str) -> str:
    """Render the draft plus its grounding metadata as a readable markdown file."""
    used = ", ".join(draft.evidence_used) if draft.evidence_used else "none"
    citation_lines = [
        f"- **[{label}]** — {meta['source_file']}, page {meta['page_num']}, "
        f"chunk #{meta['chunk_index']} (similarity {meta['similarity_score']:.2f})"
        for label, meta in draft.citation_map.items()
    ]
    return (
        f"# {draft_type} — {source_file}\n\n"
        f"> Grounding confidence: **{draft.confidence_level}**  \n"
        f"> Citations referenced in this draft: **{used}**\n\n"
        "---\n\n"
        f"{draft.draft_text}\n\n"
        "---\n\n"
        "## Citation map (evidence behind each label)\n\n"
        + ("\n".join(citation_lines) if citation_lines else "_No evidence retrieved._")
        + "\n"
    )


def _write_json(path: Path, payload: Any) -> None:
    """Write a JSON payload with stable, human-readable formatting."""
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Wrote %s", path.relative_to(_ROOT))


def _write_text(path: Path, text: str) -> None:
    """Write a UTF-8 text/markdown file."""
    path.write_text(text, encoding="utf-8")
    logger.info("Wrote %s", path.relative_to(_ROOT))


def _process_case(case: Dict[str, str]) -> str:
    """Run ingest -> extract -> embed -> retrieve -> draft for one sample."""
    file_name = case["file"]
    stem = _slug(file_name)
    logger.info("Processing %s", file_name)

    pages = ingest_pdf(SAMPLES_DIR / file_name)
    full_text = "\n\n".join(p.text for p in pages if p.text.strip())

    fields = extract_fields(full_text)
    _write_json(OUTPUT_DIR / f"{stem}.extracted.json", {
        "source_file": file_name,
        "pages": len(pages),
        "extraction_methods": sorted({p.extraction_method for p in pages}),
        "fields": fields,
    })

    embed_and_store(chunk_pages(pages, file_name), file_name)
    result = retrieve(case["query"], file_name)
    _write_json(OUTPUT_DIR / f"{stem}.evidence.json", _evidence_payload(result))

    draft = generate_draft(result, case["draft_type"])
    _write_text(OUTPUT_DIR / f"{stem}.draft.md",
                _draft_markdown(draft, case["draft_type"], file_name))
    return draft.draft_text


def _simulate_edit(original: str) -> str:
    """Apply a clear, reusable-style operator edit to demonstrate learning."""
    addition = (
        "\n\n## Recommended Next Steps\n"
        "- Issue a final demand before initiating proceedings.\n"
        "- Confirm all monetary amounts are stated in both figures and words.\n"
    )
    return original.replace("Case Overview", "Executive Case Overview", 1) + addition


def _demonstrate_feedback_loop(original_draft: str) -> None:
    """Edit a draft, learn from it, and capture the before/after of the loop."""
    file_name = CASES[0]["file"]
    edited = _simulate_edit(original_draft)
    learned = learn_from_edit(file_name, original_draft, edited)
    injected = get_learned_instructions()
    _write_json(OUTPUT_DIR / "feedback_loop_example.json", {
        "doc_id": file_name,
        "operator_edit_summary": (
            "Renamed 'Case Overview' to 'Executive Case Overview' and appended a "
            "'Recommended Next Steps' section."
        ),
        "instructions_learned_from_edit": learned,
        "instructions_available_for_next_draft": injected,
        "note": (
            "On the next draft these instructions are injected into the system "
            "prompt under 'Previous operator corrections — apply these:'."
        ),
    })


def main() -> None:
    """Generate all sample outputs into ``samples/outputs/``."""
    if not settings.is_configured():
        logger.error("GROQ_API_KEY is not set; cannot generate LLM-backed outputs.")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    init_db()

    first_draft = ""
    for index, case in enumerate(CASES):
        draft_text = _process_case(case)
        if index == 0:
            first_draft = draft_text

    if first_draft:
        _demonstrate_feedback_loop(first_draft)

    logger.info("Done. Outputs written to %s", OUTPUT_DIR.relative_to(_ROOT))


if __name__ == "__main__":
    main()
