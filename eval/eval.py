"""Evaluation harness aligned to the assessment rubric.

Run it as a script:

    python eval/eval.py

It exercises the pipeline end-to-end on the bundled samples and reports, per
rubric category, whether the system behaves as designed:

* Document Processing — pages extracted, OCR routing recorded, fields pulled.
* Retrieval & Grounding — relevant queries clear the threshold, irrelevant ones
  trip the low-confidence flag, and drafts only cite evidence that exists.
* Improvement from Edits — an edit yields stored, injectable instructions.

Checks that need the LLM are skipped (not failed) when no Groq key is configured,
so the deterministic core can still be validated offline.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List

# Make the project root importable and isolate the feedback DB before importing
# anything that reads configuration, so eval never touches the operator's data.
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
os.environ.setdefault(
    "FEEDBACK_DB_PATH", str(Path(tempfile.mkdtemp(prefix="eval_")) / "feedback.sqlite3")
)

from config import get_logger, settings  # noqa: E402
from drafting.drafter import generate_draft  # noqa: E402
from drafting.prompts import build_system_prompt  # noqa: E402
from feedback.db import init_db  # noqa: E402
from feedback.learner import get_learned_instructions, learn_from_edit  # noqa: E402
from pipeline.chunker import chunk_pages, count_tokens  # noqa: E402
from pipeline.embedder import embed_and_store  # noqa: E402
from pipeline.extractor import extract_fields  # noqa: E402
from pipeline.ingestor import ingest_pdf  # noqa: E402
from retrieval.retriever import retrieve  # noqa: E402

logger = get_logger("eval")

SAMPLES_DIR = _ROOT / "samples"
PROCESSING, RETRIEVAL, GROUNDING, IMPROVEMENT = (
    "Document Processing", "Retrieval & Grounding", "Grounding", "Improvement from Edits",
)

# A relevant query (should retrieve strongly) and an off-topic one (should not).
CASES = [
    {"file": "contract_dispute.pdf",
     "relevant": "outstanding milestone payment and liquidated damages owed by the defendant",
     "irrelevant": "recipe for sourdough bread fermentation"},
    {"file": "property_notice.pdf",
     "relevant": "arrears of monthly rent and termination of the shop tenancy",
     "irrelevant": "orbital mechanics of low-earth satellites"},
]


@dataclass
class CheckResult:
    """Outcome of a single evaluation check."""

    category: str
    name: str
    status: str  # PASS | FAIL | SKIP
    detail: str = ""


def _check(category: str, name: str, condition: bool, detail: str = "") -> CheckResult:
    """Build a PASS/FAIL result from a boolean condition."""
    return CheckResult(category, name, "PASS" if condition else "FAIL", detail)


def _evaluate_processing(file_name: str) -> List[CheckResult]:
    """Validate ingestion, chunk sizing, and (if possible) field extraction."""
    path = SAMPLES_DIR / file_name
    pages = ingest_pdf(path)
    chunks = chunk_pages(pages, file_name)
    oversize = [c for c in chunks if count_tokens(c.text) > settings.chunk_size_tokens]
    results = [
        _check(PROCESSING, f"{file_name}: pages extracted", len(pages) > 0,
               f"{len(pages)} pages"),
        _check(PROCESSING, f"{file_name}: every page records a method",
               all(p.extraction_method for p in pages)),
        _check(PROCESSING, f"{file_name}: chunks within token budget",
               not oversize, f"{len(chunks)} chunks, {len(oversize)} oversize"),
    ]
    results.append(_evaluate_extraction(file_name, pages))
    return results


def _evaluate_extraction(file_name: str, pages) -> CheckResult:
    """Check the extractor finds parties/amounts (skipped without a Groq key)."""
    if not settings.is_configured():
        return CheckResult(PROCESSING, f"{file_name}: field extraction", "SKIP",
                           "no GROQ_API_KEY")
    text = "\n\n".join(p.text for p in pages)
    fields = extract_fields(text)
    found = bool(fields["parties"]) and bool(fields["amounts"])
    return _check(PROCESSING, f"{file_name}: parties & amounts extracted", found,
                  f"{len(fields['parties'])} parties, {len(fields['amounts'])} amounts")


def _evaluate_retrieval(case: dict) -> List[CheckResult]:
    """Index a document, then probe retrieval with relevant/irrelevant queries."""
    file_name = case["file"]
    embed_and_store(chunk_pages(ingest_pdf(SAMPLES_DIR / file_name), file_name), file_name)

    relevant = retrieve(case["relevant"], file_name)
    irrelevant = retrieve(case["irrelevant"], file_name)
    return [
        _check(RETRIEVAL, f"{file_name}: returns top-k", len(relevant.chunks) > 0,
               f"{len(relevant.chunks)} chunks"),
        _check(RETRIEVAL, f"{file_name}: relevant query is confident",
               not relevant.low_confidence, f"top score {relevant.top_score:.2f}"),
        _check(RETRIEVAL, f"{file_name}: irrelevant query flagged low-confidence",
               irrelevant.low_confidence, f"top score {irrelevant.top_score:.2f}"),
    ]


def _evaluate_grounding(case: dict) -> List[CheckResult]:
    """Generate a draft and verify structure and citation integrity."""
    file_name = case["file"]
    if not settings.is_configured():
        return [CheckResult(GROUNDING, f"{file_name}: grounded draft", "SKIP",
                            "no GROQ_API_KEY")]
    result = retrieve(case["relevant"], file_name)
    draft = generate_draft(result, settings.default_draft_type)
    return [
        _check(GROUNDING, f"{file_name}: all sections present",
               _has_all_sections(draft.draft_text)),
        _check(GROUNDING, f"{file_name}: citations are all valid",
               _citations_valid(draft.draft_text, draft.citation_map)),
        _check(GROUNDING, f"{file_name}: Missing/Uncertain section populated",
               _missing_section_filled(draft.draft_text)),
    ]


def _has_all_sections(text: str) -> bool:
    """True if every required section heading appears in the draft."""
    lowered = text.lower()
    return all(section.lower() in lowered for section in settings.draft_sections)


def _citations_valid(text: str, citation_map: dict) -> bool:
    """True if every [C#] in the draft maps to a real retrieved chunk."""
    cited = set(re.findall(r"\[(C\d+)\]", text))
    return cited.issubset(set(citation_map.keys()))


def _missing_section_filled(text: str) -> bool:
    """True if the 'Missing / Uncertain Information' section has real content."""
    marker = settings.draft_sections[-1].lower()
    idx = text.lower().rfind(marker)
    return idx != -1 and len(text[idx + len(marker):].strip()) > 20


def _evaluate_improvement() -> List[CheckResult]:
    """Simulate an operator edit and confirm instructions are learned and injected."""
    file_name = CASES[0]["file"]
    if not settings.is_configured():
        return [CheckResult(IMPROVEMENT, "learn & inject instructions", "SKIP",
                            "no GROQ_API_KEY")]
    original = generate_draft(retrieve(CASES[0]["relevant"], file_name)).draft_text
    edited = _simulate_edit(original)

    learned = learn_from_edit(file_name, original, edited)
    injected = get_learned_instructions()
    prompt = build_system_prompt(settings.default_draft_type, injected)
    return [
        _check(IMPROVEMENT, "edit produced instructions", len(learned) > 0,
               f"{len(learned)} learned"),
        _check(IMPROVEMENT, "instructions retrievable for injection",
               len(injected) > 0, f"{len(injected)} available"),
        _check(IMPROVEMENT, "instructions injected into next prompt",
               bool(injected) and all(i in prompt for i in injected)),
    ]


def _simulate_edit(original: str) -> str:
    """Apply a clear, reusable-style edit an operator might realistically make."""
    addition = (
        "\n\n## Recommended Next Steps\n"
        "- Issue a final demand before initiating proceedings.\n"
        "- Confirm all monetary amounts are stated in both figures and words.\n"
    )
    return original.replace("Case Overview", "Executive Case Overview", 1) + addition


def _report(results: List[CheckResult]) -> int:
    """Log per-check outcomes and a per-category scorecard; return failure count."""
    for r in results:
        logger.info("[%-4s] %-22s | %s%s", r.status, r.category, r.name,
                    f" ({r.detail})" if r.detail else "")
    logger.info("-" * 72)
    for category in (PROCESSING, RETRIEVAL, GROUNDING, IMPROVEMENT):
        subset = [r for r in results if r.category == category]
        passed = sum(1 for r in subset if r.status == "PASS")
        skipped = sum(1 for r in subset if r.status == "SKIP")
        logger.info("%-22s %d/%d passed (%d skipped)",
                    category, passed, len(subset) - skipped, skipped)
    return sum(1 for r in results if r.status == "FAIL")


def run_all(steps: List[Callable[[], List[CheckResult]]]) -> int:
    """Run every evaluation step, tolerating hard failures, and report."""
    results: List[CheckResult] = []
    for step in steps:
        try:
            results.extend(step())
        except Exception as exc:
            logger.error("Evaluation step crashed: %s", exc)
            results.append(CheckResult("Harness", step.__name__, "FAIL", str(exc)))
    return _report(results)


def main() -> None:
    """Entry point: build the step list and exit non-zero on any failure."""
    init_db()
    steps: List[Callable[[], List[CheckResult]]] = []
    for case in CASES:
        steps.append(lambda c=case: _evaluate_processing(c["file"]))
        steps.append(lambda c=case: _evaluate_retrieval(c))
        steps.append(lambda c=case: _evaluate_grounding(c))
    steps.append(_evaluate_improvement)

    failures = run_all(steps)
    logger.info("=" * 72)
    logger.info("Evaluation complete: %d failure(s)", failures)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
