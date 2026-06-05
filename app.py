"""Streamlit entry point: a 5-tab operator console for the legal doc pipeline.

The flow mirrors how an operator actually works a matter:

    Upload & Process  ->  Extracted Data  ->  Grounded Draft
                                   |                 |
                            Evidence Viewer    Feedback Learning

State produced by one tab (pages, extracted fields, retrieval, draft) is held in
``st.session_state`` so the operator can move between tabs freely without
recomputing. Each tab keeps its rendering in small helpers; the heavy lifting
lives in the pipeline modules, not here.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import streamlit as st

from config import get_logger, settings
from drafting.drafter import DraftResult, generate_draft
from feedback.db import all_instructions, init_db
from feedback.learner import get_learned_instructions, learn_from_edit
from pipeline.chunker import chunk_pages
from pipeline.embedder import embed_and_store
from pipeline.extractor import extract_fields
from pipeline.ingestor import METHOD_OCR, ingest_pdf, load_bytes_to_temp
from retrieval.retriever import RetrievalResult, retrieve

logger = get_logger(__name__)

_SAMPLES_DIR = settings.chroma_dir.parent / "samples"
_NO_SELECTION = "—"

_STATE_DEFAULTS = {
    "processed": False,
    "source_file": "",
    "pages": [],
    "fields": {},
    "full_text": "",
    "retrieval": None,
    "draft": None,
    "applied_instructions": [],
    "learned_now": [],
}


def _init_state() -> None:
    """Seed session state with defaults on first run."""
    for key, value in _STATE_DEFAULTS.items():
        st.session_state.setdefault(key, value)


def _process_document(name: str, file_bytes: bytes) -> bool:
    """Run ingest -> extract -> chunk -> embed for one upload; update state."""
    try:
        path = load_bytes_to_temp(file_bytes, name)
        pages = ingest_pdf(path)
        full_text = "\n\n".join(p.text for p in pages if p.text.strip())
        fields = extract_fields(full_text)
        chunks = chunk_pages(pages, name)
        embed_and_store(chunks, name)
    except Exception as exc:
        logger.error("Processing failed for '%s': %s", name, exc)
        st.error(f"Could not process '{name}': {exc}")
        return False

    st.session_state.update(
        processed=True, source_file=name, pages=pages, fields=fields,
        full_text=full_text, retrieval=None, draft=None,
        applied_instructions=[], learned_now=[],
    )
    return True


def _retrieval_query(draft_type: str) -> str:
    """Build a retrieval query that targets the facts a draft needs."""
    doc_type = st.session_state.fields.get("document_type") or "legal document"
    return (
        f"{draft_type} for this {doc_type}: parties involved, key facts, "
        "important dates, financial amounts, obligations and key claims"
    )


def _run_draft(draft_type: str, use_feedback: bool) -> None:
    """Retrieve evidence and generate a draft; store both in session state."""
    name = st.session_state.source_file
    instructions = get_learned_instructions() if use_feedback else []
    try:
        result = retrieve(_retrieval_query(draft_type), name)
        draft = generate_draft(result, draft_type, instructions)
    except Exception as exc:
        logger.error("Draft generation failed for '%s': %s", name, exc)
        st.error(f"Draft generation failed: {exc}")
        return
    st.session_state.update(
        retrieval=result, draft=draft, applied_instructions=instructions
    )


def _list_samples() -> List[str]:
    """Return available bundled sample PDFs, if any."""
    if not _SAMPLES_DIR.is_dir():
        return []
    return sorted(p.name for p in _SAMPLES_DIR.glob("*.pdf"))


def _choose_source() -> Optional[Tuple[str, bytes]]:
    """Let the operator upload a PDF or pick a bundled sample."""
    uploaded = st.file_uploader("Upload a legal PDF", type=["pdf"])
    if uploaded is not None:
        return uploaded.name, uploaded.getvalue()

    samples = _list_samples()
    if samples:
        choice = st.selectbox("…or use a bundled sample", [_NO_SELECTION, *samples])
        if choice != _NO_SELECTION:
            return choice, (_SAMPLES_DIR / choice).read_bytes()
    return None


def _tab_upload() -> None:
    """Tab 1: choose a document, process it, and show the per-page log."""
    st.header("1 · Upload & Process")
    source = _choose_source()
    if st.button("Process document", type="primary", disabled=source is None):
        with st.spinner("Ingesting, extracting and embedding…"):
            if _process_document(*source):
                st.success(f"Processed '{source[0]}' — see the other tabs.")

    if st.session_state.processed:
        _render_page_log()


def _render_page_log() -> None:
    """Render the per-page extraction log (method, char count, confidence)."""
    pages = st.session_state.pages
    st.subheader("Per-page extraction log")
    rows = [{
        "Page": p.page_num,
        "Method": p.extraction_method,
        "Characters": p.char_count,
        "Confidence": round(p.confidence, 2),
    } for p in pages]
    st.dataframe(rows, use_container_width=True, hide_index=True)

    ocr_pages = [p.page_num for p in pages if p.extraction_method == METHOD_OCR]
    if ocr_pages:
        st.info(f"OCR fallback was used on page(s): {ocr_pages}")
    else:
        st.caption("All pages had a usable text layer; OCR was not needed.")


def _tab_extracted() -> None:
    """Tab 2: present the structured extraction in a readable layout."""
    st.header("2 · Extracted Data")
    if not st.session_state.processed:
        st.info("Process a document in Tab 1 to see extracted fields.")
        return

    fields = st.session_state.fields
    top = st.columns(3)
    top[0].metric("Document type", fields.get("document_type") or "—")
    top[1].metric("Document number", fields.get("document_number") or "—")
    top[2].metric("Parties", len(fields.get("parties", [])))

    _render_pairs("Parties Involved", fields.get("parties", []), "No parties found.")
    _render_pairs("Key Dates", fields.get("dates", []), "No dates found.")
    _render_pairs("Financial Amounts", fields.get("amounts", []), "No amounts found.")
    _render_claims(fields.get("key_claims", []))


def _render_pairs(title: str, rows: List[dict], empty_msg: str) -> None:
    """Render a list of two-key dicts as a titled table (or an empty note)."""
    st.subheader(title)
    if rows:
        st.table(rows)
    else:
        st.caption(empty_msg)


def _render_claims(claims: List[str]) -> None:
    """Render key claims as a markdown bullet list."""
    st.subheader("Key Claims")
    if claims:
        st.markdown("\n".join(f"- {claim}" for claim in claims))
    else:
        st.caption("No key claims found.")


def _tab_draft() -> None:
    """Tab 3: configure and generate a grounded, cited draft."""
    st.header("3 · Grounded Draft")
    if not st.session_state.processed:
        st.info("Process a document in Tab 1 before drafting.")
        return

    draft_type = st.selectbox("Draft type", settings.draft_types, index=0)
    use_feedback = st.toggle(
        "Use Learned Feedback", value=False,
        help="Inject previously learned operator corrections into the prompt.",
    )
    _preview_learned(use_feedback)

    if st.button("Generate draft", type="primary"):
        with st.spinner("Retrieving evidence and drafting…"):
            _run_draft(draft_type, use_feedback)

    _render_draft()


def _preview_learned(use_feedback: bool) -> None:
    """Show which learned instructions will be injected, if the toggle is on."""
    if not use_feedback:
        return
    learned = get_learned_instructions()
    if learned:
        st.info("Applying learned corrections:\n" + "\n".join(f"- {i}" for i in learned))
    else:
        st.caption("No learned corrections stored yet.")


def _render_draft() -> None:
    """Render the generated draft, its confidence, and citations used."""
    draft: Optional[DraftResult] = st.session_state.draft
    if draft is None:
        return
    colour = {"High": "green", "Medium": "orange", "Low": "red"}[draft.confidence_level]
    st.markdown(f"**Grounding confidence:** :{colour}[{draft.confidence_level}]")
    used = ", ".join(draft.evidence_used) if draft.evidence_used else "none"
    st.caption(f"Citations referenced in this draft: {used}")
    st.divider()
    st.markdown(draft.draft_text)


def _tab_evidence() -> None:
    """Tab 4: show retrieved evidence as inspectable cards with scores."""
    st.header("4 · Evidence Viewer")
    result: Optional[RetrievalResult] = st.session_state.retrieval
    if result is None:
        st.info("Generate a draft in Tab 3 to inspect its supporting evidence.")
        return

    if result.low_confidence:
        st.warning(
            "Low confidence: every retrieved passage scored below the "
            f"{settings.similarity_threshold:.2f} similarity threshold. Treat the "
            "draft's claims as weakly supported."
        )
    for label, chunk in result.labelled():
        _render_evidence_card(label, chunk)


def _render_evidence_card(label: str, chunk) -> None:
    """Render a single evidence chunk as a bordered card."""
    with st.container(border=True):
        st.markdown(
            f"**[{label}]** · page {chunk.page_num} · chunk #{chunk.chunk_index} "
            f"· `{chunk.source_file}`"
        )
        st.progress(
            chunk.similarity_score,
            text=f"similarity {chunk.similarity_score:.2f}",
        )
        st.markdown(chunk.chunk_text)


def _tab_feedback() -> None:
    """Tab 5: edit the draft, learn reusable instructions, and review history."""
    st.header("5 · Feedback Learning")
    draft: Optional[DraftResult] = st.session_state.draft
    if draft is None:
        st.info("Generate a draft in Tab 3 before submitting feedback.")
        _render_instruction_history()
        return

    edited = st.text_area(
        "Edit the draft, then submit to teach the system.",
        value=draft.draft_text, height=360,
    )
    if st.button("Submit feedback", type="primary"):
        _submit_feedback(draft.draft_text, edited)

    _render_learned_now()
    _render_instruction_history()


def _submit_feedback(original: str, edited: str) -> None:
    """Run the learner on an edit and surface what it learned."""
    with st.spinner("Comparing versions and learning…"):
        try:
            learned = learn_from_edit(st.session_state.source_file, original, edited)
        except Exception as exc:
            logger.error("Feedback learning failed: %s", exc)
            st.error(f"Feedback learning failed: {exc}")
            return
    st.session_state.learned_now = learned
    if learned:
        st.success(f"Learned {len(learned)} reusable instruction(s).")
    else:
        st.info("No reusable instructions were learned from this edit.")


def _render_learned_now() -> None:
    """Show instructions extracted from the most recent submission."""
    learned = st.session_state.learned_now
    if learned:
        st.subheader("Just learned")
        st.markdown("\n".join(f"- {text}" for text in learned))


def _render_instruction_history() -> None:
    """Show the full table of stored instructions with timestamps."""
    st.subheader("All stored instructions")
    rows = all_instructions()
    if not rows:
        st.caption("No instructions learned yet.")
        return
    display = [{
        "When": r["created_at"], "Document": r["doc_id"], "Instruction": r["instruction"],
    } for r in rows]
    st.dataframe(display, use_container_width=True, hide_index=True)


def _sidebar() -> None:
    """Render config status and the active document in the sidebar."""
    with st.sidebar:
        st.subheader("Status")
        if settings.is_configured():
            st.success("Groq API key detected.")
        else:
            st.error("GROQ_API_KEY missing. Add it to .env to enable the LLM steps.")
        st.caption(f"Model: `{settings.groq_model}`")
        if st.session_state.processed:
            st.divider()
            st.write(f"**Active document:** {st.session_state.source_file}")
            st.write(f"**Pages:** {len(st.session_state.pages)}")


def main() -> None:
    """Configure the page, initialise state/DB, and render all five tabs."""
    st.set_page_config(page_title="Legal Document Intelligence", layout="wide")
    st.title("Legal Document Intelligence")
    _init_state()
    init_db()
    _sidebar()

    tabs = st.tabs([
        "Upload & Process", "Extracted Data", "Grounded Draft",
        "Evidence Viewer", "Feedback Learning",
    ])
    renderers = [_tab_upload, _tab_extracted, _tab_draft, _tab_evidence, _tab_feedback]
    for tab, render in zip(tabs, renderers):
        with tab:
            render()


if __name__ == "__main__":
    main()
