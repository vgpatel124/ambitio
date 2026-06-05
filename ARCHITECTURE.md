# Architecture

## Overview

The system is a linear processing pipeline with a feedback loop wrapped around the
drafting stage. Each stage is a small, independently testable module; orchestration
(and only orchestration) lives in the Streamlit layer.

```
            ┌─────────────────────────── Streamlit (app.py) ───────────────────────────┐
            │  Tab 1        Tab 2         Tab 3          Tab 4            Tab 5           │
            │  Upload   →   Extracted  →  Grounded   →   Evidence    →   Feedback        │
            │  & Process    Data          Draft          Viewer          Learning        │
            └───┬───────────────────────────┬──────────────────┬──────────────┬─────────┘
                │                            │                  │              │
        ┌───────▼────────┐          ┌────────▼───────┐   ┌──────▼──────┐  ┌────▼─────────┐
        │  pipeline/     │          │  drafting/     │   │ retrieval/  │  │  feedback/   │
        │  ingestor      │          │  drafter       │◄──│ retriever   │  │  capture     │
        │  extractor     │          │  prompts       │   └──────┬──────┘  │  learner     │
        │  chunker       │          └────────┬───────┘          │         │  db (SQLite) │
        │  embedder      │                   │                  │         └──────┬───────┘
        └───────┬────────┘                   │                  │                │
                │                             ▼                  │                │
                ▼                       ┌───────────┐            │                │
          ┌───────────┐                 │ Groq LLM  │◄───────────┼────────────────┘
          │ ChromaDB  │◄────────────────┤ (shared   │  learned instructions injected
          │ (cosine)  │   query/store   │ llm_client)│  back into the draft prompt
          └───────────┘                 └───────────┘
```

## Data flow

### 1. Ingestion (`pipeline/ingestor.py`)

PyMuPDF extracts each page's text layer first (fast, accurate, free). If a page
yields fewer than `OCR_MIN_CHARS_PER_PAGE` (80) characters, it is assumed to be a
scan: the page is rasterised at 300 DPI and run through Tesseract. Each page
becomes a `PageExtraction { page_num, text, extraction_method, confidence }`.
Confidence is `1.0` for native text and the mean Tesseract word confidence for OCR.

### 2. Extraction (`pipeline/extractor.py`)

The concatenated document text is sent to Groq in JSON mode with a strict schema.
The response is normalised into a guaranteed shape — every field present, missing
values as empty lists/strings, never `null`. Any LLM or parse failure falls back to
the empty structure so downstream code never sees a malformed result.

### 3. Chunking (`pipeline/chunker.py`)

Text is split on **token** boundaries via tiktoken into 600-token windows with a
100-token overlap. Chunking happens **per page** so the page number stays exact —
in a legal-evidence setting, page provenance is part of the citation. Each chunk
carries `{ source_file, page_num, chunk_index, extraction_method }`.

### 4. Embedding & storage (`pipeline/embedder.py`)

Chunks are embedded with `all-MiniLM-L6-v2` (L2-normalised) and written to a
ChromaDB collection named after the source file, created with `hnsw:space=cosine`.
One collection per document prevents cross-document contamination, and re-uploading
a file deletes and rebuilds its collection so stale chunks never linger.

### 5. Retrieval (`retrieval/retriever.py`)

A query is embedded and matched against the document's collection, returning the
top 6 chunks. Chroma's cosine *distance* is converted to a 0-1 *similarity*. If
every chunk scores below `SIMILARITY_THRESHOLD` (0.45) — or nothing is found — the
whole `RetrievalResult` is flagged `low_confidence`.

### 6. Drafting (`drafting/`)

`prompts.py` builds a system prompt encoding the grounding contract: use only the
provided passages, cite them inline as `[C1]`/`[C2]`, admit insufficiency
explicitly, and always populate the Missing/Uncertain section. `drafter.py`:

- builds the `citation_map` from the **actual** retrieved chunks (so labels can't
  point at fabricated sources),
- records `evidence_used` (which citations the model genuinely referenced),
- grades `confidence_level` from how much evidence cleared the threshold.

Output: `{ draft_text, citation_map, confidence_level, evidence_used }`.

### 7. Feedback loop (`feedback/`)

- `capture.py` diffs the original vs. edited draft (difflib) and persists the raw
  pair for audit — kept separate from learning so the ground-truth edit survives
  even if the LLM step fails.
- `learner.py` sends both versions to Groq with the task "what changed, and what
  1-3 reusable instructions would close the gap?", parses the JSON array, and
  stores each instruction string with a timestamp and `doc_id`.
- `db.py` (SQLite) stores instruction **text** (not category counts). On the next
  draft, the 5 most recent **distinct** instructions are fetched and injected into
  the system prompt under "Previous operator corrections — apply these:".

This is what makes improvement real and inspectable: concrete instructions in,
concrete instructions back into the prompt out.

## Cross-cutting concerns

- **Configuration** — every threshold, path, model name and section list lives in
  `config.py`; nothing downstream hardcodes them. Env vars override defaults.
- **LLM access** — `llm_client.py` is the single Groq entrypoint (client caching,
  JSON mode, uniform error handling). It is plain SDK code, not a LangChain wrapper.
- **Logging** — all modules use `config.get_logger`; no `print`.
- **Error handling** — every external call (Groq, ChromaDB, file/OCR I/O) is
  wrapped and either degrades gracefully or raises a message a human can act on.

## Where LangChain is (and isn't) used

It is intentionally **not** used. The two places it might have helped — wrapping a
single Groq call and the retrieval chain — are both simpler as raw code here, since
we already own the Groq client and the ChromaDB collection lifecycle directly.
Adding LangChain would have been abstraction for its own sake. See `TRADEOFFS.md`.
