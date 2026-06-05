# Legal Document Intelligence

A pipeline that ingests messy legal PDFs, extracts structured data, retrieves
relevant evidence via RAG, generates **grounded** case-fact summaries with inline
citations, and **learns from operator edits** so each draft gets closer to how a
given reviewer wants drafts written.

Built with a Streamlit operator console (5 tabs), PyMuPDF + Tesseract OCR,
HuggingFace MiniLM embeddings, ChromaDB, Groq (`llama-3.3-70b-versatile`), and a
SQLite-backed feedback loop.

---

## What it does

1. **Ingest** — extracts text page-by-page with PyMuPDF; any page with almost no
   text layer is rasterised and run through Tesseract OCR. Every page reports the
   method used and a confidence score.
2. **Extract** — pulls structured fields (parties, dates, amounts, document
   number/type, key claims) into guaranteed-valid JSON.
3. **Chunk & embed** — 600-token / 100-overlap chunks (tiktoken) embedded with
   `all-MiniLM-L6-v2` into a per-document ChromaDB collection (cosine space).
4. **Retrieve** — top-6 chunks with similarity scores; the result set is flagged
   `low_confidence` when nothing clears the 0.45 threshold.
5. **Draft** — a grounded summary that may only use the retrieved passages, cites
   them inline as `[C1]`, `[C2]`, and explicitly lists what's missing/uncertain.
6. **Learn** — when an operator edits a draft, the system compares the two
   versions, distils 1-3 reusable instructions, stores them, and injects the most
   recent ones into future drafts.

---

## Architecture

A linear processing pipeline with a feedback loop wrapped around drafting. Each
stage is a small, independently testable module; orchestration lives only in the
Streamlit layer. See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the stage-by-stage
walkthrough.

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

**Flow:** `ingestor` (PyMuPDF + Tesseract fallback) → `extractor` (structured
JSON) → `chunker` (600/100-token, per-page) → `embedder` (MiniLM → ChromaDB,
cosine) → `retriever` (top-6 + low-confidence flag) → `drafter` (grounded, cited
draft) → `feedback` (capture edit → learn reusable instructions → inject into the
next prompt).

---

## Setup

### Prerequisites

- Python 3.10+ (developed and tested on 3.13)
- Tesseract OCR installed on the system (only needed for scanned/image PDFs):
  - macOS: `brew install tesseract`
  - Debian/Ubuntu: `sudo apt-get install tesseract-ocr`
- A Groq API key — create one at https://console.groq.com/keys

### Install

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> The first run downloads the MiniLM embedding model (~90 MB) and pulls in
> PyTorch as a transitive dependency, so the initial install/run is the slow one.

### Configure

```bash
cp .env.example .env
# edit .env and set GROQ_API_KEY
```

Only `GROQ_API_KEY` is required. Everything else (model, thresholds, paths, chunk
sizes) has a sensible default in `config.py` and can be overridden via `.env`.

### Run

```bash
streamlit run app.py
```

Then, in the browser:

1. **Upload & Process** — upload a PDF or pick a bundled sample, click *Process*.
2. **Extracted Data** — review the structured fields.
3. **Grounded Draft** — pick a draft type, optionally toggle *Use Learned
   Feedback*, and generate.
4. **Evidence Viewer** — inspect the passages behind the draft and their scores.
5. **Feedback Learning** — edit the draft, submit, and watch the system learn.

### Sample documents

Two synthetic PDFs ship in `samples/` (a contract dispute and a property notice).
Regenerate them with:

```bash
python samples/generate_samples.py
```

### Sample outputs

Pre-generated outputs for both samples live in `samples/outputs/` so you can see
what the system produces without running it:

- `*.extracted.json` — the structured fields pulled from each document
- `*.evidence.json` — the retrieved passages with similarity scores
- `*.draft.md` — the grounded draft with inline `[C#]` citations and its
  citation map
- `feedback_loop_example.json` — an operator edit, the reusable instructions
  learned from it, and what gets injected into the next draft

Regenerate them (needs a Groq key) with:

```bash
python samples/generate_outputs.py
```

### Evaluation

```bash
python eval/eval.py
```

Runs the pipeline on the samples and reports, per rubric category, whether
processing, retrieval/grounding, and the improvement loop behave as designed.
LLM-dependent checks are skipped (not failed) if no Groq key is configured. A
saved run (23/23 checks passing) is in [`eval/RESULTS.md`](eval/RESULTS.md).

---

## Project layout

```
ambitio/
├── config.py            # single source of truth for all settings
├── llm_client.py        # shared Groq client + chat helper
├── pipeline/
│   ├── ingestor.py      # PyMuPDF + Tesseract fallback
│   ├── extractor.py     # structured field extraction (LLM, JSON)
│   ├── chunker.py       # 600/100 token chunks with provenance metadata
│   └── embedder.py      # MiniLM embeddings -> ChromaDB (per-doc collections)
├── retrieval/
│   └── retriever.py     # top-6 + low-confidence flag
├── drafting/
│   ├── prompts.py       # all grounding/drafting prompts
│   └── drafter.py       # grounded draft + citation map + confidence
├── feedback/
│   ├── db.py            # SQLite read/write
│   ├── capture.py       # diff original vs edited
│   └── learner.py       # learn reusable instructions, inject into prompts
├── app.py               # Streamlit 5-tab console
├── samples/             # synthetic legal PDFs + generator
└── eval/eval.py         # rubric-aligned evaluation harness
```

See `ARCHITECTURE.md` for how the pieces fit together and `TRADEOFFS.md` for the
design decisions behind them.

---

## Notes & limitations

- Tesseract must be installed separately; if it isn't, scanned pages degrade to
  empty text rather than crashing the run.
- Retrieval is scoped to a single active document at a time (one collection per
  file), which keeps citations unambiguous.
- The system stores learned instructions globally; in a multi-operator setting
  you'd partition them per user/matter (see `TRADEOFFS.md`).
