# Design Trade-offs

A record of the non-obvious decisions, the alternatives considered, and why the
chosen option won. The theme throughout: favour grounding, inspectability, and
simplicity over cleverness.

## 1. PyMuPDF first, Tesseract only as a fallback

**Decision.** Always try the embedded text layer; only OCR pages under 80 chars.

**Why.** OCR is slow and lossy. Most legal PDFs have a perfectly good text layer;
running OCR on every page would be wasteful and would *reduce* accuracy on
text-native pages. The 80-char threshold cheaply distinguishes a real page from a
scanned/blank one.

**Trade-off.** A genuine page with very little text (e.g. a cover sheet) may be
sent to OCR unnecessarily. That is harmless — OCR will still read it — and far
cheaper than the reverse error of OCR-ing everything. The threshold is configurable.

## 2. Chunk per page, not across pages

**Decision.** Chunks never span a page boundary, even if a page is short.

**Why.** The page number is part of every citation. If a chunk straddled pages 3
and 4, "[C2] (page 3)" would be a lie. Honest provenance matters more here than
squeezing pages into maximally-full chunks.

**Trade-off.** Occasional short tail chunks at page ends, and slightly more chunks
overall. Cheap, and a fair price for trustworthy citations.

## 3. Cosine space + normalised embeddings

**Decision.** Create collections with `hnsw:space=cosine` and L2-normalise vectors.

**Why.** The retriever needs a stable, interpretable 0-1 similarity so the
confidence threshold is meaningful and comparable across documents. Cosine on
normalised vectors gives exactly that; raw L2 distance would make the threshold
arbitrary.

**Trade-off.** The threshold is model-specific. It is set to **0.45**, calibrated
for `all-MiniLM-L6-v2`: on the sample corpus, genuinely relevant passages score
~0.5-0.7 while off-topic queries score ~0.0-0.1, so 0.45 separates them cleanly.
A sharper embedding model would warrant a higher threshold — it lives in
`config.py` and is overridable via `SIMILARITY_THRESHOLD`. The conversion
(`1 - distance`) is clamped to guard against tiny negative values.

## 4. Build the citation map from retrieved chunks, not the model's text

**Decision.** `citation_map` is derived from the actual retrieved chunks; the model
is only trusted to *reference* labels, never to *define* them.

**Why.** This closes the most dangerous hallucination vector in a RAG drafter — a
model inventing a `[C7]` that points nowhere. Here, `[C1]..[C6]` are fixed by
retrieval, and `evidence_used` records which the model actually cited.

**Trade-off.** If the model cites `[C9]`, it simply won't appear in the map (and
won't count as used). We surface that rather than fabricating a source.

## 5. Low-confidence as a property of the result *set*

**Decision.** `low_confidence` is set when *all* chunks fall below the threshold (or
none are found), not per chunk.

**Why.** The operator's real question is "should I trust this draft at all?" A
single weak chunk among strong ones isn't alarming; *every* chunk being weak is.
That set-level verdict drives both the drafter's caution and the Tab 4 banner.

**Trade-off.** A draft built on one strong chunk and five weak ones is not flagged.
The per-chunk scores are still shown, so the operator can judge granularly.

## 6. Store instruction *text*, inject it verbatim

**Decision.** The learner stores full instruction strings and injects the 5 most
recent distinct ones into the next prompt — no taxonomy, no category counters.

**Why.** This is the core of the assessment and the difference between a system
that *appears* to learn and one that does. "Always state the contract value in the
Case Overview" changes the next draft; "tone: 1 edit, structure: 3 edits" does not.
It is also fully inspectable in Tab 5.

**Trade-off.** Instructions can drift, conflict, or accumulate noise over time.
Mitigations: distinct + most-recent selection, a hard cap of 3 per edit, and a
visible audit table. A production version would add operator review/curation and
relevance scoping.

## 7. Separate "capture" from "learn"

**Decision.** Diffing/persisting the edit (`capture.py`) is independent from LLM
instruction extraction (`learner.py`).

**Why.** The raw edit is ground truth and should be recorded even if the LLM call
fails or returns nothing useful. Decoupling also makes each piece trivially
testable.

**Trade-off.** Two steps instead of one. Negligible cost for a meaningful
reliability and auditability gain.

## 8. No LangChain

**Decision.** Use the raw Groq SDK and raw ChromaDB; skip LangChain entirely.

**Why.** The brief said to use it only where it genuinely reduces complexity. The
candidate spots were a single Groq call (a one-liner — wrapping it adds indirection)
and the retrieval chain (we already manage collections and the
distance→similarity conversion directly). In both cases LangChain would have added
a dependency and an abstraction without removing real code.

**Trade-off.** If the system grew multi-step agentic chains, re-rankers, or
tool-use, LangChain (or LangGraph) would start to pay for itself. At this scope it
does not.

## 9. One ChromaDB collection per document

**Decision.** Each file gets its own collection, named from a sanitised filename;
retrieval is scoped to the active document.

**Why.** Citations stay unambiguous and one document's text can't leak into
another's evidence. Re-upload cleanly rebuilds, avoiding stale chunks.

**Trade-off.** No cross-document search ("find this clause across all matters").
That is a deliberate scope choice; a shared collection with a `source_file` filter
would enable it later without changing the chunk schema.

## 10. Global feedback store (current scope)

**Decision.** Learned instructions are stored globally, not per operator/matter.

**Why.** Simplicity for a single-operator assessment context, and it makes the
loop easy to demonstrate end-to-end.

**Trade-off.** In a real multi-operator deployment, one reviewer's stylistic
preferences would bleed into another's drafts. The schema already carries `doc_id`
and timestamps, so partitioning by operator/matter is a small, additive change.
