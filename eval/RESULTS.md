# Evaluation Results

Output of `python eval/eval.py` against the two bundled sample documents, run
with `GROQ_API_KEY` configured (model: `llama-3.3-70b-versatile`). The harness
isolates its own temporary feedback DB, so a run never touches operator data.

Regenerate any time with:

```bash
python eval/eval.py
```

## Scorecard

| Rubric category | Checks passed |
|---|---|
| Document Processing | 8 / 8 |
| Retrieval & Grounding | 6 / 6 |
| Grounding (draft structure & citations) | 6 / 6 |
| Improvement from Edits | 3 / 3 |
| **Total** | **23 / 23 (0 failures)** |

## Full run

```
[PASS] Document Processing    | contract_dispute.pdf: pages extracted (2 pages)
[PASS] Document Processing    | contract_dispute.pdf: every page records a method
[PASS] Document Processing    | contract_dispute.pdf: chunks within token budget (2 chunks, 0 oversize)
[PASS] Document Processing    | contract_dispute.pdf: parties & amounts extracted (2 parties, 3 amounts)
[PASS] Retrieval & Grounding  | contract_dispute.pdf: returns top-k (2 chunks)
[PASS] Retrieval & Grounding  | contract_dispute.pdf: relevant query is confident (top score 0.55)
[PASS] Retrieval & Grounding  | contract_dispute.pdf: irrelevant query flagged low-confidence (top score 0.00)
[PASS] Grounding              | contract_dispute.pdf: all sections present
[PASS] Grounding              | contract_dispute.pdf: citations are all valid
[PASS] Grounding              | contract_dispute.pdf: Missing/Uncertain section populated
[PASS] Document Processing    | property_notice.pdf: pages extracted (1 pages)
[PASS] Document Processing    | property_notice.pdf: every page records a method
[PASS] Document Processing    | property_notice.pdf: chunks within token budget (1 chunks, 0 oversize)
[PASS] Document Processing    | property_notice.pdf: parties & amounts extracted (2 parties, 2 amounts)
[PASS] Retrieval & Grounding  | property_notice.pdf: returns top-k (1 chunks)
[PASS] Retrieval & Grounding  | property_notice.pdf: relevant query is confident (top score 0.67)
[PASS] Retrieval & Grounding  | property_notice.pdf: irrelevant query flagged low-confidence (top score 0.10)
[PASS] Grounding              | property_notice.pdf: all sections present
[PASS] Grounding              | property_notice.pdf: citations are all valid
[PASS] Grounding              | property_notice.pdf: Missing/Uncertain section populated
[PASS] Improvement from Edits | edit produced instructions (3 learned)
[PASS] Improvement from Edits | instructions retrievable for injection (3 available)
[PASS] Improvement from Edits | instructions injected into next prompt
Document Processing    8/8 passed (0 skipped)
Retrieval & Grounding  6/6 passed (0 skipped)
Grounding              6/6 passed (0 skipped)
Improvement from Edits 3/3 passed (0 skipped)
Evaluation complete: 0 failure(s)
```

## How to read this

- **Document Processing** — both samples extract cleanly; `contract_dispute.pdf`
  exercises the OCR fallback (page 2 is rasterised and read by Tesseract), proving
  the messy-input path. Chunks stay within the 600-token budget.
- **Retrieval & Grounding** — a *relevant* query clears the `0.45` similarity
  threshold (scores 0.55 / 0.67) while an *off-topic* query is correctly flagged
  low-confidence (0.00 / 0.10). This is the guardrail that keeps unsupported
  generation in check.
- **Grounding** — every draft contains all required sections, every `[C#]`
  citation maps to a real retrieved chunk (no fabricated sources), and the
  "Missing / Uncertain Information" section is always populated.
- **Improvement from Edits** — a simulated operator edit yields reusable
  instructions that are stored and verifiably injected into the next draft's
  prompt.

LLM-dependent checks are skipped (not failed) when no Groq key is configured, so
the deterministic core can still be validated offline.
