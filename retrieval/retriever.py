"""Top-k evidence retrieval with explicit confidence signalling.

A draft is only as trustworthy as the evidence behind it, so retrieval returns
not just the best chunks but a verdict on whether they are actually good enough:
if *every* retrieved chunk scores below the similarity threshold, the whole
result set is flagged ``low_confidence`` and the drafter is expected to say so.

This is intentionally raw ChromaDB rather than a LangChain retriever chain — we
already own the collections and the cosine→similarity conversion, so an extra
abstraction layer would add complexity without buying anything here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from config import get_logger, settings
from pipeline.embedder import collection_name_for, embed_texts, get_chroma_client

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    """One retrieved piece of evidence with its provenance and score."""

    chunk_text: str
    page_num: int
    chunk_index: int
    similarity_score: float
    source_file: str

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain dict for UI rendering / serialisation."""
        return asdict(self)


@dataclass
class RetrievalResult:
    """The full result set for a query, plus an overall confidence flag."""

    query: str
    source_file: str
    chunks: List[RetrievedChunk] = field(default_factory=list)
    low_confidence: bool = False

    @property
    def top_score(self) -> float:
        """Highest similarity in the set (0.0 when empty)."""
        return max((c.similarity_score for c in self.chunks), default=0.0)

    def labelled(self) -> List[tuple[str, RetrievedChunk]]:
        """Pair each chunk with a citation label (``C1``, ``C2``, ...)."""
        return [(f"C{i + 1}", chunk) for i, chunk in enumerate(self.chunks)]


def _similarity_from_distance(distance: float) -> float:
    """Convert a cosine *distance* (0-2) into a clamped 0-1 similarity score."""
    return round(max(0.0, min(1.0, 1.0 - distance)), 4)


def _parse_chroma_response(response: Dict[str, Any], source_file: str) -> List[RetrievedChunk]:
    """Turn ChromaDB's nested query response into a flat list of chunks."""
    documents = (response.get("documents") or [[]])[0]
    metadatas = (response.get("metadatas") or [[]])[0]
    distances = (response.get("distances") or [[]])[0]

    chunks: List[RetrievedChunk] = []
    for text, meta, distance in zip(documents, metadatas, distances):
        meta = meta or {}
        chunks.append(RetrievedChunk(
            chunk_text=text,
            page_num=int(meta.get("page_num", -1)),
            chunk_index=int(meta.get("chunk_index", -1)),
            similarity_score=_similarity_from_distance(float(distance)),
            source_file=str(meta.get("source_file", source_file)),
        ))
    return chunks


def retrieve(query: str, source_file: str, top_k: Optional[int] = None) -> RetrievalResult:
    """Retrieve the most relevant chunks for ``query`` from a document's collection.

    Args:
        query: Natural-language query (e.g. the draft type framed as a question).
        source_file: Filename whose collection should be searched.
        top_k: Number of chunks to return; defaults to the configured value.

    Returns:
        A :class:`RetrievalResult`. ``low_confidence`` is True when the collection
        is empty or every chunk scores below the similarity threshold.

    Raises:
        RuntimeError: If the collection is missing or the query fails.
    """
    k = top_k or settings.retrieval_top_k
    name = collection_name_for(source_file)
    collection = _open_collection(name, source_file)

    try:
        response = collection.query(
            query_embeddings=embed_texts([query]),
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        raise RuntimeError(f"Retrieval query failed for '{source_file}': {exc}") from exc

    chunks = _parse_chroma_response(response, source_file)
    low_confidence = _is_low_confidence(chunks)
    logger.info(
        "Retrieved %d chunks for '%s' (top score %.3f, low_confidence=%s)",
        len(chunks), source_file,
        max((c.similarity_score for c in chunks), default=0.0), low_confidence,
    )
    return RetrievalResult(query, source_file, chunks, low_confidence)


def _is_low_confidence(chunks: List[RetrievedChunk]) -> bool:
    """True if there is no evidence, or all of it is below the threshold."""
    if not chunks:
        return True
    return all(c.similarity_score < settings.similarity_threshold for c in chunks)


def _open_collection(name: str, source_file: str):
    """Open an existing collection, raising a clear error if it is absent."""
    try:
        return get_chroma_client().get_collection(name)
    except Exception as exc:
        raise RuntimeError(
            f"No indexed collection for '{source_file}'. Process the document first."
        ) from exc
