"""Token-aware chunking of extracted pages, with provenance metadata.

We split on *token* boundaries (tiktoken) rather than characters so chunk sizes
line up with what the embedding/LLM models actually consume: 600-token windows
with a 100-token overlap so context isn't lost at the seams.

Design choice: chunking happens **per page**, never across a page break. In a
legal-evidence setting the page number is part of the citation, so keeping each
chunk anchored to exactly one page keeps "[C3] (page 4)" honest. The cost is the
occasional short tail chunk on a page boundary, which is a fair trade.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Union

import tiktoken

from config import get_logger, settings
from pipeline.ingestor import PageExtraction

logger = get_logger(__name__)

ChunkMeta = Dict[str, Union[str, int]]


@dataclass
class Chunk:
    """A single embeddable unit of text with its provenance metadata."""

    text: str
    metadata: ChunkMeta = field(default_factory=dict)

    @property
    def chunk_index(self) -> int:
        """Convenience accessor for the document-wide chunk index."""
        return int(self.metadata.get("chunk_index", -1))


@lru_cache(maxsize=1)
def _encoder() -> "tiktoken.Encoding":
    """Return the configured tiktoken encoding (loaded once)."""
    return tiktoken.get_encoding(settings.tiktoken_encoding)


def count_tokens(text: str) -> int:
    """Return the number of tokens in ``text`` under the configured encoding."""
    return len(_encoder().encode(text))


def _window_token_ranges(num_tokens: int) -> List[range]:
    """Yield overlapping [start, end) token windows over ``num_tokens`` tokens.

    Steps forward by ``chunk_size - overlap``; the final partial window is kept.
    """
    size = settings.chunk_size_tokens
    step = max(1, size - settings.chunk_overlap_tokens)
    if num_tokens <= size:
        return [range(0, num_tokens)] if num_tokens else []
    starts = range(0, num_tokens, step)
    windows = [range(s, min(s + size, num_tokens)) for s in starts]
    # Drop a trailing window fully contained in its predecessor (pure overlap).
    if len(windows) >= 2 and windows[-1].start >= windows[-2].start and windows[-1].stop == windows[-2].stop:
        windows.pop()
    return windows


def _split_page(page: PageExtraction, source_file: str, start_index: int) -> List[Chunk]:
    """Split one page's text into overlapping token chunks with metadata."""
    encoder = _encoder()
    tokens = encoder.encode(page.text)
    chunks: List[Chunk] = []
    for offset, window in enumerate(_window_token_ranges(len(tokens))):
        piece = encoder.decode(tokens[window.start : window.stop]).strip()
        if not piece:
            continue
        chunks.append(Chunk(text=piece, metadata={
            "source_file": source_file,
            "page_num": page.page_num,
            "chunk_index": start_index + offset,
            "extraction_method": page.extraction_method,
        }))
    return chunks


def chunk_pages(pages: List[PageExtraction], source_file: str) -> List[Chunk]:
    """Chunk every page of a document into a flat, globally-indexed list.

    Args:
        pages: Per-page extractions from the ingestor.
        source_file: Original filename, recorded on every chunk for citations.

    Returns:
        Document-order chunks, each tagged with source/page/index/method.
    """
    all_chunks: List[Chunk] = []
    for page in pages:
        if not page.text.strip():
            continue
        page_chunks = _split_page(page, source_file, start_index=len(all_chunks))
        all_chunks.extend(page_chunks)

    logger.info(
        "Chunked '%s': %d chunks from %d pages (size=%d, overlap=%d tokens)",
        source_file, len(all_chunks), len(pages),
        settings.chunk_size_tokens, settings.chunk_overlap_tokens,
    )
    return all_chunks
