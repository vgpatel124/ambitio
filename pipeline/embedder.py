"""Embed chunks with MiniLM and persist them to a per-document ChromaDB collection.

Choices that matter downstream:

* **Cosine space.** Collections are created with ``hnsw:space = cosine`` and
  embeddings are L2-normalised, so the retriever can turn Chroma's distance into a
  0-1 similarity and compare it against the 0.45 threshold meaningfully.
* **One collection per file.** The collection name is derived from the filename,
  so multiple documents never bleed into each other's results.
* **Rebuild on re-upload.** Re-processing the same file deletes the old collection
  first, so stale chunks can't linger after an edit/re-upload.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import List

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from sentence_transformers import SentenceTransformer

from config import get_logger, settings
from pipeline.chunker import Chunk

logger = get_logger(__name__)

_COSINE_SPACE = {"hnsw:space": "cosine"}


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load the MiniLM sentence-transformer once and reuse it."""
    logger.info("Loading embedding model '%s'", settings.embedding_model)
    return SentenceTransformer(settings.embedding_model)


@lru_cache(maxsize=1)
def get_chroma_client() -> ClientAPI:
    """Return a persistent ChromaDB client rooted at the configured store dir."""
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(settings.chroma_dir))


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a list of texts into normalised vectors.

    Normalisation is required for cosine similarity to behave; batching keeps
    memory bounded on large documents.
    """
    if not texts:
        return []
    try:
        model = get_embedding_model()
        vectors = model.encode(
            texts,
            batch_size=settings.embed_batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    except Exception as exc:
        raise RuntimeError(f"Embedding failed: {exc}") from exc
    return [vector.tolist() for vector in vectors]


def collection_name_for(source_file: str) -> str:
    """Derive a valid, collision-free ChromaDB collection name from a filename.

    Chroma names must be 3-512 chars of ``[a-zA-Z0-9._-]`` and start/end
    alphanumeric, so we slugify and prefix.
    """
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", source_file).strip("_").lower()
    stem = stem or "document"
    name = f"{settings.collection_prefix}_{stem}"
    return name[:512]


def _reset_collection(client: ClientAPI, name: str) -> Collection:
    """Delete any existing collection with this name, then create it fresh."""
    try:
        client.delete_collection(name)
        logger.info("Removed existing collection '%s' before rebuild", name)
    except Exception:
        # delete_collection raises if it does not exist; that is the normal path.
        logger.debug("No existing collection '%s' to remove", name)
    return client.create_collection(name=name, metadata=_COSINE_SPACE)


def embed_and_store(chunks: List[Chunk], source_file: str) -> str:
    """Embed chunks and (re)build the document's ChromaDB collection.

    Args:
        chunks: Chunks produced by the chunker.
        source_file: Original filename, used to name the collection.

    Returns:
        The collection name the chunks were written to.

    Raises:
        ValueError: If there are no chunks to store.
        RuntimeError: If embedding or persistence fails.
    """
    if not chunks:
        raise ValueError(f"No chunks to embed for '{source_file}'")

    name = collection_name_for(source_file)
    client = get_chroma_client()
    collection = _reset_collection(client, name)

    documents = [chunk.text for chunk in chunks]
    ids = [f"{name}-{chunk.chunk_index}" for chunk in chunks]
    metadatas = [chunk.metadata for chunk in chunks]
    try:
        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embed_texts(documents),
            metadatas=metadatas,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to persist chunks for '{source_file}': {exc}") from exc

    logger.info("Stored %d chunks in collection '%s'", len(chunks), name)
    return name
