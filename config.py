"""Central configuration for the legal document intelligence pipeline.

Every tunable value in the system lives here so the rest of the codebase never
hardcodes a path, threshold, model name or prompt knob. Values can be overridden
through environment variables (loaded from a local ``.env``); otherwise the
defaults below apply.

Import style throughout the project:

    from config import settings, get_logger
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv

# Resolve everything relative to this file so the app behaves the same no matter
# which directory it is launched from.
PROJECT_ROOT: Path = Path(__file__).resolve().parent

load_dotenv(PROJECT_ROOT / ".env")


def _env_str(key: str, default: str) -> str:
    """Return an environment string, falling back to ``default`` when unset/blank."""
    value = os.getenv(key)
    return value if value not in (None, "") else default


def _env_float(key: str, default: float) -> float:
    """Return an environment value parsed as float, tolerating bad input."""
    raw = os.getenv(key)
    if raw in (None, ""):
        return default
    try:
        return float(raw)
    except ValueError:
        logging.getLogger(__name__).warning(
            "Env var %s=%r is not a float; using default %s", key, raw, default
        )
        return default


def _env_int(key: str, default: int) -> int:
    """Return an environment value parsed as int, tolerating bad input."""
    raw = os.getenv(key)
    if raw in (None, ""):
        return default
    try:
        return int(raw)
    except ValueError:
        logging.getLogger(__name__).warning(
            "Env var %s=%r is not an int; using default %s", key, raw, default
        )
        return default


def _resolve(path_str: str) -> Path:
    """Turn a (possibly relative) path string into an absolute Path under the project."""
    p = Path(path_str).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p)


@dataclass(frozen=True)
class Settings:
    """Immutable bundle of every runtime setting.

    Grouped by pipeline stage so the relevant knobs are easy to find. A single
    frozen instance (`settings`) is shared across modules.
    """

    # --- Groq / LLM ---
    groq_api_key: str = field(default_factory=lambda: _env_str("GROQ_API_KEY", ""))
    groq_model: str = field(
        default_factory=lambda: _env_str("GROQ_MODEL", "llama-3.3-70b-versatile")
    )
    # Legal summarisation wants determinism, not creativity, hence the low default.
    llm_temperature: float = field(
        default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.1)
    )
    llm_max_tokens: int = field(
        default_factory=lambda: _env_int("LLM_MAX_TOKENS", 4096)
    )
    llm_request_timeout: float = field(
        default_factory=lambda: _env_float("LLM_REQUEST_TIMEOUT", 60.0)
    )
    # Upper bound on characters of document text fed to the extractor in one call.
    # Generous for the 70B's context window while guarding against pathological inputs.
    extraction_max_input_chars: int = field(
        default_factory=lambda: _env_int("EXTRACTION_MAX_INPUT_CHARS", 60000)
    )

    # --- Ingestor (PyMuPDF + Tesseract fallback) ---
    # A real text page almost always clears 80 chars; below it we assume the page
    # is scanned/image-only and route it through OCR.
    ocr_min_chars_per_page: int = field(
        default_factory=lambda: _env_int("OCR_MIN_CHARS_PER_PAGE", 80)
    )
    # 300 DPI is the sweet spot for Tesseract accuracy vs. render time.
    ocr_render_dpi: int = field(default_factory=lambda: _env_int("OCR_RENDER_DPI", 300))
    ocr_language: str = field(default_factory=lambda: _env_str("OCR_LANGUAGE", "eng"))
    tesseract_cmd: str = field(default_factory=lambda: _env_str("TESSERACT_CMD", ""))

    # --- Chunker ---
    chunk_size_tokens: int = field(
        default_factory=lambda: _env_int("CHUNK_SIZE_TOKENS", 600)
    )
    chunk_overlap_tokens: int = field(
        default_factory=lambda: _env_int("CHUNK_OVERLAP_TOKENS", 100)
    )
    # cl100k_base is the tiktoken encoding shared by modern OpenAI/Groq-class models;
    # it gives a stable, model-agnostic token count for chunk sizing.
    tiktoken_encoding: str = field(
        default_factory=lambda: _env_str("TIKTOKEN_ENCODING", "cl100k_base")
    )

    # --- Embedder / Vector store ---
    embedding_model: str = field(
        default_factory=lambda: _env_str(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    chroma_dir: Path = field(
        default_factory=lambda: _resolve(_env_str("CHROMA_DIR", "./chroma_store"))
    )
    embed_batch_size: int = field(
        default_factory=lambda: _env_int("EMBED_BATCH_SIZE", 64)
    )

    # --- Retriever ---
    retrieval_top_k: int = field(default_factory=lambda: _env_int("RETRIEVAL_TOP_K", 6))
    # If the best matches are all weaker than this cosine similarity, we treat the
    # whole result set as low-confidence and surface that to the operator. Calibrated
    # for all-MiniLM-L6-v2, whose relevant (paraphrased, non-duplicate) passages land
    # around 0.5-0.7 while off-topic passages sit near 0.0-0.1 — so 0.45 cleanly
    # separates the two. Raise it if you swap in a sharper embedding model.
    similarity_threshold: float = field(
        default_factory=lambda: _env_float("SIMILARITY_THRESHOLD", 0.45)
    )

    # --- Feedback learner ---
    feedback_db_path: Path = field(
        default_factory=lambda: _resolve(
            _env_str("FEEDBACK_DB_PATH", "./feedback_store.sqlite3")
        )
    )
    # How many recent, distinct learned instructions to inject into a new draft.
    max_injected_instructions: int = field(
        default_factory=lambda: _env_int("MAX_INJECTED_INSTRUCTIONS", 5)
    )

    # --- Logging ---
    log_level: str = field(default_factory=lambda: _env_str("LOG_LEVEL", "INFO"))

    @property
    def collection_prefix(self) -> str:
        """Prefix applied to every ChromaDB collection name."""
        return "legaldoc"

    @property
    def default_draft_type(self) -> str:
        """Draft type pre-selected in the UI."""
        return "Case Fact Summary"

    @property
    def draft_types(self) -> List[str]:
        """Draft types offered in the drafting tab (first is the default)."""
        return [
            "Case Fact Summary",
            "Client Briefing Note",
            "Dispute Chronology",
        ]

    @property
    def draft_sections(self) -> List[str]:
        """Ordered sections every grounded draft must contain."""
        return [
            "Case Overview",
            "Parties Involved",
            "Key Facts",
            "Important Dates",
            "Financial Details",
            "Missing / Uncertain Information",
        ]

    @property
    def extraction_fields(self) -> List[str]:
        """Structured fields the extractor pulls from each document."""
        return [
            "parties",
            "dates",
            "amounts",
            "document_number",
            "document_type",
            "key_claims",
        ]

    def is_configured(self) -> bool:
        """True when the minimum required configuration (a Groq key) is present."""
        return bool(self.groq_api_key)


settings = Settings()


_LOGGING_CONFIGURED = False


def _configure_root_logging() -> None:
    """Install a single stream handler with a consistent format (idempotent)."""
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    _LOGGING_CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module logger, configuring root logging on first use.

    Using one helper everywhere keeps log formatting uniform and means modules
    never call ``logging.basicConfig`` themselves.
    """
    _configure_root_logging()
    return logging.getLogger(name)
