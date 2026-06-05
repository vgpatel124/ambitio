"""PDF ingestion with a PyMuPDF-first, Tesseract-OCR-fallback strategy.

Most legal PDFs we receive are a messy mix: some pages carry a real text layer,
others are scans pasted into a PDF wrapper. The strategy here is simple and
robust:

1. Pull the embedded text for every page with PyMuPDF (fast, accurate, free).
2. If a page yields almost no text (below ``ocr_min_chars_per_page``), assume it
   is image-only and re-process it with Tesseract OCR.

Each page comes back as a :class:`PageExtraction` carrying the text, which method
produced it, and a confidence score so downstream stages and the UI can reason
about reliability.
"""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

import fitz  # PyMuPDF
import pytesseract
from PIL import Image
from pytesseract import Output

from config import get_logger, settings

logger = get_logger(__name__)

# Method labels are referenced by the UI and the chunker, so define them once.
METHOD_PYMUPDF = "pymupdf"
METHOD_OCR = "tesseract_ocr"
METHOD_EMPTY = "empty"


@dataclass
class PageExtraction:
    """The result of extracting a single PDF page.

    Attributes:
        page_num: 1-based page number (human-friendly, matches viewers).
        text: Extracted text, stripped of surrounding whitespace.
        extraction_method: One of the ``METHOD_*`` constants.
        confidence: 0.0-1.0 reliability estimate for the extracted text.
    """

    page_num: int
    text: str
    extraction_method: str
    confidence: float

    @property
    def char_count(self) -> int:
        """Number of characters extracted — handy for the per-page UI log."""
        return len(self.text)

    def to_dict(self) -> Dict[str, Union[int, str, float]]:
        """Return a plain dict (e.g. for JSON or Streamlit tables)."""
        data = asdict(self)
        data["char_count"] = self.char_count
        return data


def _configure_tesseract() -> None:
    """Point pytesseract at an explicit binary if one is configured."""
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd


def _render_page_to_image(page: "fitz.Page") -> Image.Image:
    """Rasterise a PDF page to a PIL image at the configured OCR DPI."""
    zoom = settings.ocr_render_dpi / 72.0  # PDF user space is 72 DPI
    matrix = fitz.Matrix(zoom, zoom)
    pixmap = page.get_pixmap(matrix=matrix, alpha=False)
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def _ocr_image(image: Image.Image) -> Tuple[str, float]:
    """Run Tesseract on an image, returning ``(text, mean_word_confidence)``.

    Tesseract reports a per-word confidence in 0-100; we average the positive
    values and rescale to 0.0-1.0. A failed OCR call degrades to empty text.
    """
    try:
        data = pytesseract.image_to_data(
            image, lang=settings.ocr_language, output_type=Output.DICT
        )
    except Exception as exc:  # pytesseract raises generic errors on missing binary
        logger.error("Tesseract OCR failed: %s", exc)
        return "", 0.0

    words = [w for w in data.get("text", []) if w.strip()]
    confidences = [float(c) for c in data.get("conf", []) if _is_valid_conf(c)]
    text = " ".join(words).strip()
    mean_conf = (sum(confidences) / len(confidences) / 100.0) if confidences else 0.0
    return text, round(mean_conf, 3)


def _is_valid_conf(raw: Union[str, int, float]) -> bool:
    """True if a Tesseract confidence value is a real (non ``-1``) measurement."""
    try:
        return float(raw) >= 0
    except (TypeError, ValueError):
        return False


def _extract_single_page(page: "fitz.Page", page_num: int) -> PageExtraction:
    """Extract one page: trust the text layer, else fall back to OCR."""
    native_text = (page.get_text("text") or "").strip()
    if len(native_text) >= settings.ocr_min_chars_per_page:
        return PageExtraction(page_num, native_text, METHOD_PYMUPDF, 1.0)

    logger.info(
        "Page %d has %d chars (< %d) — routing to OCR",
        page_num, len(native_text), settings.ocr_min_chars_per_page,
    )
    ocr_text, ocr_conf = _ocr_image(_render_page_to_image(page))
    if ocr_text:
        return PageExtraction(page_num, ocr_text, METHOD_OCR, ocr_conf)

    # OCR produced nothing; keep whatever native text existed and flag it empty.
    return PageExtraction(page_num, native_text, METHOD_EMPTY, 0.0)


def ingest_pdf(pdf_path: Union[str, Path]) -> List[PageExtraction]:
    """Ingest a PDF into a list of per-page extractions.

    Args:
        pdf_path: Path to the source PDF.

    Returns:
        One :class:`PageExtraction` per page, in document order.

    Raises:
        FileNotFoundError: If the path does not exist.
        RuntimeError: If the file cannot be opened as a PDF.
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    _configure_tesseract()
    try:
        document = fitz.open(path)
    except Exception as exc:
        raise RuntimeError(f"Could not open '{path.name}' as a PDF: {exc}") from exc

    pages: List[PageExtraction] = []
    try:
        for index, page in enumerate(document):
            pages.append(_extract_single_page(page, page_num=index + 1))
    finally:
        document.close()

    _log_summary(path.name, pages)
    return pages


def _log_summary(file_name: str, pages: List[PageExtraction]) -> None:
    """Emit a one-line summary, calling out exactly which pages needed OCR."""
    ocr_pages = [p.page_num for p in pages if p.extraction_method == METHOD_OCR]
    empty_pages = [p.page_num for p in pages if p.extraction_method == METHOD_EMPTY]
    logger.info(
        "Ingested '%s': %d pages | OCR pages: %s | empty pages: %s",
        file_name, len(pages), ocr_pages or "none", empty_pages or "none",
    )


def load_bytes_to_temp(file_bytes: bytes, file_name: str) -> Path:
    """Persist uploaded bytes to a temp PDF so PyMuPDF can open it by path.

    Streamlit hands us an in-memory buffer; PyMuPDF is happiest with a real file,
    and a stable on-disk copy also lets us reuse the original name for collections.
    """
    temp_dir = settings.chroma_dir.parent / "uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    target = temp_dir / file_name
    try:
        target.write_bytes(file_bytes)
    except OSError as exc:
        raise RuntimeError(f"Failed to stage upload '{file_name}': {exc}") from exc
    return target
