"""
PDF text extraction utility for UniBox hybrid ingestion.

Supports both local file paths and remote HTTP(S) URLs. Remote PDFs are
pre-checked via HEAD (when supported) and streamed into an auto-deleted
temporary file capped at 15 MB and a 20-second timeout. Extracted text
undergoes strict sanitization (control-character removal, repeated
page header/footer removal, whitespace normalization) and scanned/image-only
PDFs yielding fewer than 100 clean characters are silently skipped.
"""

from collections import Counter
import logging
import re
import tempfile
from pathlib import Path
from typing import IO
from urllib.parse import urlparse

import requests
from pypdf import PdfReader

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & domain exceptions
# ---------------------------------------------------------------------------

_MAX_DOWNLOAD_BYTES: int = 15 * 1024 * 1024  # 15 MB
_DOWNLOAD_TIMEOUT_SECONDS: int = 20
_MIN_CLEAN_TEXT_CHARS: int = 100

# Control characters excluding newline (\n) and tab (\t), plus U+FFFD replacement.
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd]")
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t]+")

_session: requests.Session | None = None


class PdfTooLargeError(ValueError):
    """Raised when a remote PDF exceeds the maximum allowed byte size."""


def _get_session() -> requests.Session:
    """Return a lazily-initialised, shared :class:`requests.Session`."""
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers["User-Agent"] = (
            "UniBox-PDF-Loader/1.0 (educational research crawler)"
        )
    return _session


def _is_url(source: str) -> bool:
    """Return ``True`` when *source* looks like an HTTP(S) URL."""
    parsed = urlparse(source)
    return parsed.scheme in {"http", "https"}


def _download_pdf(url: str) -> IO[bytes]:
    """
    Validate size/type via HEAD when supported and stream a remote PDF into an
    auto-deleted :class:`tempfile.NamedTemporaryFile` (20s timeout, 15 MB cap).
    """
    logger.info("Downloading PDF: %s", url)
    session = _get_session()

    # Pre-flight HEAD check to reject obviously oversized/HTML targets early.
    try:
        head_resp = session.head(
            url,
            allow_redirects=True,
            timeout=_DOWNLOAD_TIMEOUT_SECONDS,
        )
        if head_resp.status_code < 400:
            head_ct = head_resp.headers.get("Content-Type", "").lower()
            if "text/html" in head_ct:
                raise ValueError(
                    f"URL returned HTML (Content-Type: {head_ct!r}), not a binary PDF: {url}"
                )
            raw_len = head_resp.headers.get("Content-Length")
            if raw_len and raw_len.isdigit() and int(raw_len) > _MAX_DOWNLOAD_BYTES:
                raise PdfTooLargeError(
                    f"PDF at {url!r} exceeds the {_MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB "
                    f"limit ({int(raw_len)} bytes reported by HEAD)."
                )
    except PdfTooLargeError:
        raise
    except ValueError:
        raise
    except requests.RequestException as exc:
        logger.debug("HEAD check skipped for %s (%s); falling back to streamed GET.", url, exc)

    response = session.get(url, stream=True, timeout=_DOWNLOAD_TIMEOUT_SECONDS)
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "").lower()
    if "text/html" in content_type:
        raise ValueError(
            f"URL returned HTML (Content-Type: {content_type!r}), not a binary PDF: {url}"
        )

    raw_get_len = response.headers.get("Content-Length")
    if raw_get_len and raw_get_len.isdigit() and int(raw_get_len) > _MAX_DOWNLOAD_BYTES:
        raise PdfTooLargeError(
            f"PDF at {url!r} exceeds the {_MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB "
            f"limit ({int(raw_get_len)} bytes)."
        )

    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=True)
    downloaded = 0

    for chunk in response.iter_content(chunk_size=65_536):
        if chunk:
            downloaded += len(chunk)
            if downloaded > _MAX_DOWNLOAD_BYTES:
                tmp.close()
                raise PdfTooLargeError(
                    f"PDF at {url!r} exceeds the {_MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB safety limit."
                )
            tmp.write(chunk)

    tmp.flush()
    tmp.seek(0)

    header = tmp.read(5)
    tmp.seek(0)
    if not header.startswith(b"%PDF"):
        tmp.close()
        raise ValueError(
            f"Downloaded file from {url} does not start with PDF magic bytes (%PDF); likely an error page."
        )

    logger.info("Downloaded %.1f KB from %s", downloaded / 1024, url)
    return tmp


# ---------------------------------------------------------------------------
# Text-only sanitization helpers
# ---------------------------------------------------------------------------


def strip_control_chars(text: str) -> str:
    """Remove non-printable control characters while preserving tabs and newlines."""
    if not text:
        return ""
    return _CONTROL_CHAR_RE.sub("", text)


def _clean_line(line: str) -> str:
    return _HORIZONTAL_SPACE_RE.sub(" ", line).strip()


def strip_repeated_headers_footers(
    page_texts: list[str],
    edge_lines: int = 2,
) -> list[str]:
    """
    Remove identical header/footer lines that repeat across pages of a PDF.

    When at least 3 non-empty pages are present, any line appearing inside the
    first ``edge_lines`` or last ``edge_lines`` non-empty lines on at least
    ``max(3, (num_pages + 1) // 2)`` pages is stripped from page boundaries.
    """
    non_empty_indices = [i for i, txt in enumerate(page_texts) if txt and txt.strip()]
    if len(non_empty_indices) < 3:
        return list(page_texts)

    header_counts: Counter[str] = Counter()
    footer_counts: Counter[str] = Counter()
    split_pages: dict[int, list[str]] = {}

    for idx in non_empty_indices:
        lines = [_clean_line(line) for line in page_texts[idx].replace("\r\n", "\n").replace("\r", "\n").split("\n")]
        split_pages[idx] = lines
        non_blank = [line for line in lines if line]
        for line in set(non_blank[:edge_lines]):
            header_counts[line] += 1
        for line in set(non_blank[-edge_lines:]):
            footer_counts[line] += 1

    min_repeat = max(3, (len(non_empty_indices) + 1) // 2)
    repeated_headers = {line for line, cnt in header_counts.items() if cnt >= min_repeat}
    repeated_footers = {line for line, cnt in footer_counts.items() if cnt >= min_repeat}

    if not repeated_headers and not repeated_footers:
        return list(page_texts)

    cleaned_pages = list(page_texts)
    for idx in non_empty_indices:
        lines = split_pages[idx]
        non_blank_positions = [pos for pos, line in enumerate(lines) if line]

        drop_positions: set[int] = set()
        for pos in non_blank_positions[:edge_lines]:
            if lines[pos] in repeated_headers:
                drop_positions.add(pos)
        for pos in non_blank_positions[-edge_lines:]:
            if lines[pos] in repeated_footers:
                drop_positions.add(pos)

        cleaned_pages[idx] = "\n".join(
            line for pos, line in enumerate(lines) if pos not in drop_positions
        )

    return cleaned_pages


def _normalize_whitespace(text: str) -> str:
    """Normalize line endings, horizontal spacing, and excessive blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_clean_line(line) for line in text.split("\n")]

    normalized_lines: list[str] = []
    blank_run = 0
    for line in lines:
        if line == "":
            blank_run += 1
            if blank_run <= 1:
                normalized_lines.append(line)
        else:
            blank_run = 0
            normalized_lines.append(line)

    return "\n".join(normalized_lines).strip()


def clean_extracted_pdf_pages(
    page_texts: list[str],
    min_chars: int = _MIN_CLEAN_TEXT_CHARS,
) -> str:
    """
    Sanitize per-page extracted PDF strings into clean text.

    Returns ``""`` when the resulting clean text has fewer than *min_chars*
    characters (silently skipping scanned/image-only PDFs).
    """
    sanitized_pages = [strip_control_chars(page) for page in page_texts]
    deduped_pages = strip_repeated_headers_footers(sanitized_pages)
    cleaned = _normalize_whitespace("\n".join(deduped_pages))
    if len(cleaned) < min_chars:
        return ""
    return cleaned


def _extract_pages_from_reader(reader: PdfReader, source_label: str) -> list[str]:
    """Extract raw text from each readable page of *reader*."""
    page_texts: list[str] = []
    n_pages = len(reader.pages)
    skipped = 0

    for page_num, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:
            logger.warning(
                "Could not extract text from page %d/%d of %r: %s",
                page_num,
                n_pages,
                source_label,
                exc,
            )
            skipped += 1
            continue

        if page_text.strip():
            page_texts.append(page_text)
        else:
            logger.debug(
                "Page %d/%d of %r yielded no text (possibly scanned).",
                page_num,
                n_pages,
                source_label,
            )
            skipped += 1

    if skipped:
        logger.debug(
            "%d/%d page(s) skipped in %r (no extractable text).",
            skipped,
            n_pages,
            source_label,
        )

    return page_texts


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_pdf_text(file_path_or_url: str) -> str:
    """
    Extract and sanitize text from a local PDF or a remote PDF URL.

    Returns ``""`` silently if the PDF is scanned/image-only or yields fewer
    than 100 characters of clean text.
    """
    source_label = file_path_or_url
    tmp_file: IO[bytes] | None = None

    try:
        if _is_url(file_path_or_url):
            tmp_file = _download_pdf(file_path_or_url)
            reader = PdfReader(tmp_file)
        else:
            local_path = Path(file_path_or_url)
            if not local_path.exists():
                raise FileNotFoundError(
                    f"PDF not found at local path: {local_path.resolve()}"
                )
            if local_path.is_dir():
                raise IsADirectoryError(
                    f"Expected a PDF file but got a directory: {local_path.resolve()}"
                )
            logger.info("Reading local PDF: %s", local_path.resolve())
            reader = PdfReader(str(local_path))

        page_texts = _extract_pages_from_reader(reader, source_label)
        cleaned = clean_extracted_pdf_pages(page_texts)

        if not cleaned:
            logger.info(
                "Skipping scanned/low-text PDF %r (< %d clean chars).",
                source_label,
                _MIN_CLEAN_TEXT_CHARS,
            )
            return ""

        logger.info(
            "Extracted %d clean characters from %r (%d pages).",
            len(cleaned),
            source_label,
            len(reader.pages),
        )
        return cleaned

    except (FileNotFoundError, IsADirectoryError, ValueError):
        raise
    except requests.RequestException as exc:
        logger.error("Network error loading PDF %r: %s", source_label, exc)
        raise
    except Exception as exc:
        logger.exception("Unexpected error loading PDF %r: %s", source_label, exc)
        raise
    finally:
        if tmp_file is not None:
            try:
                tmp_file.close()
            except Exception:
                pass
