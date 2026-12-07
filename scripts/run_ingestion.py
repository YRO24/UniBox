"""
UniBox Hybrid Ingestion Pipeline.

Orchestrates the full ingestion workflow from a single JSON seed registry
(``data/seed_sources.json``) plus automatic linked-PDF discovery:

``url``
    Web pages crawled via ``crawl4ai`` (HTML -> markdown -> chunks). Linked
    ``.pdf`` URLs across ``*.somaiya.edu`` discovered during crawling are
    extracted, deduplicated against ``seed_sources.json``, and ingested as
    ``source_type="pdf"`` up to ``--max-discovered-pdfs``.
``pdf_url``
    Remote PDFs downloaded and extracted via :mod:`ingestion.pdf_loader`.
``pdf_file``
    Local PDFs (relative to the project root) extracted via the same loader.

All extracted text is routed through :func:`ingestion.chunker.chunk_text`
with an explicit semantic ``title`` so embeddings are context-aware, then
upserted into MongoDB Atlas in document-aligned batches.
"""

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Path bootstrap — ensure the repo root is on sys.path when the script is
# invoked directly (python scripts/run_ingestion.py).
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from ingestion.chunker import chunk_text
from ingestion.crawler import crawl_urls, normalize_url
from ingestion.embedder import generate_embeddings
from ingestion.pdf_loader import PdfTooLargeError, load_pdf_text
from database.mongo_client import insert_documents

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("unibox.ingestion")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_SEED_REGISTRY_PATH: Path = _PROJECT_ROOT / "data" / "seed_sources.json"
_MONGO_BATCH_SIZE: int = 100
_DEFAULT_MAX_DISCOVERED_PDFS: int = 40


# ---------------------------------------------------------------------------
# Registry loading & filtering
# ---------------------------------------------------------------------------

def load_seed_registry(
    registry_path: Path,
    filter_tags: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Parse ``data/seed_sources.json`` and return filtered HTML and PDF sources.
    """
    if not registry_path.exists():
        raise FileNotFoundError(
            f"Seed registry not found at: {registry_path}\n"
            "Expected: data/seed_sources.json relative to the project root."
        )

    with registry_path.open(encoding="utf-8") as fh:
        data = json.load(fh)

    def _keep(entry: dict[str, Any]) -> bool:
        if not entry.get("active", True):
            return False
        if filter_tags:
            return bool(set(entry.get("tags", [])) & set(filter_tags))
        return True

    html_sources: list[dict[str, Any]] = []
    pdf_sources: list[dict[str, Any]] = []

    if "sources" in data and isinstance(data["sources"], list):
        for item in data["sources"]:
            if not _keep(item):
                continue
            item_type = item.get("type", "").lower()
            if item_type == "url":
                html_sources.append({
                    "source": item.get("url") or item.get("source", ""),
                    "title": item.get("description") or item.get("title", ""),
                    "tags": item.get("tags", []),
                    "active": item.get("active", True),
                })
            elif item_type in ("pdf_file", "pdf_url"):
                pdf_sources.append({
                    "source": item.get("path") or item.get("source") or item.get("url", ""),
                    "title": item.get("description") or item.get("title", ""),
                    "type": item_type,
                    "tags": item.get("tags", []),
                    "active": item.get("active", True),
                })

    if "html_sources" in data:
        html_sources.extend([e for e in data.get("html_sources", []) if _keep(e)])
    if "pdf_sources" in data:
        pdf_sources.extend([e for e in data.get("pdf_sources", []) if _keep(e)])

    logger.info(
        "Registry loaded — %d HTML source(s), %d PDF source(s) will be processed.",
        len(html_sources),
        len(pdf_sources),
    )
    return html_sources, pdf_sources


# ---------------------------------------------------------------------------
# Document representation
# ---------------------------------------------------------------------------

class IngestableDocument:
    """
    Lightweight value object representing a single extracted document
    before chunking.
    """

    __slots__ = ("url", "title", "content", "source_type")

    def __init__(
        self,
        url: str,
        title: str,
        content: str,
        source_type: str,
    ) -> None:
        self.url = url
        self.title = title
        self.content = content
        self.source_type = source_type

    def __repr__(self) -> str:
        return (
            f"IngestableDocument(source_type={self.source_type!r}, "
            f"url={self.url!r}, content_len={len(self.content)})"
        )


# ---------------------------------------------------------------------------
# HTML ingestion (crawl4ai) + linked-PDF discovery
# ---------------------------------------------------------------------------

async def collect_html_documents(
    html_sources: list[dict[str, Any]],
) -> tuple[list[IngestableDocument], list[dict[str, Any]]]:
    """
    Crawl active HTML seed URLs and return ``(html_docs, discovered_pdfs)``.
    """
    if not html_sources:
        return [], []

    seed_urls: list[str] = [entry["source"] for entry in html_sources]
    seed_title_map: dict[str, str] = {
        normalize_url(entry["source"]): entry.get("title", "")
        for entry in html_sources
        if entry.get("source")
    }

    logger.info("[HTML] Starting crawl of %d seed URL(s).", len(seed_urls))
    crawled_pages, raw_discovered_pdfs = await crawl_urls(seed_urls)
    logger.info(
        "[HTML] Crawl complete — %d page(s) retrieved, %d PDF link(s) discovered.",
        len(crawled_pages),
        len(raw_discovered_pdfs),
    )

    documents: list[IngestableDocument] = []
    for page in crawled_pages:
        page_title: str = page.get("title", "").strip()
        if not page_title:
            page_title = seed_title_map.get(page["url"], page["url"])

        content: str = page.get("content", "").strip()
        if not content:
            logger.debug("[HTML] Skipping empty page: %s", page["url"])
            continue

        documents.append(
            IngestableDocument(
                url=page["url"],
                title=page_title,
                content=content,
                source_type="html",
            )
        )

    discovered_pdf_entries: list[dict[str, Any]] = [
        {
            "source": pdf["url"],
            "title": pdf.get("title", ""),
            "type": "pdf_url",
            "source_page": pdf.get("source_page", ""),
        }
        for pdf in raw_discovered_pdfs
        if pdf.get("url")
    ]

    return documents, discovered_pdf_entries


def deduplicate_discovered_pdfs(
    discovered_pdfs: list[dict[str, Any]],
    seed_pdf_sources: list[dict[str, Any]],
    max_discovered_pdfs: int = _DEFAULT_MAX_DISCOVERED_PDFS,
) -> list[dict[str, Any]]:
    """
    Remove discovered PDF URLs already declared in ``seed_sources.json`` (or
    repeated across crawled pages) and enforce *max_discovered_pdfs*.
    """
    seed_urls: set[str] = set()
    for entry in seed_pdf_sources:
        raw = entry.get("source") or entry.get("path") or entry.get("url", "")
        if entry.get("type") == "pdf_url" or raw.startswith(("http://", "https://")):
            norm = normalize_url(raw)
            if norm:
                seed_urls.add(norm)

    unique_discovered: list[dict[str, Any]] = []
    seen: set[str] = set(seed_urls)

    for entry in discovered_pdfs:
        norm = normalize_url(entry.get("source", ""))
        if not norm or norm in seen:
            continue
        seen.add(norm)
        unique_discovered.append({**entry, "source": norm})
        if max_discovered_pdfs >= 0 and len(unique_discovered) >= max_discovered_pdfs:
            break

    return unique_discovered


# ---------------------------------------------------------------------------
# PDF ingestion (pdf_loader)
# ---------------------------------------------------------------------------

def collect_pdf_documents(
    pdf_sources: list[dict[str, Any]],
    stats: dict[str, int] | None = None,
) -> list[IngestableDocument]:
    """
    Extract clean text from PDF sources (local files and remote URLs).

    Populates *stats* (when supplied) with counts for ``extracted``,
    ``skipped_scanned``, ``skipped_oversized``, and ``failed``.
    """
    if stats is not None:
        stats.setdefault("extracted", 0)
        stats.setdefault("skipped_scanned", 0)
        stats.setdefault("skipped_oversized", 0)
        stats.setdefault("failed", 0)

    if not pdf_sources:
        return []

    documents: list[IngestableDocument] = []

    for entry in pdf_sources:
        source: str = entry.get("source") or entry.get("path") or entry.get("url", "")
        title: str = entry.get("title") or entry.get("description", source)
        source_type: str = entry.get("type", "pdf_file" if "path" in entry else "pdf_url")

        if title == "Authoritative local document" or not title:
            clean_name = Path(source).stem.replace("-", " ").replace("_", " ").title()
            title = f"{clean_name} — Authoritative local document"

        resolved_source: str = source
        if source_type == "pdf_file":
            local_path = _PROJECT_ROOT / source
            if not local_path.exists():
                logger.warning("[PDF] Local file not found, skipping: %s", local_path)
                if stats is not None:
                    stats["failed"] += 1
                continue
            resolved_source = str(local_path)

        logger.info("[PDF] Loading: %s", resolved_source)
        try:
            text = load_pdf_text(resolved_source)
        except PdfTooLargeError as exc:
            logger.warning("[PDF] Oversized PDF skipped: %s", exc)
            if stats is not None:
                stats["skipped_oversized"] += 1
            continue
        except FileNotFoundError:
            logger.warning("[PDF] File not found — skipping: %s", resolved_source)
            if stats is not None:
                stats["failed"] += 1
            continue
        except Exception as exc:
            logger.error("[PDF] Failed to load %r: %s — skipping.", resolved_source, exc)
            if stats is not None:
                stats["failed"] += 1
            continue

        if not text.strip():
            logger.info("[PDF] Scanned or insufficient clean text in %r — skipping.", resolved_source)
            if stats is not None:
                stats["skipped_scanned"] += 1
            continue

        logger.info(
            "[PDF] Extracted %d clean characters from %r.",
            len(text),
            resolved_source,
        )
        if stats is not None:
            stats["extracted"] += 1
        documents.append(
            IngestableDocument(
                url=resolved_source,
                title=title,
                content=text,
                source_type="pdf",
            )
        )

    return documents


# ---------------------------------------------------------------------------
# Chunking -> embedding -> MongoDB upsert
# ---------------------------------------------------------------------------

def chunk_and_embed(
    documents: list[IngestableDocument],
    dry_run: bool = False,
) -> dict[str, int]:
    """
    Convert raw documents into embedded MongoDB chunks and upsert them.

    Flushes batches only at document boundaries so ``insert_documents`` always
    sees every chunk ``0..N-1`` of a document together for stale-chunk cleanup.
    """
    mongo_batch: list[dict[str, Any]] = []
    total_chunks = 0
    total_inserted = 0
    total_updated = 0
    failed_docs = 0

    for doc in documents:
        logger.info(
            "[CHUNK] Processing %s doc: %s (%d chars)",
            doc.source_type.upper(),
            doc.url,
            len(doc.content),
        )

        try:
            chunks: list[str] = chunk_text(text=doc.content, title=doc.title)
        except Exception as exc:
            logger.error("[CHUNK] Failed to chunk %r: %s — skipping.", doc.url, exc)
            failed_docs += 1
            continue

        if not chunks:
            logger.warning("[CHUNK] No chunks produced for %r — skipping.", doc.url)
            continue

        logger.info("[CHUNK] %d chunk(s) from %r.", len(chunks), doc.url)

        try:
            embeddings: list[list[float]] = generate_embeddings(chunks)
        except Exception as exc:
            logger.error(
                "[EMBED] Failed to embed chunks for %r: %s — skipping.", doc.url, exc
            )
            failed_docs += 1
            continue

        if len(embeddings) != len(chunks):
            logger.warning(
                "[EMBED] Mismatch: %d chunks vs %d embeddings for %r — skipping.",
                len(chunks),
                len(embeddings),
                doc.url,
            )
            failed_docs += 1
            continue

        for chunk_index, (chunk_text_val, embedding) in enumerate(
            zip(chunks, embeddings)
        ):
            mongo_batch.append(
                {
                    "url": doc.url,
                    "title": doc.title,
                    "text": chunk_text_val,
                    "chunk_index": chunk_index,
                    "source_type": doc.source_type,
                    "embedding": embedding,
                }
            )
            total_chunks += 1

        if len(mongo_batch) >= _MONGO_BATCH_SIZE:
            inserted, updated = _flush_batch(mongo_batch, dry_run)
            total_inserted += inserted
            total_updated += updated
            mongo_batch.clear()

    if mongo_batch:
        inserted, updated = _flush_batch(mongo_batch, dry_run)
        total_inserted += inserted
        total_updated += updated

    return {
        "total_chunks": total_chunks,
        "inserted": total_inserted,
        "updated": total_updated,
        "failed_docs": failed_docs,
    }


def _flush_batch(
    batch: list[dict[str, Any]],
    dry_run: bool,
) -> tuple[int, int]:
    if dry_run:
        logger.info("[MONGO] DRY-RUN — would upsert %d chunk(s).", len(batch))
        return 0, 0

    try:
        result = insert_documents(batch)
        logger.info(
            "[MONGO] Upserted %d chunk(s): %d new, %d updated.",
            len(batch),
            result.get("inserted", 0),
            result.get("updated", 0),
        )
        return result.get("inserted", 0), result.get("updated", 0)
    except Exception as exc:
        logger.error("[MONGO] Batch upsert failed: %s", exc)
        return 0, 0


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="UniBox Hybrid Ingestion Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Crawl, chunk, and embed — but skip MongoDB writes.",
    )
    parser.add_argument(
        "--tags",
        nargs="*",
        metavar="TAG",
        default=None,
        help=(
            "Only process seed sources whose 'tags' list contains at least "
            "one of these values. Omit to process all active sources."
        ),
    )
    parser.add_argument(
        "--skip-html",
        action="store_true",
        default=False,
        help="Skip crawl4ai HTML sources (useful when testing PDF-only ingestion).",
    )
    parser.add_argument(
        "--skip-pdf",
        action="store_true",
        default=False,
        help="Skip PDF sources (useful when testing HTML-only ingestion).",
    )
    parser.add_argument(
        "--max-discovered-pdfs",
        type=int,
        default=_DEFAULT_MAX_DISCOVERED_PDFS,
        help=(
            "Maximum number of linked PDFs discovered during HTML crawls to "
            f"download and ingest (default: {_DEFAULT_MAX_DISCOVERED_PDFS})."
        ),
    )
    return parser.parse_args()


async def run_pipeline(
    dry_run: bool = False,
    filter_tags: list[str] | None = None,
    skip_html: bool = False,
    skip_pdf: bool = False,
    max_discovered_pdfs: int = _DEFAULT_MAX_DISCOVERED_PDFS,
) -> int:
    start_time = time.monotonic()
    banner = "=" * 64

    print(banner)
    print("  UNIBOX HYBRID INGESTION PIPELINE")
    if dry_run:
        print("  *** DRY-RUN MODE — MongoDB writes disabled ***")
    if filter_tags:
        print(f"  Filtering by tags: {filter_tags}")
    print(banner)

    # STEP 1 — Load seed registry
    print("\n[1/4] Loading seed registry…")
    try:
        html_sources, pdf_sources = load_seed_registry(
            _SEED_REGISTRY_PATH, filter_tags=filter_tags
        )
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        logger.critical("Cannot load seed registry: %s", exc)
        return 1

    if skip_html:
        logger.info("--skip-html set: skipping %d HTML source(s).", len(html_sources))
        html_sources = []
    if skip_pdf:
        logger.info("--skip-pdf set: skipping %d PDF source(s).", len(pdf_sources))
        pdf_sources = []

    if not html_sources and not pdf_sources:
        logger.warning("No active sources to process. Check seed_sources.json and tag filters.")
        return 0

    # STEP 2 — Collect documents (HTML crawl + linked-PDF discovery + seed PDFs)
    print("\n[2/4] Collecting documents…")

    all_documents: list[IngestableDocument] = []
    crawled_html_count = 0
    discovered_pdf_candidates: list[dict[str, Any]] = []
    discovered_pdf_queued: list[dict[str, Any]] = []
    seed_pdf_stats: dict[str, int] = {}
    discovered_pdf_stats: dict[str, int] = {}

    if html_sources:
        html_docs, discovered_pdf_candidates = await collect_html_documents(html_sources)
        crawled_html_count = len(html_docs)
        print(
            f"       [HTML] {crawled_html_count} page(s) crawled; "
            f"{len(discovered_pdf_candidates)} linked PDF(s) discovered."
        )
        all_documents.extend(html_docs)

    if pdf_sources:
        seed_pdf_docs = collect_pdf_documents(pdf_sources, stats=seed_pdf_stats)
        print(f"       [PDF]  {len(seed_pdf_docs)} seed PDF(s) extracted.")
        all_documents.extend(seed_pdf_docs)

    if not skip_pdf and discovered_pdf_candidates:
        discovered_pdf_queued = deduplicate_discovered_pdfs(
            discovered_pdf_candidates,
            pdf_sources,
            max_discovered_pdfs=max_discovered_pdfs,
        )
        print(
            f"       [PDF]  Processing {len(discovered_pdf_queued)} discovered linked PDF(s) "
            f"(cap={max_discovered_pdfs})."
        )
        discovered_pdf_docs = collect_pdf_documents(
            discovered_pdf_queued,
            stats=discovered_pdf_stats,
        )
        print(f"       [PDF]  {len(discovered_pdf_docs)} discovered PDF(s) extracted.")
        all_documents.extend(discovered_pdf_docs)

    if not all_documents:
        logger.warning("No documents collected — nothing to ingest.")
        return 0

    print(f"\n       Total documents: {len(all_documents)}")

    # STEP 3 — Chunk + embed + upsert
    print("\n[3/4] Chunking, embedding, and upserting…")
    summary = chunk_and_embed(all_documents, dry_run=dry_run)

    total_scanned_skipped = (
        seed_pdf_stats.get("skipped_scanned", 0)
        + discovered_pdf_stats.get("skipped_scanned", 0)
    )
    total_oversized_skipped = (
        seed_pdf_stats.get("skipped_oversized", 0)
        + discovered_pdf_stats.get("skipped_oversized", 0)
    )
    total_pdf_failed = (
        seed_pdf_stats.get("failed", 0)
        + discovered_pdf_stats.get("failed", 0)
    )

    # STEP 4 — Summary
    elapsed = time.monotonic() - start_time
    print(f"\n[4/4] INGESTION COMPLETE  ({elapsed:.1f}s)")
    print(banner)
    print(f"  Crawled HTML pages     : {crawled_html_count}")
    print(f"  Seed PDFs extracted    : {seed_pdf_stats.get('extracted', 0)}")
    print(f"  Discovered PDFs (raw)  : {len(discovered_pdf_candidates)}")
    print(f"  Discovered PDFs queued : {len(discovered_pdf_queued)}")
    print(f"  Discovered PDFs ok     : {discovered_pdf_stats.get('extracted', 0)}")
    print(f"  Skipped scanned PDFs   : {total_scanned_skipped}")
    print(f"  Skipped oversized PDFs : {total_oversized_skipped}")
    print(f"  Failed PDFs            : {total_pdf_failed}")
    print(f"  Documents processed    : {len(all_documents)}")
    print(f"  Total chunks           : {summary['total_chunks']}")
    print(f"  New (inserted)         : {summary['inserted']}")
    print(f"  Updated                : {summary['updated']}")
    print(f"  Failed documents       : {summary['failed_docs']}")
    if dry_run:
        print("  *** DRY-RUN — no data was written to MongoDB ***")
    print(banner)

    return 0


if __name__ == "__main__":
    args = _parse_args()
    exit_code = asyncio.run(
        run_pipeline(
            dry_run=args.dry_run,
            filter_tags=args.tags,
            skip_html=args.skip_html,
            skip_pdf=args.skip_pdf,
            max_discovered_pdfs=args.max_discovered_pdfs,
        )
    )
    sys.exit(exit_code)
