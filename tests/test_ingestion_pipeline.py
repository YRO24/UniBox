"""Unit tests for deep scraping, PDF sanitization, seed config, and Atlas cleanup."""

import json
import sys
import types as py_types
from pathlib import Path

import pytest
from pymongo import DeleteMany, UpdateOne

# Prevent ingestion/chunker.py from hitting HuggingFace when imported by run_ingestion.py.
if "transformers" not in sys.modules:
    _tf = py_types.ModuleType("transformers")

    class _FakeTok:
        @classmethod
        def from_pretrained(cls, *a, **k):
            return cls()

        def encode(self, text, **k):
            return list(range(max(1, len(text.split()))))

        def decode(self, tokens, **k):
            return " ".join(f"tok{i}" for i in tokens)

    _tf.AutoTokenizer = _FakeTok
    sys.modules["transformers"] = _tf

from database import mongo_client
from ingestion import pdf_loader
from ingestion.crawler import (
    _HtmlCrawlUrlFilter,
    _MODAL_STRIP_JS,
    extract_pdf_links_from_result,
    is_soft_404,
    normalize_url,
)
from scripts.run_ingestion import deduplicate_discovered_pdfs, load_seed_registry


# ---------------------------------------------------------------------------
# URL normalization & BFS filter
# ---------------------------------------------------------------------------

def test_normalize_url_collapses_slashes_and_strips_ui_params():
    assert (
        normalize_url("HTTPS://KJSCE.somaiya.edu:443/en//view-announcement/1155/?vthmstablink=vtmhs3#top")
        == "https://kjsce.somaiya.edu/en/view-announcement/1155"
    )
    # Meaningful query parameters are preserved while tracking/UI params are dropped.
    assert (
        normalize_url("https://kjsce.somaiya.edu/en//notices?cat_id=14&vthmstablink=vtmhs1&utm_source=web")
        == "https://kjsce.somaiya.edu/en/notices?cat_id=14"
    )
    # Relative URLs resolve cleanly against base_url.
    assert (
        normalize_url("../documents/fee.pdf", base_url="https://kjsce.somaiya.edu/en/admission/btech")
        == "https://kjsce.somaiya.edu/en/documents/fee.pdf"
    )


def test_html_crawl_filter_skips_pdfs_and_deduplicates_tab_variants():
    seen = set()
    flt = _HtmlCrawlUrlFilter(seen)

    # .pdf and image URLs must never enter Playwright's HTML queue.
    assert flt.apply("https://kjsce.somaiya.edu/docs/brochure.pdf") is False
    assert flt.apply("https://kjsce-files.somaiya.edu/NIRF.PDF") is False
    assert flt.apply("https://kjsce.somaiya.edu/assets/banner.png") is False

    # Tab query duplicates collapse to the same normalized URL.
    assert flt.apply("https://kjsce.somaiya.edu/en/admission/mtech?vthmstablink=vtmhs1") is True
    assert flt.apply("https://kjsce.somaiya.edu/en/admission/mtech?vthmstablink=vtmhs2") is False
    assert flt.apply("https://kjsce.somaiya.edu/en//admission/mtech") is False


def test_modal_strip_js_targets_only_actual_modals():
    assert "#EnquireVelocityModal" in _MODAL_STRIP_JS
    assert ".modal" in _MODAL_STRIP_JS
    for broad in ('[class*="enquiry"]', "[data-mfp-src]", "'.overlay'"):
        assert broad not in _MODAL_STRIP_JS


# ---------------------------------------------------------------------------
# Soft-404 detection
# ---------------------------------------------------------------------------

def test_soft_404_detection():
    assert is_soft_404(title="404 ERROR", content="Back to Home") is True
    assert is_soft_404(title="KJSSE", content="Sorry, The Page Not Found. Back to Home") is True
    assert is_soft_404(
        title="Somaiya",
        content="Some boilerplate",
        raw_html='<section class="errorpg"><div class="errorbtn">404 ERROR</div></section>',
    ) is True
    # Valid page mentioning 'error' or 'not found' inside long legitimate content is kept.
    assert is_soft_404(
        title="Exam Cell | K J Somaiya School of Engineering",
        content="Students who report a grading error in the mark sheet can apply for revaluation. " * 40,
    ) is False


# ---------------------------------------------------------------------------
# *.somaiya.edu PDF discovery & deduplication
# ---------------------------------------------------------------------------

def test_extract_pdf_links_allows_somaiya_subdomains_and_blocks_external():
    links = {
        "internal": [
            {"href": "/assets/academic-calendar.pdf", "text": "Academic Calendar"},
            {"href": "https://kjsce.somaiya.edu/en/admission/btech", "text": "B.Tech Page"},
        ],
        "external": [
            {"href": "https://svu-files.somaiya.edu/Admission-Brochure-2026-27/KJSSE-Brochure-2026.pdf", "text": ""},
            {"href": "http://kjsce-files.somaiya.edu/ARIIA+Report+2021.pdf?vthmstablink=x", "text": "ARIIA Report"},
            {"href": "https://kjsse-files.somaiya.edu/About/Strategic-Plan.pdf", "text": "Strategic Plan"},
            {"href": "https://unrelated-third-party.org/spam.pdf", "text": "External PDF"},
        ],
    }

    pdfs = extract_pdf_links_from_result(
        "https://kjsce.somaiya.edu/en/admission/btech",
        links,
        allowed_hosts={"kjsce.somaiya.edu"},
    )
    urls = [p["url"] for p in pdfs]
    assert urls == [
        "https://kjsce.somaiya.edu/assets/academic-calendar.pdf",
        "https://svu-files.somaiya.edu/Admission-Brochure-2026-27/KJSSE-Brochure-2026.pdf",
        "https://kjsce-files.somaiya.edu/ARIIA+Report+2021.pdf",
        "https://kjsse-files.somaiya.edu/About/Strategic-Plan.pdf",
    ]
    # Derived title falls back cleanly when anchor text is empty.
    assert pdfs[1]["title"] == "KJSSE Brochure 2026"


def test_deduplicate_discovered_pdfs_respects_seed_registry_and_cap():
    discovered = [
        {"source": "https://svu-files.somaiya.edu/brochure.pdf", "title": "Brochure", "type": "pdf_url"},
        {"source": "https://kjsce-files.somaiya.edu/a.pdf", "title": "A", "type": "pdf_url"},
        {"source": "https://kjsce-files.somaiya.edu/a.pdf#page=2", "title": "A dup", "type": "pdf_url"},
        {"source": "https://kjsse-files.somaiya.edu/b.pdf", "title": "B", "type": "pdf_url"},
        {"source": "https://kjsse-files.somaiya.edu/c.pdf", "title": "C", "type": "pdf_url"},
    ]
    seeds = [{"source": "https://svu-files.somaiya.edu/brochure.pdf", "type": "pdf_url"}]

    out = deduplicate_discovered_pdfs(discovered, seeds, max_discovered_pdfs=2)
    assert [item["source"] for item in out] == [
        "https://kjsce-files.somaiya.edu/a.pdf",
        "https://kjsse-files.somaiya.edu/b.pdf",
    ]


# ---------------------------------------------------------------------------
# PDF text sanitization, empty/scanned PDF skipping, size/timeout caps
# ---------------------------------------------------------------------------

def test_pdf_text_sanitization_and_scanned_skipping():
    pages = [
        "Somaiya Vidyavihar University\nPage 1\n\x00Tuition fee is INR 4,50,000 per year for B.Tech engineering students.\x07\nConfidential Footer",
        "Somaiya Vidyavihar University\nPage 2\nScholarships are awarded based on academic merit and financial need.\ufffd\nConfidential Footer",
        "Somaiya Vidyavihar University\nPage 3\nHostel accommodation includes mess and reading room facilities.\nConfidential Footer",
    ]
    cleaned = pdf_loader.clean_extracted_pdf_pages(pages)
    assert "Somaiya Vidyavihar University" not in cleaned
    assert "Confidential Footer" not in cleaned
    assert "\x00" not in cleaned and "\x07" not in cleaned and "\ufffd" not in cleaned
    assert "Tuition fee is INR 4,50,000" in cleaned
    assert "Hostel accommodation" in cleaned

    # Scanned / low-text PDF (< 100 clean chars) returns empty string silently.
    assert pdf_loader.clean_extracted_pdf_pages(["Page 1\n\x00   \nShort OCR noise"]) == ""


def test_remote_pdf_size_limit_and_timeout(monkeypatch):
    calls = {}

    class FakeResp:
        def __init__(self, status_code=200, headers=None, chunks=None):
            self.status_code = status_code
            self.headers = headers or {}
            self._chunks = chunks or []

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size=65536):
            return iter(self._chunks)

    class FakeSession:
        def head(self, url, allow_redirects=True, timeout=None):
            calls["head_timeout"] = timeout
            return FakeResp(200, {"Content-Length": str(20 * 1024 * 1024), "Content-Type": "application/pdf"})

        def get(self, url, stream=True, timeout=None):
            calls["get_timeout"] = timeout
            return FakeResp(200, {"Content-Type": "application/pdf"}, [b"%PDF-" + b"x" * (16 * 1024 * 1024)])

    monkeypatch.setattr(pdf_loader, "_get_session", lambda: FakeSession())

    with pytest.raises(pdf_loader.PdfTooLargeError):
        pdf_loader.load_pdf_text("https://kjsce-files.somaiya.edu/huge.pdf")
    assert calls["head_timeout"] == 20

    # Also verify streaming guard rejects oversized payloads when HEAD is unsupported.
    class FakeNoHeadSession(FakeSession):
        def head(self, url, allow_redirects=True, timeout=None):
            return FakeResp(405, {})

    monkeypatch.setattr(pdf_loader, "_get_session", lambda: FakeNoHeadSession())
    with pytest.raises(pdf_loader.PdfTooLargeError):
        pdf_loader.load_pdf_text("https://kjsce-files.somaiya.edu/huge-stream.pdf")
    assert calls["get_timeout"] == 20


# ---------------------------------------------------------------------------
# Stale chunk deletion in mongo_client.insert_documents
# ---------------------------------------------------------------------------

def test_mongo_insert_documents_deletes_stale_chunks(monkeypatch):
    captured = {}

    class FakeBulkResult:
        upserted_count = 1
        modified_count = 1

    class FakeCollection:
        def bulk_write(self, ops, ordered=False):
            captured["ops"] = ops
            return FakeBulkResult()

    monkeypatch.setattr(mongo_client, "get_collection", lambda *a, **k: FakeCollection())

    res = mongo_client.insert_documents([
        {
            "url": "https://kjsce.somaiya.edu/en/admission/btech",
            "title": "Admissions",
            "text": "Chunk 0",
            "chunk_index": 0,
            "source_type": "html",
            "embedding": [0.1] * 384,
        },
        {
            "url": "https://kjsce.somaiya.edu/en/admission/btech",
            "title": "Admissions",
            "text": "Chunk 1",
            "chunk_index": 1,
            "source_type": "html",
            "embedding": [0.2] * 384,
        },
    ])
    assert res == {"inserted": 1, "updated": 1}

    upserts = [op for op in captured["ops"] if isinstance(op, UpdateOne)]
    deletes = [op for op in captured["ops"] if isinstance(op, DeleteMany)]
    assert len(upserts) == 2
    assert len(deletes) == 1
    assert deletes[0]._filter == {
        "url": "https://kjsce.somaiya.edu/en/admission/btech",
        "chunk_index": {"$gte": 2},
    }


# ---------------------------------------------------------------------------
# Seed registry sanity check
# ---------------------------------------------------------------------------

def test_seed_sources_has_valid_mandatory_disclosure_tags_and_active_flags():
    seed_path = Path(__file__).resolve().parents[1] / "data" / "seed_sources.json"
    data = json.loads(seed_path.read_text(encoding="utf-8"))
    sources = data["sources"]

    urls = [s.get("url", "") for s in sources]
    assert "https://kjsce.somaiya.edu/en/view-mandatory-disclosure" not in urls
    assert "https://kjsce.somaiya.edu/en/mandatory-disclosure/" in urls

    for entry in sources:
        assert entry.get("active") is True
        assert isinstance(entry.get("tags"), list) and len(entry["tags"]) > 0

    html_sources, pdf_sources = load_seed_registry(seed_path, filter_tags=["kjsce"])
    assert len(html_sources) >= 5
    assert pdf_sources == []
