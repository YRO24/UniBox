"""
Crawler module for UniBox using crawl4ai.

Provides async web crawling with depth-limited BFS traversal, noise
reduction via content pruning, soft-404 rejection, URL normalization,
linked-PDF discovery across *.somaiya.edu asset subdomains, and
rate-limited concurrency.
"""

import asyncio
import logging
import re
from pathlib import Path
from typing import Any, NamedTuple, TypedDict
from urllib.parse import parse_qsl, unquote_plus, urldefrag, urlencode, urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig
from crawl4ai.content_filter_strategy import PruningContentFilter
from crawl4ai.deep_crawling import BFSDeepCrawlStrategy
from crawl4ai.deep_crawling.filters import FilterChain, URLFilter
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type definitions
# ---------------------------------------------------------------------------


class CrawledDocument(TypedDict):
    """A single crawled webpage document."""
    url: str
    title: str
    content: str


class DiscoveredPdf(TypedDict):
    """A linked PDF discovered during an HTML crawl."""
    url: str
    title: str
    source_page: str


class CrawlResultBundle(NamedTuple):
    """Combined output from ``crawl_urls``."""
    documents: list[CrawledDocument]
    discovered_pdfs: list[DiscoveredPdf]


# ---------------------------------------------------------------------------
# Link normalization & filtering helpers
# ---------------------------------------------------------------------------

_UI_ONLY_QUERY_PARAMS = {
    "vthmstablink",
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
}

_SKIP_NON_HTML_EXTENSIONS = (
    ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico",
    ".zip", ".rar", ".tar", ".gz", ".doc", ".docx", ".xls", ".xlsx",
    ".ppt", ".pptx", ".mp3", ".mp4", ".avi", ".mov",
)

_SOFT_404_TITLE_MARKERS = (
    "404 error",
    "404 page not found",
    "page not found",
    "error 404",
)

_SOFT_404_BODY_MARKERS = (
    "404 error",
    "sorry, the page not found",
    "404 page not found",
    "the page you requested was not found",
)


def normalize_url(raw_url: str, base_url: str | None = None) -> str:
    """
    Clean and standardize a URL using stdlib urllib.parse.

    Steps:
        1. Strip surrounding whitespace.
        2. Resolve relative URLs against *base_url* when provided.
        3. Drop the fragment component (``#section``).
        4. Normalize scheme and hostname to lowercase.
        5. Remove default ports (80 for http, 443 for https).
        6. Collapse duplicate slashes (``//``) in the path and strip trailing
           slashes (except bare root ``/``).
        7. Strip UI-only / tracking query parameters (such as ``vthmstablink``).
    """
    url = (raw_url or "").strip()
    if not url:
        return ""

    if base_url:
        url = urljoin(base_url, url)

    url, _ = urldefrag(url)
    parsed = urlparse(url)

    scheme = parsed.scheme.lower()
    if scheme and scheme not in {"http", "https"}:
        return urlunparse((scheme, parsed.netloc, parsed.path, parsed.params, parsed.query, ""))

    netloc = (parsed.hostname or "").lower()
    port = parsed.port
    if port and not (
        (scheme == "http" and port == 80)
        or (scheme == "https" and port == 443)
    ):
        netloc = f"{netloc}:{port}"

    path = re.sub(r"/+", "/", parsed.path or "/")
    if len(path) > 1:
        path = path.rstrip("/")

    filtered_query = ""
    if parsed.query:
        kept_params = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=True)
            if k.lower() not in _UI_ONLY_QUERY_PARAMS
        ]
        filtered_query = urlencode(kept_params, doseq=True)

    return urlunparse((scheme, netloc, path, parsed.params, filtered_query, ""))


def is_pdf_url(url: str) -> bool:
    """Return True when *url* points to an HTTP(S) ``.pdf`` resource."""
    parsed = urlparse((url or "").strip())
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    return parsed.path.lower().endswith(".pdf")


def is_allowed_pdf_domain(
    url: str,
    allowed_hosts: set[str] | None = None,
) -> bool:
    """
    Allow Somaiya asset/site subdomains (``*.somaiya.edu``) and explicit seed hosts.
    """
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return False
    if host == "somaiya.edu" or host.endswith(".somaiya.edu"):
        return True
    return host in {h.lower() for h in (allowed_hosts or set())}


def is_soft_404(title: str = "", content: str = "", raw_html: str = "") -> bool:
    """
    Detect HTTP-200 error pages (e.g. Somaiya's custom 404 HTML template).
    """
    title_l = (title or "").strip().lower()
    if any(marker in title_l for marker in _SOFT_404_TITLE_MARKERS):
        return True
    if re.search(r"\b404\b", title_l) and ("error" in title_l or "not found" in title_l):
        return True

    html_l = (raw_html or "").lower()
    if '<section class="errorpg"' in html_l or '<div class="errorbtn">404' in html_l:
        return True

    content_l = (content or "").strip().lower()
    if len(content_l) < 2000 and any(
        marker in content_l for marker in _SOFT_404_BODY_MARKERS
    ):
        return True

    return False


def _upgrade_somaiya_pdf_scheme(url: str) -> str:
    """Upgrade legacy http://*.somaiya.edu PDF URLs to https:// (CDN rejects HTTP with 403)."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "http" and (host == "somaiya.edu" or host.endswith(".somaiya.edu")):
        return urlunparse(("https", parsed.netloc, parsed.path, parsed.params, parsed.query, parsed.fragment))
    return url


def _derive_pdf_title(link_text: str, pdf_url: str) -> str:
    """Build a readable title from anchor text or the PDF filename."""
    cleaned = re.sub(r"\s+", " ", (link_text or "").strip())
    if cleaned and len(cleaned) > 3 and cleaned.lower() not in {"download", "view", "click here", "pdf"}:
        return cleaned
    stem = Path(urlparse(pdf_url).path).stem
    decoded = unquote_plus(stem).replace("-", " ").replace("_", " ")
    decoded = re.sub(r"\s+", " ", decoded).strip()
    return decoded or pdf_url


def extract_pdf_links_from_result(
    page_url: str,
    links: dict[str, Any] | None,
    allowed_hosts: set[str] | None = None,
) -> list[DiscoveredPdf]:
    """
    Extract normalized ``.pdf`` links from both internal and external link lists.
    """
    if not links or not isinstance(links, dict):
        return []

    discovered: list[DiscoveredPdf] = []
    seen_pdf_urls: set[str] = set()
    all_entries = list(links.get("internal") or []) + list(links.get("external") or [])

    for entry in all_entries:
        if isinstance(entry, dict):
            raw_href = entry.get("href") or ""
            link_text = entry.get("text") or entry.get("title") or ""
        elif isinstance(entry, str):
            raw_href = entry
            link_text = ""
        else:
            continue

        norm_url = _upgrade_somaiya_pdf_scheme(normalize_url(raw_href, base_url=page_url))
        if not norm_url or norm_url in seen_pdf_urls:
            continue
        if not is_pdf_url(norm_url):
            continue
        if not is_allowed_pdf_domain(norm_url, allowed_hosts=allowed_hosts):
            continue

        seen_pdf_urls.add(norm_url)
        discovered.append(
            DiscoveredPdf(
                url=norm_url,
                title=_derive_pdf_title(link_text, norm_url),
                source_page=page_url,
            )
        )

    return discovered


def fetch_mandatory_disclosure_pdfs(
    page_url: str,
    page_html: str,
    allowed_hosts: set[str] | None = None,
) -> list[DiscoveredPdf]:
    """
    Query KJSSE's ``get_mandatory_disclosures`` AJAX endpoint when crawling
    ``/mandatory-disclosure`` so dynamically loaded PDFs are also discovered.
    Fails gracefully and returns ``[]`` if the endpoint is unavailable.
    """
    if not page_html or "get_mandatory_disclosures" not in page_html:
        return []

    raw_calls = re.findall(
        r"get_mandatory_disclosures\(\s*'([^']*)'\s*,\s*'([^']*)'\s*,\s*'([^']*)'\s*,\s*'([^']*)'\s*\)",
        page_html,
    )
    if not raw_calls:
        return []

    inst_match = re.search(r'institute_id\s*=\s*["\'](\d+)["\']', page_html)
    institute_id = inst_match.group(1) if inst_match else "16"

    # Query distinct top-level categories (sub_cat_id == "") first; if a category
    # only appears with sub_cat_ids, query those too.
    top_categories = {(cat_name, cat_id) for cat_name, cat_id, _, sub_id in raw_calls if cat_id and not sub_id}
    if not top_categories:
        top_categories = {(cat_name, cat_id) for cat_name, cat_id, _, _ in raw_calls if cat_id}

    parsed_page = urlparse(page_url)
    endpoint = f"{parsed_page.scheme}://{parsed_page.netloc}/arigel_general/get_mandatory_disclosures"
    headers = {
        "X-Requested-With": "XMLHttpRequest",
        "Referer": page_url,
        "User-Agent": "UniBox-Crawler/1.0",
    }

    discovered: list[DiscoveredPdf] = []
    seen_pdf_urls: set[str] = set()

    for cat_name, cat_id in sorted(top_categories):
        try:
            resp = requests.post(
                endpoint,
                data={
                    "page_no": "0",
                    "category_id": cat_id,
                    "sub_category_id": "",
                    "institute_id": institute_id,
                    "cat_name": cat_name,
                    "sub_cat_name": "",
                    "lang": "en",
                },
                headers=headers,
                timeout=10,
            )
            if resp.status_code != 200 or not resp.text.strip():
                logger.warning(
                    "Mandatory disclosure AJAX returned status %s for category %s",
                    resp.status_code,
                    cat_id,
                )
                continue

            soup = BeautifulSoup(resp.text, "html.parser")
            for anchor in soup.find_all("a", href=True):
                norm_url = _upgrade_somaiya_pdf_scheme(normalize_url(anchor["href"], base_url=page_url))
                if not norm_url or norm_url in seen_pdf_urls:
                    continue
                if not is_pdf_url(norm_url):
                    continue
                if not is_allowed_pdf_domain(norm_url, allowed_hosts=allowed_hosts):
                    continue
                seen_pdf_urls.add(norm_url)
                label = anchor.get_text(" ", strip=True)
                if cat_name.strip() and label:
                    title = f"{cat_name.strip()} — {label}"
                else:
                    title = _derive_pdf_title(label, norm_url)
                discovered.append(
                    DiscoveredPdf(
                        url=norm_url,
                        title=title,
                        source_page=page_url,
                    )
                )
        except Exception as exc:
            logger.warning(
                "Mandatory disclosure AJAX query failed for category %s: %s",
                cat_id,
                exc,
            )

    return discovered


def clean_markdown_links(text: str) -> str:
    """
    Sanitize markdown link targets without regex.

    Walks the text looking for ``](`` link patterns, extracts each href,
    and normalizes it via :func:`normalize_url`.
    """
    if not text:
        return text

    result_parts: list[str] = []
    search_start = 0

    while True:
        link_marker = text.find("](", search_start)
        if link_marker == -1:
            result_parts.append(text[search_start:])
            break

        result_parts.append(text[search_start : link_marker + 2])

        url_start = link_marker + 2
        depth = 1
        pos = url_start
        while pos < len(text) and depth > 0:
            if text[pos] == "(":
                depth += 1
            elif text[pos] == ")":
                depth -= 1
            pos += 1

        raw_href = text[url_start : pos - 1]
        normalized = normalize_url(raw_href)
        result_parts.append(normalized)
        result_parts.append(")")

        search_start = pos

    return "".join(result_parts)


# ---------------------------------------------------------------------------
# BFS URL filter (keeps .pdf and binary URLs out of Playwright)
# ---------------------------------------------------------------------------


class _HtmlCrawlUrlFilter(URLFilter):
    """
    Filter applied by ``BFSDeepCrawlStrategy`` before queuing child URLs.

    - Rejects ``.pdf`` and non-HTML binary files so Playwright never attempts
      to render them as webpages.
    - Deduplicates normalized URLs across seeds (collapsing ``//`` and UI-only
      query params such as ``vthmstablink``).
    """

    def __init__(self, seen_normalized: set[str]):
        super().__init__(name="HtmlCrawlUrlFilter")
        self._seen = seen_normalized

    def apply(self, url: str) -> bool:
        norm = normalize_url(url)
        if not norm:
            self._update_stats(False)
            return False

        parsed = urlparse(norm)
        if parsed.scheme not in {"http", "https"}:
            self._update_stats(False)
            return False

        path_lower = parsed.path.lower()
        if any(path_lower.endswith(ext) for ext in _SKIP_NON_HTML_EXTENSIONS):
            self._update_stats(False)
            return False

        if norm in self._seen:
            self._update_stats(False)
            return False

        self._seen.add(norm)
        self._update_stats(True)
        return True


# ---------------------------------------------------------------------------
# Core crawl function
# ---------------------------------------------------------------------------

_MAX_DEPTH = 2
_MAX_PAGES_PER_URL = 50
_SEMAPHORE_COUNT = 3
_DELAY_BETWEEN_REQUESTS = 1.5  # seconds
_PAGE_TIMEOUT_MS = 30_000

_EXCLUDED_TAGS = [
    "nav", "footer", "header", "aside",
    "form", "script", "style", "noscript",
    "iframe",
]

# Tightened modal-strip JavaScript hook targeting only actual modal overlays.
_MODAL_STRIP_JS: str = """
(function stripCRMModals() {
    const selectors = [
        '#EnquireVelocityModal',
        '.modal',
        '.modal-backdrop'
    ];
    selectors.forEach(function(sel) {
        document.querySelectorAll(sel).forEach(function(el) {
            el.remove();
        });
    });
    document.body.style.overflow = 'auto';
    document.documentElement.style.overflow = 'auto';
    if (document.body.style.height === '100%' && document.body.style.overflow === 'hidden') {
        document.body.style.height = '';
    }
})();
"""
_EXPAND_TABS_JS = """
document.querySelectorAll('.tab-pane, .collapse, [role="tabpanel"], [hidden]').forEach(el => {
    el.removeAttribute('hidden');
    el.style.display = 'block';
    el.style.visibility = 'visible';
    el.style.opacity = '1';
    el.classList.add('show', 'active');
});
"""


async def crawl_urls(urls: list[str]) -> CrawlResultBundle:
    """
    Crawl one or more seed URLs asynchronously with depth-limited BFS.

    For every seed URL the crawler follows same-domain HTML links up to
    ``depth=2`` (never sending ``.pdf`` URLs to Playwright), rejects soft-404
    pages, and collects both clean HTML page documents and all discovered
    ``.pdf`` links across ``*.somaiya.edu`` subdomains.

    Returns:
        :class:`CrawlResultBundle` ``(documents, discovered_pdfs)``.
    """
    if not urls:
        return CrawlResultBundle(documents=[], discovered_pdfs=[])

    browser_config = BrowserConfig(
        headless=True,
        verbose=False,
    )

    pruning_filter = PruningContentFilter(
        threshold=0.45,
        threshold_type="fixed",
        min_word_threshold=15,
    )

    md_generator = DefaultMarkdownGenerator(
        content_filter=pruning_filter,
    )

    documents: list[CrawledDocument] = []
    discovered_pdfs: list[DiscoveredPdf] = []
    seen_urls: set[str] = set()
    seen_pdf_urls: set[str] = set()
    seed_hosts: set[str] = {
        (urlparse(u).hostname or "").lower()
        for u in urls
        if urlparse(u).hostname
    }
    # Pre-seed normalized seed URLs so depth>=1 branches don't re-crawl other seeds.
    shared_bfs_seen: set[str] = {
        norm for norm in (normalize_url(u) for u in urls) if norm
    }
    semaphore = asyncio.Semaphore(_SEMAPHORE_COUNT)

    async def _crawl_seed(crawler: AsyncWebCrawler, seed_url: str) -> None:
        async with semaphore:
            if is_pdf_url(seed_url):
                norm_seed_pdf = normalize_url(seed_url)
                if norm_seed_pdf and norm_seed_pdf not in seen_pdf_urls:
                    seen_pdf_urls.add(norm_seed_pdf)
                    discovered_pdfs.append(
                        DiscoveredPdf(
                            url=norm_seed_pdf,
                            title=_derive_pdf_title("", norm_seed_pdf),
                            source_page=seed_url,
                        )
                    )
                return

            deep_strategy = BFSDeepCrawlStrategy(
                max_depth=_MAX_DEPTH,
                filter_chain=FilterChain([_HtmlCrawlUrlFilter(shared_bfs_seen)]),
                include_external=False,
                max_pages=_MAX_PAGES_PER_URL,
            )
            

            config = CrawlerRunConfig(
                deep_crawl_strategy=deep_strategy,
                markdown_generator=md_generator,
                excluded_tags=_EXCLUDED_TAGS,
                page_timeout=_PAGE_TIMEOUT_MS,
                js_code=f"{_MODAL_STRIP_JS}\n{_EXPAND_TABS_JS}",
                remove_overlay_elements=True,
                remove_consent_popups=True,
                verbose=False,
            )

            try:
                results = await crawler.arun(seed_url, config=config)

                if not isinstance(results, list):
                    results = [results]

                for result in results:
                    if not result.success:
                        logger.warning(
                            "Failed to crawl %s (status=%s)",
                            result.url,
                            result.status_code,
                        )
                        continue

                    normalized = normalize_url(result.url)
                    if not normalized or is_pdf_url(normalized):
                        continue

                    # Extract linked PDFs even before HTML deduplication check on first visit.
                    raw_html = getattr(result, "html", "") or ""
                    page_pdfs = extract_pdf_links_from_result(
                        normalized,
                        getattr(result, "links", None),
                        allowed_hosts=seed_hosts,
                    )
                    if "mandatory-disclosure" in normalized and "get_mandatory_disclosures" in raw_html:
                        page_pdfs.extend(
                            fetch_mandatory_disclosure_pdfs(
                                normalized,
                                raw_html,
                                allowed_hosts=seed_hosts,
                            )
                        )

                    for pdf in page_pdfs:
                        if pdf["url"] not in seen_pdf_urls:
                            seen_pdf_urls.add(pdf["url"])
                            discovered_pdfs.append(pdf)

                    if normalized in seen_urls:
                        continue
                    seen_urls.add(normalized)

                    title = ""
                    if result.metadata and isinstance(result.metadata, dict):
                        title = (result.metadata.get("title") or "").strip()

                    content = ""
                    if result.markdown:
                        content = (
                            result.markdown.fit_markdown
                            or result.markdown.raw_markdown
                            or ""
                        )
                    content = clean_markdown_links(content).strip()

                    noise_strings = [
                        "We are happy to answer all your admission related enquiries. Fill out the form and we will be in touch with you shortly.",
                        "We acknowledge the receipt of your enquiry. Our team will get back to you shortly.",
                        "We acknowledge the receipt of your enquiry. Our team will get back to you short...",
                    ]
                    for noise in noise_strings:
                        content = content.replace(noise, "")
                    content = content.strip()

                    if is_soft_404(title=title, content=content, raw_html=raw_html):
                        logger.info("Dropping soft-404 page: %s (title=%r)", normalized, title)
                        continue

                    if not content:
                        logger.debug("Empty content for %s — skipping", normalized)
                        continue

                    documents.append(
                        CrawledDocument(
                            url=normalized,
                            title=title or normalized,
                            content=content,
                        )
                    )

            except asyncio.TimeoutError:
                logger.error("Timeout while crawling seed URL: %s", seed_url)
            except Exception:
                logger.exception("Unexpected error crawling %s", seed_url)

            await asyncio.sleep(_DELAY_BETWEEN_REQUESTS)

    async with AsyncWebCrawler(config=browser_config) as crawler:
        tasks = [_crawl_seed(crawler, url) for url in urls]
        await asyncio.gather(*tasks)

    logger.info(
        "Crawling complete — %d HTML document(s), %d discovered PDF(s) from %d seed URL(s)",
        len(documents),
        len(discovered_pdfs),
        len(urls),
    )
    return CrawlResultBundle(documents=documents, discovered_pdfs=discovered_pdfs)


# ---------------------------------------------------------------------------
# Quick verification block
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )

    sample_urls = [
        "https://www.somaiya.edu",
        "https://kjsce.somaiya.edu",
    ]

    async def _main() -> None:
        docs, pdfs = await crawl_urls(sample_urls)
        print(f"\n{'='*60}")
        print(f"  Crawled {len(docs)} HTML document(s), discovered {len(pdfs)} PDF(s)")
        print(f"{'='*60}\n")
        for i, doc in enumerate(docs, 1):
            print(f"[{i}] {doc['title']}")
            print(f"    URL:     {doc['url']}")
            print(f"    Content: {doc['content'][:200]}...")
            print()

    asyncio.run(_main())
