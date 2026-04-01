from sklearn.metrics.pairwise import cosine_similarity
import requests
from bs4 import BeautifulSoup
import numpy as np
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from tavily import TavilyClient
import os
import time
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

embedder = NVIDIAEmbeddings()

# ── Domains to always block ───────────────────────────────────────────────────
BLOCKED_DOMAINS = [
    # Chinese / Korean / Asian social & Q&A
    "zhihu.com", "weibo.com", "baidu.com", "sina.com", "163.com",
    "sohu.com", "qq.com", "naver.com", "daum.net", "namu.wiki",
    "bilibili.com", "douban.com", "tieba.baidu.com",
    # Western social / non-academic
    "quora.com", "reddit.com", "twitter.com", "x.com", "facebook.com",
    "instagram.com", "youtube.com", "tiktok.com", "pinterest.com",
    "linkedin.com", "tumblr.com", "medium.com",
    # News / misc
    "wikipedia.org", "wikihow.com", "wikibooks.org",
    "amazon.com", "ebay.com", "etsy.com",
]

def _is_blocked(url: str) -> bool:
    return any(domain in url.lower() for domain in BLOCKED_DOMAINS)

def _is_english_url(url: str) -> bool:
    """Heuristic: reject URLs with obvious non-English TLDs or path patterns."""
    non_english_tlds = [".cn", ".kr", ".jp", ".ru", ".de", ".fr", ".es",
                        ".it", ".nl", ".pl", ".pt", ".ar", ".br"]
    # allow .br only for academic domains
    for tld in non_english_tlds:
        if tld in url.lower():
            return False
    return True

# ── Priority domains (ordered by academic weight) ────────────────────────────
PRIORITY_DOMAINS = [
    "arxiv.org",
    "scholar.google.com",
    "semanticscholar.org",
    "pubmed.ncbi.nlm.nih.gov",
    "ncbi.nlm.nih.gov",
    "researchgate.net",
    "sciencedirect.com",
    "springer.com",
    "ieeexplore.ieee.org",
    "jstor.org",
    "tandfonline.com",
    "wiley.com",
    "nature.com",
    "science.org",
    "acm.org",
    "nih.gov",
    "who.int",
    "cdc.gov",
    "frontiersin.org",
    "mdpi.com",
    "plos.org",
    "bmj.com",
    "thelancet.com",
    "nejm.org",
]

def _domain_priority(url: str) -> int:
    for i, domain in enumerate(PRIORITY_DOMAINS):
        if domain in url:
            return i
    return len(PRIORITY_DOMAINS)


def _tavily_search(query: str, max_results: int = 5,
                   search_type: str = "search") -> list:
    """
    Run a Tavily search — returns English, high-quality results by default.
    search_type: "search" (general) or "news"
    Returns list of URL strings, never raises.
    """
    try:
        client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        response = client.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",   # deep search for better academic results
            include_domains=[],        # no restriction — rely on our priority sorting
            exclude_domains=BLOCKED_DOMAINS,
        )
        return [r.get("url", "") for r in response.get("results", []) if r.get("url")]
    except Exception as e:
        print(f"  ⚠️ Tavily search failed for '{query[:50]}': {e}")
        return []


def search_urls(topic, max_results=15):
    """
    Three-pass URL collection:
      Pass 1 — Direct academic domain queries (arxiv, IEEE, PubMed…)
      Pass 2 — General academic search terms in English
      Pass 3 — Plain topic search in English to fill remaining slots
    All results are deduplicated, blocked-domain filtered, English-only filtered,
    and sorted so priority academic domains come first.
    """
    seen = set()
    urls = []

    def _add(href):
        if (href
                and href not in seen
                and not _is_blocked(href)
                and _is_english_url(href)
                and href.startswith("http")):
            seen.add(href)
            urls.append(href)

    # ── Pass 1: targeted academic domain queries ──────────────────────────────
    academic_queries = [
        f"{topic} filetype:pdf arxiv",
        f"{topic} IEEE Xplore journal",
        f"{topic} PubMed clinical study",
        f"{topic} ResearchGate full text",
        f"{topic} Springer academic paper",
        f"{topic} Semantic Scholar research",
        f"{topic} Frontiers journal open access",
        f"{topic} MDPI article research",
        f"{topic} ScienceDirect journal",
        f"{topic} PLOS ONE study",
    ]

    print(f"🔎 Pass 1: querying {len(academic_queries)} academic sources...")
    for query in academic_queries:
        hrefs = _tavily_search(query, max_results=4)
        for h in hrefs:
            _add(h)
        time.sleep(0.4)

    # ── Pass 2: broader academic English search ───────────────────────────────
    broad_queries = [
        f"{topic} research paper english",
        f"{topic} academic article review",
        f"{topic} systematic review study",
    ]

    print(f"🔎 Pass 2: {len(broad_queries)} broad academic queries...")
    for query in broad_queries:
        hrefs = _tavily_search(query, max_results=5)
        for h in hrefs:
            _add(h)
        time.sleep(0.4)

    # ── Pass 3: plain topic fill ──────────────────────────────────────────────
    remaining = max(0, max_results + 5 - len(urls))
    if remaining > 0:
        print(f"🔎 Pass 3: general fill ({remaining} slots remaining)...")
        hrefs = _tavily_search(topic, max_results=remaining + 10)
        for h in hrefs:
            _add(h)

    # ── Sort by academic priority ─────────────────────────────────────────────
    urls.sort(key=_domain_priority)

    priority_count = sum(1 for u in urls if _domain_priority(u) < len(PRIORITY_DOMAINS))
    general_count  = len(urls) - priority_count
    print(f"🔗 URLs collected: {len(urls)} total — "
          f"✅ {priority_count} academic, 🌐 {general_count} general")

    return urls[:max_results + 5]   # return a few extra for scrape failures


def _scrape_single(url: str, topic: str, topic_embedding, embedder) -> dict | None:
    """
    Scrape a single URL. Returns a doc dict or None if failed/irrelevant.
    """
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/122.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "en-US,en;q=0.9",
        }
        response = requests.get(url, headers=headers, timeout=12)

        # Check content-type — skip binary, non-HTML
        ct = response.headers.get("content-type", "")
        if "html" not in ct and "text" not in ct:
            return None

        soup = BeautifulSoup(response.text, "html.parser")
        title = soup.title.text.strip() if soup.title else "Unknown Title"

        # ── Language checks ────────────────────────────────────────────────────
        html_tag  = soup.find("html")
        lang_attr = (html_tag.get("lang", "") if html_tag else "").lower()

        # If lang is explicitly set and not English → skip
        if lang_attr and not lang_attr.startswith("en"):
            print(f"  🌐 Non-English lang='{lang_attr}': {url[:60]}")
            return None

        # CJK character check on title and first 500 chars of body text
        body_sample = soup.get_text()[:500]
        cjk_pattern = re.compile(r'[\u4e00-\u9fff\uac00-\ud7af\u3040-\u30ff]')
        if cjk_pattern.search(title) or cjk_pattern.search(body_sample):
            print(f"  🌐 CJK characters detected, skipping: {url[:60]}")
            return None

        # ── Extract text blocks ────────────────────────────────────────────────
        # Only <p> tags for now — div/section caused too many nav/footer fragments
        paragraphs_raw = []
        seen_texts = set()
        for tag in soup.find_all("p"):
            text = tag.get_text(" ", strip=True)
            # Min length, no duplicates, skip nav/cookie/footer boilerplate
            if (len(text) >= 80
                    and text not in seen_texts
                    and not re.search(
                        r'cookie|privacy policy|terms of use|all rights reserved'
                        r'|subscribe|newsletter|javascript|click here',
                        text, re.IGNORECASE
                    )):
                seen_texts.add(text)
                paragraphs_raw.append(text)

        if not paragraphs_raw:
            return None

        # ── Relevance filtering via cosine similarity ──────────────────────────
        relevant = []
        for text in paragraphs_raw:
            try:
                para_emb = embedder.embed_query(text)
                sim = cosine_similarity([topic_embedding], [para_emb])[0][0]
                if sim > 0.28:
                    relevant.append({"text": text, "similarity": float(sim)})
            except Exception:
                continue

        if not relevant:
            return None

        relevant.sort(key=lambda x: x["similarity"], reverse=True)

        return {
            "title": title,
            "url": url,
            "content": [p["text"] for p in relevant[:30]]  # cap per-page
        }

    except Exception as e:
        print(f"  ❌ Scrape error ({url[:60]}): {e}")
        return None


def scrape_relevant_paragraphs(url: str, topic: str, embedder) -> dict | None:
    """
    Public scraping interface — single URL.
    Pre-checks blocked/non-English before attempting full scrape.
    """
    if _is_blocked(url) or not _is_english_url(url):
        print(f"  🚫 Blocked/non-English URL skipped: {url[:60]}")
        return None

    topic_embedding = embedder.embed_query(topic)
    return _scrape_single(url, topic, topic_embedding, embedder)


def scrape_urls_parallel(urls: list, topic: str, embedder,
                         target: int = 10, max_workers: int = 5) -> list:
    """
    Scrape multiple URLs in parallel, stopping once `target` successful
    docs are collected.  Returns list of doc dicts.
    """
    # Pre-filter before even trying
    clean_urls = [u for u in urls
                  if not _is_blocked(u) and _is_english_url(u)]

    print(f"🕷️  Parallel scraping: {len(clean_urls)} candidate URLs "
          f"(target {target} docs, {max_workers} workers)")

    topic_embedding = embedder.embed_query(topic)
    docs = []
    attempted = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_scrape_single, url, topic, topic_embedding, embedder): url
            for url in clean_urls
        }

        for future in as_completed(futures):
            attempted += 1
            url = futures[future]
            try:
                result = future.result()
                if result:
                    docs.append(result)
                    print(f"  ✅ [{len(docs)}/{target}] Scraped: {url[:70]}")
                    if len(docs) >= target:
                        # Cancel remaining futures
                        for f in futures:
                            f.cancel()
                        break
                else:
                    print(f"  ⚠️  No content: {url[:70]}")
            except Exception as e:
                print(f"  ❌ Future error ({url[:60]}): {e}")

    print(f"📄 Scraping done: {len(docs)} docs from {attempted} attempts")
    return docs
