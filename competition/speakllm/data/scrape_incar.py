#!/usr/bin/env python3
# ruff: noqa: T201
"""Scrape public in-car reference pages with Firecrawl for SpeakLLM v2.

A site from incar_sources.json is used only when its policy page, scraped first,
contains the quoted reuse statement. A page is kept only under an approved site,
with at least 800 characters, and with no copyright mark and no "tesla".
Pages are split into train and held-out eval per topic by the SHA-1 of the URL:
the first 20 % of each topic's pages (at least 3) go to eval. Stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[3]
SOURCES = HERE / "incar_sources.json"
CACHE = REPO / "data" / "speakllm-v2" / "pages"
MANIFEST = REPO / "competition" / "speakllm" / "results" / "v2" / "data" / "pages_manifest.json"
API = "https://api.firecrawl.dev/v2"
MIN_CHARS = 800
EVAL_SHARE = 0.2
MIN_EVAL = 3
TOPICS = ("charging", "navigation", "climate", "owner_manual")
_BLOCK = re.compile(r"©|&copy;|all rights reserved|\btesla\b", re.IGNORECASE)
_SKIP_URL = re.compile(r"\.(pdf|xlsx?|docx?|pptx?|zip|csv|jpe?g|png)(\?|$)|/es/|#", re.IGNORECASE)


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def norm(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("\u2019", "'"))
    return re.sub(r"\s+", " ", cleaned).strip()


def clean_markdown(markdown: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", markdown)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def under_site(url: str, site: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host == site or host.endswith("." + site)


def page_reason(url: str, sites: list[str], text: str) -> str | None:
    """Why a page is dropped, or None when it is kept."""
    if not any(under_site(url, site) for site in sites):
        return "off_allowlist"
    if _SKIP_URL.search(url):
        return "not_html"
    if _BLOCK.search(text) or "tesla" in url.lower():
        return "copyright_or_brand"
    if len(text) < MIN_CHARS:
        return "too_short"
    return None


def split_pages(pages: list[dict]) -> None:
    """Set page["split"] in place: per topic, the lowest SHA-1 URLs go to eval."""
    for topic in TOPICS:
        group = sorted((page for page in pages if page["topic"] == topic), key=lambda page: sha1(page["url"]))
        n_eval = max(MIN_EVAL, math.ceil(EVAL_SHARE * len(group))) if group else 0
        for index, page in enumerate(group):
            page["split"] = "eval" if index < n_eval else "train"


def _post(endpoint: str, payload: dict, key: str, attempts: int = 3) -> dict:
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(attempts):
        request = urllib.request.Request(
            f"{API}/{endpoint}",
            data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == attempts - 1:
                return {"success": False, "error": str(error)}
            time.sleep(3 * (attempt + 1))
    return {"success": False, "error": "unreachable"}


def scrape(url: str, key: str, cache: Path) -> dict:
    path = cache / f"{sha1(url)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    reply = _post("scrape", {"url": url, "formats": ["markdown"], "onlyMainContent": True}, key)
    data = reply.get("data") or {}
    meta = data.get("metadata") or {}
    record = {
        "url": url,
        "status": meta.get("statusCode"),
        "title": meta.get("title") or "",
        "markdown": data.get("markdown") or "",
        "error": reply.get("error"),
        "credits": meta.get("creditsUsed", 1),
    }
    if reply.get("success"):
        cache.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    return record


def site_map(site: str, search: str, key: str, cache: Path, limit: int = 60) -> list[str]:
    path = cache / f"map-{sha1(site + '|' + search)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    reply = _post("map", {"url": f"https://{site}", "search": search, "limit": limit}, key)
    links = [link.get("url") for link in reply.get("links") or [] if link.get("url")]
    if reply.get("success"):
        cache.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(links), encoding="utf-8")
    return links


def approve_sites(config: dict, key: str, cache: Path) -> list[dict]:
    checked = []
    for entry in config["sites"]:
        record = scrape(entry["policy_url"], key, cache)
        found = norm(entry["policy_statement"]) in norm(clean_markdown(record["markdown"]))
        checked.append(
            {
                "site": entry["site"],
                "operator": entry["operator"],
                "policy_url": entry["policy_url"],
                "policy_status": record["status"],
                "license": entry["license"],
                "policy_statement": entry["policy_statement"],
                "statement_found": found,
            }
        )
        print(f"policy {entry['site']}: status={record['status']} statement_found={found}", flush=True)
    return checked


def collect(config: dict, approved: set[str], key: str, cache: Path) -> tuple[list[dict], dict]:
    sites = sorted(approved)
    exclude = re.compile(config["exclude"]) if config.get("exclude") else None
    pages: list[dict] = []
    seen: set[str] = set()
    dropped: dict[str, int] = {}
    for entry in config["sites"]:
        if entry["site"] not in approved:
            continue
        for query in entry["queries"]:
            include = re.compile(query["include"])
            candidates = [url.split("#")[0].rstrip("/") for url in query.get("seeds", [])]
            if query.get("search"):
                candidates += [
                    url.split("#")[0].rstrip("/") for url in site_map(entry["site"], query["search"], key, cache)
                ]
            kept = 0
            for url in candidates:
                if kept >= query["limit"]:
                    break
                if url in seen or not include.search(url) or _SKIP_URL.search(url):
                    continue
                if exclude is not None and exclude.search(url):
                    dropped["off_topic"] = dropped.get("off_topic", 0) + 1
                    continue
                seen.add(url)
                record = scrape(url, key, cache)
                text = clean_markdown(record["markdown"])
                reason = "http_" + str(record["status"]) if record["status"] != 200 else page_reason(url, sites, text)
                if reason is not None:
                    dropped[reason] = dropped.get(reason, 0) + 1
                    continue
                pages.append(
                    {
                        "url": url,
                        "site": entry["site"],
                        "topic": query["topic"],
                        "license": entry["license"],
                        "title": record["title"],
                        "sha1": sha1(url),
                        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                        "characters": len(text),
                    }
                )
                kept += 1
            print(f"{entry['site']} {query['topic']} '{query['search']}': kept {kept}", flush=True)
    split_pages(pages)
    return pages, dropped


def load_page_text(url: str, cache: Path = CACHE) -> str:
    record = json.loads((cache / f"{sha1(url)}.json").read_text(encoding="utf-8"))
    return clean_markdown(record["markdown"])


def fixture() -> None:
    sites = ["www.energy.gov", "www.nhtsa.gov"]
    body = "Level 2 chargers add about 25 miles of range per hour of charging. " * 20
    assert page_reason("https://www.energy.gov/a", sites, body) is None
    assert page_reason("https://example.com/a", sites, body) == "off_allowlist"
    assert page_reason("https://evil.energy.gov.example.com/a", sites, body) == "off_allowlist"
    assert page_reason("https://www.energy.gov/a", sites, body + " © 2024 Acme") == "copyright_or_brand"
    assert page_reason("https://www.energy.gov/a", sites, body + " All Rights Reserved.") == "copyright_or_brand"
    assert page_reason("https://www.energy.gov/a", sites, body + " a Tesla Supercharger") == "copyright_or_brand"
    assert page_reason("https://www.energy.gov/a", sites, body[:500]) == "too_short"
    assert page_reason("https://www.energy.gov/a.pdf", sites, body) == "not_html"
    assert clean_markdown("see [the map](https://x.gov/m) ![i](https://x.gov/i.png)") == "see the map"
    pages = [{"url": f"https://www.energy.gov/{topic}/{n}", "topic": topic} for topic in TOPICS for n in range(20)]
    split_pages(pages)
    for topic in TOPICS:
        group = [page for page in pages if page["topic"] == topic]
        n_eval = sum(page["split"] == "eval" for page in group)
        assert n_eval == 4, (topic, n_eval)
    few = [{"url": f"https://www.nhtsa.gov/f/{n}", "topic": "navigation"} for n in range(5)]
    split_pages(few)
    assert sum(page["split"] == "eval" for page in few) == 3
    again = [{"url": page["url"], "topic": page["topic"]} for page in pages]
    split_pages(again)
    assert [page["split"] for page in again] == [page["split"] for page in pages]
    print("scrape_incar fixture ok", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    if args.fixture:
        fixture()
        return
    key = os.environ.get("FIRECRAWL_API_KEY")
    if not key:
        raise SystemExit("FIRECRAWL_API_KEY is not set")
    config = json.loads(args.sources.read_text(encoding="utf-8"))
    checked = approve_sites(config, key, args.cache)
    approved = {site["site"] for site in checked if site["statement_found"]}
    pages, dropped = collect(config, approved, key, args.cache)
    counts = {
        topic: {
            split: sum(page["topic"] == topic and page["split"] == split for page in pages)
            for split in ("train", "eval")
        }
        for topic in TOPICS
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "split_rule": "per topic, sort pages by sha1(url); the first max(3, ceil(0.2 n)) go to eval",
        "filters": "approved site only; status 200; >= 800 characters; no ©, 'all rights reserved' or 'tesla'",
        "sites": checked,
        "counts": counts,
        "dropped": dropped,
        "pages": sorted(pages, key=lambda page: (page["topic"], page["split"], page["url"])),
    }
    args.manifest.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"pages={len(pages)} counts={counts} dropped={dropped}", flush=True)
    print(f"wrote {args.manifest}", flush=True)


if __name__ == "__main__":
    main()
