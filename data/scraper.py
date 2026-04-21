from __future__ import annotations

import hashlib
import logging
import sqlite3
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config
from src.preprocess import clean_article
from src.utils import ensure_parent_dir, setup_logging

LOGGER = logging.getLogger(__name__)

SOURCES: Dict[str, List[str]] = {
    "VnExpress": [
        "https://vnexpress.net/rss/tin-moi-nhat.rss",
        "https://vnexpress.net/rss/thoi-su.rss",
        "https://vnexpress.net/rss/the-gioi.rss",
        "https://vnexpress.net/rss/kinh-doanh.rss",
        "https://vnexpress.net/rss/giai-tri.rss",
        "https://vnexpress.net/rss/the-thao.rss",
    ],
    "TuoiTre": [
        "https://tuoitre.vn/rss/tin-moi-nhat.rss",
        "https://tuoitre.vn/rss/thoi-su.rss",
        "https://tuoitre.vn/rss/the-gioi.rss",
        "https://tuoitre.vn/rss/kinh-doanh.rss",
        "https://tuoitre.vn/rss/giai-tri.rss",
    ],
    "VietnamNet": [
        "https://vietnamnet.vn/rss/index.rss",
        "https://vietnamnet.vn/chinhtri/index.rss",
        "https://vietnamnet.vn/kinhte/index.rss",
        "https://vietnamnet.vn/thegioi/index.rss",
    ],
}


def build_session() -> requests.Session:
    """Build a resilient HTTP session."""
    config = get_config()
    session = requests.Session()
    retries = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("http://", HTTPAdapter(max_retries=retries))
    session.mount("https://", HTTPAdapter(max_retries=retries))
    session.headers.update({"User-Agent": config.scraper.user_agent})
    return session


def init_db(path: Path) -> sqlite3.Connection:
    """Initialize the scraper cache database."""
    ensure_parent_dir(path)
    connection = sqlite3.connect(path)
    cursor = connection.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS articles (
            url_hash TEXT PRIMARY KEY,
            url TEXT NOT NULL,
            source TEXT NOT NULL,
            content TEXT NOT NULL,
            scraped_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS seen_urls (
            url TEXT PRIMARY KEY
        )
        """
    )
    connection.commit()
    return connection


def hash_url(url: str) -> str:
    """Hash a URL for deduplicated article storage."""
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def is_seen(connection: sqlite3.Connection, url: str) -> bool:
    """Return whether a URL has already been processed."""
    cursor = connection.cursor()
    cursor.execute("SELECT 1 FROM seen_urls WHERE url = ?", (url,))
    return cursor.fetchone() is not None


def mark_seen(connection: sqlite3.Connection, url: str) -> None:
    """Mark a URL as seen."""
    connection.execute("INSERT OR IGNORE INTO seen_urls (url) VALUES (?)", (url,))
    connection.commit()


def save_article(connection: sqlite3.Connection, output_path: Path, source: str, url: str, content: str) -> None:
    """Persist an article to SQLite and the raw corpus file."""
    cleaned = clean_article(content)
    if not cleaned:
        return

    connection.execute(
        """
        INSERT OR REPLACE INTO articles (url_hash, url, source, content)
        VALUES (?, ?, ?, ?)
        """,
        (hash_url(url), url, source, cleaned),
    )
    connection.commit()

    ensure_parent_dir(output_path)
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(cleaned)
        handle.write("\n")


def get_links_from_rss(session: requests.Session, rss_url: str, timeout_seconds: int) -> List[str]:
    """Fetch article links from an RSS feed."""
    try:
        response = session.get(rss_url, timeout=timeout_seconds)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        links: List[str] = []
        for item in root.findall(".//item"):
            link = item.findtext("link", default="").strip()
            if link.startswith("http"):
                links.append(link)
        return links
    except Exception as exc:
        LOGGER.warning("Failed to read RSS %s: %s", rss_url, exc)
        return []


def extract_paragraphs(soup: BeautifulSoup, selectors: Iterable[str]) -> List[str]:
    """Collect paragraphs from the first selector that matches."""
    for selector in selectors:
        content = soup.select_one(selector)
        if content:
            return [paragraph.get_text(" ", strip=True) for paragraph in content.find_all("p")]
    return []


def scrape_content(session: requests.Session, url: str, source: str, timeout_seconds: int) -> Optional[str]:
    """Scrape article body text using source-specific selectors."""
    selectors = {
        "VnExpress": ["article.fck_detail", "section.sidebar_1"],
        "TuoiTre": ["div.detail-content", "div#main-detail-body"],
        "VietnamNet": ["div.maincontent", "div.content-detail"],
    }
    try:
        response = session.get(url, timeout=timeout_seconds)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        paragraphs = extract_paragraphs(soup, selectors.get(source, []))
        text = " ".join(paragraph for paragraph in paragraphs if len(paragraph) > 30)
        return text or None
    except Exception as exc:
        LOGGER.warning("Failed to scrape %s: %s", url, exc)
        return None


def main() -> None:
    """Run the RSS scraper and append new articles to the raw corpus."""
    config = get_config()
    setup_logging(config.logging)

    connection = init_db(config.paths.scraper_cache_path)
    session = build_session()
    total_new = 0

    for source, rss_urls in SOURCES.items():
        LOGGER.info("Processing source: %s", source)
        links = set()
        for rss_url in rss_urls:
            links.update(get_links_from_rss(session, rss_url, config.scraper.timeout_seconds))
            time.sleep(config.scraper.request_delay_seconds)

        for url in sorted(links):
            if is_seen(connection, url):
                continue

            content = scrape_content(session, url, source, config.scraper.timeout_seconds)
            if content and len(content) >= config.scraper.min_article_length:
                save_article(connection, config.paths.raw_corpus_path, source, url, content)
                total_new += 1
            mark_seen(connection, url)
            time.sleep(config.scraper.request_delay_seconds)

    connection.close()
    LOGGER.info("Scraping complete. Added %s new articles to %s", total_new, config.paths.raw_corpus_path)


if __name__ == "__main__":
    main()
