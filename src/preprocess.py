from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path
from typing import Iterable, List

if __package__ in {None, ""}:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config
from src.utils import ensure_parent_dir, setup_logging

LOGGER = logging.getLogger(__name__)

QUOTE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\xa0": " ",
    }
)


def normalize_text(text: str) -> str:
    """Normalize raw article text before sentence splitting."""
    text = unicodedata.normalize("NFKC", text).translate(QUOTE_TRANSLATION).lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,;:.!?])", r"\1", text)
    return text.strip()


def clean_article(article: str) -> str:
    """Remove common scraper artifacts while preserving sentence punctuation."""
    article = normalize_text(article)
    article = re.sub(r"\b(theo [^)]+?\)|ảnh[:,]?\s*[^.?!]+|video[:,]?\s*[^.?!]+)\b", " ", article)
    article = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", " ", article)
    article = re.sub(r"https?://\S+", " ", article)
    article = re.sub(r"\s+", " ", article)
    return article.strip()


def load_articles(path: Path) -> List[str]:
    """Load one raw article per line, skipping empty rows."""
    with path.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def preprocess_articles(articles: Iterable[str]) -> List[str]:
    """Normalize and filter a list of raw articles."""
    cleaned = [clean_article(article) for article in articles]
    return [article for article in cleaned if article]


def save_preprocessed_text(articles: Iterable[str], destination: Path) -> None:
    """Persist cleaned articles one per line."""
    ensure_parent_dir(destination)
    with destination.open("w", encoding="utf-8") as handle:
        for article in articles:
            handle.write(article)
            handle.write("\n")


def run() -> Path:
    """Run preprocessing from configured input to configured output."""
    config = get_config()
    setup_logging(config.logging)

    raw_path = config.paths.raw_corpus_path
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw corpus file not found: {raw_path}")

    LOGGER.info("Loading raw corpus from %s", raw_path)
    articles = load_articles(raw_path)
    cleaned = preprocess_articles(articles)
    save_preprocessed_text(cleaned, config.paths.preprocessed_corpus_path)
    LOGGER.info("Saved %s cleaned articles to %s", len(cleaned), config.paths.preprocessed_corpus_path)
    return config.paths.preprocessed_corpus_path


if __name__ == "__main__":
    run()
