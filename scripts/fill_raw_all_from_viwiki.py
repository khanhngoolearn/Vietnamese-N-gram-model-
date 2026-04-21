from __future__ import annotations

import bz2
import hashlib
import html
import re
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_PATH = DATA_DIR / "raw_all.txt"
DUMP_URL = "https://dumps.wikimedia.org/viwiki/latest/viwiki-latest-pages-articles-multistream.xml.bz2"
DUMP_PATH = DATA_DIR / "viwiki-latest-pages-articles-multistream.xml.bz2"
TARGET_BYTES = 1_000_000_000
MIN_CHARS = 500


def download_dump() -> None:
    """Download the Vietnamese Wikipedia dump if it is not present."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DUMP_PATH.exists() and DUMP_PATH.stat().st_size > 0:
        print(f"Using existing dump: {DUMP_PATH}")
        return

    print(f"Downloading: {DUMP_URL}")
    with urllib.request.urlopen(DUMP_URL) as response, DUMP_PATH.open("wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    print(f"Downloaded dump to: {DUMP_PATH}")


def load_existing_hashes() -> set[str]:
    """Load content hashes for lines already present in raw_all.txt."""
    hashes: set[str] = set()
    if not RAW_PATH.exists():
        return hashes

    with RAW_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                hashes.add(hashlib.sha1(text.encode("utf-8")).hexdigest())
    return hashes


def normalize_wiki_text(text: str) -> str:
    """Convert rough MediaWiki markup to plain Vietnamese text."""
    text = html.unescape(text)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    text = re.sub(r"<ref[^>/]*?>.*?</ref>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<ref[^>]*/>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)

    for _ in range(3):
        text = re.sub(r"\{\{[^{}]*\}\}", " ", text, flags=re.DOTALL)

    text = re.sub(r"\{\|.*?\|\}", " ", text, flags=re.DOTALL)
    text = re.sub(r"\[\[(?:Tập tin|File|Image|Category|Thể loại):[^\]]+\]\]", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\[(https?://[^\s\]]+)\s+([^\]]+)\]", r"\2", text)
    text = re.sub(r"\[(https?://[^\s\]]+)\]", " ", text)
    text = re.sub(r"\[\[([^|\]]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"={2,}\s*(.*?)\s*={2,}", r" \1 ", text)
    text = re.sub(r"''+", "", text)
    text = re.sub(r"\{\{|\}\}|\[\[|\]\]", " ", text)
    text = re.sub(r"\|", " ", text)
    text = re.sub(r"[*#;:]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_valid_article(text: str) -> bool:
    """Filter out very short or obviously low-value content."""
    if len(text) < MIN_CHARS:
        return False
    letters = sum(1 for char in text if char.isalpha())
    return letters >= 200


def iter_viwiki_articles():
    """Yield article text from namespace-0 pages in the dump."""
    namespace = "{http://www.mediawiki.org/xml/export-0.11/}"
    with bz2.open(DUMP_PATH, "rb") as handle:
        context = ET.iterparse(handle, events=("end",))
        for _, elem in context:
            if elem.tag != f"{namespace}page":
                continue

            title = elem.findtext(f"{namespace}title", default="")
            ns = elem.findtext(f"{namespace}ns", default="")
            redirect = elem.find(f"{namespace}redirect")
            text_node = elem.find(f"{namespace}revision/{namespace}text")
            raw_text = text_node.text if text_node is not None and text_node.text else ""

            if ns == "0" and redirect is None and raw_text:
                yield title, raw_text

            elem.clear()


def append_until_target() -> None:
    """Append unique Vietnamese Wikipedia article text until raw_all.txt reaches target size."""
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing_hashes = load_existing_hashes()
    added = 0

    with RAW_PATH.open("a", encoding="utf-8") as handle:
        for title, raw_text in iter_viwiki_articles():
            if RAW_PATH.stat().st_size >= TARGET_BYTES:
                break

            cleaned = normalize_wiki_text(raw_text)
            if not is_valid_article(cleaned):
                continue

            digest = hashlib.sha1(cleaned.encode("utf-8")).hexdigest()
            if digest in existing_hashes:
                continue

            handle.write(cleaned)
            handle.write("\n")
            existing_hashes.add(digest)
            added += 1

            if added % 1000 == 0:
                print(f"Added {added} articles | current size: {RAW_PATH.stat().st_size} bytes")

    print(f"Done. Added {added} unique articles.")
    print(f"Final size: {RAW_PATH.stat().st_size} bytes")


def main() -> None:
    download_dump()
    append_until_target()


if __name__ == "__main__":
    main()
