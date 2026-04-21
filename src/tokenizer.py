from __future__ import annotations

import logging
import math
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set, Tuple

if __package__ in {None, ""}:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config
from src.utils import ensure_parent_dir, load_pickle, save_pickle, setup_logging

LOGGER = logging.getLogger(__name__)

try:
    from underthesea import word_tokenize as _word_tokenize

    HAS_UNDERTHESEA = True
except Exception:
    _word_tokenize = None
    HAS_UNDERTHESEA = False

ABBREVIATION_PATTERN = re.compile(r"\b(tp|ths|ths\.bs|pgs|gs|mr|mrs|dr|ts)\.", flags=re.IGNORECASE)
DECIMAL_PATTERN = re.compile(r"(?<=\d)\.(?=\d)")
ELLIPSIS_PATTERN = re.compile(r"\.\.\.")
Phrase = Tuple[str, ...]
_PHRASE_LEXICON_CACHE: Optional[Set[Phrase]] = None


def _protect_boundaries(text: str) -> str:
    text = ELLIPSIS_PATTERN.sub("<ellipsis>", text)
    text = DECIMAL_PATTERN.sub("<dot>", text)
    text = ABBREVIATION_PATTERN.sub(lambda match: match.group(0).replace(".", "<abbr>"), text)
    return text


def _restore_boundaries(text: str) -> str:
    return text.replace("<ellipsis>", "...").replace("<dot>", ".").replace("<abbr>", ".")


def split_sentences(text: str) -> List[str]:
    """Split text into sentences with basic protection for decimals and abbreviations."""
    protected = _protect_boundaries(text)
    chunks = re.split(r"(?<=[.!?])\s+", protected)
    sentences = [_restore_boundaries(chunk).strip() for chunk in chunks]
    return [sentence for sentence in sentences if sentence]


def normalize_token(token: str, number_token: str) -> Optional[str]:
    """Normalize a single token for n-gram training."""
    token = token.strip()
    if not token:
        return None
    if any(char.isdigit() for char in token):
        return number_token

    token = token.strip("\"'â€œâ€â€˜â€™.,:;!?()[]{}<>")
    token = token.replace("-", "_").replace("/", "_")
    token = re.sub(r"[^\w_]", "", token, flags=re.UNICODE)
    token = re.sub(r"_+", "_", token).strip("_")
    if not token:
        return None
    return token


def _base_segment(sentence: str) -> List[str]:
    if HAS_UNDERTHESEA:
        segmented = _word_tokenize(sentence, format="text")
    else:
        segmented = re.sub(r"([,;:.!?()\"'])", r" \1 ", sentence)
    return segmented.split()


def _is_mergeable(token: str) -> bool:
    if not token or token.startswith("<") or token.endswith(">"):
        return False
    if "_" in token:
        return False
    return token.isalpha()


def _score_bigram(freq: int, left_count: int, right_count: int, total_tokens: int) -> float:
    return math.log2((freq * total_tokens) / max(1, left_count * right_count))


def mine_phrase_lexicon(
    sentences: Sequence[Sequence[str]],
    min_bigram_freq: int,
    min_trigram_freq: int,
    min_pmi: float,
    min_dice: float,
) -> Set[Phrase]:
    """Learn common Vietnamese multi-syllable compounds from tokenized syllable sequences."""
    unigram_counts: Counter[str] = Counter()
    bigram_counts: Counter[Phrase] = Counter()
    trigram_counts: Counter[Phrase] = Counter()

    for sentence in sentences:
        unigram_counts.update(sentence)
        for index in range(len(sentence) - 1):
            bigram_counts[(sentence[index], sentence[index + 1])] += 1
        for index in range(len(sentence) - 2):
            trigram_counts[(sentence[index], sentence[index + 1], sentence[index + 2])] += 1

    total_tokens = sum(unigram_counts.values())
    bigram_candidates: Set[Phrase] = set()
    trigram_candidates: Set[Phrase] = set()

    for phrase, freq in bigram_counts.items():
        left, right = phrase
        if freq < min_bigram_freq:
            continue
        if not (_is_mergeable(left) and _is_mergeable(right)):
            continue
        score = _score_bigram(freq, unigram_counts[left], unigram_counts[right], total_tokens)
        dice = (2 * freq) / max(1, unigram_counts[left] + unigram_counts[right])
        if score >= min_pmi or dice >= min_dice:
            bigram_candidates.add(phrase)

    for phrase, freq in trigram_counts.items():
        if freq < min_trigram_freq:
            continue
        first, second, third = phrase
        if not (_is_mergeable(first) and _is_mergeable(second) and _is_mergeable(third)):
            continue
        if (first, second) not in bigram_candidates or (second, third) not in bigram_candidates:
            continue
        left_score = _score_bigram(
            bigram_counts[(first, second)],
            unigram_counts[first],
            unigram_counts[second],
            total_tokens,
        )
        right_score = _score_bigram(
            bigram_counts[(second, third)],
            unigram_counts[second],
            unigram_counts[third],
            total_tokens,
        )
        left_dice = (2 * bigram_counts[(first, second)]) / max(1, unigram_counts[first] + unigram_counts[second])
        right_dice = (2 * bigram_counts[(second, third)]) / max(1, unigram_counts[second] + unigram_counts[third])
        if min(left_score, right_score) >= min_pmi - 0.5 or min(left_dice, right_dice) >= min_dice:
            trigram_candidates.add(phrase)

    return bigram_candidates | trigram_candidates


def merge_phrases(tokens: Sequence[str], phrase_lexicon: Set[Phrase]) -> List[str]:
    """Greedily merge 3-syllable then 2-syllable phrases using the learned lexicon."""
    merged: List[str] = []
    index = 0
    while index < len(tokens):
        trigram = tuple(tokens[index : index + 3])
        bigram = tuple(tokens[index : index + 2])
        next_bigram = tuple(tokens[index + 2 : index + 4])
        if (
            len(trigram) == 3
            and trigram in phrase_lexicon
            and bigram in phrase_lexicon
            and len(next_bigram) == 2
            and next_bigram in phrase_lexicon
        ):
            merged.append("_".join(bigram))
            index += 2
        elif len(trigram) == 3 and trigram in phrase_lexicon:
            merged.append("_".join(trigram))
            index += 3
        elif len(bigram) == 2 and bigram in phrase_lexicon:
            merged.append("_".join(bigram))
            index += 2
        else:
            merged.append(tokens[index])
            index += 1
    return merged


def load_phrase_lexicon() -> Set[Phrase]:
    """Load the saved phrase lexicon if available."""
    global _PHRASE_LEXICON_CACHE
    if _PHRASE_LEXICON_CACHE is not None:
        return _PHRASE_LEXICON_CACHE

    config = get_config()
    path = config.paths.phrase_lexicon_path
    if path.exists():
        _PHRASE_LEXICON_CACHE = load_pickle(path)
    else:
        _PHRASE_LEXICON_CACHE = set()
    return _PHRASE_LEXICON_CACHE


def tokenize_sentence(sentence: str, number_token: str, phrase_lexicon: Optional[Set[Phrase]] = None) -> List[str]:
    """Tokenize and normalize a single sentence."""
    base_tokens = []
    for raw_token in _base_segment(sentence):
        normalized = normalize_token(raw_token, number_token=number_token)
        if normalized:
            base_tokens.append(normalized)

    lexicon = phrase_lexicon if phrase_lexicon is not None else load_phrase_lexicon()
    if lexicon:
        return merge_phrases(base_tokens, lexicon)
    return base_tokens


def tokenize_sentences(
    sentences: Iterable[str],
    number_token: str,
    min_tokens: int,
    phrase_lexicon: Optional[Set[Phrase]] = None,
) -> List[List[str]]:
    """Tokenize sentences and drop very short or empty results."""
    tokenized: List[List[str]] = []
    for sentence in sentences:
        tokens = tokenize_sentence(sentence, number_token=number_token, phrase_lexicon=phrase_lexicon)
        if len(tokens) >= min_tokens:
            tokenized.append(tokens)
    return tokenized


def save_tokenized_sentences(sentences: List[List[str]], destination: Path) -> None:
    """Persist tokenized sentences to pickle."""
    ensure_parent_dir(destination)
    with destination.open("wb") as handle:
        pickle.dump(sentences, handle, protocol=pickle.HIGHEST_PROTOCOL)


def run() -> Path:
    """Tokenize the preprocessed corpus into sentence token lists."""
    config = get_config()
    setup_logging(config.logging)

    source = config.paths.preprocessed_corpus_path
    if not source.exists():
        raise FileNotFoundError(f"Preprocessed corpus file not found: {source}")

    if not HAS_UNDERTHESEA:
        LOGGER.warning("Underthesea is unavailable; using regex fallback tokenization.")

    LOGGER.info("Loading preprocessed corpus from %s", source)
    with source.open("r", encoding="utf-8") as handle:
        text = handle.read()

    sentences = split_sentences(text)
    base_tokenized = tokenize_sentences(
        sentences,
        number_token=config.data.number_token,
        min_tokens=config.data.min_sentence_tokens,
        phrase_lexicon=set(),
    )
    phrase_lexicon = mine_phrase_lexicon(
        base_tokenized,
        min_bigram_freq=config.data.collocation_min_bigram_freq,
        min_trigram_freq=config.data.collocation_min_trigram_freq,
        min_pmi=config.data.collocation_min_pmi,
        min_dice=config.data.collocation_min_dice,
    )
    save_pickle(phrase_lexicon, config.paths.phrase_lexicon_path)

    global _PHRASE_LEXICON_CACHE
    _PHRASE_LEXICON_CACHE = phrase_lexicon

    tokenized = [merge_phrases(sentence, phrase_lexicon) for sentence in base_tokenized]
    tokenized = [sentence for sentence in tokenized if len(sentence) >= config.data.min_sentence_tokens]
    save_tokenized_sentences(tokenized, config.paths.tokenized_sentences_path)
    LOGGER.info("Saved %s tokenized sentences to %s", len(tokenized), config.paths.tokenized_sentences_path)
    LOGGER.info("Learned %s multi-syllable phrases", len(phrase_lexicon))
    return config.paths.tokenized_sentences_path


if __name__ == "__main__":
    run()
