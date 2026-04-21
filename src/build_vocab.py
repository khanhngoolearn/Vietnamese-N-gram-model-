from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Sequence, Set

if __package__ in {None, ""}:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config
from src.utils import load_pickle, save_pickle, setup_logging

LOGGER = logging.getLogger(__name__)


def build_vocab(tokenized_sentences: Iterable[Sequence[str]], min_count: int, unk_token: str) -> Set[str]:
    """Build a vocabulary from tokenized sentences."""
    counts: Counter[str] = Counter()
    for sentence in tokenized_sentences:
        counts.update(sentence)
    vocab = {token for token, count in counts.items() if count >= min_count}
    vocab.add(unk_token)
    return vocab


def replace_oov(sentence: Sequence[str], vocab: Set[str], unk_token: str) -> List[str]:
    """Replace tokens that are not in the vocabulary."""
    return [token if token in vocab else unk_token for token in sentence]


def run() -> Path:
    """Build vocabulary from the training split and save it."""
    config = get_config()
    setup_logging(config.logging)

    train_path = config.paths.train_split_path
    if not train_path.exists():
        raise FileNotFoundError(f"Training split file not found: {train_path}")

    train_sentences = load_pickle(train_path)
    vocab = build_vocab(
        train_sentences,
        min_count=config.model.min_count,
        unk_token=config.model.unk_token,
    )
    save_pickle(vocab, config.paths.vocab_path)
    LOGGER.info("Saved vocabulary with %s tokens to %s", len(vocab), config.paths.vocab_path)
    return config.paths.vocab_path


if __name__ == "__main__":
    run()
