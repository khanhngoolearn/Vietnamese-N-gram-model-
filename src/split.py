from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import List, Sequence, Tuple

if __package__ in {None, ""}:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config
from src.utils import load_pickle, save_pickle, setup_logging

LOGGER = logging.getLogger(__name__)


def split_sentences(
    sentences: Sequence[Sequence[str]],
    train_ratio: float,
    dev_ratio: float,
    seed: int,
) -> Tuple[List[Sequence[str]], List[Sequence[str]], List[Sequence[str]]]:
    """Split tokenized sentences into train, dev, and test sets."""
    indices = list(range(len(sentences)))
    random.Random(seed).shuffle(indices)
    shuffled = [list(sentences[index]) for index in indices]

    train_end = int(len(shuffled) * train_ratio)
    dev_end = train_end + int(len(shuffled) * dev_ratio)
    train = shuffled[:train_end]
    dev = shuffled[train_end:dev_end]
    test = shuffled[dev_end:]
    return train, dev, test


def run() -> None:
    """Split tokenized sentences into configured dataset partitions."""
    config = get_config()
    setup_logging(config.logging)

    tokenized_path = config.paths.tokenized_sentences_path
    if not tokenized_path.exists():
        raise FileNotFoundError(f"Tokenized sentence file not found: {tokenized_path}")

    tokenized = load_pickle(tokenized_path)
    train, dev, test = split_sentences(
        tokenized,
        train_ratio=config.data.train_ratio,
        dev_ratio=config.data.dev_ratio,
        seed=config.data.random_seed,
    )

    save_pickle(train, config.paths.train_split_path)
    save_pickle(dev, config.paths.dev_split_path)
    save_pickle(test, config.paths.test_split_path)
    LOGGER.info("Saved splits: train=%s dev=%s test=%s", len(train), len(dev), len(test))


if __name__ == "__main__":
    run()
