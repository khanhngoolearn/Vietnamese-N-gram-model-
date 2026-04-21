from __future__ import annotations

import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Sequence, Set, Tuple

if __package__ in {None, ""}:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config
from src.build_vocab import replace_oov
from src.model import ModelMetadata, NGramLanguageModel
from src.utils import load_pickle, save_json, save_pickle, setup_logging

LOGGER = logging.getLogger(__name__)

NGram = Tuple[str, ...]


def count_ngrams(sentences: Iterable[Sequence[str]], max_order: int, bos_token: str, eos_token: str) -> Dict[int, Counter[NGram]]:
    """Count all n-grams from order 1 to max_order."""
    counts: Dict[int, Counter[NGram]] = {order: Counter() for order in range(1, max_order + 1)}
    for sentence in sentences:
        tokens = [bos_token] * (max_order - 1) + list(sentence) + [eos_token]
        for order in range(1, max_order + 1):
            for index in range(len(tokens) - order + 1):
                ngram = tuple(tokens[index : index + order])
                counts[order][ngram] += 1
    return counts


def build_context_counts(ngram_counts: Dict[int, Counter[NGram]]) -> Dict[int, Counter[NGram]]:
    """Build context counts for each n-gram order."""
    context_counts: Dict[int, Counter[NGram]] = {}
    for order, counts in ngram_counts.items():
        if order == 1:
            context_counts[order] = Counter({tuple(): sum(counts.values())})
            continue
        contexts: Counter[NGram] = Counter()
        for ngram, count in counts.items():
            contexts[ngram[:-1]] += count
        context_counts[order] = contexts
    return context_counts


def build_followers(ngram_counts: Dict[int, Counter[NGram]]) -> Dict[int, Dict[NGram, Set[str]]]:
    """Map each context to the set of observed next tokens."""
    followers: Dict[int, DefaultDict[NGram, Set[str]]] = {}
    for order, counts in ngram_counts.items():
        mapping: DefaultDict[NGram, Set[str]] = defaultdict(set)
        if order > 1:
            for ngram in counts:
                mapping[ngram[:-1]].add(ngram[-1])
        followers[order] = dict(mapping)
    return followers


def prepare_training_sentences(sentences: Iterable[Sequence[str]], vocab: Set[str], unk_token: str) -> List[List[str]]:
    """Replace out-of-vocabulary tokens before counting n-grams."""
    return [replace_oov(sentence, vocab, unk_token=unk_token) for sentence in sentences]


def run() -> Path:
    """Train and save the canonical language model artifact."""
    config = get_config()
    setup_logging(config.logging)

    train_sentences = load_pickle(config.paths.train_split_path)
    vocab = load_pickle(config.paths.vocab_path)
    train_sentences = prepare_training_sentences(train_sentences, vocab=vocab, unk_token=config.model.unk_token)

    LOGGER.info("Counting n-grams up to order %s", config.model.order)
    ngram_counts = count_ngrams(
        train_sentences,
        max_order=config.model.order,
        bos_token=config.model.bos_token,
        eos_token=config.model.eos_token,
    )
    context_counts = build_context_counts(ngram_counts)
    followers = build_followers(ngram_counts)
    model = NGramLanguageModel(
        ngram_counts=ngram_counts,
        context_counts=context_counts,
        followers=followers,
        vocab=vocab,
        order=config.model.order,
        smoothing=config.model.smoothing,
        add_k=config.model.add_k,
        interpolation_weights=config.model.interpolation_weights,
        discount=config.model.discount,
        bos_token=config.model.bos_token,
        eos_token=config.model.eos_token,
        unk_token=config.model.unk_token,
    )

    metadata = ModelMetadata(
        order=config.model.order,
        smoothing=config.model.smoothing,
        add_k=config.model.add_k,
        discount=config.model.discount,
        interpolation_weights=list(config.model.interpolation_weights),
        vocab_size=len(vocab),
        train_sentences=len(train_sentences),
        train_tokens=sum(len(sentence) for sentence in train_sentences),
    )

    save_pickle(model.to_dict(), config.paths.model_artifact_path)
    save_json(metadata.to_dict(), config.paths.model_metadata_path)
    LOGGER.info("Saved model artifact to %s", config.paths.model_artifact_path)
    return config.paths.model_artifact_path


if __name__ == "__main__":
    run()
