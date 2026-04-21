from __future__ import annotations

import logging
from math import exp
from pathlib import Path
from typing import Dict

if __package__ in {None, ""}:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config
from src.build_vocab import replace_oov
from src.model import NGramLanguageModel
from src.utils import load_pickle, save_json, setup_logging

LOGGER = logging.getLogger(__name__)


def evaluate_model() -> Dict[str, float]:
    """Evaluate the saved model on dev and test splits."""
    config = get_config()
    setup_logging(config.logging)

    artifact = load_pickle(config.paths.model_artifact_path)
    model = NGramLanguageModel.from_dict(artifact)
    vocab = set(artifact["vocab"])

    metrics: Dict[str, float] = {}
    for split_name, split_path in {
        "dev": config.paths.dev_split_path,
        "test": config.paths.test_split_path,
    }.items():
        if not split_path.exists():
            LOGGER.warning("Skipping %s evaluation because %s is missing", split_name, split_path)
            continue

        sentences = load_pickle(split_path)
        total_log_probability = 0.0
        total_tokens = 0
        skipped = 0

        for sentence in sentences:
            processed = replace_oov(sentence, vocab=vocab, unk_token=config.model.unk_token)
            if not processed:
                skipped += 1
                continue
            total_log_probability += model.sentence_log_probability(processed)
            total_tokens += len(processed) + 1

        if total_tokens == 0:
            LOGGER.warning("No valid tokens available for %s evaluation", split_name)
            continue

        perplexity = float(exp(-total_log_probability / total_tokens))
        metrics[f"{split_name}_perplexity"] = perplexity
        metrics[f"{split_name}_skipped_sentences"] = float(skipped)
        LOGGER.info("%s perplexity: %.4f", split_name.capitalize(), perplexity)

    if metrics:
        save_json(metrics, config.paths.evaluation_metrics_path)
    return metrics


if __name__ == "__main__":
    evaluate_model()
