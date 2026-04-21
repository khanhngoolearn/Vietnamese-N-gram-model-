from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Callable, Dict, Iterable, List

from config import get_config
from src import build_ngrams, build_vocab, evaluate, preprocess, split, tokenizer
from src.utils import setup_logging

LOGGER = logging.getLogger(__name__)


def file_exists(path: Path) -> bool:
    """Return whether a pipeline output already exists."""
    return path.exists() and path.stat().st_size > 0


def maybe_run(step_name: str, action: Callable[[], object], outputs: Iterable[Path], force: bool) -> None:
    """Run or skip a pipeline step based on output existence."""
    output_list = list(outputs)
    if not force and output_list and all(file_exists(path) for path in output_list):
        LOGGER.info("Skipping %s because outputs already exist", step_name)
        return
    LOGGER.info("Running %s", step_name)
    action()


def build_step_registry() -> Dict[str, Dict[str, object]]:
    """Create the ordered pipeline registry."""
    config = get_config()
    return {
        "preprocess": {
            "action": preprocess.run,
            "outputs": [config.paths.preprocessed_corpus_path],
        },
        "tokenize": {
            "action": tokenizer.run,
            "outputs": [config.paths.tokenized_sentences_path],
        },
        "split": {
            "action": split.run,
            "outputs": [config.paths.train_split_path, config.paths.dev_split_path, config.paths.test_split_path],
        },
        "vocab": {
            "action": build_vocab.run,
            "outputs": [config.paths.vocab_path],
        },
        "train": {
            "action": build_ngrams.run,
            "outputs": [config.paths.model_artifact_path, config.paths.model_metadata_path],
        },
        "evaluate": {
            "action": evaluate.evaluate_model,
            "outputs": [config.paths.evaluation_metrics_path],
        },
    }


def parse_steps(raw_steps: str) -> List[str]:
    """Parse comma-separated step names."""
    steps = [step.strip().lower() for step in raw_steps.split(",") if step.strip()]
    if not steps:
        raise ValueError("At least one pipeline step must be provided.")
    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Vietnamese n-gram pipeline")
    parser.add_argument(
        "--steps",
        default="preprocess,tokenize,split,vocab,train,evaluate",
        help="Comma-separated pipeline steps",
    )
    parser.add_argument("--force", action="store_true", help="Re-run steps even if outputs already exist")
    args = parser.parse_args()

    config = get_config()
    setup_logging(config.logging)

    registry = build_step_registry()
    requested_steps = parse_steps(args.steps)
    unknown = [step for step in requested_steps if step not in registry]
    if unknown:
        raise ValueError(f"Unknown pipeline steps: {', '.join(unknown)}")

    for step_name in requested_steps:
        definition = registry[step_name]
        maybe_run(
            step_name=step_name,
            action=definition["action"],
            outputs=definition["outputs"],
            force=args.force,
        )


if __name__ == "__main__":
    main()
