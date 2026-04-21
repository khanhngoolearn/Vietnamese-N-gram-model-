from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

if __package__ in {None, ""}:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config
from src.model import NGramLanguageModel
from src.tokenizer import tokenize_sentence
from src.utils import load_pickle, setup_logging


def load_model() -> NGramLanguageModel:
    """Load the saved language model."""
    config = get_config()
    setup_logging(config.logging)
    return NGramLanguageModel.from_dict(load_pickle(config.paths.model_artifact_path))


def prepare_tokens(text: str) -> List[str]:
    """Normalize and tokenize input text."""
    config = get_config()
    return tokenize_sentence(text, number_token=config.data.number_token)


def main() -> None:
    parser = argparse.ArgumentParser(description="Vietnamese n-gram model inference")
    parser.add_argument("text", help="Input Vietnamese text")
    parser.add_argument("--mode", choices=["perplexity", "suggest"], default="suggest")
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    model = load_model()
    tokens = prepare_tokens(args.text)

    if args.mode == "perplexity":
        output = {"tokens": tokens, "perplexity": model.perplexity(tokens)}
    else:
        output = {
            "tokens": tokens,
            "next_words": model.predict_next_words(tokens, top_k=args.top_k),
        }

    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
