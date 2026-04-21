from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any


def ensure_directory(path: Path) -> Path:
    """Create a directory if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_parent_dir(path: Path) -> Path:
    """Create the parent directory for a file path if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def setup_logging(logging_config: Any) -> None:
    """Configure console and optional file logging once per process."""
    root_logger = logging.getLogger()
    if getattr(setup_logging, "_configured", False):
        root_logger.setLevel(logging_config.level)
        return

    handlers = [logging.StreamHandler()]
    if logging_config.log_to_file:
        ensure_parent_dir(logging_config.log_file)
        handlers.append(logging.FileHandler(logging_config.log_file, encoding="utf-8"))

    logging.basicConfig(
        level=getattr(logging, logging_config.level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
    )
    setup_logging._configured = True


def save_pickle(payload: Any, destination: Path) -> None:
    """Save a Python object as a pickle file."""
    ensure_parent_dir(destination)
    with destination.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(source: Path) -> Any:
    """Load a pickle file."""
    with source.open("rb") as handle:
        return pickle.load(handle)


def save_json(payload: Any, destination: Path) -> None:
    """Save JSON with UTF-8 encoding."""
    ensure_parent_dir(destination)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def load_json(source: Path) -> Any:
    """Load a JSON file."""
    with source.open("r", encoding="utf-8") as handle:
        return json.load(handle)
