from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class PathsConfig:
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    splits_dir: Path = PROJECT_ROOT / "data" / "splits"
    models_dir: Path = PROJECT_ROOT / "models"
    logs_dir: Path = PROJECT_ROOT / "logs"
    raw_corpus_path: Path = PROJECT_ROOT / "data" / "raw_all.txt"
    preprocessed_corpus_path: Path = PROJECT_ROOT / "data" / "preprocessed.txt"
    tokenized_sentences_path: Path = PROJECT_ROOT / "data" / "tokenized_sentences.pkl"
    phrase_lexicon_path: Path = PROJECT_ROOT / "models" / "phrase_lexicon.pkl"
    train_split_path: Path = PROJECT_ROOT / "data" / "splits" / "train.pkl"
    dev_split_path: Path = PROJECT_ROOT / "data" / "splits" / "dev.pkl"
    test_split_path: Path = PROJECT_ROOT / "data" / "splits" / "test.pkl"
    vocab_path: Path = PROJECT_ROOT / "models" / "vocab.pkl"
    model_artifact_path: Path = PROJECT_ROOT / "models" / "language_model.pkl"
    model_metadata_path: Path = PROJECT_ROOT / "models" / "model_metadata.json"
    evaluation_metrics_path: Path = PROJECT_ROOT / "models" / "evaluation_metrics.json"
    scraper_cache_path: Path = PROJECT_ROOT / "data" / "scraper_cache.db"


@dataclass(frozen=True)
class DataConfig:
    train_ratio: float = 0.9
    dev_ratio: float = 0.05
    test_ratio: float = 0.05
    random_seed: int = 42
    min_sentence_tokens: int = 3
    number_token: str = "<num>"
    collocation_min_bigram_freq: int = 20
    collocation_min_trigram_freq: int = 8
    collocation_min_pmi: float = 6.0
    collocation_min_dice: float = 0.03


@dataclass(frozen=True)
class ModelConfig:
    order: int = 3
    min_count: int = 2
    smoothing: str = "kneser_ney"
    add_k: float = 0.01
    discount: float = 0.75
    interpolation_weights: List[float] = field(default_factory=lambda: [0.1, 0.3, 0.6])
    bos_token: str = "<s>"
    eos_token: str = "</s>"
    unk_token: str = "<unk>"


@dataclass(frozen=True)
class ScraperConfig:
    request_delay_seconds: float = 1.0
    timeout_seconds: int = 15
    min_article_length: int = 200
    user_agent: str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"
    log_to_file: bool = True
    log_file: Path = PROJECT_ROOT / "logs" / "project.log"


@dataclass(frozen=True)
class AppConfig:
    host: str = "127.0.0.1"
    port: int = 5000
    debug: bool = False


@dataclass(frozen=True)
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    scraper: ScraperConfig = field(default_factory=ScraperConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    app: AppConfig = field(default_factory=AppConfig)


def get_config() -> Config:
    """Return validated project configuration."""
    config = Config()
    total_ratio = config.data.train_ratio + config.data.dev_ratio + config.data.test_ratio
    if abs(total_ratio - 1.0) > 1e-9:
        raise ValueError("Train/dev/test ratios must sum to 1.0")
    if len(config.model.interpolation_weights) != config.model.order:
        raise ValueError("Interpolation weights must match the n-gram order")
    return config
