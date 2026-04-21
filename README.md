# Vietnamese N-gram Language Model

This project trains and serves a Vietnamese n-gram language model on scraped news text. It includes:

- corpus preprocessing
- sentence tokenization
- train/dev/test splitting
- vocabulary building with `<unk>`
- n-gram model training
- perplexity evaluation
- a small Flask app for inference

The codebase has been refactored around a single reproducible pipeline, centralized configuration, and robust path handling.

## Project Layout

```text
Project1/
├── app/
│   └── app.py
├── data/
│   ├── raw_all.txt
│   ├── preprocessed.txt
│   ├── tokenized_sentences.pkl
│   ├── scraper.py
│   └── splits/
│       ├── train.pkl
│       ├── dev.pkl
│       └── test.pkl
├── logs/
├── models/
│   ├── language_model.pkl
│   ├── model_metadata.json
│   ├── evaluation_metrics.json
│   └── vocab.pkl
├── src/
│   ├── preprocess.py
│   ├── tokenizer.py
│   ├── split.py
│   ├── build_vocab.py
│   ├── build_ngrams.py
│   ├── model.py
│   ├── evaluate.py
│   ├── inference.py
│   └── utils.py
├── config.py
├── run_pipeline.py
├── requirements.txt
└── README.md
```

## How the Project Works

The pipeline is:

1. `preprocess`
2. `tokenize`
3. `split`
4. `vocab`
5. `train`
6. `evaluate`

The model currently uses:

- word-level n-grams
- default order `3`
- default smoothing `kneser_ney`
- rare-word replacement through `<unk>`
- number normalization through `<num>`

## Setup

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

## Data Input

The main raw corpus file is:

[`data/raw_all.txt`](D:/ML/Project1/data/raw_all.txt)

Expected format:

- one article per line
- UTF-8 text

If you want to scrape more news data, run:

```powershell
.\.venv\Scripts\python.exe data\scraper.py
```

That appends cleaned article content into `data/raw_all.txt` and caches seen URLs in `data/scraper_cache.db`.

## Run the Full Pipeline

From the project root:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --force
```

This will regenerate:

- `data/preprocessed.txt`
- `data/tokenized_sentences.pkl`
- `data/splits/*.pkl`
- `models/vocab.pkl`
- `models/language_model.pkl`
- `models/model_metadata.json`
- `models/evaluation_metrics.json`

If you do not want to rebuild existing outputs, omit `--force`:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py
```

## Run Individual Steps

You can run specific steps only:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --steps preprocess,tokenize,split
.\.venv\Scripts\python.exe run_pipeline.py --steps vocab,train,evaluate --force
```

Available step names:

- `preprocess`
- `tokenize`
- `split`
- `vocab`
- `train`
- `evaluate`

## Configuration

All main settings are in:

[`config.py`](D:/ML/Project1/config.py)

Important sections:

- `PathsConfig`: all file and directory paths
- `DataConfig`: split ratios, random seed, number token, minimum sentence length
- `ModelConfig`: n-gram order, smoothing type, min frequency, interpolation weights
- `ScraperConfig`: request delay, timeout, minimum article length
- `LoggingConfig`: log level and log file
- `AppConfig`: Flask host, port, debug mode

Typical values you may want to change:

- `order`
- `min_count`
- `smoothing`
- `discount`
- `interpolation_weights`
- `train_ratio`, `dev_ratio`, `test_ratio`

After changing model or data settings, rerun the pipeline with `--force`.

## Inference from the Command Line

Suggestion mode:

```powershell
.\.venv\Scripts\python.exe -m src.inference "xin chào việt nam" --mode suggest --top-k 5
```

Perplexity mode:

```powershell
.\.venv\Scripts\python.exe -m src.inference "xin chào việt nam" --mode perplexity
```

## Run the Web App

```powershell
.\.venv\Scripts\python.exe app\app.py
```

Then open:

```text
http://127.0.0.1:5000
```

The app expects that the training pipeline has already produced:

- `models/language_model.pkl`

## Output Files

### Data outputs

- `data/preprocessed.txt`: cleaned article text
- `data/tokenized_sentences.pkl`: tokenized sentences
- `data/splits/train.pkl`: training sentences
- `data/splits/dev.pkl`: development sentences
- `data/splits/test.pkl`: test sentences

### Model outputs

- `models/vocab.pkl`: training vocabulary
- `models/language_model.pkl`: canonical model artifact
- `models/model_metadata.json`: metadata about training and configuration
- `models/evaluation_metrics.json`: dev/test perplexity

### Logs

- `logs/project.log`

## Current Tokenization Note

The code is written to use `underthesea` when available. In this environment, the installed package is missing the native `underthesea_core` extension, so the tokenizer automatically falls back to a regex-based tokenizer instead of crashing.

That means:

- the project runs end to end
- tokenization quality is lower than a fully working `underthesea` install

If you fix the `underthesea` installation, the same code will use it automatically.

## Current Model Behavior

Compared with the older version of the project, the refactored pipeline now:

- removes punctuation-only tokens from training
- replaces numeric expressions with `<num>`
- builds vocab on train only
- uses one canonical saved model artifact
- evaluates with corpus-level perplexity
- keeps preprocessing consistent between training and inference

## Troubleshooting

### `FileNotFoundError` for model or split files

Run the pipeline first:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --force
```

### `underthesea_core` import error

The current code already falls back safely. If you want better tokenization quality, reinstall a working version of `underthesea` and its compiled dependency in the same virtual environment.

### App starts but predictions look weak

Possible reasons:

- regex fallback tokenization is being used
- the corpus is still noisy
- n-gram models are sensitive to data sparsity

Try:

- improving tokenization
- collecting more domain-consistent Vietnamese text
- increasing corpus size
- tuning `min_count`, smoothing, and interpolation weights

### Pipeline is slow during training

This is expected on larger corpora because the model counts many n-grams. The main heavy steps are:

- tokenization
- n-gram counting
- evaluation

## Recommended Workflow

1. Put or scrape text into `data/raw_all.txt`
2. Adjust settings in `config.py`
3. Run `run_pipeline.py --force`
4. Check `models/evaluation_metrics.json`
5. Test CLI inference
6. Run the Flask app

## Example Commands

Full rebuild:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --force
```

Retrain only:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --steps vocab,train,evaluate --force
```

Run app:

```powershell
.\.venv\Scripts\python.exe app\app.py
```

CLI suggestion:

```powershell
.\.venv\Scripts\python.exe -m src.inference "hôm nay thời tiết" --mode suggest
```
