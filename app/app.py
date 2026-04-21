from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from flask import Flask, render_template_string, request

if __package__ in {None, ""}:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config
from src.model import NGramLanguageModel
from src.tokenizer import HAS_UNDERTHESEA, load_phrase_lexicon, tokenize_sentence
from src.utils import load_json, load_pickle, setup_logging

config = get_config()
setup_logging(config.logging)
LOGGER = logging.getLogger(__name__)

app = Flask(__name__)
model: Optional[NGramLanguageModel] = None
phrase_lexicon: set[Tuple[str, ...]] = set()
evaluation_metrics: Dict[str, float] = {}
model_metadata: Dict[str, object] = {}


def load_model() -> NGramLanguageModel:
    """Load the canonical trained model artifact."""
    artifact_path = config.paths.model_artifact_path
    if not artifact_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")
    return NGramLanguageModel.from_dict(load_pickle(artifact_path))


def load_state() -> None:
    """Load model and optional metadata used by the app."""
    global model, phrase_lexicon, evaluation_metrics, model_metadata
    if model is None:
        model = load_model()
    phrase_lexicon = load_phrase_lexicon()
    if config.paths.evaluation_metrics_path.exists():
        evaluation_metrics = load_json(config.paths.evaluation_metrics_path)
    if config.paths.model_metadata_path.exists():
        model_metadata = load_json(config.paths.model_metadata_path)


def prepare_tokens(text: str) -> List[str]:
    """Normalize and tokenize user input with the training pipeline."""
    return tokenize_sentence(text, number_token=config.data.number_token)


def format_token(token: str) -> str:
    """Display merged tokens in a user-friendly way."""
    return token.replace("_", " ")


def get_context_diagnostics(tokens: Sequence[str], language_model: NGramLanguageModel) -> List[Dict[str, object]]:
    """Inspect which context orders are available for the current input."""
    diagnostics: List[Dict[str, object]] = []
    normalized = list(tokens)
    max_history = language_model._normalize_history(normalized)

    for order in range(language_model.order, 0, -1):
        if order == 1:
            context = tuple()
            count = language_model.context_counts[1].get(context, 0)
            seen = count > 0
        else:
            context = tuple(max_history[-(order - 1) :])
            count = language_model.context_counts[order].get(context, 0)
            seen = count > 0
        diagnostics.append(
            {
                "order": order,
                "label": f"{order}-gram" if order > 1 else "unigram",
                "context": [format_token(token) for token in context] if context else ["<root>"],
                "count": count,
                "seen": seen,
            }
        )
    return diagnostics


def get_order_predictions(tokens: Sequence[str], language_model: NGramLanguageModel, order: int, top_k: int = 5) -> Dict[str, object]:
    """Build one prediction block for a fixed n-gram order."""
    normalized_history = language_model._normalize_history(tokens)
    if order == 1:
        context_display = ["<root>"]
    else:
        context = tuple(normalized_history[-(order - 1) :])
        context_display = [format_token(token) for token in context]

    rows: List[Dict[str, object]] = []
    predictions = language_model.predict_next_words_by_order(tokens, order=order, top_k=top_k)
    for rank, (token, probability) in enumerate(predictions, start=1):
        rows.append(
            {
                "rank": rank,
                "token": format_token(token),
                "raw_token": token,
                "probability": probability,
            }
        )

    label = "Top 5 unigram predictions" if order == 1 else f"Top 5 {order}-gram predictions"
    return {
        "order": order,
        "label": label,
        "context": context_display,
        "rows": rows,
    }


def get_phrase_matches(query: str, top_k: int = 20) -> List[Tuple[str, int]]:
    """Return learned compounds that match the query text."""
    query_tokens = prepare_tokens(query)
    query_parts = [part for token in query_tokens for part in token.split("_")]
    if not query_parts:
        return []

    query_text = " ".join(query_parts)
    matches: List[Tuple[str, int]] = []
    for phrase in phrase_lexicon:
        display = " ".join(phrase)
        if query_text in display:
            matches.append((display, len(phrase)))
    matches.sort(key=lambda item: (item[1], item[0]))
    return matches[:top_k]


HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Vietnamese N-gram Workbench</title>
    <style>
        :root {
            --sand: #f4efe4;
            --ink: #13262f;
            --accent: #0f766e;
            --accent-soft: rgba(15, 118, 110, 0.12);
            --panel: rgba(255, 255, 255, 0.92);
            --border: rgba(19, 38, 47, 0.12);
            --muted: #61737c;
        }
        * { box-sizing: border-box; }
        body {
            margin: 0;
            font-family: "Georgia", "Times New Roman", serif;
            color: var(--ink);
            background:
                radial-gradient(circle at top left, rgba(15, 118, 110, 0.12), transparent 30%),
                linear-gradient(145deg, #f4efe4 0%, #efe7d3 48%, #f8f5ed 100%);
            min-height: 100vh;
        }
        .shell {
            max-width: 1440px;
            margin: 0 auto;
            padding: 28px 20px 40px;
        }
        .hero {
            display: grid;
            grid-template-columns: 1.4fr 0.9fr;
            gap: 18px;
            margin-bottom: 18px;
        }
        .panel {
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 20px;
            padding: 22px;
            box-shadow: 0 18px 45px rgba(19, 38, 47, 0.10);
            backdrop-filter: blur(10px);
        }
        .title {
            margin: 0 0 8px;
            font-size: clamp(2rem, 5vw, 3.1rem);
            line-height: 0.95;
        }
        .lead {
            margin: 0;
            color: var(--muted);
            max-width: 52rem;
        }
        .badge-row {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
            margin-top: 14px;
        }
        .badge {
            padding: 7px 12px;
            border-radius: 999px;
            background: var(--accent-soft);
            color: var(--accent);
            font-size: 0.92rem;
        }
        .warning {
            background: rgba(180, 83, 9, 0.12);
            color: #92400e;
        }
        form { margin: 0; }
        textarea {
            width: 100%;
            min-height: 110px;
            resize: vertical;
            border-radius: 14px;
            border: 1px solid var(--border);
            padding: 14px;
            font: inherit;
            background: rgba(255, 255, 255, 0.84);
        }
        .row {
            display: flex;
            gap: 12px;
            flex-wrap: wrap;
            margin-top: 14px;
            align-items: center;
        }
        .controls {
            display: flex;
            gap: 14px;
            flex-wrap: wrap;
            color: var(--muted);
        }
        button {
            border: 0;
            border-radius: 999px;
            padding: 12px 18px;
            background: var(--accent);
            color: white;
            font: inherit;
            cursor: pointer;
        }
        .workspace {
            display: grid;
            grid-template-columns: 1.35fr 0.75fr;
            gap: 18px;
        }
        .stack {
            display: grid;
            gap: 18px;
        }
        .prediction-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 16px;
        }
        h2, h3 {
            margin: 0 0 10px;
            font-size: 1.1rem;
        }
        .subtle {
            color: var(--muted);
            font-size: 0.95rem;
        }
        .token-list, .phrase-list {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
        }
        .token-chip {
            padding: 8px 11px;
            border-radius: 999px;
            border: 1px solid var(--border);
            background: white;
            font-size: 0.95rem;
        }
        .token-chip small {
            color: var(--muted);
            display: block;
            margin-top: 2px;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.95rem;
        }
        th, td {
            text-align: left;
            padding: 10px 8px;
            border-bottom: 1px solid rgba(19, 38, 47, 0.08);
            vertical-align: top;
        }
        th {
            color: var(--muted);
            font-weight: 600;
        }
        .metric-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 12px;
        }
        .metric {
            border: 1px solid var(--border);
            background: rgba(255,255,255,0.82);
            border-radius: 14px;
            padding: 14px;
        }
        .metric strong {
            display: block;
            font-size: 1.3rem;
            margin-top: 6px;
        }
        .context-row {
            display: grid;
            grid-template-columns: 100px 1fr 90px 80px;
            gap: 10px;
            padding: 10px 0;
            border-bottom: 1px solid rgba(19, 38, 47, 0.08);
            align-items: start;
        }
        .seen {
            color: #166534;
        }
        .unseen {
            color: #b45309;
        }
        @media (max-width: 1200px) {
            .hero, .workspace, .prediction-grid { grid-template-columns: 1fr; }
        }
    </style>
</head>
<body>
    <main class="shell">
        <section class="hero">
            <div class="panel">
                <h1 class="title">Vietnamese N-gram Workbench</h1>
                <p class="lead">Inspect tokenization, active n-gram context, learned Vietnamese compounds, and separate unigram, bigram, and trigram next-word predictions.</p>
                <div class="badge-row">
                    <span class="badge">Model order: {{ metadata.order or 3 }}</span>
                    <span class="badge">Smoothing: {{ metadata.smoothing or 'unknown' }}</span>
                    <span class="badge">Phrase lexicon: {{ phrase_count }}</span>
                    {% if tokenizer_warning %}
                    <span class="badge warning">Using regex tokenizer fallback</span>
                    {% endif %}
                </div>
            </div>
            <div class="panel">
                <form method="post">
                    <textarea name="sentence" placeholder="Nhap cau tieng Viet">{{ sentence }}</textarea>
                    <div class="row">
                        <div class="controls">
                            <label><input type="radio" name="mode" value="suggest" {% if mode == 'suggest' %}checked{% endif %}> Prediction</label>
                            <label><input type="radio" name="mode" value="perplexity" {% if mode == 'perplexity' %}checked{% endif %}> Perplexity</label>
                        </div>
                        <button type="submit">Analyze</button>
                    </div>
                </form>
            </div>
        </section>

        <section class="workspace">
            <div class="stack">
                <div class="panel">
                    <h2>Prediction</h2>
                    <p class="subtle">Top 5 predictions from fixed unigram, bigram, and trigram views.</p>
                    {% if result and result.mode == 'suggest' %}
                    <div class="prediction-grid">
                        {% for block in result.prediction_blocks %}
                        <div>
                            <h3>{{ block.label }}</h3>
                            <p class="subtle">Context: {{ block.context|join(' · ') }}</p>
                            <table>
                                <thead>
                                    <tr>
                                        <th>#</th>
                                        <th>Prediction</th>
                                        <th>Probability</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    {% for row in block.rows %}
                                    <tr>
                                        <td>{{ row.rank }}</td>
                                        <td>{{ row.token }}</td>
                                        <td>{{ "%.6f"|format(row.probability) }}</td>
                                    </tr>
                                    {% endfor %}
                                </tbody>
                            </table>
                        </div>
                        {% endfor %}
                    </div>
                    {% elif result and result.mode == 'perplexity' %}
                    <div class="metric-grid">
                        <div class="metric">
                            Log probability
                            <strong>{{ result.logprob }}</strong>
                        </div>
                        <div class="metric">
                            Perplexity
                            <strong>{{ result.perplexity }}</strong>
                        </div>
                    </div>
                    {% else %}
                    <p class="subtle">Submit a sentence to inspect predictions.</p>
                    {% endif %}
                </div>

                <div class="panel">
                    <h2>Context Debug</h2>
                    <p class="subtle">See which unigram, bigram, and trigram contexts are present in the training data.</p>
                    {% if diagnostics %}
                        {% for item in diagnostics %}
                        <div class="context-row">
                            <div>{{ item.label }}</div>
                            <div>{{ item.context|join(' · ') }}</div>
                            <div>{{ item.count }}</div>
                            <div class="{{ 'seen' if item.seen else 'unseen' }}">{{ 'seen' if item.seen else 'backoff' }}</div>
                        </div>
                        {% endfor %}
                    {% else %}
                        <p class="subtle">No context to inspect yet.</p>
                    {% endif %}
                </div>
            </div>

            <div class="stack">
                <div class="panel">
                    <h2>Tokenization</h2>
                    <p class="subtle">Normalized Vietnamese tokens used internally by the model.</p>
                    {% if tokens %}
                    <div class="token-list">
                        {% for token in tokens %}
                        <div class="token-chip">
                            {{ token.display }}
                            <small>{{ token.raw }}</small>
                        </div>
                        {% endfor %}
                    </div>
                    {% else %}
                    <p class="subtle">Submit a sentence to view segmented tokens.</p>
                    {% endif %}
                </div>

                <div class="panel">
                    <h2>Phrase Inspector</h2>
                    <p class="subtle">Learned multi-syllable Vietnamese compounds that match the current input.</p>
                    {% if phrase_matches %}
                    <div class="phrase-list">
                        {% for phrase, size in phrase_matches %}
                        <div class="token-chip">{{ phrase }}<small>{{ size }} syllables</small></div>
                        {% endfor %}
                    </div>
                    {% else %}
                    <p class="subtle">No learned phrase matches for the current query.</p>
                    {% endif %}
                </div>

                <div class="panel">
                    <h2>Model Snapshot</h2>
                    <div class="metric-grid">
                        <div class="metric">
                            Vocabulary size
                            <strong>{{ metadata.vocab_size or 'n/a' }}</strong>
                        </div>
                        <div class="metric">
                            Train sentences
                            <strong>{{ metadata.train_sentences or 'n/a' }}</strong>
                        </div>
                        <div class="metric">
                            Dev perplexity
                            <strong>{{ metrics.dev_perplexity or 'n/a' }}</strong>
                        </div>
                        <div class="metric">
                            Test perplexity
                            <strong>{{ metrics.test_perplexity or 'n/a' }}</strong>
                        </div>
                    </div>
                </div>
            </div>
        </section>
    </main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index() -> str:
    """Render the workbench UI."""
    load_state()
    assert model is not None

    sentence = ""
    mode = "suggest"
    result: Optional[Dict[str, object]] = None
    tokens: List[Dict[str, str]] = []
    diagnostics: List[Dict[str, object]] = []
    phrase_matches: List[Tuple[str, int]] = []

    if request.method == "POST":
        sentence = request.form.get("sentence", "")
        mode = request.form.get("mode", "suggest")
        prepared_tokens = prepare_tokens(sentence)
        tokens = [{"display": format_token(token), "raw": token} for token in prepared_tokens]
        diagnostics = get_context_diagnostics(prepared_tokens, model)
        phrase_matches = get_phrase_matches(sentence)

        if mode == "perplexity":
            result = {
                "mode": "perplexity",
                "logprob": f"{model.sentence_log_probability(prepared_tokens):.4f}",
                "perplexity": f"{model.perplexity(prepared_tokens):.4f}",
            }
        else:
            result = {
                "mode": "suggest",
                "prediction_blocks": [
                    get_order_predictions(prepared_tokens, model, order=1, top_k=5),
                    get_order_predictions(prepared_tokens, model, order=2, top_k=5),
                    get_order_predictions(prepared_tokens, model, order=3, top_k=5),
                ],
            }

    return render_template_string(
        HTML,
        sentence=sentence,
        mode=mode,
        result=result,
        tokens=tokens,
        diagnostics=diagnostics,
        phrase_matches=phrase_matches,
        metrics=evaluation_metrics,
        metadata=model_metadata,
        phrase_count=len(phrase_lexicon),
        tokenizer_warning=not HAS_UNDERTHESEA,
    )


if __name__ == "__main__":
    load_state()
    app.run(host=config.app.host, port=config.app.port, debug=config.app.debug)
