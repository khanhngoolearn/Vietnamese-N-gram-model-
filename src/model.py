from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

NGram = Tuple[str, ...]
ScoredContinuation = Tuple[Tuple[str, ...], float]
ContinuationChain = Dict[str, object]


@dataclass
class ModelMetadata:
    order: int
    smoothing: str
    add_k: float
    discount: float
    interpolation_weights: List[float]
    vocab_size: int
    train_sentences: int
    train_tokens: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "order": self.order,
            "smoothing": self.smoothing,
            "add_k": self.add_k,
            "discount": self.discount,
            "interpolation_weights": self.interpolation_weights,
            "vocab_size": self.vocab_size,
            "train_sentences": self.train_sentences,
            "train_tokens": self.train_tokens,
        }


class NGramLanguageModel:
    """Language model with interpolated add-k or interpolated Kneser-Ney smoothing."""

    def __init__(
        self,
        ngram_counts: Mapping[int, Mapping[NGram, int]],
        context_counts: Mapping[int, Mapping[NGram, int]],
        followers: Mapping[int, Mapping[NGram, Set[str]]],
        vocab: Iterable[str],
        order: int,
        smoothing: str,
        add_k: float,
        interpolation_weights: Sequence[float],
        discount: float,
        bos_token: str,
        eos_token: str,
        unk_token: str,
    ) -> None:
        self.ngram_counts: Dict[int, Counter[NGram]] = {
            current_order: Counter(counts) for current_order, counts in ngram_counts.items()
        }
        self.context_counts: Dict[int, Counter[NGram]] = {
            current_order: Counter(counts) for current_order, counts in context_counts.items()
        }
        self.followers = {
            current_order: {context: set(tokens) for context, tokens in mapping.items()}
            for current_order, mapping in followers.items()
        }
        self.vocab = set(vocab)
        self.order = order
        self.smoothing = smoothing
        self.add_k = add_k
        self.discount = discount
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.unk_token = unk_token
        self.vocab_with_specials = set(self.vocab) | {self.bos_token, self.eos_token}
        self.vocab_size = len(self.vocab_with_specials)
        self.interpolation_weights = self._normalize_weights(interpolation_weights)
        self.unigram_total = sum(self.ngram_counts[1].values())
        self.top_unigrams = [
            token
            for (token,), _ in self.ngram_counts[1].most_common()
            if token not in {self.bos_token, self.eos_token}
        ]
        self.unique_predecessors = self._build_unique_predecessors()
        self.total_bigram_types = max(1, len(self.ngram_counts.get(2, {})))

    @staticmethod
    def _normalize_weights(weights: Sequence[float]) -> Dict[int, float]:
        total = sum(weights)
        if total <= 0:
            raise ValueError("Interpolation weights must sum to a positive value.")
        return {index + 1: weight / total for index, weight in enumerate(weights)}

    def _build_unique_predecessors(self) -> Dict[str, int]:
        predecessors: Dict[str, Set[str]] = {}
        for bigram in self.ngram_counts.get(2, {}):
            previous, token = bigram
            predecessors.setdefault(token, set()).add(previous)
        return {token: len(previous_tokens) for token, previous_tokens in predecessors.items()}

    def _normalize_history(self, history: Sequence[str]) -> List[str]:
        normalized = list(history[-(self.order - 1) :])
        if len(normalized) < self.order - 1:
            normalized = [self.bos_token] * (self.order - 1 - len(normalized)) + normalized
        return normalized

    def _add_k_probability(self, token: str, history: Sequence[str], order: int) -> float:
        trimmed_history = tuple(history[-(order - 1) :]) if order > 1 else tuple()
        if order == 1:
            count = self.ngram_counts[1].get((token,), 0)
            return (count + self.add_k) / (self.unigram_total + self.add_k * self.vocab_size)

        ngram = trimmed_history + (token,)
        ngram_count = self.ngram_counts[order].get(ngram, 0)
        context_count = self.context_counts[order].get(trimmed_history, 0)
        return (ngram_count + self.add_k) / (context_count + self.add_k * self.vocab_size)

    def _interpolated_add_k_probability(self, token: str, history: Sequence[str]) -> float:
        probability = 0.0
        for current_order in range(1, self.order + 1):
            probability += self.interpolation_weights[current_order] * self._add_k_probability(
                token, history, current_order
            )
        return probability

    def _continuation_probability(self, token: str) -> float:
        return self.unique_predecessors.get(token, 0) / self.total_bigram_types

    def _kneser_ney_probability(self, token: str, history: Sequence[str], order: int) -> float:
        if order == 1:
            continuation = self._continuation_probability(token)
            if continuation > 0:
                return continuation
            return 1.0 / self.vocab_size

        trimmed_history = tuple(history[-(order - 1) :])
        context_count = self.context_counts[order].get(trimmed_history, 0)
        if context_count == 0:
            return self._kneser_ney_probability(token, history[1:], order - 1)

        ngram = trimmed_history + (token,)
        ngram_count = self.ngram_counts[order].get(ngram, 0)
        unique_followers = len(self.followers.get(order, {}).get(trimmed_history, set()))
        discounted = max(ngram_count - self.discount, 0.0) / context_count
        lambda_weight = (self.discount * unique_followers) / context_count
        backoff = self._kneser_ney_probability(token, history[1:], order - 1)
        return discounted + lambda_weight * backoff

    def probability(self, token: str, history: Sequence[str]) -> float:
        """Return the probability of a token given its history."""
        token = token if token in self.vocab_with_specials else self.unk_token
        normalized_history = self._normalize_history(history)
        if self.smoothing == "kneser_ney":
            return self._kneser_ney_probability(token, normalized_history, self.order)
        return self._interpolated_add_k_probability(token, normalized_history)

    def probability_by_order(self, token: str, history: Sequence[str], order: int) -> float:
        """Return the probability using one specific n-gram order."""
        if order < 1 or order > self.order:
            raise ValueError(f"Order must be between 1 and {self.order}")

        token = token if token in self.vocab_with_specials else self.unk_token
        normalized_history = self._normalize_history(history)
        if self.smoothing == "kneser_ney":
            return self._kneser_ney_probability(token, normalized_history, order)
        return self._add_k_probability(token, normalized_history, order)

    def sentence_log_probability(self, sentence: Sequence[str]) -> float:
        """Compute the log probability of a tokenized sentence."""
        history = [self.bos_token] * (self.order - 1)
        tokens = list(sentence) + [self.eos_token]
        log_probability = 0.0
        for token in tokens:
            probability = max(self.probability(token, history), 1e-12)
            log_probability += math.log(probability)
            history.append(token)
        return log_probability

    def perplexity(self, sentence: Sequence[str]) -> float:
        """Compute sentence perplexity."""
        length = max(1, len(sentence) + 1)
        return math.exp(-self.sentence_log_probability(sentence) / length)

    def predict_next_words(self, history: Sequence[str], top_k: int = 5, candidate_pool: int = 200) -> List[Tuple[str, float]]:
        """Predict the top next-token candidates."""
        normalized_history = self._normalize_history(history)
        candidates: Set[str] = set()
        blocked_tokens = {self.bos_token, self.eos_token, self.unk_token}

        # Prefer the highest-order observed context. Only back off when needed.
        for current_order in range(self.order, 1, -1):
            context = tuple(normalized_history[-(current_order - 1) :])
            observed = set(self.followers.get(current_order, {}).get(context, set()))
            observed = {
                token
                for token in observed
                if token not in blocked_tokens and not (token.startswith("<") and token.endswith(">"))
            }
            if observed:
                candidates.update(observed)
                break

        # If the context is unseen at every order, fall back to frequent unigrams.
        if not candidates:
            candidates.update(self.top_unigrams[:candidate_pool])

        scored = [
            (token, self.probability(token, normalized_history))
            for token in candidates
            if token not in blocked_tokens and not (token.startswith("<") and token.endswith(">"))
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def predict_next_words_by_order(
        self,
        history: Sequence[str],
        order: int,
        top_k: int = 5,
        candidate_pool: int = 200,
    ) -> List[Tuple[str, float]]:
        """Predict next-token candidates using a fixed n-gram order."""
        blocked_tokens = {self.bos_token, self.eos_token, self.unk_token}
        normalized_history = self._normalize_history(history)

        if order == 1:
            candidates = set(self.top_unigrams[:candidate_pool])
        else:
            context = tuple(normalized_history[-(order - 1) :])
            observed = set(self.followers.get(order, {}).get(context, set()))
            observed = {
                token
                for token in observed
                if token not in blocked_tokens and not (token.startswith("<") and token.endswith(">"))
            }
            candidates = observed or set(self.top_unigrams[:candidate_pool])

        scored = [
            (token, self.probability_by_order(token, normalized_history, order))
            for token in candidates
            if token not in blocked_tokens and not (token.startswith("<") and token.endswith(">"))
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def predict_continuations(
        self,
        history: Sequence[str],
        continuation_length: int,
        top_k: int = 5,
        beam_width: int = 12,
        candidate_pool: int = 200,
    ) -> List[ScoredContinuation]:
        """Predict multi-token continuations with beam search."""
        if continuation_length <= 0:
            return []

        beams: List[Tuple[List[str], float]] = [([], 0.0)]
        base_history = list(history)

        for _ in range(continuation_length):
            expanded: List[Tuple[List[str], float]] = []
            for continuation, score in beams:
                candidates = self.predict_next_words(
                    base_history + continuation,
                    top_k=beam_width,
                    candidate_pool=candidate_pool,
                )
                for token, probability in candidates:
                    expanded.append((continuation + [token], score + math.log(max(probability, 1e-12))))

            if not expanded:
                break

            expanded.sort(key=lambda item: item[1], reverse=True)
            beams = expanded[:beam_width]

        results: List[ScoredContinuation] = []
        for continuation, score in beams[:top_k]:
            results.append((tuple(continuation), math.exp(score)))
        return results

    def complete_phrase(
        self,
        history: Sequence[str],
        max_tokens: int = 5,
        min_tokens: int = 2,
        beam_width: int = 12,
        candidate_pool: int = 200,
    ) -> List[ScoredContinuation]:
        """Return phrase-like continuations up to a maximum token length."""
        completions: List[ScoredContinuation] = []
        seen: Set[Tuple[str, ...]] = set()

        start_length = max(1, min_tokens)
        for length in range(start_length, max_tokens + 1):
            for continuation, score in self.predict_continuations(
                history,
                continuation_length=length,
                top_k=beam_width,
                beam_width=beam_width,
                candidate_pool=candidate_pool,
            ):
                if continuation not in seen:
                    completions.append((continuation, score))
                    seen.add(continuation)

        completions.sort(key=lambda item: item[1], reverse=True)
        return completions[:beam_width]

    def predict_continuation_chains(
        self,
        history: Sequence[str],
        top_k: int = 5,
        max_length: int = 3,
        branch_width: int = 5,
        candidate_pool: int = 200,
    ) -> List[ContinuationChain]:
        """Return hierarchical continuations where longer phrases extend the same path."""
        chains: List[ContinuationChain] = []
        first_tokens = self.predict_next_words(history, top_k=top_k, candidate_pool=candidate_pool)

        for token, token_probability in first_tokens:
            continuation = [token]
            scores = [token_probability]
            chain: ContinuationChain = {
                "token": token,
                "token_probability": token_probability,
                "continuations": [],
            }

            current_history = list(history) + continuation
            for length in range(2, max_length + 1):
                next_candidates = self.predict_next_words(
                    current_history,
                    top_k=branch_width,
                    candidate_pool=candidate_pool,
                )
                if not next_candidates:
                    break

                next_token, next_probability = next_candidates[0]
                continuation.append(next_token)
                scores.append(next_probability)
                current_history = list(history) + continuation
                chain["continuations"].append(
                    {
                        "tokens": tuple(continuation),
                        "probability": math.prod(scores),
                        "length": length,
                    }
                )

            chains.append(chain)

        return chains

    def to_dict(self) -> Dict[str, object]:
        """Serialize the model for persistence."""
        return {
            "ngram_counts": {order: dict(counts) for order, counts in self.ngram_counts.items()},
            "context_counts": {order: dict(counts) for order, counts in self.context_counts.items()},
            "followers": {
                order: {context: sorted(tokens) for context, tokens in mapping.items()}
                for order, mapping in self.followers.items()
            },
            "vocab": sorted(self.vocab),
            "order": self.order,
            "smoothing": self.smoothing,
            "add_k": self.add_k,
            "interpolation_weights": [self.interpolation_weights[index] for index in range(1, self.order + 1)],
            "discount": self.discount,
            "bos_token": self.bos_token,
            "eos_token": self.eos_token,
            "unk_token": self.unk_token,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "NGramLanguageModel":
        """Restore a model from serialized state."""
        followers_payload = payload["followers"]
        return cls(
            ngram_counts=payload["ngram_counts"],
            context_counts=payload["context_counts"],
            followers={
                int(order): {tuple(context): set(tokens) for context, tokens in mapping.items()}
                for order, mapping in followers_payload.items()
            },
            vocab=payload["vocab"],
            order=int(payload["order"]),
            smoothing=str(payload["smoothing"]),
            add_k=float(payload["add_k"]),
            interpolation_weights=list(payload["interpolation_weights"]),
            discount=float(payload["discount"]),
            bos_token=str(payload["bos_token"]),
            eos_token=str(payload["eos_token"]),
            unk_token=str(payload["unk_token"]),
        )
