r"""
src/ngram_model.py
==================
Statistical N-gram character language model for Arabic text generation.

Implements a backoff-free conditional probability model over character n-grams
extracted from a corpus.  Supports two inference modes at generation time:

* **Greedy** — deterministically selects the highest-probability next token at
  every step (argmax decoding).
* **Stochastic** — samples the next token from the conditional distribution
  using ``random.choices`` weighted by probability mass.

Mathematical framing
--------------------
Given a context of length ``n-1`` characters :math:`c = (c_1, \ldots, c_{n-1})`,
the model estimates the conditional probability

.. math::

    P(w \mid c) = \\frac{\\text{Count}(c, w)}{\\sum_{w'} \\text{Count}(c, w')}

for every observed continuation token :math:`w`.

Corpus construction is performed by :meth:`NGramLanguageModel.fit`; the model
is subsequently queried through :meth:`NGramLanguageModel.generate`.
"""

from __future__ import annotations

import logging
import random
from collections import Counter, defaultdict
from typing import Literal

from src.tokenizer import CharacterTokenizer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal utilities
# ---------------------------------------------------------------------------

def _argmax(values: list[float]) -> int:
    """Return the index of the maximum value in *values*.

    Args:
        values: Non-empty list of comparable floats.

    Returns:
        Zero-based index of the largest element.  Ties are broken in favour
        of the first occurrence (left-most maximum).

    Raises:
        ValueError: If *values* is empty.
    """
    if not values:
        raise ValueError("_argmax received an empty list.")
    return max(range(len(values)), key=values.__getitem__)


# ---------------------------------------------------------------------------
# N-gram language model
# ---------------------------------------------------------------------------

class NGramLanguageModel:
    """Statistical character-level N-gram language model.

    The model is built in two stages:

    1. **Count collection** — :meth:`_collect_ngram_counts` scans the corpus
       and tallies ``(context, next_token)`` pairs.
    2. **Normalisation** — :meth:`fit` converts raw counts into conditional
       probability distributions stored in ``self.model_``.

    After fitting, :meth:`generate` produces text autoregressively from a
    seed prompt using either greedy or stochastic decoding.

    Args:
        n: N-gram order (minimum 2).  An order of 4 corresponds to trigram
           contexts (n-1 = 3 context characters).
        tokenizer: A :class:`CharacterTokenizer` (or subclass) instance used
                   for both corpus tokenisation and generation-time encoding /
                   decoding.

    Attributes:
        n (int): N-gram order.
        tokenizer (CharacterTokenizer): Tokenizer bound to this model instance.
        model_ (dict[str, dict[str, float]] | None): Conditional probability
            table built by :meth:`fit`. ``None`` before fitting.
        context_length_ (int | None): Context window length (``n - 1``).
            ``None`` before fitting.
        is_fitted_ (bool): Whether :meth:`fit` has been called successfully.
    """

    def __init__(self, n: int, tokenizer: CharacterTokenizer) -> None:
        if n < 2:
            raise ValueError(f"n must be ≥ 2, got {n}.")
        self.n: int = n
        self.tokenizer: CharacterTokenizer = tokenizer
        self.model_: dict[str, dict[str, float]] | None = None
        self.context_length_: int | None = None
        self.is_fitted_: bool = False

    # ------------------------------------------------------------------
    # Internal corpus processing
    # ------------------------------------------------------------------

    def _generate_ngrams(self, text: str) -> list[tuple[str, ...]]:
        """Extract all character n-grams from a single *text* string.

        Args:
            text: Pre-processed text to n-gram.

        Returns:
            List of n-tuples of character tokens.  The list has length
            ``max(0, len(tokens) - n + 1)``.
        """
        tokens: list[str] = self.tokenizer.character_tokenize(text)
        num_tokens: int = len(tokens)
        ngrams: list[tuple[str, ...]] = [
            tuple(tokens[i : i + self.n])
            for i in range(num_tokens - self.n + 1)
        ]
        return ngrams

    def _collect_ngram_counts(
        self, corpus: list[str]
    ) -> dict[str, Counter]:
        """Aggregate ``(context, next_token)`` counts across the entire corpus.

        Args:
            corpus: List of pre-processed text strings.

        Returns:
            Nested mapping: ``context_str → Counter({next_token: count})``.
        """
        ngram_counts: dict[str, Counter] = defaultdict(Counter)
        for text in corpus:
            for ngram in self._generate_ngrams(text):
                context: str = "".join(ngram[:-1])
                next_token: str = ngram[-1]
                ngram_counts[context][next_token] += 1
        return dict(ngram_counts)

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, corpus: list[str]) -> "NGramLanguageModel":
        """Estimate conditional probability distributions from *corpus*.

        Counts are normalised so that for every observed context
        :math:`c`, :math:`sum_w P(w | c) = 1.0`.

        Args:
            corpus: List of pre-processed text strings constituting the
                    training corpus.

        Returns:
            ``self`` (fluent interface).

        Raises:
            ValueError: If *corpus* is empty or no n-grams can be extracted.
        """
        if not corpus:
            raise ValueError("corpus must be a non-empty list of strings.")

        logger.info(
            "Fitting %d-gram model on corpus of %d documents …",
            self.n,
            len(corpus),
        )

        raw_counts: dict[str, Counter] = self._collect_ngram_counts(corpus)

        if not raw_counts:
            raise ValueError(
                f"No {self.n}-grams found — corpus may be too short for n={self.n}."
            )

        model: dict[str, dict[str, float]] = {}
        for context, next_tokens in raw_counts.items():
            context_total: int = sum(next_tokens.values())
            model[context] = {
                token: count / context_total
                for token, count in next_tokens.items()
            }

        self.model_ = model
        self.context_length_ = self.n - 1
        self.is_fitted_ = True

        unique_contexts: int = len(model)
        total_ngrams: int = sum(
            sum(v.values() for v in raw_counts.values())  # type: ignore[arg-type]
            if False else len(v)
            for v in model.values()
        )
        logger.info(
            "Model fitted — unique contexts: %d, total continuation types: %d.",
            unique_contexts,
            total_ngrams,
        )
        return self

    # ------------------------------------------------------------------
    # Conditional probability query
    # ------------------------------------------------------------------

    def conditional_distribution(
        self, context: str
    ) -> dict[str, float] | None:
        """Return ``P(· | context)`` for an observed context string.

        Args:
            context: Context string of length ``n - 1``.

        Returns:
            Dictionary mapping each observed continuation token to its
            conditional probability, or ``None`` when *context* is unseen.

        Raises:
            RuntimeError: If the model has not been fitted.
        """
        self._assert_fitted()
        return self.model_.get(context)  # type: ignore[union-attr]

    def vocabulary_coverage(self) -> int:
        """Return the number of distinct contexts observed during fitting."""
        self._assert_fitted()
        return len(self.model_)  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # Text generation
    # ------------------------------------------------------------------

    def generate(
        self,
        start_prompt: str,
        n_tokens: int,
        sampling_mode: Literal["greedy", "random"] = "random",
    ) -> str:
        """Generate text autoregressively from *start_prompt*.

        At each step the model looks up the conditional distribution for the
        most recent ``context_length_`` characters and either:

        * **greedy** — picks the argmax token, or
        * **random** — samples from the distribution using probability weights.

        Generation halts early if the current context has never been observed.

        Args:
            start_prompt: Seed string; must be at least ``context_length_``
                          characters long for the first context lookup.
            n_tokens: Number of additional tokens to generate beyond the prompt.
            sampling_mode: ``"greedy"`` for argmax decoding; ``"random"`` for
                           weighted random sampling.

        Returns:
            Full generated string including the original *start_prompt*.

        Raises:
            RuntimeError: If the model has not been fitted.
            ValueError: If *sampling_mode* is not ``"greedy"`` or ``"random"``.
        """
        self._assert_fitted()
        if sampling_mode not in ("greedy", "random"):
            raise ValueError(
                f"sampling_mode must be 'greedy' or 'random', got {sampling_mode!r}."
            )

        context_len: int = self.context_length_  # type: ignore[assignment]
        generated_tokens: list[str] = self.tokenizer.character_tokenize(start_prompt)

        for step in range(n_tokens):
            context_str: str = self.tokenizer.join_text(
                generated_tokens[-context_len:]
            )
            distribution: dict[str, float] | None = self.conditional_distribution(context_str)

            if distribution is None:
                logger.debug(
                    "Context %r unseen at step %d — stopping early.", context_str, step
                )
                break

            tokens_list: list[str] = list(distribution.keys())
            probs_list: list[float] = list(distribution.values())

            if sampling_mode == "greedy":
                next_token: str = tokens_list[_argmax(probs_list)]
            else:
                next_token = random.choices(tokens_list, weights=probs_list, k=1)[0]

            generated_tokens.append(next_token)

        generated_text: str = self.tokenizer.join_text(generated_tokens)
        logger.debug(
            "Generated %d tokens (%s mode) — total length %d chars.",
            n_tokens,
            sampling_mode,
            len(generated_text),
        )
        return generated_text

    # ------------------------------------------------------------------
    # Internal guard
    # ------------------------------------------------------------------

    def _assert_fitted(self) -> None:
        if not self.is_fitted_:
            raise RuntimeError(
                "NGramLanguageModel has not been fitted. Call .fit(corpus) first."
            )

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        status: str = (
            f"fitted, contexts={self.vocabulary_coverage()}"
            if self.is_fitted_
            else "unfitted"
        )
        return f"NGramLanguageModel(n={self.n}, {status})"
