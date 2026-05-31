"""
src/tokenizer.py
================
Production-grade character-level tokenizer for morphologically rich Arabic text.

Implements two tokenizer tiers:
  - CharacterTokenizer: base segmentation and reconstruction with BiDi / diacritic
    normalization, following the preprocessing strategy validated in the
    Google DeepMind AI Foundations challenge lab.
  - EnhancedTokenizer: vocabulary-indexed extension supporting encode / decode
    with full OOV handling, PAD / UNK special tokens, and deterministic
    vocabulary construction.

Design notes
------------
* Arabic is morphologically rich and benefits from character-level granularity
  rather than word-level tokenisation (Mohamed & Al-Azani, 2025, COLING).
* The vocabulary is built from a corpus at init time; a pre-built vocabulary
  list may optionally be supplied to support inference-time re-use.
* All methods are pure functions of their arguments — no hidden mutable state
  outside ``self``.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Unicode range constants
# ---------------------------------------------------------------------------

_BIDI_CONTROL_PATTERN: re.Pattern[str] = re.compile(
    r"[\u202A-\u202E\u2066-\u2069]"
)
_ARABIC_DIACRITIC_PATTERN: re.Pattern[str] = re.compile(
    r"[\u064B-\u065F\u0670\u0640]"
)
_RTL_OVERRIDE: str = "\u202E"
_PDF_CHAR: str = "\u202C"


# ---------------------------------------------------------------------------
# Text normalisation helpers (module-level for reuse)
# ---------------------------------------------------------------------------

def clean_bidi_chars(text: str) -> str:
    """Remove Unicode bidirectional control characters from *text*.

    Args:
        text: Raw input string potentially containing BiDi control characters
              in the range U+202A–U+202E and U+2066–U+2069.

    Returns:
        Sanitised string with all BiDi control characters stripped.
    """
    return _BIDI_CONTROL_PATTERN.sub("", text)


def remove_diacritics(text: str) -> str:
    """Strip Arabic diacritical marks and the tatweel extension character.

    Diacritics (U+064B–U+065F, U+0670) and tatweel (U+0640) are removed to
    reduce vocabulary size while preserving lexical content.

    Args:
        text: Arabic string, optionally carrying short-vowel diacritics.

    Returns:
        Normalised string with diacritics removed.
    """
    return _ARABIC_DIACRITIC_PATTERN.sub("", text)


def normalise_arabic(text: str) -> str:
    """Apply the full normalisation pipeline: BiDi removal → diacritic removal.

    Args:
        text: Raw Arabic text.

    Returns:
        Clean, normalised Arabic string ready for tokenisation.
    """
    text = clean_bidi_chars(text)
    text = remove_diacritics(text)
    return text


def display_arabic(text: str) -> str:
    """Wrap *text* in RTL override characters for terminal display.

    Args:
        text: Arabic string to render right-to-left in a terminal.

    Returns:
        String wrapped with U+202E (RIGHT-TO-LEFT OVERRIDE) and U+202C
        (POP DIRECTIONAL FORMATTING) for correct terminal rendering.
    """
    return f"{_RTL_OVERRIDE}{text}{_PDF_CHAR}"


# ---------------------------------------------------------------------------
# Base tokenizer
# ---------------------------------------------------------------------------

class CharacterTokenizer:
    """Segment and reconstruct Arabic text at character granularity.

    This class implements the minimum interface required by the n-gram model
    and data pipeline:

    * ``character_tokenize`` — split a string into a list of single-character
      tokens preserving original ordering.
    * ``join_text`` — reconstruct a string from a token list.

    The tokenizer does **not** perform normalisation by default; callers should
    pre-process with :func:`normalise_arabic` when required.

    Example::

        >>> tok = CharacterTokenizer()
        >>> tokens = tok.character_tokenize("الشمس طلعت")
        >>> tok.join_text(tokens)
        'الشمس طلعت'
    """

    def character_tokenize(self, text: str) -> list[str]:
        """Split *text* into a list of single-character string tokens.

        Args:
            text: Input string (any Unicode content).

        Returns:
            Ordered list of single-character tokens. An empty string yields
            an empty list.
        """
        if not isinstance(text, str):
            raise TypeError(
                f"Expected str, got {type(text).__name__!r}. "
                "Pass pre-processed text as a Python str."
            )
        tokens: list[str] = list(text)
        logger.debug("Tokenised %d characters from input of length %d.", len(tokens), len(text))
        return tokens

    def join_text(self, tokens: list[str]) -> str:
        """Reconstruct a string from a list of character *tokens*.

        Args:
            tokens: Ordered list of single-character (or multi-character)
                    string tokens.

        Returns:
            Concatenated string. Empty list yields an empty string.

        Raises:
            TypeError: If *tokens* is not a list, or any element is not a str.
        """
        if not isinstance(tokens, list):
            raise TypeError(
                f"Expected list[str], got {type(tokens).__name__!r}."
            )
        non_str = [i for i, t in enumerate(tokens) if not isinstance(t, str)]
        if non_str:
            raise TypeError(
                f"Non-str elements at indices {non_str[:5]}. "
                "All tokens must be str objects."
            )
        text: str = "".join(tokens)
        logger.debug("Joined %d tokens into string of length %d.", len(tokens), len(text))
        return text


# ---------------------------------------------------------------------------
# Enhanced (vocabulary-indexed) tokenizer
# ---------------------------------------------------------------------------

class EnhancedTokenizer(CharacterTokenizer):
    """Vocabulary-indexed character tokenizer with encode / decode support.

    Extends :class:`CharacterTokenizer` with:

    * A deterministic vocabulary built from a corpus (or supplied externally).
    * Bidirectional token ↔ index mappings.
    * Special ``<PAD>`` (index 0) and ``<UNK>`` (last index) tokens.
    * :meth:`encode` — text → ``list[int]``, with OOV → ``<UNK>``.
    * :meth:`decode` — ``list[int]`` → text, with unknown index → ``<UNK>``.

    Args:
        corpus: List of text strings from which the vocabulary is inferred.
                Ignored when *vocabulary* is supplied explicitly.
        vocabulary: Pre-built vocabulary list (must include ``<PAD>`` and
                    ``<UNK>``). When ``None``, the vocabulary is derived from
                    *corpus*.

    Attributes:
        vocabulary (list[str]): Ordered list of all tokens including specials.
        vocabulary_size (int): Total number of distinct tokens.
        pad_token_id (int): Integer index of the ``<PAD>`` token (always 0).
        unknown_token_id (int): Integer index of the ``<UNK>`` token.
        token_to_index (dict[str, int]): Forward mapping token → index.
        index_to_token (dict[int, str]): Reverse mapping index → token.
    """

    UNKNOWN_TOKEN: str = "<UNK>"
    PAD_TOKEN: str = "<PAD>"

    def __init__(
        self,
        corpus: list[str],
        vocabulary: Optional[list[str]] = None,
    ) -> None:
        super().__init__()

        if vocabulary is None:
            if isinstance(corpus, str):
                corpus = [corpus]
                logger.warning(
                    "corpus was a bare str; wrapped in a list. "
                    "Pass a list[str] to suppress this warning."
                )
            all_tokens: list[str] = []
            for text in corpus:
                all_tokens.extend(self.character_tokenize(text))

            base_vocab: list[str] = self._build_vocabulary(all_tokens)
            self.vocabulary = [self.PAD_TOKEN] + base_vocab + [self.UNKNOWN_TOKEN]
        else:
            self.vocabulary = vocabulary

        self.vocabulary_size: int = len(self.vocabulary)

        # Build bidirectional index mappings
        self.token_to_index: dict[str, int] = {}
        self.index_to_token: dict[int, str] = {}
        for index, token in enumerate(self.vocabulary):
            self.token_to_index[token] = index
            self.index_to_token[index] = token

        self.pad_token_id: int = self.token_to_index[self.PAD_TOKEN]
        self.unknown_token_id: int = self.token_to_index[self.UNKNOWN_TOKEN]

        logger.info(
            "EnhancedTokenizer initialised — vocabulary_size=%d, "
            "pad_token_id=%d, unknown_token_id=%d.",
            self.vocabulary_size,
            self.pad_token_id,
            self.unknown_token_id,
        )

    # ------------------------------------------------------------------
    # Vocabulary construction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_vocabulary(tokens: list[str]) -> list[str]:
        """Derive a sorted, deduplicated vocabulary from a flat token list.

        Args:
            tokens: All character tokens extracted from the training corpus.

        Returns:
            Alphabetically sorted list of unique tokens (special tokens
            excluded — they are inserted by the caller).
        """
        return sorted(set(tokens))

    # ------------------------------------------------------------------
    # Encode / decode
    # ------------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        """Convert a text string into a list of vocabulary indices.

        Out-of-vocabulary characters are mapped to ``unknown_token_id``.

        Args:
            text: Input string to encode.

        Returns:
            List of integer indices, one per character token.
        """
        indices: list[int] = []
        for token in self.character_tokenize(text):
            indices.append(
                self.token_to_index.get(token, self.unknown_token_id)
            )
        logger.debug("Encoded %d characters → %d indices.", len(text), len(indices))
        return indices

    def decode(self, indices: int | list[int]) -> str:
        """Convert a list (or single integer) of indices back into text.

        Unknown indices are replaced with the ``<UNK>`` token string.

        Args:
            indices: A single integer or a list of integers to decode.

        Returns:
            Decoded text string.
        """
        if isinstance(indices, int):
            indices = [indices]
        tokens: list[str] = [
            self.index_to_token.get(idx, self.UNKNOWN_TOKEN)
            for idx in indices
        ]
        text: str = self.join_text(tokens)
        logger.debug("Decoded %d indices → string of length %d.", len(indices), len(text))
        return text

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"EnhancedTokenizer("
            f"vocabulary_size={self.vocabulary_size}, "
            f"pad_token_id={self.pad_token_id}, "
            f"unknown_token_id={self.unknown_token_id})"
        )

    def __len__(self) -> int:
        return self.vocabulary_size
