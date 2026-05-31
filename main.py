"""
main.py
=======
Orchestration entry point for the Arabic SLM pre-training data pipeline.

Execution order
---------------
1. Configure structured logging (stdout + optional file handler).
2. Load and normalise the Google DeepMind AI-Foundations Arabic children's
   story corpus (200 stories, fetched from GCS).
3. **Task A — Tokeniser validation**
   Instantiate :class:`~src.tokenizer.CharacterTokenizer`, tokenise the first
   story line, and verify round-trip fidelity (tokenise → join == original).
4. **Task B — N-gram language model**
   Fit an :class:`~src.ngram_model.NGramLanguageModel` (n=4) on the full corpus
   and generate sample text using both greedy and stochastic decoding from a
   fixed Arabic seed prompt.
5. **Task C — CLM data pipeline**
   Build an :class:`~src.tokenizer.EnhancedTokenizer`, then call
   :func:`~src.data_pipeline.create_training_sequences` to produce
   ``inputs`` / ``targets`` arrays ready for Transformer SLM pre-training.
6. Print structured validation metrics to stdout and exit cleanly.

Usage::

    python main.py [--log-level {DEBUG,INFO,WARNING}] [--log-file PATH]
                   [--n-gram-order N] [--context-length L] [--n-overlap K]
                   [--n-tokens T] [--seed S]
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from src.data_pipeline import create_training_sequences
from src.ngram_model import NGramLanguageModel
from src.tokenizer import (
    CharacterTokenizer,
    EnhancedTokenizer,
    display_arabic,
    normalise_arabic,
)

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"

_CORPUS_URL = (
    "https://storage.googleapis.com/dm-educational/assets/"
    "ai_foundations/200-stories-ar.json"
)


def configure_logging(level: str, log_file: str | None = None) -> None:
    """Initialise root logger with console and optional file handlers.

    Args:
        level: Logging level string (``"DEBUG"``, ``"INFO"``, ``"WARNING"``).
        log_file: Optional file path for a persistent log; ``None`` disables
                  file logging.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=numeric_level,
        format=_LOG_FORMAT,
        datefmt=_DATE_FORMAT,
        handlers=handlers,
    )


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_corpus(url: str = _CORPUS_URL) -> list[str]:
    """Fetch and normalise the Arabic children's story corpus.

    Applies BiDi control character removal and diacritic stripping to every
    story before returning the cleaned corpus.

    Args:
        url: GCS URL of the JSON corpus file.

    Returns:
        List of normalised Arabic story strings.
    """
    logger.info("Fetching corpus from: %s", url)
    t0 = time.perf_counter()
    df: pd.DataFrame = pd.read_json(url)
    corpus: list[str] = [normalise_arabic(s) for s in df["story_ar"].tolist()]
    elapsed = time.perf_counter() - t0
    total_chars: int = sum(len(s) for s in corpus)
    logger.info(
        "Corpus loaded — %d stories, %d total characters (%.2fs).",
        len(corpus),
        total_chars,
        elapsed,
    )
    return corpus


# ---------------------------------------------------------------------------
# Task runners
# ---------------------------------------------------------------------------

def run_tokenizer_validation(corpus: list[str]) -> dict[str, Any]:
    """Task A — validate CharacterTokenizer round-trip fidelity.

    Tokenises the first line of the first story and verifies that joining the
    resulting tokens reconstructs the original string exactly.

    Args:
        corpus: Normalised corpus returned by :func:`load_corpus`.

    Returns:
        Dictionary of validation metrics.
    """
    logger.info("=" * 60)
    logger.info("TASK A — Character Tokenizer Validation")
    logger.info("=" * 60)

    tokenizer = CharacterTokenizer()
    first_line: str = corpus[0].split("\n")[0]

    tokens: list[str] = tokenizer.character_tokenize(first_line)
    rejoined: str = tokenizer.join_text(tokens)

    round_trip_ok: bool = rejoined == first_line
    metrics: dict[str, Any] = {
        "first_line_length": len(first_line),
        "token_count": len(tokens),
        "round_trip_fidelity": round_trip_ok,
    }

    logger.info("First line (RTL display): %s", display_arabic(first_line))
    logger.info("Token count            : %d", len(tokens))
    logger.info("Round-trip fidelity    : %s", "✓ PASS" if round_trip_ok else "✗ FAIL")

    if not round_trip_ok:
        logger.error("Round-trip check FAILED — tokeniser may be lossy.")

    return metrics


def run_ngram_model(
    corpus: list[str],
    n: int = 4,
    start_prompt: str = "يوم واحد",
    n_tokens: int = 50,
    seed: int | None = None,
) -> dict[str, Any]:
    """Task B — fit N-gram model and generate sample text in both modes.

    Args:
        corpus: Normalised training corpus.
        n: N-gram order.
        start_prompt: Arabic seed string for generation.
        n_tokens: Number of tokens to generate after the prompt.
        seed: Optional random seed for reproducible stochastic generation.

    Returns:
        Dictionary of generation metrics.
    """
    logger.info("=" * 60)
    logger.info("TASK B — N-gram Language Model  (n=%d)", n)
    logger.info("=" * 60)

    base_tokenizer = CharacterTokenizer()
    model = NGramLanguageModel(n=n, tokenizer=base_tokenizer)

    t0 = time.perf_counter()
    model.fit(corpus)
    fit_time = time.perf_counter() - t0
    logger.info(
        "Model fitted in %.3fs — unique contexts: %d.",
        fit_time,
        model.vocabulary_coverage(),
    )

    # Greedy generation
    greedy_text: str = model.generate(
        start_prompt=start_prompt,
        n_tokens=n_tokens,
        sampling_mode="greedy",
    )
    logger.info("GREEDY output  : %s", display_arabic(greedy_text))

    # Stochastic generation
    if seed is not None:
        import random
        random.seed(seed)
    random_text: str = model.generate(
        start_prompt=start_prompt,
        n_tokens=n_tokens,
        sampling_mode="random",
    )
    logger.info("RANDOM output  : %s", display_arabic(random_text))

    metrics: dict[str, Any] = {
        "n_gram_order": n,
        "unique_contexts": model.vocabulary_coverage(),
        "fit_time_seconds": round(fit_time, 4),
        "greedy_word_count": len(greedy_text.split()),
        "random_word_count": len(random_text.split()),
        "greedy_char_length": len(greedy_text),
        "random_char_length": len(random_text),
    }
    return metrics


def run_clm_pipeline(
    corpus: list[str],
    context_length: int = 256,
    n_overlap: int = 8,
) -> dict[str, Any]:
    """Task C — build EnhancedTokenizer and generate CLM training arrays.

    Args:
        corpus: Normalised training corpus.
        context_length: Transformer context window size :math:`L_{\\text{max}}`.
        n_overlap: Overlap between consecutive segmentation windows.

    Returns:
        Dictionary containing shape and memory statistics.
    """
    logger.info("=" * 60)
    logger.info(
        "TASK C — CLM Data Pipeline  "
        "(context_length=%d, n_overlap=%d)",
        context_length,
        n_overlap,
    )
    logger.info("=" * 60)

    # Build vocabulary-indexed tokenizer
    t0 = time.perf_counter()
    enhanced_tokenizer = EnhancedTokenizer(corpus)
    tok_time = time.perf_counter() - t0
    logger.info(
        "EnhancedTokenizer built in %.3fs — vocabulary_size=%d.",
        tok_time,
        enhanced_tokenizer.vocabulary_size,
    )

    # Build CLM arrays
    t1 = time.perf_counter()
    inputs: np.ndarray
    targets: np.ndarray
    inputs, targets = create_training_sequences(
        corpus,
        context_length=context_length,
        n_overlap=n_overlap,
        tokenizer=enhanced_tokenizer,
    )
    pipeline_time = time.perf_counter() - t1

    inputs_mb = inputs.nbytes / (1024 ** 2)
    targets_mb = targets.nbytes / (1024 ** 2)

    logger.info("inputs  shape  : %s  (%.2f MB)", inputs.shape, inputs_mb)
    logger.info("targets shape  : %s  (%.2f MB)", targets.shape, targets_mb)
    logger.info("Pipeline time  : %.3fs", pipeline_time)

    # Spot-check: first window CLM alignment
    if len(inputs) > 0:
        mismatch = int(np.sum(inputs[0, 1:] != targets[0, :-1]))
        logger.info(
            "CLM shift alignment check (window 0): %s  [mismatches=%d]",
            "✓ PASS" if mismatch == 0 else "✗ FAIL",
            mismatch,
        )

    metrics: dict[str, Any] = {
        "vocabulary_size": enhanced_tokenizer.vocabulary_size,
        "context_length": context_length,
        "n_overlap": n_overlap,
        "num_sequences": int(inputs.shape[0]),
        "inputs_shape": list(inputs.shape),
        "targets_shape": list(targets.shape),
        "inputs_size_mb": round(inputs_mb, 3),
        "targets_size_mb": round(targets_mb, 3),
        "pipeline_time_seconds": round(pipeline_time, 4),
    }
    return metrics


# ---------------------------------------------------------------------------
# Metrics summary
# ---------------------------------------------------------------------------

def print_summary(
    task_a: dict[str, Any],
    task_b: dict[str, Any],
    task_c: dict[str, Any],
) -> None:
    """Print a structured validation summary to stdout.

    Args:
        task_a: Metrics from :func:`run_tokenizer_validation`.
        task_b: Metrics from :func:`run_ngram_model`.
        task_c: Metrics from :func:`run_clm_pipeline`.
    """
    divider = "=" * 60
    print(f"\n{divider}")
    print("  ARABIC SLM PIPELINE — VALIDATION SUMMARY")
    print(divider)

    print("\n[Task A] Character Tokenizer")
    for k, v in task_a.items():
        print(f"  {k:<30} {v}")

    print("\n[Task B] N-gram Language Model")
    for k, v in task_b.items():
        print(f"  {k:<30} {v}")

    print("\n[Task C] CLM Data Pipeline")
    for k, v in task_c.items():
        print(f"  {k:<30} {v}")

    print(f"\n{divider}\n")


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Arabic SLM pre-training data pipeline orchestrator.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING"],
        help="Root logging verbosity.",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        metavar="PATH",
        help="Optional path for persistent log output.",
    )
    parser.add_argument("--n-gram-order", type=int, default=4, metavar="N",
                        help="N-gram model order.")
    parser.add_argument("--context-length", type=int, default=256, metavar="L",
                        help="Transformer context window length.")
    parser.add_argument("--n-overlap", type=int, default=8, metavar="K",
                        help="Token overlap between segmentation windows.")
    parser.add_argument("--n-tokens", type=int, default=50, metavar="T",
                        help="Tokens to generate from the n-gram model.")
    parser.add_argument("--seed", type=int, default=42, metavar="S",
                        help="Random seed for stochastic generation.")
    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Orchestrate the full pipeline and exit with code 0 on success."""
    parser = _build_parser()
    args = parser.parse_args()

    configure_logging(level=args.log_level, log_file=args.log_file)

    logger.info("╔══════════════════════════════════════════════════════╗")
    logger.info("║  Arabic SLM Pre-training Pipeline                   ║")
    logger.info("║  Google DeepMind AI Foundations · Challenge Lab     ║")
    logger.info("╚══════════════════════════════════════════════════════╝")

    # ------------------------------------------------------------------
    # 1. Load corpus
    # ------------------------------------------------------------------
    corpus: list[str] = load_corpus()

    # ------------------------------------------------------------------
    # 2. Task A — tokeniser
    # ------------------------------------------------------------------
    task_a_metrics = run_tokenizer_validation(corpus)

    # ------------------------------------------------------------------
    # 3. Task B — n-gram model
    # ------------------------------------------------------------------
    task_b_metrics = run_ngram_model(
        corpus,
        n=args.n_gram_order,
        n_tokens=args.n_tokens,
        seed=args.seed,
    )

    # ------------------------------------------------------------------
    # 4. Task C — CLM data pipeline
    # ------------------------------------------------------------------
    task_c_metrics = run_clm_pipeline(
        corpus,
        context_length=args.context_length,
        n_overlap=args.n_overlap,
    )

    # ------------------------------------------------------------------
    # 5. Summary
    # ------------------------------------------------------------------
    print_summary(task_a_metrics, task_b_metrics, task_c_metrics)

    logger.info("Pipeline completed successfully.")
    sys.exit(0)


if __name__ == "__main__":
    main()
