r"""
src/data_pipeline.py
====================
Advanced data engineering pipeline for Causal Language Modelling (CLM)
pre-training of character-level Transformer-based Small Language Models (SLMs).

Core responsibilities
---------------------
1. **Overlapping segmentation** — :func:`segment_encoded_sequence` chunks a
   variable-length encoded sequence into fixed-size windows of length
   :math:`L_{\text{max}}` with configurable token overlap :math:`n_{\text{overlap}}`.

2. **CLM target construction** — :func:`create_training_sequences` implements
   the standard autoregressive target shift:

   .. math::

       \text{inputs}  &= S[0 \mathbin{:} N-1] \\
       \text{targets} &= S[1 \mathbin{:} N]

   where :math:`S` is a padded sequence of length :math:`L_{\text{max}} + 1`.

3. **Dataset encoding** — the full corpus is encoded via
   :class:`~src.tokenizer.EnhancedTokenizer` and segmented before being
   stacked into ``numpy`` arrays consumable by Keras / PyTorch training loops.

Window stride formula
---------------------
For a window of length :math:`L_{\text{max}}` with overlap
:math:`n_{\text{overlap}}`:

.. math::

    \text{stride} = L_{\text{max}} - n_{\text{overlap}}

The number of windows :math:`W` produced from a sequence of length :math:`T` is

.. math::

    W = \left\lceil \frac{T - n_{\text{overlap}}}{\text{stride}} \right\rceil
"""

from __future__ import annotations

import logging

import numpy as np

from src.tokenizer import EnhancedTokenizer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sequence segmentation
# ---------------------------------------------------------------------------

def segment_encoded_sequence(
    sequence: list[int],
    max_length: int,
    n_overlap: int,
) -> list[list[int]]:
    """Partition an encoded token sequence into overlapping fixed-length windows.

    The sliding window advances ``stride = max_length - n_overlap`` positions
    between consecutive windows.  All windows except the last are exactly
    ``max_length`` tokens; the final window may be shorter if the sequence
    length is not an exact multiple of the stride.

    Example::

        sequence  = [17, 40, 30, 41, 29,  2, 33, 40, 35, 20]
        max_length = 3
        n_overlap  = 1

        Returns:
            [[17, 40, 30],
             [30, 41, 29],
             [29,  2, 33],
             [33, 40, 35],
             [35, 20]]

    Args:
        sequence: Flat list of integer token indices.
        max_length: Maximum number of tokens in each output window
                    (:math:`L_{\\text{max}}`).
        n_overlap: Number of tokens shared between consecutive windows
                   (:math:`n_{\\text{overlap}}`).

    Returns:
        List of windows; each window is a ``list[int]``.  All windows except
        the last have exactly ``max_length`` elements; the last may be shorter.

    Raises:
        ValueError: If ``max_length < 1``, ``n_overlap < 0``, or
                    ``n_overlap >= max_length`` (which would produce zero or
                    negative stride, causing an infinite loop).
    """
    if max_length < 1:
        raise ValueError(f"max_length must be ≥ 1, got {max_length}.")
    if n_overlap < 0:
        raise ValueError(f"n_overlap must be ≥ 0, got {n_overlap}.")
    if n_overlap >= max_length:
        raise ValueError(
            f"n_overlap ({n_overlap}) must be strictly less than "
            f"max_length ({max_length}); stride would be ≤ 0."
        )

    if not sequence:
        logger.debug("segment_encoded_sequence received an empty sequence — returning [].")
        return []

    stride: int = max_length - n_overlap
    subsequences: list[list[int]] = []
    seq_len: int = len(sequence)

    start: int = 0
    while start < seq_len:
        window: list[int] = sequence[start : start + max_length]
        subsequences.append(window)
        # If this window already reached (or passed) the end, stop.
        if start + max_length >= seq_len:
            break
        start += stride

    logger.debug(
        "Segmented sequence of length %d → %d windows "
        "(max_length=%d, n_overlap=%d, stride=%d).",
        seq_len,
        len(subsequences),
        max_length,
        n_overlap,
        stride,
    )
    return subsequences


# ---------------------------------------------------------------------------
# CLM training sequence construction
# ---------------------------------------------------------------------------

def create_training_sequences(
    dataset: list[str],
    context_length: int,
    n_overlap: int,
    tokenizer: EnhancedTokenizer,
) -> tuple[np.ndarray, np.ndarray]:
    """Build input / target arrays for autoregressive CLM pre-training.

    Processing pipeline per document:

    1. Encode text → ``list[int]`` via ``tokenizer.encode``.
    2. Segment into overlapping windows of length ``context_length + 1``
       (the extra token is required to produce both ``inputs`` and ``targets``
       after the one-position shift).
    3. Post-pad each window to ``context_length + 1`` with ``pad_token_id``.
    4. Split each padded window:

       * ``inputs[i]  = window[0 : context_length]``   (indices 0 … N−1)
       * ``targets[i] = window[1 : context_length + 1]`` (indices 1 … N)

    The resulting arrays are directly consumable by a Keras ``model.fit`` call.

    Args:
        dataset: List of raw (pre-processed) text strings.
        context_length: Model input context length :math:`L_{\\text{max}}`.
                        Corresponds to the Transformer's maximum sequence length.
        n_overlap: Token overlap between consecutive windows during segmentation.
        tokenizer: :class:`~src.tokenizer.EnhancedTokenizer` instance whose
                   ``encode`` method converts text to integer token indices.

    Returns:
        Tuple ``(inputs, targets)`` where both arrays have shape
        ``(num_sequences, context_length)`` and dtype ``int32``.

    Raises:
        ValueError: If ``context_length < 1``, ``n_overlap < 0``, or
                    ``n_overlap >= context_length + 1``.
    """
    if context_length < 1:
        raise ValueError(f"context_length must be ≥ 1, got {context_length}.")
    if n_overlap < 0:
        raise ValueError(f"n_overlap must be ≥ 0, got {n_overlap}.")

    # Segmentation length is one token longer than the model's maximum input
    # length to accommodate the CLM target shift.
    segmentation_length: int = context_length + 1

    if n_overlap >= segmentation_length:
        raise ValueError(
            f"n_overlap ({n_overlap}) must be < segmentation_length "
            f"({segmentation_length} = context_length + 1)."
        )

    pad_token_id: int = tokenizer.pad_token_id
    encoded_tokens: list[list[int]] = []

    logger.info(
        "Building CLM training sequences — "
        "corpus_size=%d, context_length=%d, n_overlap=%d, segmentation_length=%d.",
        len(dataset),
        context_length,
        n_overlap,
        segmentation_length,
    )

    for idx, text in enumerate(dataset):
        token_ids: list[int] = tokenizer.encode(text)
        segments: list[list[int]] = segment_encoded_sequence(
            token_ids, segmentation_length, n_overlap
        )
        encoded_tokens.extend(segments)
        if (idx + 1) % 50 == 0:
            logger.debug("Processed %d / %d documents …", idx + 1, len(dataset))

    logger.info(
        "Total segments before padding: %d.", len(encoded_tokens)
    )

    # Post-pad to uniform length with pad_token_id.
    padded: np.ndarray = _pad_sequences(
        encoded_tokens,
        maxlen=segmentation_length,
        pad_value=pad_token_id,
    )

    # CLM target shift: input tracks [0, N-1], target tracks [1, N].
    inputs: np.ndarray = padded[:, :-1].astype(np.int32)   # shape: (S, context_length)
    targets: np.ndarray = padded[:, 1:].astype(np.int32)   # shape: (S, context_length)

    logger.info(
        "create_training_sequences complete — "
        "inputs.shape=%s, targets.shape=%s.",
        inputs.shape,
        targets.shape,
    )
    return inputs, targets


# ---------------------------------------------------------------------------
# Internal padding helper (avoids Keras dependency at module level)
# ---------------------------------------------------------------------------

def _pad_sequences(
    sequences: list[list[int]],
    maxlen: int,
    pad_value: int = 0,
) -> np.ndarray:
    """Post-pad a list of variable-length integer sequences to a fixed length.

    Sequences longer than *maxlen* are **truncated from the left** (pre-truncation)
    to remain consistent with Keras ``pad_sequences`` default behaviour.

    Args:
        sequences: List of variable-length integer lists.
        maxlen: Target uniform length.
        pad_value: Integer value used for padding positions.

    Returns:
        ``numpy.ndarray`` of shape ``(len(sequences), maxlen)`` and dtype
        ``int32``.
    """
    num_seqs: int = len(sequences)
    result: np.ndarray = np.full(
        (num_seqs, maxlen), fill_value=pad_value, dtype=np.int32
    )
    for i, seq in enumerate(sequences):
        truncated = seq[-maxlen:]          # left-truncate if necessary
        result[i, : len(truncated)] = truncated
    return result
