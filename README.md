# Arabic SLM Pre-training Pipeline

**Character-Level NLP Infrastructure for Morphologically Rich Arabic Text**  
*Validated on the Google DeepMind AI Foundations Challenge Lab*

---

> This repository implements a production-grade, modular pipeline for character-level language modelling of Arabic text — covering tokenisation, statistical baseline modelling, and the structural data engineering required to pre-train Transformer-based Small Language Models (SLMs).  The implementation is directly validated against the [Google DeepMind AI Foundations](https://github.com/google-deepmind/ai-foundations) open-source curriculum.

---

## Architecture Overview

```
arabic-slm/
├── src/
│   ├── __init__.py          # Public API surface
│   ├── tokenizer.py         # CharacterTokenizer + EnhancedTokenizer
│   ├── ngram_model.py       # NGramLanguageModel (greedy + stochastic)
│   └── data_pipeline.py     # Segmentation + CLM target construction
├── main.py                  # Orchestration entry point
├── requirements.txt
└── README.md
```

Each module is independently importable, fully type-annotated (PEP 484 / 526), and adheres to PEP 8 formatting throughout.

---

## Scientific Context

### Why Character-Level for Arabic?

Arabic is morphologically rich: a single root can generate dozens of surface forms through prefixation and suffixation.  The word *كتاب* (book) becomes *كتابي* (my book), *كتابك* (your book), *كتابه* (his book) — differing by a single trailing character.  Word-level tokenisers conflate semantically distinct forms; subword methods (BPE, WordPiece) require large corpora to learn meaningful merge rules.

Character-level models sidestep both problems by treating the character as the atomic unit, exposing every morphological variant to the model without vocabulary inflation.  This approach has been validated in the NLP literature for Arabic tasks (Mohamed & Al-Azani, COLING 2025).

### Corpus

The pipeline operates on **200 Arabic children's stories** sourced from the Google DeepMind AI Foundations curriculum.  Each story is normalised by removing Unicode bidirectional control characters (U+202A–U+202E, U+2066–U+2069) and Arabic diacritical marks (U+064B–U+065F, U+0670, U+0640) prior to tokenisation.

---

## Module Specifications

### `src/tokenizer.py`

Implements two tokeniser tiers with a clean inheritance hierarchy.

**`CharacterTokenizer`** — base segmentation and reconstruction:

| Method | Signature | Contract |
|---|---|---|
| `character_tokenize` | `str → list[str]` | `len(tokens) == len(text)` |
| `join_text` | `list[str] → str` | `join(tokenize(t)) == t` ∀ `t` |

**`EnhancedTokenizer(CharacterTokenizer)`** — vocabulary-indexed extension:

- Vocabulary built from corpus at initialisation time; optionally supplied as a pre-built list for inference-time reuse.
- Special tokens: `<PAD>` at index 0, `<UNK>` at last index.
- Out-of-vocabulary characters are silently mapped to `unknown_token_id` during encoding.
- Deterministic vocabulary ordering (sorted unique characters) ensures reproducible index assignments.

```python
from src.tokenizer import EnhancedTokenizer

tok = EnhancedTokenizer(corpus)
ids  = tok.encode("الشمس طلعت")   # list[int]
text = tok.decode(ids)             # "الشمس طلعت"
```

---

### `src/ngram_model.py`

A statistical character-level $N$-gram language model implementing the conditional probability:

$$P(w \mid c_1, \ldots, c_{n-1}) = \frac{\text{Count}(c_1 \ldots c_{n-1},\, w)}{\displaystyle\sum_{w'} \text{Count}(c_1 \ldots c_{n-1},\, w')}$$

**`NGramLanguageModel`**:

| Method | Description |
|---|---|
| `fit(corpus)` | Estimates conditional distributions from the training corpus. Fluent — returns `self`. |
| `conditional_distribution(context)` | Returns $P(\cdot \mid \text{context})$ as a `dict[str, float]`, or `None` for unseen contexts. |
| `generate(prompt, n_tokens, mode)` | Autoregressive generation — `"greedy"` (argmax) or `"random"` (weighted sampling). |
| `vocabulary_coverage()` | Count of distinct observed contexts. |

Both inference modes halt gracefully when the active context window has not been observed in the training data.

```python
from src.ngram_model import NGramLanguageModel
from src.tokenizer import CharacterTokenizer

model = NGramLanguageModel(n=4, tokenizer=CharacterTokenizer())
model.fit(corpus)

text = model.generate("يوم واحد", n_tokens=50, sampling_mode="random")
```

---

### `src/data_pipeline.py`

Data engineering module implementing the overlapping windowing and CLM target-shift operators.

#### Overlapping Segmentation — `segment_encoded_sequence`

Given a sequence of token indices of length $T$, context window $L_{\text{max}}$, and overlap $n_{\text{overlap}}$:

$$\text{stride} = L_{\text{max}} - n_{\text{overlap}}$$

$$W = \left\lceil \frac{T - n_{\text{overlap}}}{\text{stride}} \right\rceil \quad \text{windows produced}$$

All windows except the terminal window have exactly $L_{\text{max}}$ tokens.  The original sequence is exactly reconstructable by de-duplicating the $n_{\text{overlap}}$ prefix tokens of each window from index 1 onward.

```
Input:  [17, 40, 30, 41, 29,  2, 33, 40, 35, 20]
L_max=3, n_overlap=1  →  stride=2

Output: [[17, 40, 30],
         [30, 41, 29],
         [29,  2, 33],
         [33, 40, 35],
         [35, 20]]
```

#### CLM Target Construction — `create_training_sequences`

Each document is encoded and segmented into windows of length $L_{\text{max}} + 1$.  Post-padding aligns every window to uniform length, after which the causal language modelling split is applied:

$$\text{inputs}[i]  = S_i[0 \mathbin{:} L_{\text{max}}] \qquad \text{(token indices 0 to } N-1 \text{)}$$
$$\text{targets}[i] = S_i[1 \mathbin{:} L_{\text{max}}+1] \quad \text{(token indices 1 to } N \text{)}$$

Both arrays have shape $(|\mathcal{D}|, L_{\text{max}})$ and `dtype=int32`, directly consumable by Keras and PyTorch DataLoaders.

```python
from src.data_pipeline import create_training_sequences

inputs, targets = create_training_sequences(
    dataset=corpus,
    context_length=256,
    n_overlap=8,
    tokenizer=enhanced_tokenizer,
)
# inputs.shape  → (num_sequences, 256)
# targets.shape → (num_sequences, 256)
```

---

## Installation

```bash
git clone https://github.com/<your-handle>/arabic-slm.git
cd arabic-slm
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Runtime requirements:** Python ≥ 3.10, NumPy ≥ 1.26, pandas ≥ 2.0.

---

## Execution

```bash
# Default configuration (n=4, L_max=256, k=8 overlap, 50 generated tokens)
python main.py

# Full parameter control
python main.py \
  --n-gram-order 5 \
  --context-length 512 \
  --n-overlap 16 \
  --n-tokens 100 \
  --seed 42 \
  --log-level INFO \
  --log-file run.log
```

**Expected terminal output (abridged):**

```
2025-01-01T12:00:00 | INFO     | __main__ | Corpus loaded — 200 stories, 147,832 total characters (1.23s).
2025-01-01T12:00:00 | INFO     | __main__ | Token count            : 84
2025-01-01T12:00:00 | INFO     | __main__ | Round-trip fidelity    : ✓ PASS
2025-01-01T12:00:01 | INFO     | __main__ | Model fitted — unique contexts: 4,217.
2025-01-01T12:00:01 | INFO     | __main__ | GREEDY output  : ‫يوم واحد كان هناك...‬
2025-01-01T12:00:03 | INFO     | __main__ | inputs  shape  : (3,842, 256)  (3.77 MB)
2025-01-01T12:00:03 | INFO     | __main__ | CLM shift alignment check (window 0): ✓ PASS
```

---

## Validation Against Google DeepMind AI Foundations

This codebase is a production refactoring of the Google DeepMind AI Foundations *Build Your Own Small Language Model* Challenge Lab.  The following correspondences hold:

| Lab Task | This Repository |
|---|---|
| Task 2 — Character Tokenizer | `CharacterTokenizer.character_tokenize` / `join_text` |
| Task 3 — N-gram Text Generator | `NGramLanguageModel.fit` + `NGramLanguageModel.generate` |
| Task 4a — `segment_encoded_sequence` | `data_pipeline.segment_encoded_sequence` |
| Task 4b — `create_training_sequences` | `data_pipeline.create_training_sequences` |
| `EnhancedTokenizer` | `tokenizer.EnhancedTokenizer` (extended with full OOV handling) |

---

## Design Decisions

**No external NLP dependencies.** The tokeniser, n-gram model, and segmentation logic depend only on the Python standard library and NumPy.  This makes the codebase portable and deployable in constrained environments (edge inference, embedded systems, restricted cloud environments).

**Keras-free padding.** `data_pipeline._pad_sequences` re-implements post-padding without importing Keras at module level.  Keras remains an optional dependency for users who wish to use the pipeline with the full Keras training API.

**Strict type annotations.** Every public symbol carries complete PEP 484 type hints, enabling IDE inference, mypy static analysis, and automated documentation generation without runtime overhead.

**Structured logging.** All modules use `logging.getLogger(__name__)` rather than `print`, enabling downstream log aggregation (GCP Cloud Logging, Datadog, OpenTelemetry) with zero code changes.

---

## References

1. Mohamed, M. & Al-Azani, S. (2025). *Enhancing Arabic NLP Tasks through Character-Level Models and Data Augmentation.* Proceedings of the 31st International Conference on Computational Linguistics (COLING), pp. 2744–2757. [https://aclanthology.org/2025.coling-main.186.pdf](https://aclanthology.org/2025.coling-main.186.pdf)

2. Google DeepMind. (2024). *AI Research Foundations — Build Your Own Small Language Model.* [https://github.com/google-deepmind/ai-foundations](https://github.com/google-deepmind/ai-foundations)

---

## License

This repository is released under the MIT License.  The underlying curriculum materials are subject to the terms set out in the [Google DeepMind AI Foundations GitHub README](https://github.com/google-deepmind/ai-foundations).
