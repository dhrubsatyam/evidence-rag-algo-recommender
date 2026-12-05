"""Dataset and weak-label construction for the neural family tagger.

Labels are derived from algorithm-name mentions in the title and
abstract. An abstract can carry several family labels; families with no
mention get a 0. This is weak supervision: a mention is not proof the
paper is *about* that algorithm, so the model learns mention patterns,
not ground-truth algorithm relevance.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

# "linear" was dropped: only 6/671 LLM-labeled abstracts are primarily
# about linear models, which is too few positives to learn (its F1 ~0
# dominated the 4-class macro-F1). Documented in outputs/neural/metrics.json.
FAMILIES = [
    "instance_kernel",
    "tree_ensemble",
    "neural",
]

FAMILY_PATTERNS = {
    "linear": [
        "logistic regression",
        "logistic regressions",
        "regularized logistic regression",
        "linear discriminant analysis",
        "linear classifier",
        "linear classifiers",
        "linear model",
        "linear models",
        "naive bayes",
        "naive bayes classifier",
    ],
    "instance_kernel": [
        "k-nearest neighbors",
        "k-nearest neighbour",
        "knn",
        "support vector machine",
        "support vector machines",
        "support vector",
        "svm",
        "kernel method",
        "kernel methods",
    ],
    "tree_ensemble": [
        "decision tree",
        "decision trees",
        "random forest",
        "random forests",
        "extra trees",
        "gradient boosting",
        "gradient boosting machines",
        "xgboost",
        "lightgbm",
        "catboost",
        "gbm",
    ],
    "neural": [
        "multilayer perceptron",
        "mlp",
        "neural network",
        "neural networks",
        "deep learning",
        "deep neural",
        "deep neural network",
        "feedforward network",
        "feed-forward network",
    ],
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def weak_labels(title: str, abstract: str) -> np.ndarray:
    """Multi-hot family labels from keyword mentions. Returns float32 vector."""
    blob = f" {title} {abstract}".lower()
    labels = np.zeros(len(FAMILIES), dtype=np.float32)
    for idx, family in enumerate(FAMILIES):
        for pattern in FAMILY_PATTERNS[family]:
            # word-boundary match so abbreviations like "svm"/"mlp" don't
            # fire inside unrelated tokens
            if re.search(rf"\b{re.escape(pattern)}\b", blob):
                labels[idx] = 1.0
                break
    return labels


def load_llm_labels(path: str | Path) -> dict[str, np.ndarray]:
    """Load LLM-assigned family labels keyed by arxiv_id."""
    labels: dict[str, np.ndarray] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            vec = np.zeros(len(FAMILIES), dtype=np.float32)
            for fam in row.get("labels") or []:
                if fam in FAMILIES:
                    vec[FAMILIES.index(fam)] = 1.0
            labels[row["arxiv_id"]] = vec
    return labels


def load_corpus(path: str | Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_vocab(records: list[dict], max_vocab: int = 15000) -> dict[str, int]:
    """Most-frequent tokens -> id. id 0 is reserved for padding."""
    from collections import Counter

    counts: Counter[str] = Counter()
    for record in records:
        counts.update(tokenize(record["title"] + " " + record["abstract"]))
    vocab = {"<pad>": 0, "<unk>": 1}
    for token, _ in counts.most_common(max_vocab - 2):
        vocab[token] = len(vocab)
    return vocab


def encode(text: str, vocab: dict[str, int], max_len: int = 200) -> list[int]:
    ids = [vocab.get(tok, 1) for tok in tokenize(text)]
    ids = ids[:max_len]
    if len(ids) < max_len:
        ids = ids + [0] * (max_len - len(ids))
    return ids


def make_arrays(
    records: list[dict],
    vocab: dict[str, int],
    max_len: int = 200,
    label_map: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    X = np.array(
        [encode(r["title"] + " " + r["abstract"], vocab, max_len) for r in records],
        dtype=np.int64,
    )
    if label_map is not None:
        Y = np.stack(
            [
                label_map.get(r["arxiv_id"], weak_labels(r["title"], r["abstract"]))
                for r in records
            ]
        )
    else:
        Y = np.stack([weak_labels(r["title"], r["abstract"]) for r in records])
    return X, Y
