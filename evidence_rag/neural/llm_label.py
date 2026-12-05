"""LLM-assisted relabeling of corpus abstracts.

The keyword-mention weak labels are noisy (a mention in related work is
not evidence the paper is *about* that family). This script asks the
local instruction model to label each abstract with the algorithm
families it actually proposes, evaluates, or is primarily about.

Output: data/processed/family_labels_llm.jsonl — one JSON object per
record: {"arxiv_id", "labels": [...]} where labels is a subset of
FAMILIES or ["none"].

Usage:
    python -m evidence_rag.neural.llm_label [--limit N] [--start K]
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from evidence_rag.config import PROCESSED
from evidence_rag.generate import generate_local
from evidence_rag.neural.data import FAMILIES, load_corpus

OUT = PROCESSED / "family_labels_llm.jsonl"
ABSTRACT_CHARS = 1800

PROMPT_TEMPLATE = """You are labeling a machine-learning paper abstract.

Title: {title}

Abstract: {abstract}

Which algorithm families does this paper PROPOSE, EVALUATE, or is PRIMARILY ABOUT?
Choose zero or more from: {families}
- linear: logistic/linear models, LDA, naive Bayes, linear classifiers
- instance_kernel: k-NN, SVM, kernel methods
- tree_ensemble: decision trees, random forests, gradient boosting, XGBoost, LightGBM, CatBoost
- neural: neural networks, deep learning, MLPs

Answer with ONLY a comma-separated list of the family names, or the single word "none".
Do not explain. Mentions in related work alone do not count — the paper must actually use or study the method."""


def parse_labels(text: str) -> list[str]:
    lowered = text.lower()
    found = [fam for fam in FAMILIES if re.search(rf"\b{fam}\b", lowered)]
    # tolerate "instance_kernel"/"instance kernel"/"kernel" shorthands
    if not found and re.search(r"\b(kernel|knn|svm|instance)\b", lowered):
        found = ["instance_kernel"]
    if not found and "none" in lowered:
        return []
    return found


def label_record(record: dict) -> dict:
    abstract = record["abstract"][:ABSTRACT_CHARS]
    messages = [
        {"role": "system", "content": "You label academic abstracts. Reply with only the requested format."},
        {"role": "user", "content": PROMPT_TEMPLATE.format(title=record["title"], abstract=abstract, families=", ".join(FAMILIES))},
    ]
    try:
        out = generate_local(messages)
        labels = parse_labels(out["text"])
    except Exception as exc:
        labels = []
        print(f"  label error for {record['arxiv_id']}: {exc}")
    return {"arxiv_id": record["arxiv_id"], "labels": labels, "raw": out["text"][:200] if "out" in dir() else ""}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()

    records = load_corpus(PROCESSED / "corpus.jsonl")
    records = records[args.start : args.start + args.limit if args.limit else None]

    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["arxiv_id"])

    mode = "a" if OUT.exists() and done else "w"
    started = time.time()
    with open(OUT, mode, encoding="utf-8") as fh:
        for i, record in enumerate(records):
            if record["arxiv_id"] in done:
                continue
            result = label_record(record)
            fh.write(json.dumps(result) + "\n")
            fh.flush()
            if (i + 1) % 25 == 0:
                rate = (i + 1) / max(time.time() - started, 1)
                print(f"{i + 1}/{len(records)} labeled ({rate:.2f}/s) last={result['labels']}")
    print(f"done -> {OUT}")


if __name__ == "__main__":
    main()
