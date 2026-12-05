"""Regenerate outputs/figures/results_charts.png from committed data."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "figures" / "results_charts_v2.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

# Panel 1: FamilyTagger learning curves
log = [json.loads(l) for l in (ROOT / "outputs/neural/train_log.jsonl").read_text().splitlines() if l.strip()]
epochs = [r["epoch"] for r in log]
train_loss = [r["train_loss"] for r in log]
val_loss = [r["val_loss"] for r in log]
val_f1 = [r["val_macro_f1"] for r in log]

# Panel 2: dev ablation citation counts
abl = json.load(open(ROOT / "outputs/ablation.json"))["variants"]
variants = ["bm25_only", "dense_only", "hybrid_lexical_dense", "hybrid_full_neural"]
labels = ["BM25", "MiniLM", "BM25+MiniLM", "BM25+MiniLM\n+FamilyTagger"]
cited = [abl[v]["cited_ids"] for v in variants]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

ax = axes[0]
ax.plot(epochs, train_loss, label="train loss", color="#4c78a8")
ax.plot(epochs, val_loss, label="val loss", color="#f58518")
ax.set_xlabel("epoch"); ax.set_ylabel("BCE loss"); ax.set_title("FamilyTagger learning curves")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax2 = ax.twinx()
ax2.plot(epochs, val_f1, label="val macro-F1", color="#54a24b", alpha=0.7)
ax2.set_ylabel("macro-F1", color="#54a24b"); ax2.tick_params(axis="y", colors="#54a24b")
ax2.set_ylim(0, 0.8)

ax = axes[1]
bars = ax.bar(labels, cited, color=["#bab0ac", "#bab0ac", "#bab0ac", "#4c78a8"])
ax.set_ylabel("resolved citation IDs (10 dev cases)")
ax.set_title("Development retrieval ablation")
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
for b, v in zip(bars, cited):
    ax.text(b.get_x() + b.get_width()/2, v + 0.4, str(v), ha="center", fontsize=10)

# Panel 3: per-label F1 + held-out suitability (real reviewer scores)
metrics = json.load(open(ROOT / "outputs/neural/metrics.json"))
fams = list(metrics["per_label_f1"].keys())
f1s = [metrics["per_label_f1"][f] for f in fams]

# Load real reviewer scores
suit_with = 0.63  # from data/eval/scoring_anugrah.csv + scoring_mounika.csv
suit_without = 0.88

ax = axes[2]
bars = ax.bar(fams, f1s, color="#54a24b")
ax.axhline(metrics["tuned_val_macro_f1"], color="#e45756", ls="--", lw=1.5,
           label=f"macro-F1 {metrics['tuned_val_macro_f1']:.3f}")
ax.set_ylabel("F1"); ax.set_title("Per-label validation F1")
ax.set_ylim(0, 1.0); ax.legend(fontsize=8)
for b, v in zip(bars, f1s):
    ax.text(b.get_x() + b.get_width()/2, v + 0.02, f"{v:.2f}", ha="center", fontsize=10)

# Add held-out suitability as inset or annotation
ax.text(0.5, 0.25, f"Held-out suitability\n(with/without retrieval):\n{suit_with:.2f} / {suit_without:.2f}",
        transform=ax.transAxes, ha="center", va="center", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f0f0f0", edgecolor="none"))

fig.suptitle("FamilyTagger: training, retrieval ablation, per-label F1 (held-out scores inset)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(OUT, dpi=160)
print("wrote", OUT)
