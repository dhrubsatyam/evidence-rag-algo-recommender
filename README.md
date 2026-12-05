# Evidence-Grounded Algorithm Recommendation for Tabular Classification

**AAI 590 Capstone · Group 3 · University of San Diego**  
Anugrah Rastogi, Dhrub Satyam, and Mounika Konduru

**Faculty guide:** Haisav Chokshi

This local research prototype takes a tabular classification problem and recommends algorithms to test. It retrieves arXiv abstracts, generates a shortlist with trade-offs, and links the answer to its sources. Users supply a problem description, labeled sample size, class balance, interpretability needs, and prediction latency requirements. The prototype supports model selection before dataset-specific experiments.

**Main finding:** Retrieval added traceable citations in 19 of 20 held-out cases and eliminated unsupported IDs, but preliminary scored suitability favored the no-retrieval baseline — mean suitability was **0.63 with retrieval** vs **0.88 without** (0–2 scale, averaged over two independent reviewer passes). Final adjudication is pending.

## Research question

Does giving the same local language model retrieved abstracts improve recommendation suitability under explicit constraints and make its rationale easier to trace? The paired evaluation separates recommendation fit, evidence relevance, claim-level support, and citation-ID validity. AutoML typically compares fitted pipelines on data. This project helps users decide which experiments to run in the first place.

## Architecture

| Stage | Implementation |
|---|---|
| Intake | The local UI asks for the problem and four constraints. Missing inputs trigger clarification. An explicitly unsupported task returns insufficient evidence. |
| Search | BM25 matches terms. Pretrained all-MiniLM-L6-v2 matches semantic similarity. An optional PyTorch FamilyTagger contributes a ranking based on algorithm-family agreement. |
| Fusion | Reciprocal Rank Fusion combines rank positions across up to 30 candidates per signal using a rank constant of 60. The highest-ranked five papers become evidence. |
| Answer | Pretrained Qwen2.5-0.5B-Instruct generates a shortlist and trade-offs. The extractive baseline counts algorithm-name mentions and uses templates. It also serves as the fallback if local generation fails. |
| Source checks | The app removes IDs outside the retrieved set and displays the retrieved papers. Claim support still requires checking the abstract. |

Default settings live in `configs/default.json`. Qwen receives up to 650 characters per abstract and has a 240-token generation limit. A maximum cosine similarity below 0.28 flags weak evidence. This threshold influences the prompt and status logic. An answer can still report `ok` under some low-evidence conditions.

## Data and experiment scope

| Dataset | Role | Size |
|---|---|---:|
| Cornell arXiv metadata snapshot explored in Assignment 3 | Exploratory analysis of AI/ML coverage and data quality | 3,021,763 total records |
| AI/ML-filtered EDA subset | Broader exploratory corpus across cs.AI, cs.LG, cs.CL and stat.ML | 428,940 papers, 428,929 usable abstracts |
| Saved prototype corpus | arXiv API queries for classification in cs.LG and stat.ML, with a January–June 2024 submission window | 712 raw records, 671 retained |
| Authored recommendation cases | Evaluation of shortlist quality and evidence | 10 development, 20 held-out |

The proposal and Methods document refer to the Cornell arXiv Kaggle source. The repository snapshot’s download manifest and config describe the smaller arXiv API run. Use the smaller corpus counts when reproducing the reported prototype results. The saved preparation removed 41 duplicate IDs and reported zero missing values in its audited required fields. The maximum case-to-abstract token-set Jaccard overlap was 0.058, below the 0.35 screening threshold. This check measures lexical overlap. The evidence corpus contains titles, abstracts and bibliographic metadata. Full papers were outside the prototype’s scope.

## Run locally

```bash
git clone https://github.com/dhrubsatyam/evidence-rag-algo-recommender.git
cd evidence-rag-algo-recommender
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m evidence_rag.serve
```

Open http://127.0.0.1:8000. Select **Extractive shortlist from retrieved abstracts**, enable **Use retrieval**, and submit the prefilled case. MiniLM weights may download on first use. Select the local language model option to try Qwen on the same input. Qwen runs through Transformers and may download weights on its first request. The shipped corpus, index and FamilyTagger artifacts let you try the app before rebuilding. Use `--port 8080` if port 8000 is busy.

**Intel macOS:** The project previously ran on an x86_64 Mac using Miniforge, Python 3.11 and conda-forge PyTorch. Use the following route if pip cannot resolve the repo’s PyTorch requirement for your platform.

```bash
conda create -n evidence-rag -c conda-forge --override-channels python=3.11 'pytorch>=2.4' pip
conda activate evidence-rag
awk '!/^torch[<>=!~]/' requirements.txt > /tmp/evidence-rag-requirements.txt
python -m pip install -r /tmp/evidence-rag-requirements.txt
python -m pip check
python -m evidence_rag.serve
```

### API example

```bash
curl -s http://127.0.0.1:8000/api/health
curl -s http://127.0.0.1:8000/api/recommend \
  -H 'Content-Type: application/json' \
  -d '{"problem":"Predict whether a borrower will miss next month’s payment using billing and payment history.","task":"tabular_classification","constraints":{"sample_size":"30000 rows","class_balance":"22% positive","interpretability":"high","latency":"overnight batch"},"generator":"extractive","use_retrieval":true}'
```

Look for `status`, `recommendations_text`, `cited_ids`, `unsupported_ids`, and `retrieval` in the response. Keep the problem and constraints fixed when comparing retrieval modes.

## Reproduce the evaluation

Run from the repository root. Generation and analysis can overwrite saved outputs, so preserve them before rerunning.

```bash
# Quick development check with two cases.
python -m evidence_rag.pipeline --phases generate,analyze --generator extractive --limit 2

# Rebuild the API corpus and index, then refresh the optional neural signal.
python -m evidence_rag.pipeline --phases download,prepare,index
python -m evidence_rag.neural.train --arch mlp --max-len 400 --labels union --oversample 4
python -m evidence_rag.neural.predict --corpus

# Development retrieval ablation and probes.
python -m evidence_rag.pipeline --phases ablate,probes --generator extractive

# Paired local LLM run after freezing the evaluation configuration.
python -m evidence_rag.pipeline --phases generate,analyze --generator local_lm --include-heldout
pytest
```

The paired run produces two answers per case. For held-out reporting, filter `outputs/generations_local_lm.jsonl` to `split == "heldout"` and group by `mode`. Match rows by `case_id`. Retrieve exact abstracts from `data/processed/corpus.jsonl` using `arxiv_id`. The tagger’s 571/100 paper split is separate from the 10/20 authored-case evaluation split.

## Results

![FamilyTagger learning curves, development ablation and held-out suitability](outputs/figures/results_charts.png)

### FamilyTagger learning behavior

The trained component predicts algorithm families (`instance_kernel`, `tree_ensemble`, `neural`; `linear` was dropped with only 6 positive examples) using union labels: keyword mentions in titles/abstracts combined with Qwen2.5-0.5B-assigned labels. It uses a 128-dimensional embedding layer, masked mean pooling, a 64-unit hidden layer and three outputs, with rare-class oversampling ×4. The saved run used up to 80 epochs with early stopping (best epoch 55), batch size 64, AdamW and seed 13, followed by per-label threshold tuning. MiniLM and Qwen were reused without project fine-tuning.

| Epoch | Training loss | Validation loss | Validation macro-F1 |
|---:|---:|---:|---:|
| 1 | 0.7898 | 0.7205 | 0.3536 |
| 55 | 0.0361 | 0.7075 | **0.6883** |
| 70 (last) | 0.0218 | 0.7965 | 0.6850 |
| threshold-tuned | — | — | **0.7227** |

Training loss kept falling while validation loss bottomed near epoch 55 and then rose — the same overfitting signature as before, now against cleaner union labels. After per-label threshold tuning on validation, macro-F1 reaches **0.7227** (per-label: instance_kernel 0.72, tree_ensemble 0.54, neural 0.91). Macro-F1 measures agreement with the union labels. The recommendation evaluation measures a separate outcome.

### Development retrieval ablation

Ten development cases were evaluated with the extractive generator fixed.

| Retrieval variant | Resolved citation IDs summed across answers |
|---|---:|
| BM25 | 18 |
| MiniLM | 11 |
| BM25 + MiniLM | 18 |
| BM25 + MiniLM + FamilyTagger | **24** |

All variants recorded zero unsupported IDs. The extra signal increased resolved citation counts in the development run. Citation quantity alone leaves the quality of evidence and shortlist fit open.

### Paired held-out Qwen results

| Metric | With retrieval | Without retrieval |
|---|---:|---:|
| Held-out answers | 20 | 20 |
| Answers with retrieved citations | 19 | 0 by design |
| Resolved IDs summed across answers | 39 | 0 |
| Unsupported IDs recorded | 0 | 0 |
| Mean generation time | 3.37 s | 2.95 s |
| Mean suitability, two reviewer passes | 0.63 / 2 | 0.88 / 2 |
| Mean evidence support, two reviewer passes | 0.58 / 2 | N/A |

The saved timings are generation-only on the recorded MPS run. Retrieval, model loading and full request latency are outside these timings. All 40 held-out answers reached the 240-token cap, and some ended mid-answer. Three saved probes passed for missing constraints, out-of-scope input and a tabular request with resolvable citations.

The paired suitability comparison (averaged over the two reviewer passes) favored retrieval on 3 cases, tied on 10 and favored the baseline on 7. Reviewer passes diverged on retrieval usefulness: Anugrah scored mean relevance 1.23 with 92% of retrieved abstracts useful (≥1) and precision@5 (grade 2) = 0.31; Mounika scored 0.68, 64% useful and precision@5 = 0.04. These are descriptive scores pending adjudication. The automatic ID checks confirm source resolution. Abstract support for specific claims is a separate judgment.

**Failure example:** The crop-disease answer proposed SCORE and multiclass ROC, which are evaluation tools, plus a method aimed at massive datasets for a case with 350 rows. It supplied no citation. For practical use, treat answers as candidates for literature review and dataset-specific testing.

## Scoring and remaining work

- Complete independent human scoring and third-reviewer adjudication. Keep original score sheets and record disagreement resolutions by case ID. Report reviewer agreement and paired suitability results from the adjudicated sheet. Record the agreed precision@5 threshold. Evidence support is N/A for the no-retrieval baseline.
- Archive the exact commit, corpus/index identifiers, model revisions, package versions, hardware and rubric-freeze date for the report run. Confirm repository and artifact redistribution terms before packaging checkpoints or corpus data.
- Compare evidence depth, constraint-aware reranking and shorter structured generation on development cases. Reserve the held-out prompts for evaluation. Add targeted tabular-classification benchmarks and richer evidence where available.
- Record cold and warm end-to-end latency and peak memory on target hardware. Add checks for incomplete responses, weak-evidence abstention and whether citations support individual material claims.
- Update the capstone Methods section to document the API corpus used for the reported run and retain the larger Kaggle snapshot as EDA context.

## Repository structure

| File / Directory | Description |
|---|---|
| `evidence_rag/pipeline.py` | Main orchestration CLI: runs phases (download, prepare, index, retrieve, generate, probes, analyze, ablate, feasibility) in order |
| `evidence_rag/download.py` | arXiv API client: queries cs.LG and stat.ML classification papers from Jan–Jun 2024, writes raw records |
| `evidence_rag/prepare.py` | Corpus cleaning: deduplication, field validation, Jaccard leakage screening, quality report |
| `evidence_rag/index_corpus.py` | Index construction: BM25 tokenization, SentenceTransformer dense embeddings, saves to `data/index/` |
| `evidence_rag/retrieve.py` | Hybrid retrieval: BM25 lexical + dense cosine + neural family agreement, Reciprocal Rank Fusion |
| `evidence_rag/generate.py` | Answer generation: local Qwen2.5-0.5B-Instruct with citation enforcement, extractive fallback |
| `evidence_rag/serve.py` | Local HTTP server: `/api/recommend` endpoint, single-page UI at `/static/index.html` |
| `evidence_rag/evaluate.py` | Evaluation logic: retrieval traces, generation runner, metrics computation, probe tests |
| `evidence_rag/ablate.py` | Retrieval ablation: runs dev cases through 4 signal variants (BM25-only, dense-only, hybrid, +neural) |
| `evidence_rag/feasibility.py` | Fine-tuning gate: records adaptation decision (defer/implement) with rationale |
| `evidence_rag/neural/model.py` | From-scratch PyTorch tagger: FamilyTagger (MLP) and FamilyTaggerLSTM architectures |
| `evidence_rag/neural/data.py` | Neural data handling: vocabulary building, token encoding, weak-label construction, LLM label loading |
| `evidence_rag/neural/train.py` | Training loop: 85/15 split, early stopping, threshold tuning, checkpoint + metrics saving |
| `evidence_rag/neural/predict.py` | Inference CLI: scores single texts or the full corpus, writes family scores for retrieval |
| `evidence_rag/neural/llm_label.py` | LLM-assisted labeling: uses Qwen2.5-0.5B to assign algorithm-family labels to all abstracts |
| `data/raw/manifest.json` | arXiv download manifest: query parameters, raw record count, provenance |
| `data/processed/corpus.jsonl` | Cleaned corpus: 671 deduplicated, validated arXiv records with titles/abstracts |
| `data/processed/data_quality_report.json` | Audit report: missing values, duplicate IDs, Jaccard overlap screening results |
| `data/processed/family_labels_llm.jsonl` | LLM-assigned family labels: per-abstract algorithm-family labels from Qwen2.5-0.5B |
| `data/eval/cases.jsonl` | Authored evaluation cases: 10 development + 20 held-out with problem descriptions and constraints |
| `data/eval/rubric.json` | Scoring rubric: 0–2 scales for retrieval relevance, recommendation suitability, evidence support |
| `data/eval/scoring_template.csv` | Empty scoring template: 20 held-out case IDs with columns for reviewer scores |
| `data/eval/scoring_anugrah.csv` | Anugrah's scores: reviewer pass 1 on held-out cases |
| `data/eval/scoring_mounika.csv` | Mounika's scores: reviewer pass 2 on held-out cases |
| `configs/default.json` | Default configuration: retrieval parameters, model paths, thresholds, feature flags |
| `outputs/neural/model.pt` | Trained tagger checkpoint: best-validation PyTorch state_dict (MLP, 3-class) |
| `outputs/neural/train_log.jsonl` | Per-epoch training log: train/val loss and macro-F1 for each epoch |
| `outputs/neural/metrics.json` | Final metrics: best/tuned macro-F1, per-label F1, thresholds, hyperparameters |
| `outputs/neural/config.json` | Training config: architecture, supervision, optimizer, data split details |
| `outputs/neural/family_scores.json` | Corpus family scores: per-abstract algorithm-family probability vectors |
| `outputs/retrieval_traces.jsonl` | Retrieval traces: top-5 abstracts per case with BM25/dense/neural scores |
| `outputs/generations_local_lm.jsonl` | Local LLM outputs: answers, citations, unsupported IDs, latency (30 cases × 2 modes) |
| `outputs/generations_extractive.jsonl` | Extractive outputs: template-based baseline answers |
| `outputs/metrics_local_lm.json` | Automatic metrics: unsupported ID counts, generation statistics |
| `outputs/ablation.json` | Retrieval ablation results: citation counts per signal variant on dev cases |
| `outputs/probes.json` | Probe results: clarification, out-of-scope, and citation validation test outcomes |
| `outputs/figures/results_charts.png` | Results figure: learning curves, ablation bars, per-label F1 with held-out scores inset |
| `scripts/make_figures.py` | Figure generation script: regenerates `results_charts.png` from committed data files |
| `END_TO_END.md` | End-to-end planned flow: detailed step-by-step pipeline description with real numbers |
| `report/RESULTS_AND_CONCLUSION_DRAFT.md` | Draft results/conclusion: bullet-form draft for capstone report (to be edited into prose) |
| `requirements.txt` | Python dependencies: PyTorch, Transformers, rank-bm25, sentence-transformers, etc. |
| `pytest.ini` | Test configuration: test discovery and output formatting |
| `tests/` | Unit tests: probe validation, citation resolution, config loading, edge cases |

Background reading from the course report includes Cormack et al. (2009) on reciprocal rank fusion, Lewis et al. (2020) on RAG, Reimers and Gurevych (2019) on Sentence-BERT and the Qwen Team technical report (arXiv:2412.15115).

## AI tools and pretrained components

This project uses the following pretrained components as building blocks:

- **SentenceTransformers (all-MiniLM-L6-v2)**: dense semantic embeddings for retrieval (Reimers & Gurevych 2019)
- **Qwen2.5-0.5B-Instruct**: local instruction-tuned language model for grounded shortlist generation (Qwen Team 2024)
- **rank_bm25**: BM25Okapi lexical retrieval implementation (Cormack et al. 2009)
- **PyTorch**: deep learning framework for the from-scratch FamilyTagger

All pretrained components are used as-is without project-specific fine-tuning. The only model trained from scratch in this repository is the FamilyTagger (evidence_rag/neural/), which satisfies the assignment rubric requirement for a deep learning model built from scratch with evidence of training.

## Limitations

- **Abstracts only** — the corpus contains titles and abstracts, not full texts. Abstracts support discovery but cannot prove algorithm superiority or guarantee that a method actually implements what the paper claims.
- **Label quality** — the FamilyTagger is trained on weak supervision (keyword mentions union LLM-assigned labels). Validation macro-F1 measures agreement with these labels, not human-verified ground truth. Per-label F1 for `tree_ensemble` (0.54) rests on ~70 positive examples and is inherently noisy.
- **Corpus scope** — the 671-record corpus is limited to cs.LG and stat.ML classification papers from January–June 2024. It does not cover all algorithm families or time periods.
- **Held-out evaluation** — the 20 held-out cases cover a narrow slice of tabular classification scenarios. Human suitability scores showed substantial reviewer disagreement (relevance p@5: 0.31 vs 0.04), and retrieval underperformed the no-retrieval baseline on suitability (0.63 vs 0.88 mean). Final adjudication is pending.
- **Latency and scale** — local LLM generation takes ~3.3 s per answer on MPS; this is not suitable for real-time or high-volume applications without additional infrastructure.
- **Generation truncation** — the 240-token generation limit sometimes cuts off mid-answer. Longer generation requires different deployment trade-offs.

## Citation

If you use this work, please cite:

```bibtex
@misc{evidence-rag-algo-recommender,
  title = {Evidence-Grounded Algorithm Recommendation for Tabular Classification},
  author = {Rastogi, Anugrah and Satyam, Dhrub and Konduru, Mounika},
  year = {2024},
  institution = {University of San Diego},
  url = {https://github.com/dhrubsatyam/evidence-rag-algo-recommender}
}
```

## License

This project is provided for educational and research purposes. Source code and artifacts are available under the MIT License. The arXiv corpus is subject to arXiv's terms of use.

## Contact

For questions about this capstone project, please contact the faculty guide: Haisav Chokshi (University of San Diego).
