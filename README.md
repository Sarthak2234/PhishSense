# PhishSense: implementation (RG17, Major Project I)

An explainable phishing detector. Four model branches feed a fusion layer:

- **TF-IDF** on the email text
- a fine-tuned **DistilRoBERTa** transformer on the email text
- a **sender/header** model
- a **URL** model

Local attribution (XAI) finds the evidence inside the email. Retrieval from a curated knowledge base (RAG) adds cited guidance, and an evidence check flags any claim its source does not support.

The transformer was fine-tuned on a GPU (RTX 4090, under 2 minutes per run). Everything else, including inference, runs on CPU: about 0.1–0.2 s per email with the recommended model.


## How to run

```bash
./run_all.sh                                       # preprocess → train → evaluate → phase 2 (if transformer present) → tests
python src/pipeline.py --text-model ensemble --sender "..." --subject "..." --body "..."
streamlit run app.py                     # demo UI (Fusion v3 by default)
python -m pytest -v tests
```

`--text-model` options:
- `tfidf`: Fusion v1, fastest (about 40 ms).
- `distilroberta`: Fusion v2, transformer only, with Integrated Gradients explanations.
- `ensemble`: **Fusion v3, recommended**.

**Setup:** `python3.12 -m venv .venv && source .venv/bin/activate`, then `pip install -r requirements.txt` (CPU torch is enough). Download the datasets as described in [data/README.md](data/README.md).


**Retraining the transformer on a GPU:** bundle `vast/train_transformer.py`, `vast/run_vast.sh`, `data/processed/emails.parquet` and `models/pretrained/distilroberta-base/`, then run `bash run_vast.sh` on the GPU machine. Unpack the resulting `results.tar.gz` into `models/transformer/` and run `src/phase2.py` and `src/phase2_faithfulness.py`.

## What each file does

| File | Role |
|---|---|
| `src/preprocess.py` | Unifies 7 email and 2 URL corpora, cleans text, removes duplicates, samples, splits by source; writes `results/data_summary.json` |
| `src/features.py` | Text cleaning, 24 lexical URL features, 15 header/metadata features |
| `src/train.py` | Phase 1: TF-IDF + Logistic Regression, URL XGBoost, header XGBoost, Fusion v1; baselines Naive Bayes and MiniLM + Logistic Regression |
| `vast/train_transformer.py` | GPU fine-tuning of DistilRoBERTa: Run A (base data) and Run B (+ half of Nazario) |
| `src/transformer.py` | DistilRoBERTa branch: int8 CPU inference, Integrated Gradients and gradient × input attribution |
| `src/phase2.py` | Scores every model on identical sets; trains Fusion v2/v3; measures latency, int8 agreement and faithfulness |
| `src/phase2_faithfulness.py` | Deletion test for transformer explanations in log-odds space |
| `src/explain.py` | Exact TF-IDF attribution, TreeSHAP for URL/header, mapping of cues to indicator categories |
| `src/rag.py` | Knowledge base (34 passages), MiniLM retrieval, evidence check, one refinement, flagging |
| `src/pipeline.py` | `PhishSense(text_model=...).analyse(subject, body, sender)` returns verdict, branch scores, indicators, cited report and latency |
| `src/evaluate.py` | Phase 1 metrics, figures 01–10, example reports |
| `tests/test_phishsense.py` | 22 tests: features, labels, leakage, models, citations, attributions, int8 agreement, latency, result files |

## Data and protocol

- **Training, validation and same-source test (70/15/15):** CEAS_08 (10k), Enron (10k), Ling.
- **Unseen sources, never trained on:** SpamAssassin, Nigerian_Fraud, and Nazario. In Run B, half of Nazario is trained on and the other **750 emails stay unseen**, split by sender domain.
- **External corpus:** `Phishing_Email.csv` (Kaggle), 5,117 emails after removing duplicates.
- **URLs:** PhiUSIIL (60k, labels flipped so 1 = phishing) and Hannousse 2021 (its own train/test files).
- **Duplicates:** 22,691 removed. Train/test overlap is 0, and a test checks this.

## Results (all models on identical sets; full tables in `results/results.md` and `results/results_phase2.md`)

| Model | Same-source F1 | Unseen SpamAssassin + Nigerian F1 | Unseen Nazario recall (750) | External F1 |
|---|---|---|---|---|
| TF-IDF + LR (Phase 1) | 0.985 | 0.956 | 0.576 | 0.878 |
| DistilRoBERTa Run A | **0.992** | 0.907 | 0.280 | 0.844 |
| DistilRoBERTa Run B | 0.990 | 0.931 | 0.963 | 0.850 |
| Fusion v1 (Phase 1) | 0.985 | 0.936 | 0.587 | 0.880 |
| **Fusion v3 (recommended)** | 0.991 | **0.962** | **0.989** | **0.892** |

**Explanations:**
- Deletion test, TF-IDF: 15× random.
- Deletion test, DistilRoBERTa + Integrated Gradients: 3.3× random in log-odds. Gradient × input was rejected as no better than random.
- LIME agreement: 95% (TF-IDF) and 60% (transformer).

**RAG:** category precision 0.84 vs 0.07 for random retrieval; 95% of claims supported, the rest flagged; 97% of phishing reports cited.

**CPU latency (median per email):**

| Component | Latency |
|---|---|
| TF-IDF | 0.7 ms |
| DistilRoBERTa fp32 | 168 ms |
| DistilRoBERTa int8 | 108 ms (98.8% label agreement with fp32) |
| Full Fusion v3 report (short email) | about 150 ms |

## Findings (evidence in `results/`)

1. **Accuracy drops on unseen sources** for every model (figures 02, 11).
2. **The transformer is best on familiar data but generalises worse than TF-IDF.** It is more precise; TF-IDF has higher recall (figure 11).
3. **Spam is not phishing.** Without phishing-specific data, recall on real phishing is 28% (transformer) and 58% (TF-IDF). With half of Nazario added, it is 96% and 98% on the same 750 unseen emails.
4. **Classic and deep models are complementary.** Fusion v3 is the best model on all three unseen test sets.
5. **The PhiUSIIL URL dataset has a shortcut:** 0% of its legitimate URLs have a path, so a model trained only on PhiUSIIL gives a false-positive rate of 0.96 on Hannousse (figure 06).
6. **URL and header branches are limited by the data:** older email links and no SPF, DKIM or DMARC headers.
7. **Confident transformers need log-odds faithfulness tests** (figure 14).

## Still needed

- Recent phishing-specific emails and raw `.eml` files with full headers.
- A same-protocol benchmark against published papers.
- An LLM-generated phishing test set.
- A larger, verified knowledge base.

See `PROJECT_STATUS.md`, section 7.

## Repository structure

```
.
├── src/            core code: preprocessing, features, training, fusion, XAI, RAG, pipeline
├── tests/          pytest suite (22 tests)
├── vast/           GPU fine-tuning scripts for the transformer branch
├── kb/             curated knowledge base (34 passages) and cached embeddings
├── notebooks/      URL / email / phone rule extraction notebook
├── data/           place datasets here (not tracked, see data/README.md)
├── models/         trained models are written here (not tracked)
├── results/        proof of work: metrics, figures, example reports, test report
├── app.py          Streamlit demo
├── run_all.sh      full pipeline
└── requirements.txt
```

## Results and proof

All numbers below are produced by the code in this repo; the raw outputs are in [results/](results/).

- Metrics: [results/results.md](results/results.md), [results/results_phase2.md](results/results_phase2.md), `metrics*.csv`, `metrics.json`, `phase2_results.json`
- Example cited reports: [results/example_reports.md](results/example_reports.md)
- LIME example: [results/lime_example.html](results/lime_example.html)
- Test run: [results/test_report.txt](results/test_report.txt)
- Training and evaluation logs: `results/training_log.json`, `results/evaluate_log.txt`

### Graphs

| | |
|---|---|
| ![](results/figures/02_email_model_comparison_f1.png) | ![](results/figures/03_roc_fusion.png) |
| ![](results/figures/04_confusion_fusion.png) | ![](results/figures/06_url_generalisation.png) |
| ![](results/figures/08_xai_faithfulness.png) | ![](results/figures/09_rag_evaluation.png) |
| ![](results/figures/12_accuracy_vs_latency.png) | ![](results/figures/13_transformer_training_curves.png) |

All 14 figures are in [results/figures/](results/figures/).
