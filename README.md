# Swiggy Care Copilot

## Overview

A care-operations system built on synthetic, Swiggy-style data (no real customer data): it predicts refund risk, triages ticket text, answers policy questions from the care handbook with a retrieval step, and serves everything through an agent and a local API. The project is built in six parts (A to F); this repository contains all six parts (A to F).

| Part | Topic | Status |
| --- | --- | --- |
| A | Repository, data audit, cleaning, features | done |
| B | Segments and refund-risk model | code ready: run it to produce the report and models |
| C | Ticket text classification | code ready: run it to produce the report and models |
| D | Policy retrieval (RAG) and mock LLM | code ready: run it to produce the report and store |
| E | Tool-using agent with memory | code ready: run it to produce the report |
| F | API, batch vs real-time, model card | code ready: run it to produce the log and fill the tables |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to reproduce

Run from the repository root, in this order:

```bash
python src/generate_data.py        # writes data/raw/orders.csv, tickets.csv, policies.md
python -m src.build_part_a         # writes data/processed/orders_clean.csv, orders_features.csv,
                                   # docs/data_audit.md, docs/eda_findings.md
python -m tests.test_part_a        # Part A acceptance checks
python -m src.segments             # Part B: K-Means segments, orders_model.csv, models/segmenter.pkl
python -m src.train                # Part B: models, tuning, threshold, fairness, docs/modelling_report.md,
                                   # models/model_v1.pkl, model_v2.pkl, model_registry.md, RISK_THRESHOLD
python -m tests.test_part_b        # Part B acceptance checks
python -c "import nltk; nltk.download('wordnet')"   # once; only for the stem-vs-lemma comparison table
python -m src.train_text           # Part C: cleaning, TF-IDF, both classifiers, docs/text_report.md,
                                   # models/ticket_tfidf_v1.pkl, models/ticket_mlp_v1.pt
python -m tests.test_part_c        # Part C acceptance checks
python -m src.eval_rag             # Part D: chunkers, store, retrieval eval, MIN_SCORE (written into src/llm.py),
                                   # docs/rag_report.md, data/processed/policy_store.jsonl, prompts/system_prompt.md
python -m tests.test_part_d        # Part D acceptance checks
python -m src.run_agent_eval       # Part E: validation cases, 12-turn session, 8 scenarios -> docs/agent_report.md
python -m tests.test_part_e        # Part E acceptance checks
python -m src.make_api_log         # Part F: starts the API on localhost, sends real requests, times batch vs
                                   # real-time, writes docs/api_log.md and data/processed/batch_risk_scores.csv
python -m src.build_readme         # Part F: fills the results tables below from data/processed/metrics_summary.json
python -m tests.test_part_f        # Part F acceptance checks
```
Start the API by hand (localhost only; interactive docs at http://127.0.0.1:8000/docs):

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```
Part E needs the outputs of Parts A to D (models/model_v2.pkl, models/ticket_tfidf_v1.pkl, data/processed/policy_store.jsonl).
The first Part C run downloads the all-MiniLM-L6-v2 model (about 90 MB) from the Hugging Face hub; later runs use the local cache.
On macOS run `brew install libomp` before installing XGBoost. `python -m src.train` takes a few minutes (grid search over 27 forests).

`data/raw/` is never edited by hand or by code after generation; all cleaning writes to `data/processed/`.

## Repository layout

```
README.md  requirements.txt  app.py (Part F)
data/raw/        generator output (orders.csv, tickets.csv, policies.md)
data/processed/  derived files (orders_clean.csv, orders_features.csv, ...)
src/             data.py, features.py, build_part_a.py, mdutil.py, generate_data.py, ...
tests/           test_part_a.py
docs/            data_audit.md, eda_findings.md, (later) modelling_report.md, ...
models/  prompts/  notebooks/
```

## Versions used

Python: 3.14.3.
numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1, torch 2.16.0, sentence-transformers 6.3.0, fastapi 0.168.3, uvicorn 0.58.0.
- Row counts match the brief: raw 4,080 x 21, 80 duplicates, 4,000 clean rows, 427 refunds (10.675 percent).

## Results summary

All numbers are copied from the run's own reports by `python -m src.build_readme` (source: `data/processed/metrics_summary.json`; details in `docs/modelling_report.md`, `docs/text_report.md`, `docs/rag_report.md`).

<!-- RESULTS:START -->
| Part | Model / method | Metric | Value |
| --- | --- | --- | --- |
| B | Refund-risk champion: XGBoost (tuned) (v2) | test ROC AUC | 0.7986 |
| B | same, threshold 0.5 | precision / recall / F1 | 0.9474 / 0.2118 / 0.3462 |
| B | same, RISK_THRESHOLD = 0.2 | precision / recall / F1 | 0.3800 / 0.4471 / 0.4108 |
| B | same, cross-validated | ROC AUC (5-fold, training part) | 0.7752 |
| C | Ticket classifier 1: TF-IDF + logistic regression | test macro-F1 | 0.9668 |
| C | Ticket classifier 2: MiniLM embeddings + PyTorch network | test macro-F1 | 0.9722 |
| C | Classifier used for routing | - | mlp |
| D | Retrieval: semantic sections | hit@1 / hit@3 (of 12) | 10/12 (83.3%) / 11/12 (91.7%) |
| D | Retrieval: semantic fixed-size | hit@1 / hit@3 (of 12) | 10/12 (83.3%) / 11/12 (91.7%) |
| D | Retrieval: keyword baseline | hit@1 / hit@3 (of 12) | 5/12 (41.7%) / 6/12 (50.0%) |
| D | Hallucination check, MIN_SCORE = 0.29 | correct policy / wrongly refused / out-of-scope refused | 8/12 / 2/12 / 3/3 |
<!-- RESULTS:END -->

## Model card

**Intended use.** Rank *delivered* Swiggy-style orders by the chance that the customer will ask for a refund, so care managers can run a proactive check (for example a call or a credit) before the customer complains. The ticket classifier routes incoming messages to a category, and the agent answers care-policy questions with the policy it cites. It is a decision-support tool, not an automatic decision-maker.

**Data.** Everything is **synthetic**, produced by `src/generate_data.py` with a fixed seed (4,000 unique orders from 1,048 customers, 900 tickets, 12 policies). It imitates the structure of a food-delivery care operation; it is not Swiggy data and contains no real customer information.

**Metrics.** <!-- METRICS:START -->
Champion (v2, XGBoost (tuned)): test ROC AUC 0.7986; at RISK_THRESHOLD 0.2: precision 0.3800, recall 0.4471, F1 0.4108; test-set cost INR 6570 (false positive INR 15, false negative INR 120).
<!-- METRICS:END -->

**Fairness findings (city tier, test set).**

<!-- FAIRNESS:START -->
| city_tier | n_test | positives | share_predicted_risky | recall | precision |
| --- | --- | --- | --- | --- | --- |
| Metro | 634 | 67 | 0.1088 | 0.4179 | 0.4058 |
| Tier-2 | 166 | 18 | 0.1867 | 0.5556 | 0.3226 |

Absolute gaps (Metro vs Tier-2): share flagged 0.0779, recall 0.1376, precision 0.0832. Tier-2 has only 18 positive test orders, so these gaps are indicative only; the judgement on each gap and the proposed mitigation are in `docs/modelling_report.md` section 8.
<!-- FAIRNESS:END -->

**Known limitations.**
- Synthetic data: real orders will have different delay patterns, refund behaviour and noise, so these scores say nothing about real performance.
- The model uses delivery time, which is known only after delivery; it cannot warn about orders still on the way.
- Orders cover one six-month window (January to June 2026), so seasonal or yearly effects are not seen.
- Only about 11 percent of orders are refunds, and Tier-2 has very few positive test orders, so group metrics are noisy.
- The decision threshold and the routing classifier were chosen by looking at the test set (stated in the reports), so the test numbers are slightly optimistic.
- Fairness was checked for city tier only. The agent's answers come from a rule-based mock LLM and can only repeat the first retrieved policy text.

**Human-oversight rule.** A person must review every order flagged as high refund risk before any refund is rejected or any customer is penalised (policy P12). The model never rejects a refund by itself. A person also reviews tickets the agent refuses or cannot answer ("No policy found"), and any change to `RISK_THRESHOLD`, `MIN_SCORE` or the policy handbook.

## Monitoring and retraining

| Signal | How it is measured | Trigger that starts retraining or review |
| --- | --- | --- |
| Refund rate | share of delivered orders with a refund request, weekly | differs from the training rate (10.675 percent) by more than 3 percentage points for 2 weeks in a row |
| Delivery delay distribution | mean and spread of `delay_min`, plus the population stability index (PSI) of `delay_min` against the training data | PSI above 0.2, or mean delay moves by more than 5 minutes |
| Ticket category mix | share of each of the six categories among new tickets | any category share moves more than 10 percentage points from its training share (16.7 percent), or the average classifier confidence falls under 0.6 |
| Model quality | recall and precision at `RISK_THRESHOLD` on orders whose refund outcome is now known | recall falls more than 10 percentage points below the test recall in the report |
| Retrieval refusals | share of policy questions answered with "No policy found" | more than doubles, or `policies.md` changes (then re-embed and re-run `src/eval_rag.py`) |

None of these checks is automated in this repository; this table is the plan.

## Versioning

**Under Git:** all code (`src/`, `app.py`, `tests/`), the generator script, prompts, documentation and reports, `requirements.txt`, and `models/model_registry.md`. Here the small generated data files are also committed so graders can compare them; in a real project they would not be.

**Under a data-and-model version control system such as DVC (with the files stored outside Git):** raw and processed data (`data/raw/`, `data/processed/`), trained models (`models/*.pkl`, `models/*.pt`), embeddings and the policy store. These files are large, binary and change with the data, and Git only stores a small pointer file for each of them.

**Why code alone cannot reproduce a model.** A trained model depends on the exact data it saw, the train/test split and seeds, the library versions, and the hyperparameters chosen. The same code run on a different data version (or a different library version) gives a different model with different metrics. So each model version in `models/model_registry.md` must be tied to a data version as well as a commit.

## Responsible AI checklist

| # | Item | Status | Where / why |
| --- | --- | --- | --- |
| 1 | Data representativeness | not met | The data is synthetic, so there is no real customer population to compare it with. Group counts and refund rates are shown in `docs/eda_findings.md`, but representativeness cannot be established. |
| 2 | Missing data and outliers handled | met | `docs/data_audit.md`: median imputation with reasons, outliers flagged by the IQR rule and kept. |
| 3 | Bias evaluated on all groups | not met | Only city tier (Metro vs Tier-2) was evaluated (`docs/modelling_report.md`, section 8). Membership level, payment mode and customer age were not. |
| 4 | Stability under cross-validation | met | 5-fold stratified cross-validation mean and standard deviation for all three models, `docs/modelling_report.md` section 4. |
| 5 | Explainability | met | Global only: impurity and permutation importance, `docs/modelling_report.md` section 7. No per-prediction explanation is provided. |
| 6 | Privacy | met | No real personal data: all data is synthetic and the repository holds no keys or personal information. A real deployment would need access control and log retention rules for the order data the API receives. |
| 7 | Human oversight for high-risk decisions | met | Human-oversight rule in the Model card above (policy P12 in `data/raw/policies.md`); the agent only flags high risk and never rejects a refund. |
| 8 | Continuous monitoring | not met | Signals and triggers are planned in "Monitoring and retraining", but nothing is automated or running. |
