# App-Review Requirement-Type and Sentiment Classification

Joint classification of app-review sentences into **Requirement Type** (`UI`, `Functional`, `Non-Functional`) and **Sentiment** (`Positive`, `Negative`, `Neutral`) using lightweight transformers (`BERT`, `DistilBERT`) vs. `TF-IDF + SVM`.

## Setup
```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest -v
```

## Pipeline Commands (Run in Order)
1. **Data Pipeline (Phase 4):**
   ```bash
   .venv\Scripts\python -m src.data
   ```
2. **Dataset Statistics Table:**
   ```bash
   .venv\Scripts\python -m src.make_tables
   ```
3. **Classical Baseline (Phase 6a):**
   ```bash
   .venv\Scripts\python -m src.baseline_svm
   ```
4. **Transformers — 32-Example Smoke Test (Phase 6):**
   ```bash
   .venv\Scripts\python -m src.joint_transformer --model distilbert-base-uncased --smoke-test
   ```
5. **Full 5-Seed Transformer Runs (Run on Colab / Kaggle GPU):**
   ```bash
   for s in 13 21 42 87 123; do
     python -m src.separate_transformers --model distilbert-base-uncased --seed $s
     python -m src.joint_transformer --model distilbert-base-uncased --seed $s
     python -m src.separate_transformers --model bert-base-uncased --seed $s
     python -m src.joint_transformer --model bert-base-uncased --seed $s
   done
   ```
6. **Efficiency Benchmark (Phase 8):**
   ```bash
   .venv\Scripts\python -m src.benchmark
   ```
