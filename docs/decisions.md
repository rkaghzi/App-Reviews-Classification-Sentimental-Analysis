# Decisions Log

## Phase 1: Setup
- **Done:** Created project directory layout (`configs/`, `src/`, `data/`, `results/`, `tests/`, `docs/`), virtual environment (`.venv`), `configs/base.yaml`, `src/utils.py`, and `tests/test_utils.py`.
- **Choices made:** Pinned `configs/base.yaml` as the single source of truth for paths, split ratios, and hyperparameters.
- **Open issues:** Local machine has no `nvidia-smi` (CPU-only); training scripts will support both CPU and CUDA (Colab/Kaggle).

## Phase 2: Data Inspection
- **Done:** Inspected `Datasets/AWARE_Comprehensive.csv` (11,321 rows, 14 columns) and generated `docs/data_report.md`.
- **Key findings:**
  - `is_opinion == False` (720 rows) has `NaN` for both `category` and `sentiment` (0 non-null).
  - `is_opinion == True` (10,601 rows) has only `positive` (5,310) and `negative` (5,291) sentiments.
  - 345 `sentence_id`s appear in multiple rows (229 with 2 categories, 59 with 2 sentiments).
  - Max sentence length is 33 whitespace tokens (`max_length: 128` is sufficient).
- **Open issues:** Awaiting user decision on (1) 2-class vs. 3-class sentiment and (2) handling multi-category sentences.

## Phase 3: Label Mapping
- **Done:** Created `data/label_mapping.csv` (30 domain-category rows) and exported `data/human_annotation_200.csv` (200 random unique sentences) for a second human labeller.
- **Choices made:**
  - 3-class sentiment (`Positive`, `Negative`, `Neutral`), mapping `is_opinion == False` rows to `Neutral` + `None` requirement type.
  - Single-label requirement type per sentence (aligned with RQ1/RQ2 Cross-Entropy setup); multi-category `sentence_id`s will be dropped in Phase 4.
  - Flagged ambiguous categories (`usability`, `general`, `enjoyability`, `learnability`, `cost`) in `data/label_mapping.csv`.
- **Open issues:** Awaiting user approval of `data/label_mapping.csv` (and optional second-labeller file for Cohen's kappa).

## Phase 3 (Updated): Label Mapping & Class Counts
- **Done:** Updated `data/label_mapping.csv` with the approved working mapping (`UI`: aesthetics, usability, learnability; `Functional`: effectiveness; `Non-Functional`: efficiency, reliability, security, compatibility, safety, enjoyability; `MASKED`: general, cost, NaN).
- **Exported:** `data/human_annotation_200.csv` (200 random typed sentences without mapped labels) and `docs/label_definitions.md`.
- **Row-level class counts:**
  - Requirement Type: `Non-Functional` (3,255), `UI` (2,353), `Functional` (1,186), `MASKED` (4,527).
  - Sentiment: `Positive` (5,310), `Negative` (5,291), `Neutral` (720).
- **Open issues:** Awaiting user confirmation of the class counts and mapping before Phase 4.

## Phase 4: Data Pipeline
- **Done:** Implemented `src/data.py` and `tests/test_data.py`. Generated `data/processed/aware_clean.csv` (10,286 rows) and `data/splits/split_ids.csv`.
- **Logs:** Masked 88 type conflicts, 59 sentiment conflicts; dropped 23 both-masked sentences and 664 intra-review duplicate texts.
- **Splits:** Train = 7,202 (70.0%), Val = 1,542 (15.0%), Test = 1,542 (15.0%). All 5 pytest tests pass.

## Phase 5: Evaluation Code
- **Done:** Implemented `src/evaluate.py` (Macro-F1, Weighted-F1, per-class P/R/F1, confusion matrix, Joint Accuracy, standardized prediction CSV writer) and `tests/test_evaluate.py`.
- **Verification:** Hand-computed metric tests pass.

## Phase 6: Models & Smoke Test
- **Done:** Implemented `src/baseline_svm.py`, `src/models.py`, `src/separate_transformers.py`, and `src/joint_transformer.py`.
- **SVM Validation Results (`seed=42`):** Best `C_type=0.1` (Type Macro-F1 = `0.4742`), Best `C_sent=1.0` (Sent Macro-F1 = `0.5084`), Joint Accuracy = `0.4297`.
- **Smoke Test (`joint_transformer.py --smoke-test`):** Overfit 32 examples cleanly; loss dropped from `2.4511` (Epoch 1) to `1.1541` (Epoch 14).
- **Open issues:** Full 5-seed transformer runs should be executed on Colab/Kaggle GPU since local machine is CPU-only.
