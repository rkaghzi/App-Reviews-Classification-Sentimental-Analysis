# Data Inspection Report (`Datasets/AWARE_Comprehensive.csv`)

## 1. Overview, Schema, and Missing Values
- **Total rows:** `11,321`
- **Total columns:** `14`

| Column | Type | Missing Values |
| :--- | :--- | ---: |
| `domain` | `str` | 0 |
| `app` | `str` | 0 |
| `review_id` | `str` | 0 |
| `sentence_id` | `str` | 0 |
| `title` | `str` | 0 |
| `review` | `str` | 0 |
| `sentence` | `str` | 0 |
| `rating` | `int64` | 0 |
| `is_opinion` | `bool` | 0 |
| `category` | `str` | 720 |
| `term` | `str` | 4,497 |
| `from` | `float64` | 4,496 |
| `to` | `float64` | 4,496 |
| `sentiment` | `str` | 720 |

---

## 2. Counts by Domain, Category, Sentiment, and Opinion Flag

- **Domain (3 unique):**
  - `games`: 4,080
  - `productivity`: 3,846
  - `social networking`: 3,395

- **Opinion Flag (`is_opinion`):**
  - `True`: 10,601
  - `False`: 720

- **Sentiment (2 non-null unique + `NaN`):**
  - `positive`: 5,310
  - `negative`: 5,291
  - `NaN`: 720

- **Category (12 non-null unique + `NaN`):**
  - `general`: 2,969
  - `usability`: 2,155
  - `effectiveness`: 1,186
  - `efficiency`: 918
  - `enjoyability`: 909
  - `cost`: 838
  - `NaN`: 720
  - `reliability`: 599
  - `security`: 392
  - `compatibility`: 357
  - `learnability`: 127
  - `safety`: 80
  - `aesthetics`: 71

---

## 3. Non-Opinion Sentences (`is_opinion == False`)
- **Total non-opinion rows:** 720
- **Non-opinion rows with non-null `category`:** **0**
- **Non-opinion rows with non-null `sentiment`:** **0**
- **Opinion rows (`is_opinion == True`) with null `category` or `sentiment`:** **0**

> **Implication:** Non-opinion sentences have neither a requirement category nor a sentiment label in AWARE. Treating them as `Neutral` would leave them without a ground-truth requirement category unless assigned a separate `None`/`Non-Requirement` class.

---

## 4. Sentence Multiplicity (`sentence_id`)
- **Unique `sentence_id`s:** 10,973
- **`sentence_id`s appearing in multiple rows:** 345
  - With `> 1` distinct `category`: **229** (max 2 categories per `sentence_id`)
  - With `> 1` distinct `sentiment`: **59** (max 2 sentiments per `sentence_id`)

---

## 5. Exact Duplicate Texts (`sentence`)
- **Rows with duplicated `sentence` text:** 1,948 (across 918 unique duplicated texts)
- **Duplicated texts with `> 1` distinct `category`:** 631
- **Duplicated texts with `> 1` distinct `sentiment`:** 243

---

## 6. Sentences per Review & Token Lengths
- **Sentences per `review_id`:** min = `1`, median = `2.0`, mean = `2.65`, max = `25`
- **Sentence length (whitespace tokens):** min = `3`, median = `15.0`, mean = `15.39`, 95th percentile = `26.0`, max = `33`
  - `max_length = 128` in `configs/base.yaml` easily covers all sentences without truncation.
