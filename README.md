# 🧠 Error-Aware Sentiment Analysis with Classical and Neural NLP Models

This project implements a **real-world sentiment analysis pipeline** on large-scale Amazon product reviews, with a strong emphasis on **error-aware evaluation** rather than accuracy chasing.

The core goal is not only to measure performance, but to **understand how and why different NLP models fail**, especially on challenging linguistic phenomena such as negation, mixed sentiment, and ambiguous short reviews.

---

## 📌 Problem Statement

Sentiment analysis is widely used in recommendation systems, review mining, and customer feedback analysis. While classical NLP models often achieve strong aggregate performance, they can fail silently on linguistically complex inputs.

This project addresses the problem by:

- Building a **strong classical baseline** using TF-IDF + Logistic Regression  
- Training a **sequence-based neural model (LSTM)** under realistic compute constraints  
- Performing **comparative error analysis** to study how different model families fail  
- Demonstrating why **aggregate metrics alone are insufficient** for model evaluation  

---

## 📊 Dataset

- **Dataset:** Amazon Reviews for Sentiment Analysis (Binary)
- **Source:** Kaggle  
- **Task:** Binary sentiment classification (Negative / Positive)
- **Size:** ~400,000 reviews (balanced)
- **Labels:**  
  - `class_index = 1` → Negative  
  - `class_index = 2` → Positive  

The dataset contains informal language, long-tail vocabulary, negation, and mixed sentiment — making it suitable for studying real-world NLP failure modes.

---

## 🧠 Models Implemented

### 1️⃣ TF-IDF + Logistic Regression (Baseline)

A classical bag-of-words model used to establish a strong and interpretable baseline.

- **Features:** TF-IDF (word n-grams)
- **Classifier:** Logistic Regression
- **Training:** Full training dataset
- **Test Accuracy:** **~88.9%**

This model demonstrates that classical NLP approaches remain highly competitive on large-scale sentiment tasks.

---

### 2️⃣ LSTM-Based Sentiment Model

A sequence-based neural model designed to capture **word order and contextual dependencies**.

- **Architecture:** Embedding → SpatialDropout → LSTM → Dense
- **Regularization:** Dropout, recurrent dropout, early stopping
- **Training:** Reduced subset of data (due to computational constraints)

While overall accuracy does not dramatically exceed the baseline, the LSTM exhibits a **significantly different error profile**, particularly on negation-heavy inputs.

---

## 🔍 Error-Aware Evaluation (Core Contribution)

Rather than relying solely on accuracy, this project explicitly analyzes **misclassified samples**.

### Key Findings

- **Total Errors**
  - TF-IDF: ~44,435
  - LSTM: ~10,000

- **Negation-Related Errors**
  - TF-IDF: ~21,700
  - LSTM: ~4,600

### Observed Failure Categories

- TF-IDF struggles with long-range negation and contrastive clauses
- LSTM reduces many negation-related errors but introduces some overgeneralization
- Both models fail on very short or ambiguous reviews
- Domain-specific expressions remain challenging without contextual pretraining

This analysis shows that **error-aware evaluation reveals strengths and weaknesses that aggregate metrics hide**.

---

## 🧪 Reproducibility & Execution Flow

This project follows a strict separation between **experimentation**, **execution**, and **analysis**.

- **Notebooks** are used for:
  - Text EDA
  - Result inspection
  - Error analysis and interpretation

- **Source scripts (`src/`)** handle:
  - Data loading
  - Feature extraction
  - Model training
  - Evaluation and artifact generation

All final metrics, confusion matrices, and error cases are treated as **frozen artifacts**.

---

## ▶️ Execution Order

1. Text exploration and dataset inspection  
   → `notebooks/01_text_eda.ipynb`

2. TF-IDF baseline training and evaluation  
   → `src/train.py`, `src/evaluate.py`  
   → Results documented in `notebooks/02_tfidf_baseline.ipynb`

3. LSTM training and evaluation  
   → `notebooks/03_lstm_model.ipynb`

4. Comparative error analysis  
   → `notebooks/04_error_analysis.ipynb`

---

## ⚙️ Tech Stack

- **Programming Language:** Python  
- **NLP & ML:** Scikit-learn, TensorFlow / Keras  
- **Data Handling:** Pandas, NumPy  
- **Visualization:** Matplotlib  
- **Testing:** Pytest  

---

## 📂 Project Structure

```text
sentiment-analysis-error-aware-nlp/
├── data/
│ └── raw/
├── notebooks/
│ ├── 01_text_eda.ipynb
│ ├── 02_tfidf_baseline.ipynb
│ ├── 03_lstm_model.ipynb
│ └── 04_error_analysis.ipynb
├── src/
│ ├── preprocessing.py
│ ├── features.py
│ ├── models.py
│ ├── train.py
│ └── evaluate.py
├── tests/
├── results/
│ ├── metrics/
│ ├── confusion_matrices/
│ └── error_cases.csv
├── scripts/
└── README.md
```

---

## 🧠 Key Learnings

- Classical TF-IDF models remain strong baselines for large-scale sentiment analysis
- Sequence models change **how** errors occur, even when accuracy gains are modest
- Negation and contextual dependencies are major failure modes for bag-of-words models
- Error-aware analysis provides deeper insight than accuracy alone
- Separating experimentation from execution improves reproducibility and clarity

---

## 📌 Final Note

This project intentionally avoids leaderboard-style optimization.  
Its focus is on **model behavior, failure analysis, and honest evaluation**, making it suitable for real-world NLP system design and technical interviews.
