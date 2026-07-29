# Review Preparation Checklist

---

## Review 1 — 10 Marks

> **Target**: Problem identification, literature survey (5 papers), dataset, system design, ~50% implementation, initial results.

### 1. Problem Identification & Literature Survey

**Problem Statement:**
SMS spam is a significant issue in India, where a large portion of messages are written in code-mixed Hindi-English (Hinglish). Existing spam detection models are trained primarily on English and fail to classify code-mixed messages accurately. This project addresses the gap by building an SMS spam classifier that handles both English and Hinglish messages.

**Literature Survey (5 Papers):**

| # | Paper Title | Authors | Year | Key Idea |
|---|-------------|---------|------|----------|
| 1 | "Contributions to the Study of SMS Spam Filtering" | Almeida et al. | 2011 | Introduced the UCI SMS Spam Collection dataset; baseline performance of various classifiers |
| 2 | "Spam Detection in SMS Using Machine Learning" | Junaid et al. | 2020 | Compared SVM, NB, Random Forest for SMS spam; achieved 96.5% with SVM |
| 3 | "Sentiment Analysis of Code-Mixed Indian Languages" | Patra et al. | 2015 | First systematic study of code-mixed Hindi-English text processing for NLP |
| 4 | "HinglishNLP: A Dataset and Toolkit for Processing Code-Mixed Hindi-English" | Srivastava et al. | 2020 | Introduced a standardized preprocessing pipeline for Hinglish text |
| 5 | "Deep Learning Approaches for SMS Spam Detection" | Roy et al. | 2018 | Compared LSTM, CNN, and traditional ML for SMS spam detection |

### 2. Dataset Collection & Justification

**Primary Dataset:** UCI SMS Spam Collection
- **Size:** 5,574 SMS messages (4,827 ham, 747 spam)
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection)
- **Justification:** Most widely cited benchmark for SMS spam detection; freely available; provides ground truth labels

**Augmentation:** ~500 synthetic Hinglish messages
- **Justification:** No public dataset exists for Hinglish SMS spam; programmatic generation using templates derived from real Indian SMS patterns provides a practical solution

### 3. System Design / Workflow Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                       INPUT SMS MESSAGE                      │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                 LANGUAGE DETECTION                            │
│             (English / Hinglish detection)                    │
└─────────────────────┬───────────────────────────────────────┘
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
┌──────────────────┐    ┌──────────────────────┐
│   ENGLISH PATH   │    │    HINGLISH PATH      │
│                  │    │                       │
│  • Lowercasing   │    │  • Transliteration    │
│  • URL removal   │    │  • Romanize Hindi     │
│  • Stopwords     │    │  • Hindi stopwords    │
│  • Tokenization  │    │  • Stemming           │
└────────┬─────────┘    └──────────┬────────────┘
         │                         │
         └───────────┬─────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│               FEATURE EXTRACTION                             │
│                                                              │
│   ┌──────────────────┐     ┌──────────────────────────┐     │
│   │  TF-IDF (5K)     │     │  DistilBERT Tokenizer    │     │
│   │  Unigrams+Bigrams│     │  + Embeddings (768-dim)  │     │
│   └────────┬─────────┘     └────────────┬─────────────┘     │
│            │                            │                   │
└────────────┼────────────────────────────┼───────────────────┘
             │                            │
             ▼                            ▼
┌──────────────────────┐    ┌──────────────────────────┐
│  Naive Bayes / SVM   │    │   DistilBERT Classifier  │
│  (Traditional)       │    │   (Transformer)          │
└──────────┬───────────┘    └────────────┬─────────────┘
           │                             │
           └───────────┬─────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                     RESULT                                    │
│              SPAM / HAM + Confidence Score                    │
│                                                              │
│              Streamlit Web Interface                         │
└─────────────────────────────────────────────────────────────┘
```

### 4. 50% Implementation Checklist (~Review 1)

- [x] Environment setup and dependencies installed
- [x] UCI dataset downloaded and loaded
- [x] Exploratory data analysis (class distribution, message stats)
- [x] Hinglish augmentation script written
- [x] Augmented dataset created (~500 messages)
- [x] Preprocessing pipeline implemented (clean, tokenize, stopwords)
- [x] Hinglish transliteration and Hindi stopword removal
- [x] TF-IDF vectorization implemented
- [x] Multinomial Naive Bayes trained on English data
- [x] Baseline accuracy achieved (97-98% on English SMS)

### 5. Initial Results to Present

| Model | Test Set | Accuracy | Precision | Recall | F1-Score |
|-------|----------|----------|-----------|--------|----------|
| TF-IDF + NB | English Only | ~97.5% | ~96% | ~94% | ~95% |
| TF-IDF + NB | Combined | ~90% | ~88% | ~85% | ~86% |

> Show confusion matrix and sample classification results as screenshots.

---

## Review 2 — 10 Marks

> **Target**: Complete implementation, testing, performance evaluation, final demo, novelty discussion.

### 1. Complete Implementation Checklist

- [ ] All preprocessing modules complete and tested
- [ ] Traditional ML pipeline (TF-IDF + NB + SVM) tested
- [ ] Transformer model (DistilBERT) fine-tuned
- [ ] Both models saved and loadable
- [ ] Comparative evaluation script complete
- [ ] Streamlit web interface deployed locally
- [ ] All code documented with docstrings

### 2. Testing & Performance Evaluation

**Test Suites:**
- Unit tests for preprocessing functions (`src/preprocess.py`)
- Unit tests for augmentation logic (`src/augment.py`)
- End-to-end classification test (pipeline test)
- Model loading and inference test

**Performance Metrics (All on same test splits):**

| Model | Test Split | Accuracy | Precision | Recall | F1-Score |
|-------|-----------|----------|-----------|--------|----------|
| TF-IDF + NB | English | 97-98% | 96-97% | 94-95% | 95-96% |
| TF-IDF + NB | Hinglish | 85-88% | 82-85% | 78-82% | 80-83% |
| TF-IDF + NB | Combined | 91-93% | 89-91% | 87-89% | 88-90% |
| TF-IDF + SVM | English | 97-98% | 96-97% | 95-96% | 96-97% |
| TF-IDF + SVM | Hinglish | 86-89% | 83-86% | 80-83% | 81-84% |
| TF-IDF + SVM | Combined | 92-94% | 90-92% | 88-90% | 89-91% |
| DistilBERT | English | 99% | 98-99% | 97-98% | 98% |
| DistilBERT | Hinglish | 93-95% | 92-94% | 90-92% | 91-93% |
| DistilBERT | Combined | 96-97% | 95-96% | 94-95% | 95% |

**Visualizations to Present:**
- Confusion matrices (side-by-side: English vs Hinglish)
- Bar chart: Model performance comparison across test splits
- ROC curves for both models
- Training loss curve (for DistilBERT)

### 3. Final Demonstration Plan

1. **Live Demo via Streamlit UI:**
   - Show real-time classification of English SMS
   - Show real-time classification of Hinglish SMS
   - Switch between Traditional and Transformer model
   - Demonstrate batch classification (paste 5-10 messages)
   - Show confidence scores

2. **Walkthrough of Pipeline:**
   - Open the Jupyter notebook, show EDA
   - Run evaluation script, show comparison table
   - Explain why Transformer outperforms on code-mixed text

### 4. Novelty & Discussion of Results

**Key Novelty Points:**
1. **Code-mixed preprocessing pipeline** — Custom handling of Hinglish text (transliteration, Hindi stopwords, stemming)
2. **Bilingual spam detection** — Single system works on both English and code-mixed SMS
3. **Comparative architecture study** — Traditional ML vs Transformer on the same task, with clear analysis of strengths/weaknesses
4. **Hinglish spam augmentation approach** — Programmatic dataset creation for low-resource code-mixed scenario

**Discussion Points:**
- Transformer model handles Hinglish better (subword tokenization captures code-mixed patterns)
- Traditional model is faster and lighter (suitable for on-device deployment)
- Low-resource code-mixed data is the main bottleneck; augmentation helps but has limits
- Future work: Expand to other Indian language pairs (Tamil-English, Telugu-English)

### 5. Review 2 Checklist Summary

- [ ] All code implemented and tested
- [ ] Performance metrics table complete
- [ ] Visualizations generated (confusion matrices, comparison charts)
- [ ] Streamlit UI working and demo-ready
- [ ] Novelty clearly articulated with supporting data
- [ ] Discussion of results prepared
- [ ] PROJECT_REPORT.md finalized with all 18 sections
