# Execution Plan

## Project: Multi-Lingual SMS Spam Detection with Code-Mixed Language Support

---

## Phase 0: Setup & Dataset (Day 1-2)

### 0.1 Environment Setup
- [ ] Create virtual environment (`python -m venv venv`)
- [ ] Write `requirements.txt`
- [ ] Install dependencies

### 0.2 Data Collection
- [ ] Download UCI SMS Spam Collection dataset
- [ ] Place raw data in `data/raw/`
- [ ] Verify dataset contents (5,574 messages, labels: ham/spam)

### 0.3 Exploratory Data Analysis (Notebook)
- [ ] Load and inspect dataset
- [ ] Plot class distribution (ham vs spam)
- [ ] Analyze message length distribution
- [ ] Most common words in spam vs ham (word clouds)

---

## Phase 1: Hinglish Dataset Augmentation (Day 2-3)

### 1.1 Create Augmentation Script (`src/augment.py`)
- [ ] Define Hinglish spam templates (e.g., "Aapka loan approve ho gaya hai, link pe click karein")
- [ ] Define Hinglish ham templates
- [ ] Use randomization to generate ~300 spam + ~200 ham Hinglish messages
- [ ] Append to original UCI dataset
- [ ] Save augmented dataset to `data/processed/augmented_dataset.csv`

### 1.2 Add Language Label
- [ ] Tag each message as 'en' (English) or 'hinglish' (code-mixed)
- [ ] Verify dataset statistics after augmentation

---

## Phase 2: Preprocessing Pipeline (Day 3-4)

### 2.1 Build Preprocessing Module (`src/preprocess.py`)

Functions to implement:

| Function | Purpose |
|----------|---------|
| `clean_text(text)` | Lowercase, remove special chars, URLs, digits |
| `transliterate_hindi(text)` | Convert Hindi words (Devanagari/romanized) to consistent romanized form |
| `tokenize(text)` | Word-level tokenization |
| `remove_stopwords(tokens)` | Remove English + Hindi stopwords |
| `stem_hindi(tokens)` | Light stemming for Hindi words |
| `preprocess_pipeline(text, lang)` | Full pipeline: language-aware cleaning |

### 2.2 Apply Preprocessing
- [ ] Preprocess English messages
- [ ] Preprocess Hinglish messages (with transliteration)
- [ ] Save processed data to `data/processed/`

---

## Phase 3: Traditional ML Model (Day 4-5)

### 3.1 Feature Extraction (`src/train_traditional.py`)
- [ ] Train-Test split (80-10-10)
- [ ] TF-IDF vectorization (unigrams + bigrams, max_features=5000)
- [ ] Train Multinomial Naive Bayes classifier
- [ ] Train Linear SVM classifier (for comparison)

### 3.2 Baseline Evaluation
- [ ] Evaluate on English-only test set
- [ ] Evaluate on Hinglish-only test set
- [ ] Evaluate on combined test set
- [ ] Record: Accuracy, Precision, Recall, F1-Score
- [ ] Generate confusion matrices

### 3.3 Save Model
- [ ] Save TF-IDF vectorizer (`models/tfidf_vectorizer.pkl`)
- [ ] Save best classifier (`models/traditional_model.pkl`)

---

## Phase 4: Transformer Model (Day 5-7)

### 4.1 Model Setup (`src/train_transformer.py`)
- [ ] Load pre-trained DistilBERT (`distilbert-base-uncased`)
- [ ] Tokenize dataset with DistilBERT tokenizer
- [ ] Create PyTorch Dataset and DataLoader

### 4.2 Fine-Tuning
- [ ] Define training loops (train, validation)
- [ ] Train for 3-5 epochs
- [ ] Use cross-entropy loss, AdamW optimizer
- [ ] Early stopping based on validation loss

### 4.3 Evaluation
- [ ] Evaluate on English test set
- [ ] Evaluate on Hinglish test set
- [ ] Evaluate on combined test set
- [ ] Record metrics

### 4.4 Save Model
- [ ] Save fine-tuned model and tokenizer to `models/transformer/`

---

## Phase 5: Comparative Evaluation (Day 7-8)

### 5.1 Evaluation Script (`src/evaluate.py`)
- [ ] Load both models
- [ ] Run both on same test splits
- [ ] Generate side-by-side comparison table
- [ ] Plot comparison charts (bar charts for F1, accuracy)

### 5.2 Analysis
- [ ] Analyze which model handles code-mixed text better
- [ ] Error analysis: common failure cases
- [ ] Document findings for report

---

## Phase 6: Streamlit Web Interface (Day 8-9)

### 6.1 Build UI (`src/app.py`)
- [ ] Text input for SMS message
- [ ] Dropdown to select model (Traditional / Transformer)
- [ ] "Classify" button
- [ ] Display result: Spam/Ham with confidence score
- [ ] Show preprocessing steps (optional, collapsible)
- [ ] Dark/light theme toggle

### 6.2 UI Polish
- [ ] Add example messages (pre-loaded)
- [ ] Add batch classification (paste multiple messages)
- [ ] Add model accuracy stats display

---

## Phase 7: Documentation & Report (Day 9-10)

### 7.1 Finalize PROJECT_REPORT.md
- [ ] All 18 sections completed
- [ ] Results and screenshots added

### 7.2 Prepare for Reviews
- [ ] Review 1: Problem + Literature Survey + Dataset + 50% Implementation + Initial Results
- [ ] Review 2: Complete Implementation + Testing + Final Demo + Novelty Discussion

### 7.3 Code Cleanup
- [ ] Remove dead code
- [ ] Add docstrings
- [ ] Ensure reproducibility (seed everything)

---

## Review Milestones

### Review 1 Target (50% Complete)
- Phase 0, 1, 2, 3 complete
- Traditional ML model running with baseline results
- Literature survey of 5 papers done
- System design diagram ready

### Review 2 Target (100% Complete)
- All phases complete
- Transformer model trained
- Comparative evaluation done
- Streamlit UI working
- Full report written

---

## Dependencies Graph

```
Phase 0 (Setup)
  ├── Phase 1 (Augmentation)
  │     └── Phase 2 (Preprocessing)
  │           ├── Phase 3 (Traditional ML) ──┐
  │           └── Phase 4 (Transformer)  ────┤
  │                                          ├── Phase 5 (Evaluation)
  │                                          │     └── Phase 6 (Streamlit UI)
  │                                          └── Phase 7 (Report)
```

## Time Estimate

| Phase | Days |
|-------|------|
| Setup & Dataset | 1-2 |
| Hinglish Augmentation | 1 |
| Preprocessing | 1 |
| Traditional ML | 1-2 |
| Transformer | 2-3 |
| Evaluation | 1 |
| Streamlit UI | 1-2 |
| Report | 2 |
| **Total** | **~10 days** |
