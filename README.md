# Multi-Lingual SMS Spam Detection with Code-Mixed Language Support

A Python-based NLP project for detecting spam SMS messages, with special focus on handling Hindi-English code-mixed (Hinglish) text — a common pattern in Indian mobile communication that standard spam filters often fail on.

## Problem

SMS spam is a widespread issue in India. While English spam filters exist, a significant portion of Indian SMS traffic is code-mixed (e.g., "Aapka bill payment successful hai. Click link to get cashback"). Existing models trained only on English fail to classify these messages correctly.

## Approach

Two complementary approaches are implemented and compared:

| Approach | Technique | Purpose |
|----------|-----------|---------|
| Traditional ML | TF-IDF + Multinomial Naive Bayes / SVM | Fast, lightweight baseline |
| Transformer-based | Fine-tuned DistilBERT / BERT | Higher accuracy, handles context better |

## Novelty / Contribution

1. **Code-mixed preprocessing pipeline** — Custom tokenization and transliteration for Hinglish text
2. **Comparative study** — Traditional ML (TF-IDF + NB) vs modern Transformer (DistilBERT) on code-mixed data
3. **Hinglish dataset augmentation** — Synthetic code-mixed SMS samples added to the standard UCI dataset
4. **Interactive web interface** — Streamlit app for real-time spam classification

## Tech Stack

- **Language**: Python 3.9+
- **ML/NLP**: scikit-learn, NLTK, Hugging Face Transformers
- **UI**: Streamlit
- **Data**: pandas, numpy
- **Evaluation**: sklearn.metrics (precision, recall, F1, confusion matrix)

## Dataset

- **Primary**: [UCI SMS Spam Collection](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection) — 5,574 labeled English SMS messages
- **Augmentation**: ~500 synthetic Hinglish code-mixed SMS samples (created programmatically)

## Project Structure

```
SLP-project/
├── README.md
├── PLAN.md
├── FOR_REVIEW.md
├── PROJECT_REPORT.md
├── requirements.txt
├── src/
│   ├── preprocess.py      # Text cleaning, transliteration, code-mixed handling
│   ├── augment.py          # Hinglish dataset augmentation
│   ├── train_traditional.py # TF-IDF + NB/SVM training
│   ├── train_transformer.py # DistilBERT fine-tuning
│   ├── evaluate.py         # Evaluation and comparison
│   └── app.py              # Streamlit web interface
├── data/
│   ├── raw/                # Original UCI dataset
│   └── processed/          # Cleaned + augmented datasets
├── models/                 # Saved model files
└── notebooks/
    └── exploration.ipynb   # Data exploration and visualization
```

## Quick Start

```bash
pip install -r requirements.txt
python src/augment.py                         # Generate Hinglish samples
python src/preprocess.py                      # Preprocess data
python src/train_traditional.py               # Train traditional model
python src/train_transformer.py               # Train transformer model
python src/evaluate.py                        # Evaluate and compare
streamlit run src/app.py                      # Launch web interface
```

## Expected Results

- Traditional model: ~97-98% accuracy on English, 85-90% on code-mixed
- Transformer model: ~99% accuracy on English, 93-96% on code-mixed
- The code-mixed preprocessing pipeline shows measurable improvement over English-only baselines

## License

MIT
