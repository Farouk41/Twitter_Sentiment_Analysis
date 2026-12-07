# Twitter Sentiment Analysis

Binary sentiment classification (positive / negative) on the **Sentiment140** tweet dataset. The project compares **classical ML on TF-IDF features** against **neural networks built on word embeddings trained from scratch** (CBOW and Skip-gram).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Farouk41/Twitter_Sentiment_Analysis/blob/main/Twitter_Sentiment_Analysis_Solution.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Sentiment%20Analysis-informational)

---

## Overview

| | |
|---|---|
| **Dataset** | [Sentiment140](https://www.kaggle.com/datasets/ferno2/training1600000processednoemoticoncsv): 1.6M tweets, balanced 800k negative / 800k positive |
| **Working sample** | 200,000 tweets (198,821 after dropping tweets that became empty after cleaning) |
| **Split** | 80% train (159,056) / 20% test (39,765), stratified, balanced classes |
| **Labels** | Negative = 0 · Positive = 1 |

## Text Preprocessing

Lowercasing · URL and @mention removal · `#` stripped but the word kept · `n't` → `not` · letters only · stop-word removal **while deliberately keeping negations** (`not`, `no`, `never`, …) because they flip sentiment.

## Models

**Traditional ML**, on TF-IDF (50,000 features, unigrams + bigrams, fit on train only):
Bernoulli Naive Bayes · Linear SVM · Logistic Regression

**Embeddings from scratch (no pretrained vectors):**
- **CBOW**: predicts the center word from its 4 context words (~599K training pairs)
- **Skip-gram**: predicts context words from the center word (~1.7M training pairs)
- Vocabulary of 10,000 words, 50-dimensional vectors

**Deep learning classifiers** (one per embedding): frozen `Embedding → GlobalAveragePooling1D → Dense(64, ReLU) → Dropout(0.5) → Dense(1, sigmoid)`, max sequence length 30. Freezing the embeddings means the comparison measures the quality of the embeddings themselves.

## Results

| Model | Accuracy | F1-score (positive) |
|---|---|---|
| **Logistic Regression (TF-IDF)** | **0.7862** | **0.7894** |
| Bernoulli Naive Bayes (TF-IDF) | 0.7712 | 0.7776 |
| Linear SVM (TF-IDF) | 0.7704 | 0.7734 |
| Skip-gram + Deep Learning | 0.7197 | 0.7133 |
| CBOW + Deep Learning | 0.6837 | 0.6409 |

### Findings

- **Logistic Regression with TF-IDF is the best model overall**, and the simplest. With this training budget (3 epochs for embeddings), TF-IDF with bigrams beat the small frozen-embedding networks.
- **Skip-gram beat CBOW** (accuracy 0.720 vs 0.684). CBOW's weakness is recall on positive tweets (0.565 vs 0.698 for Skip-gram). Skip-gram also receives ~3× more training pairs from the same tweets.
- A nearest-neighbor check on the word **"love"** supports this: Skip-gram returns close variants (*loves, iloveyou, loveeee*), whereas CBOW returns words that merely co-occur (*music, hey, song*).
- Mixed or negated phrasing remains hard: *"It was okay, not great."* was labelled differently across models.

## 📁 Repository Structure

```
Twitter_Sentiment_Analysis/
├── Twitter_Sentiment_Analysis_Solution.ipynb          # Full solution
├── Twitter Sentiment Analysis using Python Project.ipynb   # Original task / requirements
└── README.md
```

## Run It

```bash
git clone https://github.com/Farouk41/Twitter_Sentiment_Analysis.git
cd Twitter_Sentiment_Analysis
pip install pandas numpy matplotlib scikit-learn tensorflow kagglehub jupyter
jupyter notebook Twitter_Sentiment_Analysis_Solution.ipynb
```

The notebook downloads the dataset automatically with `kagglehub`. A Colab GPU is recommended for embedding training.

## Possible Improvements

Train embeddings for more epochs on more data, fine-tune (unfreeze) the embedding layer, try LSTM/GRU or transformer models, and compare against pretrained embeddings (GloVe, fastText) or BERT.

## Tech Stack

Python · Pandas · NumPy · scikit-learn · TensorFlow / Keras · Matplotlib

## Author

**Abdulrahman Farouk**, Machine Learning Engineer Trainee (DEPI · Microsoft ML track)
[LinkedIn](https://www.linkedin.com/in/abdulrahman-farouk-9b679a367/) · [Portfolio](https://my-portfolio-nine-blond-28.vercel.app/) · [GitHub](https://github.com/Farouk41)
