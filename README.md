# 💬 Twitter Sentiment Analysis  
_Using Softmax Regression for Multi-Class Text Classification_

---

## 📌 Project Overview
This project focuses on **Sentiment Analysis** for Twitter posts, a crucial task in Natural Language Processing (NLP). The goal is to classify tweets into **three sentiment categories**:

- **Positive**
- **Neutral**
- **Negative**

Understanding user opinions on social platforms enables applications in:

- Brand monitoring & customer feedback
- Political opinion tracking
- Social trend analysis
- Crisis response & public reaction measurement

This project uses a **Softmax Regression model** (multi-class logistic regression) to learn linguistic patterns from tweet data and make sentiment predictions.

---

## 🧠 Methods and Techniques

| Component | Description |
|----------|-------------|
| Model | Softmax Regression (3-class output) |
| Task | Sentiment analysis (text classification) |
| Preprocessing | Text cleaning, tokenization, padding |
| Feature Representation | Bag-of-words / TF-IDF vectors |
| Evaluation Metrics | Accuracy, Precision, Recall, F1-score, Confusion Matrix |

---

## 📊 Dataset
- Source: Twitter user-generated content (filtered and preprocessed)
- Columns:
  - `clean_text` — cleaned tweet text
  - `category` — sentiment label (`-1`: Negative, `0`: Neutral, `1`: Positive)

Because model output requires non-negative class indices, labels are shifted to:

| Original | Shifted Label |
|----------|---------------|
| -1 | 0 |
| 0 | 1 |
| 1 | 2 |

---

## 🏗️ Model Architecture
- Linear layer with `input_dim` features → `output_dim = 3` classes
- Softmax activation converts logits → class probabilities
- Cross-entropy loss for optimization
- Evaluation computed via argmax accuracy comparison

---

## 🚀 How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Train model
python train.py
