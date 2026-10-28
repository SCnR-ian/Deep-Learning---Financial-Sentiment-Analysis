# Financial News Sentiment Classification

Classifying financial news headlines as positive, neutral or negative, from simple baselines up to a FinBERT-based model. Team project of 4 at UNSW.

**My part:** the best-performing model, FinBERT with a temporal-attention LSTM (macro F1 **0.90**), plus the ablation that tests whether the attention layer helps.

## The problem

Traders react to news quickly, so a model that reads headlines and flags their sentiment is useful. The data is the [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank): about 4,800 headlines about companies on the Helsinki stock exchange, labelled by people with finance backgrounds. Most headlines are neutral, so we compare models on **macro F1**, which weights the three classes equally instead of rewarding a model that just predicts "neutral".

## Results

80/20 train/test split; test set of 970 headlines.

| Model | Macro F1 |
| --- | --- |
| TF-IDF + logistic regression (baseline) | 0.61 |
| LSTM with GloVe word embeddings | 0.72 |
| 3-layer LSTM with GloVe | 0.73 |
| 3-layer LSTM with byte-pair encoding | 0.68 |
| BERT-base, fine-tuned | 0.80 |
| FinBERT, fine-tuned (best of 3 variants) | 0.81 |
| FinBERT + single-layer LSTM | 0.89 |
| **FinBERT + temporal-attention LSTM** | **0.90** |

## How the best model works

1. **FinBERT** (BERT pre-trained on financial text) turns each headline into one vector per token. Its layers are frozen, so the small dataset trains only the layers on top.
2. **An LSTM** reads those vectors in order.
3. **A temporal attention layer** learns which words matter most (for example "lowered" or "beat expectations") and weights them before the final classification.

Replacing the attention with a plain LSTM drops macro F1 from 0.90 to 0.89, so most of the gain comes from putting FinBERT's representations under a trainable sequence model; attention adds a little on top.

## Files

| File | What it is |
| --- | --- |
| [`notebook.ipynb`](notebook.ipynb) | All models, training runs and results, in the order above |
| [`report.pdf`](report.pdf) | Written report |
| [`slides.pptx`](slides.pptx) | Presentation slides |

## Tech

Python, PyTorch, TensorFlow/Keras, Hugging Face Transformers (FinBERT, BERT), scikit-learn
