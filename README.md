# Emotion Classification with Transformer Models

Basic of AI Skills, team project (NLP track). We classify English text into six emotions (sadness, joy, love, anger, fear, surprise) by fine-tuning five Hugging Face models and comparing them.

## Dataset

[dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion), used as cleaned CSV files with `text` and `label` columns.

| Split | Rows |
|---|---|
| Train | 15,999 |
| Validation | 2,000 |
| Test | 2,000 |

Labels: 0 sadness, 1 joy, 2 love, 3 anger, 4 fear, 5 surprise. The classes are imbalanced (surprise is the smallest), so we report macro F1.

## Repository structure

```
data/        train_cleaned.csv, validation_cleaned.csv, test_cleaned.csv
notebooks/   one notebook per model, plus the comparison notebook
models/      download links for the saved models
docs/        graphs and explainability examples
```

## Setup

```bash
git clone https://github.com/USERNAME/emotion-classification.git
cd emotion-classification
pip install -r requirements.txt
jupyter notebook
```

We recommend Google Colab with a T4 GPU. The notebooks expect the CSV files in different places, so upload the three files to the folder used by the notebook's data-loading cell (for example `/content/` in the BERT notebook), then run all cells in order.

## Notebooks

| Model | Notebook |
|---|---|
| ALBERT | [Albert_Emotion_Classification.ipynb](notebooks/Albert_Emotion_Classification.ipynb) |
| BERT | [BERT_Emotion_Classification_Notebook.ipynb](notebooks/BERT_Emotion_Classification_Notebook.ipynb) |
| DistilBERT | [DistilBERT_Emotion_Classification_Jupyter.ipynb](notebooks/DistilBERT_Emotion_Classification_Jupyter.ipynb) |
| RoBERTa | [Emotions_RoBERTa.ipynb](notebooks/Emotions_RoBERTa.ipynb) |
| MiniLM (includes the baseline) | [MiniLM_Emotion_Classification_edited.ipynb](notebooks/MiniLM_Emotion_Classification_edited.ipynb) |
| Comparison | [Emotion_Models_Comparison.ipynb](notebooks/Emotion_Models_Comparison.ipynb) |

## Results (test set)

| Model | Accuracy | Macro F1 | Weighted F1 | Params (M) | float32 size (MB) | Training time (s) | GPU latency (ms/text) |
|---|---|---|---|---|---|---|---|
| RoBERTa | 0.9305 | 0.8894 | 0.9308 | 124.70 | 475.7 | 264 | 14.66 |
| BERT | 0.9270 | 0.8847 | 0.9277 | 109.49 | 417.7 | 347 | not recorded |
| ALBERT | 0.9275 | 0.8783 | 0.9274 | 11.69 | 44.6 | 200 | not recorded |
| DistilBERT | 0.9245 | 0.8758 | 0.9237 | 66.96 | 255.4 | 336 | not recorded |
| MiniLM | 0.9210 | 0.8708 | 0.9204 | 33.36 | 127.3 | 222 | 16.56 |
| Baseline: TF-IDF + Logistic Regression | 0.8315 | 0.7337 | not recorded | - | 1.7 (on disk) | 5 | not measured (CPU: 0.98) |

**Best model: RoBERTa**, with the highest accuracy and macro F1. It is also the largest. ALBERT comes close at about a tenth of the parameters.

**Fairness note:** the training settings differ. Maximum length, batch size, learning rate, warmup and epochs are not the same for all models, and only RoBERTa had a hyperparameter search (19.9 minutes extra). Small gaps between models should not be over-interpreted. All used seed 42 (DistilBERT through the Trainer default).

![test_metrics](docs/images/test_metrics_1.png)

### F1 by emotion

![f1_by_emotion](docs/images/f1_by_emotion_1.png)

### Confusion matrices

![confusion_matrices](docs/images/confusion_matrices_1.png)

The most common errors are between joy and love, and between fear and surprise.

## Explainability (LIME)

### RoBERTa

![lime_roberta](docs/images/lime_roberta_1.png)
![lime_roberta](docs/images/lime_roberta_2.png)

### MiniLM

![lime_minilm](docs/images/lime_minilm_1.png)
![lime_minilm](docs/images/lime_minilm_2.png)

## Saved models

See [models/README.md](models/README.md).

## Team roles

| Member | ID | Model | Other role |
|---|---|---|---|
| TODO | TODO | ALBERT | TODO |
| TODO | TODO | BERT | TODO |
| TODO | TODO | DistilBERT | TODO |
| TODO | TODO | RoBERTa | TODO |
| TODO | TODO | MiniLM | TODO |
