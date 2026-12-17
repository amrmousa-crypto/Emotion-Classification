# Emotion Classification with Pretrained Transformers

**Course:** Basic of AI Skills: Computer Vision and NLP Team Projects
**Track:** NLP | **Idea #9:** Emotion Classification
**Team:** [Team name] | **Team size:** [5 or 6] | **Number of models compared:** [5 or 6]

> Fill in every `[bracketed]` item before submission. Search the file for `[` to find them all.

---

## 1. Project description

This project classifies short English texts into **emotions** (for example joy, anger, sadness, fear) using pretrained Hugging Face transformer models.

We fine-tune **[5 or 6] pretrained models** on the same data, compare them with a **classical TF-IDF baseline**, and analyze their errors and explanations. The main metric is **macro F1**, because the emotion classes are imbalanced and every class should count equally. We also compare model size and inference time, so we can discuss the trade-off between accuracy, size and speed.

**Project goals**
- Build a complete NLP pipeline: data, preprocessing, training, evaluation.
- Compare several transformers fairly against a simple baseline.
- Explain the models' predictions (LIME / SHAP / attention) and study their errors.
- *(Bonus)* Serve the best model with FastAPI and provide a small demo.

## 2. Dataset

| Item | Value |
|---|---|
| Dataset | [dair-ai/emotion (Hugging Face) / GoEmotions / other approved variant] |
| Source link | [URL] |
| Language | English |
| Task | Multi-class (single-label) emotion classification |
| Classes | [sadness, joy, love, anger, fear, surprise] (edit if you use another variant or a class subset) |
| Split | [train / validation / test sizes, for example 16,000 / 2,000 / 2,000] |

**Dataset variant used by our team:** [describe exactly what is different from other teams: full dataset, class subset, merged classes, subsample size, etc.]

> Each idea can be chosen by up to 5 teams, and every team must use its own dataset variant, class subset, or model set. Record ours here so it is clear what is unique to this repository.

The exploratory analysis (class distribution, text lengths, sample texts) is in `notebooks/00_data_eda_baseline.ipynb`.

## 3. Repository structure

```
emotion-classification/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── README.md                    # how to download the data (script or link)
│   ├── download_data.py             # optional download script
│   └── processed/                   # the ONE shared train/val/test split (created by notebook 00)
├── notebooks/
│   ├── 00_data_eda_baseline.ipynb   # EDA + preprocessing + TF-IDF baseline (shared)
│   ├── 01_distilbert.ipynb
│   ├── 02_bert_base.ipynb
│   ├── 03_roberta.ipynb
│   ├── 04_albert.ipynb
│   ├── 05_electra_small.ipynb
│   ├── 06_deberta_v3_small.ipynb    # team of 6 only
│   └── 07_model_comparison.ipynb    # builds the final table and graphs from results/
├── models/                          # saved models, or a file with the download link
├── results/                         # one metrics file per model (JSON/CSV), used for the comparison
├── docs/                            # figures, report, explainability examples
└── api/                             # ONLY if the FastAPI bonus is attempted
    └── app.py
```

> Rename the model notebooks to match your team's final model list (Section 5).

## 4. Setup

**Requirements:** Python 3.10+ (a GPU is recommended; Google Colab works).

```bash
# 1. Clone the repository
git clone <repo-url>
cd emotion-classification

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 3. Install the dependencies
pip install -r requirements.txt

# 4. Start Jupyter
jupyter notebook
```

**Running on Google Colab:** upload or clone the repo, run `pip install -r requirements.txt` in the first cell, and switch the runtime to GPU.

### How to run the notebooks (order matters)

1. **Run `00_data_eda_baseline.ipynb` first.** It downloads the data, creates the shared split in `data/processed/`, runs the EDA and trains the baseline.
2. Run any model notebook `01` to `06` (they are independent of each other, but all read the same split from `data/processed/`). Each one saves its metrics to `results/`.
3. Run `07_model_comparison.ipynb` last to build the comparison table and graphs.

Every notebook is run **cell by cell, with its outputs kept**. See the notebook rule in Section 10.

## 5. Models

### Baseline
- **TF-IDF + Logistic Regression** (and/or Linear SVM), in `00_data_eda_baseline.ipynb`.

### Pretrained models (fine-tuned on the task)

| # | Model | Hugging Face checkpoint | Notebook | Owner |
|---|---|---|---|---|
| 1 | DistilBERT | `distilbert-base-uncased` | `01_distilbert.ipynb` | [name] |
| 2 | BERT-base | `bert-base-uncased` | `02_bert_base.ipynb` | [name] |
| 3 | RoBERTa | `roberta-base` | `03_roberta.ipynb` | [name] |
| 4 | ALBERT | `albert-base-v2` | `04_albert.ipynb` | [name] |
| 5 | ELECTRA-small | `google/electra-small-discriminator` | `05_electra_small.ipynb` | [name] |
| 6 | DeBERTa-v3-small | `microsoft/deberta-v3-small` | `06_deberta_v3_small.ipynb` | [name] (team of 6 only) |

A team of 5 compares 5 models (delete row 6). The allowed pool is: DistilBERT, BERT-base, RoBERTa, ALBERT, ELECTRA-small, DeBERTa-v3-small, MiniLM and XLM-R. Models outside the pool need instructor approval.

## 6. Fair comparison rules

These rules are applied to **every** model:

- **Same split:** every model reads the same `train / validation / test` files from `data/processed/`.
- **Test set used once:** the test set is used **only** for the final evaluation, never for tuning or model selection. Use the validation set for that.
- **Same seed:** `SEED = [42]` in every notebook.
- **Comparable training budget:** the settings below are the same for all models unless a model needs a documented exception.

| Setting | Value |
|---|---|
| Max sequence length | [128] |
| Epochs | [3] |
| Batch size | [32] |
| Learning rate | [2e-5] |
| Optimizer / scheduler | [AdamW / linear warmup] |
| Hardware | [Colab T4 GPU / laptop] |

**Documented exceptions:** [list any model that used different settings, and why]

## 7. Evaluation

For every model (and the baseline) we report on the **test set**:

- Accuracy, **macro** precision, recall and F1 (main metric: **macro F1**), plus per-class scores.
- Confusion matrix.
- Model size (parameters and file size in MB).
- Training time and inference time (ms per text).
- Error analysis: which emotions are confused with each other, and example mistakes.

## 8. Results

> To be filled from `results/` and `07_model_comparison.ipynb`. Do not type numbers by hand if a notebook can generate them.

### Comparison table (test set)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Parameters | Size (MB) | Train time | Inference (ms/text) |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg (baseline) | | | | | | | | |
| DistilBERT | | | | | | | | |
| BERT-base | | | | | | | | |
| RoBERTa | | | | | | | | |
| ALBERT | | | | | | | | |
| ELECTRA-small | | | | | | | | |
| DeBERTa-v3-small | | | | | | | | |

### Performance graphs

![Macro F1 comparison](docs/macro_f1_comparison.png)
![Confusion matrix of the best model](docs/confusion_matrix_best.png)
![Accuracy vs size vs speed](docs/tradeoff.png)

### Discussion

- **Best model and why:** [which model is best, and by how much over the baseline]
- **Trade-offs (accuracy vs size vs speed):** [for example, a small model that is almost as good but much faster]
- **Hardest emotions:** [which classes are confused, and why]

## 9. Explainability

Explanations use **[LIME / SHAP / attention visualization]** on the best model, for **both correct and incorrect predictions**.

- Examples of correct predictions: `docs/explain_correct_*.png`
- Examples of wrong predictions: `docs/explain_wrong_*.png`
- Short interpretation: [which words push the model toward each emotion, and what the errors teach us]

## 10. Notebook rule (important)

Every model is delivered as a **real Jupyter notebook (`.ipynb`)**:

- Run **cell by cell**, with **markdown explanations** between the code cells.
- **Outputs stay visible** in the saved notebook (tables, plots, training logs).
- A notebook that is only script code, or any `.py` file used as a model notebook, is graded **0**.

> **Do not strip notebook outputs** (do not use `nbstripout` in this repository). Before each commit, run **Kernel → Restart & Run All** and save the notebook with its outputs. Only the FastAPI script (bonus) may be a script.

## 11. Bonus features (optional, up to 5 points)

| Bonus | Points | Status | Where |
|---|---|---|---|
| Real-time client (live text input with instant predictions) | 2 | [ ] | [path] |
| LoRA (PEFT) vs full fine-tuning, or quantization of the best model | 1 | [ ] | [path] |
| FastAPI backend (best model, Swagger UI, model selection) | 1 | [ ] | `api/app.py` |
| Small front end (Streamlit / Gradio / HTML) | 1 | [ ] | [path] |

### FastAPI (only if attempted)

```bash
cd api
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000/docs` for the Swagger UI.

- `GET /health`: health check.
- `POST /predict`: body `{"text": "...", "model": "distilbert"}`, returns the emotion label with its confidence.
- The model is loaded **once at startup**, the user can choose which compared model to use, and invalid input returns a clear error.

## 12. Team and roles

| Role | Member | What they own |
|---|---|---|
| Data acquisition and preprocessing | [name] | `00_data_eda_baseline.ipynb`: data download, cleaning, tokenization, split |
| Model building and training | [name(s)] | Model notebooks `0X_...` (list which) |
| Evaluation and visualization (incl. explainability) | [name] | `07_model_comparison.ipynb`, confusion matrices, LIME / SHAP |
| Bonus features | [name] | [FastAPI / front end / real-time / LoRA or quantization] |
| Documentation and report | [name] | README, `docs/`, final report |
| Repository (GitHub) management | [name] | Repo structure, reviews, merges, commit history |

In a team of 5, one member combines two roles. **Every member must still contribute with their own commits.**

## 13. Git workflow

1. Update your copy: `git pull origin main`
2. Create your own branch: `git checkout -b feature/<short-description>`
3. Work on **your own notebook or file** (one notebook per model keeps merge conflicts rare).
4. Run **Kernel → Restart & Run All**, then save with outputs.
5. Commit with a clear message and push:
   ```bash
   git add <your files>
   git commit -m "Short, clear message"
   git push origin feature/<short-description>
   ```
6. Open a **Pull Request**; another member reviews it before it is merged.

**Rules**
- Never push directly to `main`.
- Use **your own** commits, so your contribution is visible in the history.
- Keep the history meaningful (for example: "Add EDA", "Train RoBERTa", "Add LIME examples").
- Do not commit large model files. Put them in `models/` only if small, otherwise share a download link in `models/README.md`.

## 14. Requirements checklist

- [ ] Dataset documented, with a train / validation / test split and an EDA
- [ ] Preprocessing (cleaning, tokenization, stopwords where appropriate)
- [ ] TF-IDF baseline included in the comparison
- [ ] [5 or 6] pretrained models, each in its own real notebook with outputs
- [ ] Same split, same seed, comparable budget, test set used only at the end
- [ ] Accuracy, precision, recall, F1, confusion matrix, size and inference time
- [ ] Explainability on correct and incorrect predictions
- [ ] Comparison discussion (best model and trade-offs)
- [ ] README complete, `requirements.txt` present, saved models or a download link
- [ ] Every member has their own commits
- [ ] Bonus features (optional)

## 15. Acknowledgements

- Dataset: [citation or link]
- Models: [Hugging Face model cards]
- Course: Basic of AI Skills
