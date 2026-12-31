# ReviewLens — NLP-Powered Review Sentiment Analyzer

ReviewLens is an end-to-end, beginner-friendly NLP and machine-learning project that classifies a written movie review as **positive** or **negative**. It uses the IMDb Large Movie Review Dataset (50,000 labelled reviews), TF-IDF text features, and three classical ML classifiers.

> **Important:** The repository contains the project code, not the 84 MB dataset archive or a pre-trained model. Download the dataset and train the model using the commands below. No performance numbers are hard-coded or invented; the reports are generated from your actual run.

## What the project does

1. Downloads and prepares the official IMDb review dataset
2. Cleans HTML markup, URLs, punctuation and inconsistent whitespace
3. Converts review text to numerical features using TF-IDF with unigrams and bigrams
4. Compares Logistic Regression, Multinomial Naive Bayes and Linear SVM
5. Selects a model using validation F1-score
6. Refits the selected model on the full official training split
7. Evaluates it once on the untouched official test split
8. Saves the trained model, metrics, classification report and confusion-matrix plot
9. Provides a Streamlit app for single-review and CSV batch predictions

## Tech stack

- **Language:** Python
- **Data handling:** Pandas, NumPy
- **NLP:** text normalization, TF-IDF, unigrams and bigrams
- **Machine learning:** Logistic Regression, Multinomial Naive Bayes, Linear SVM
- **Evaluation:** accuracy, precision, recall, F1-score, classification report, confusion matrix
- **App:** Streamlit
- **Model storage:** Joblib

## Project structure

```text
ReviewLens/
├── app.py
├── pyproject.toml
├── requirements.txt
├── README.md
├── src/
│   └── reviewlens/
│       ├── __init__.py
│       ├── config.py
│       ├── download_data.py
│       ├── text_cleaning.py
│       └── train.py
├── data/
│   └── raw/                 # Dataset files are created here (not committed)
├── artifacts/               # Trained model is saved here (not committed)
├── reports/                 # Metrics and plots are saved here (not committed)
└── tests/
    └── test_text_cleaning.py
```

## Run it in VS Code on Windows

Open the `ReviewLens` folder in VS Code. In the VS Code terminal, run these commands one at a time.

### 1. Create and activate a virtual environment

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this for the current terminal session and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 2. Install the project

```powershell
python -m pip install --upgrade pip
pip install -e .
```

### 3. Download and prepare the dataset

```powershell
python -m reviewlens.download_data
```

This downloads the Stanford-hosted `aclImdb_v1.tar.gz` archive, extracts the labelled `train` and `test` reviews, and writes:

- `data/raw/train.csv`
- `data/raw/test.csv`

The archive is approximately 84 MB; allow extra disk space for extracted files and the generated CSVs.

### 4. Train and evaluate the models

```powershell
python -m reviewlens.train
```

The script prints a validation comparison and the final held-out test metrics for the model selected using validation F1-score.

Generated files:

- `artifacts/best_model.joblib`
- `reports/metrics.json`
- `reports/validation_comparison.csv`
- `reports/test_classification_report.txt`
- `reports/confusion_matrix.png`

### 5. Launch the app

```powershell
streamlit run app.py
```

Streamlit will show a local URL in the terminal. Open that URL in your browser. You can enter a review or upload a CSV containing a column named `review`.

## Methodology and evaluation design

The official IMDb training split is divided into training and validation portions using a stratified 80/20 split. The three candidate models are compared on validation F1-score. The selected model is then retrained on the complete official training split and evaluated on the separate official test split.

The test split is not used for model selection. The positive class is explicitly defined as `positive` when calculating precision, recall and F1-score.

### Candidate models

| Model | Why it is included |
|---|---|
| Logistic Regression | Strong, interpretable linear baseline for sparse text features |
| Multinomial Naive Bayes | Fast probabilistic baseline commonly used for word-count / TF-IDF text classification |
| Linear SVM | Strong margin-based classifier for high-dimensional sparse text |

### Text representation

TF-IDF uses unigrams and bigrams. This captures individual terms as well as short word combinations. The same text-cleaning and vectorization steps are kept inside the scikit-learn pipeline, ensuring that inference uses the same transformations as training.

## Run the lightweight tests

After installing the project, run:

```powershell
python -m unittest discover -s tests -v
```

## Limitations

- This is a **binary overall-sentiment** classifier; it does not identify individual aspects such as battery, delivery, price or customer service
- It is trained on movie reviews, so performance may drop on e-commerce, restaurant or social-media text
- Sarcasm, mixed opinions, slang and domain-specific language can be difficult to classify
- A prediction is not proof of a reviewer's actual intent
- The project is a reproducible learning baseline, not a production moderation or customer-feedback system

## Possible extensions

1. Train and test on a domain-specific product-review dataset
2. Add neutral / mixed sentiment as another class
3. Add aspect-based sentiment analysis to identify what customers praise or criticise
4. Compare TF-IDF with word embeddings or a small Transformer model
5. Add confidence calibration and a more detailed error-analysis dashboard

## Dataset reference

Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis*. Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies.

Dataset page: https://ai.stanford.edu/~amaas/data/sentiment/

Please review the dataset's original terms and citation guidance before redistributing the data.

## CV description — fill in your measured result after training

**ReviewLens — NLP-Powered Review Sentiment Analyzer**

- Built an end-to-end NLP pipeline to classify IMDb reviews using TF-IDF features and Logistic Regression, Multinomial Naive Bayes and Linear SVM
- Compared models using validation F1-score and evaluated the selected pipeline on a separate held-out test set
- Developed a Streamlit interface for individual and batch review predictions

After running the project, add the actual test F1-score or accuracy only if you can explain the evaluation setup and reproduce the result.
