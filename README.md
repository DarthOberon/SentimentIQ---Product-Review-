# SentimentIQ – Product Review Sentiment Analysis

SentimentIQ is a Python and Streamlit application that classifies product-review text into **Positive**, **Negative**, or **Neutral** sentiment. It uses traditional machine-learning models with TF-IDF text features.

The project was developed as a winter internship project. It includes a data-cleaning and exploratory-analysis pipeline, NLP preprocessing, leakage-conscious feature preparation, model training and evaluation, and an interactive Streamlit application.

## Internship Submission Files
The following 4 files constitute the primary internship submission:
| Required deliverable | File |
| -------------------- | -------------------------------------- |
| Code File            | `app.py`                               |
| Dataset              | `Dataset-SA.csv`                       |
| Requirements         | `requirements.txt`                     |
| Project Report       | `SentimentIQ_Project_Report_Final.pdf` |

### Additional Project Files

The repository also includes supporting Python scripts for data cleaning, exploratory data analysis, NLP preprocessing, feature preparation and model training.

Other directories contain cleaned and preprocessed datasets, TF-IDF features, trained models, EDA visualisations and application screenshots.

These additional files document the complete development pipeline and support reproducibility.


## Description
NLP-based product review sentiment analysis using TF-IDF, Logistic Regression and Multinomial Naive Bayes, with an interactive Streamlit dashboard.

Suggested topics:
**python · nlp · sentiment-analysis · machine-learning · scikit-learn · streamlit · tf-idf**

## Features

- **Single review prediction:** enter review text and view the predicted sentiment with class probabilities.
- **Bulk CSV prediction:** upload a CSV, select the relevant text column(s), generate predictions, and download the results.
- **Dashboard:** inspect the sentiment distribution and summary statistics for a bulk prediction run.
- **Model comparison:** compare the six trained model configurations using the held-out evaluation metrics.

### Model input variants

- **Summary:** uses the review body (`Summary`) as the input text.
- **Combined:** joins the short review headline (`Review`) and review body (`Summary`) with a space, then processes them as one text input.

The Combined model does not make two independent predictions. It makes one prediction from the concatenated text.

## Models

Three classifiers were evaluated for each of the Summary and Combined feature variants:

1. Multinomial Naive Bayes (MNB)
2. Logistic Regression (default)
3. Logistic Regression with `class_weight="balanced"`

The recommended default in the application is **Combined TF-IDF + Logistic Regression (default)**.

### Held-out test results

| Feature variant | Classifier | Accuracy | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|
| Combined | Logistic Regression (default) | **93.40%** | **0.7704** | **0.9274** |
| Combined | Logistic Regression (balanced) | 89.58% | 0.7524 | 0.9082 |
| Summary | Logistic Regression (balanced) | 87.68% | 0.7239 | 0.8929 |
| Summary | Logistic Regression (default) | 92.59% | 0.7206 | 0.9145 |
| Combined | Multinomial Naive Bayes | 91.82% | 0.6891 | 0.9053 |
| Summary | Multinomial Naive Bayes | 90.82% | 0.6581 | 0.8916 |

**Macro F1** is used as an important comparison metric because it gives each sentiment class equal weight. The dataset is imbalanced, with Positive as the majority class and Neutral as the minority class. The default Combined Logistic Regression model achieved the highest Macro F1 in this evaluation.

The balanced Logistic Regression models improve attention to minority classes, but this can trade off against overall performance. Neutral sentiment remains the most challenging class. See `dataset/models/training_report.txt` for per-class precision, recall, F1 scores, and confusion matrices.

These results are from the held-out test split prepared by the project pipeline. Manual examples in the Streamlit app are functional sanity checks, not a substitute for the held-out evaluation.

## Dataset

The project uses the **Flipkart Product Customer Reviews Dataset**, distributed through Kaggle:

https://www.kaggle.com/datasets/niraliivaghani/flipkart-product-customer-reviews-dataset

The original dataset file in this repository is `Dataset-SA.csv`. The project cleaning pipeline creates `dataset/cleaned/cleaned_reviews.csv` and records its processing and validation details in `dataset/cleaned/cleaning_report.txt`.

The dataset contains review text and sentiment labels. The `Rate` field and product metadata are not used as model input features. Dataset labels are retained rather than relabelled by this project.

Please check the dataset's Kaggle licence and terms before redistributing it or using it outside the permitted scope.

## Project structure

```text
SentimentIQ/
├── app.py
├── clean_data.py
├── sentiment_eda.py
├── nlp_preprocessing.py
├── prepare_features.py
├── train_models.py
├── requirements.txt
├── README.md
├── Dataset-SA.csv
├── UI_Screenshot/
│   ├── DashBoard.png
│   ├── SinglePred.png
│   ├── Bulk_UploadUSe.png
│   └── Model_comparison.png
├── dataset/
│   ├── cleaned/
│   ├── preprocessed/
│   ├── features/
│   │   ├── review/
│   │   ├── summary/
│   │   └── combined/
│   └── models/
│       ├── summary/
│       ├── combined/
│       └── training_report.txt
└── eda_outputs/
```

The repository also includes test CSV files and generated EDA plots/reports.

## Installation

Python **3.12** is recommended.

1. Clone the repository:

   ```bash
   git clone https://github.com/DarthOberon/SentimentIQ---Product-Review-.git SentimentIQ
   cd SentimentIQ
   ```

2. Create and activate a virtual environment:

   **Windows PowerShell**
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux**
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

## Run the application

From the repository root, run:

```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`) to open in your browser.

The app loads the saved vectorizers, label encoders, and trained models from the `dataset/features/` and `dataset/models/` directories. Keep the repository's relative folder structure intact.

## Re-run the pipeline (optional)

The processed datasets, feature matrices, and trained models are already included in the repository. You do not need to rerun the pipeline just to launch the application.

To regenerate the artifacts from the original dataset, run these scripts from the repository root, in order:

```bash
python clean_data.py
python sentiment_eda.py
python nlp_preprocessing.py
python prepare_features.py
python train_models.py
```

These scripts regenerate outputs in the `dataset/` and `eda_outputs/` folders. Running the pipeline may overwrite generated artifacts and reports.

## Application Screenshots

### DashBoard
![SentimentIQ DashBoard](UI_Screenshot/DashBoard.png)

### Single Review Prediction
![Single Review Prediction](UI_Screenshot/SinglePred.png)

### Bulk CSV Analysis
![Bulk CSV Analysis](UI_Screenshot/Bulk_UploadUSe.png)

### Model Comparison
![Model Comparison](UI_Screenshot/Model_comparison.png)

## Methodology overview

1. **Data cleaning:** remove exact duplicate records and rows without usable review text, normalise text, and create quality/diagnostic flags. The original dataset is not modified.
2. **Exploratory data analysis:** inspect class distribution, text lengths, frequent terms, duplicate-text patterns, and potential ambiguity.
3. **NLP preprocessing:** normalise and tokenise review text while preserving negation terms.
4. **Feature preparation:** create Review, Summary, and Combined text variants; split using stratified group folds so identical tokenised texts are kept together; fit TF-IDF on training text only.
5. **Model training:** train and evaluate MNB and Logistic Regression variants using the prepared training split.
6. **Application:** load the saved artefacts and provide single prediction, bulk prediction, dashboard, and model comparison functionality.

The feature preparation script also creates a Review-only feature set for analysis, but the training script trains the six final model configurations on Summary and Combined variants.

## Important notes and limitations

- The dataset is imbalanced; Positive reviews are much more common than Neutral reviews.
- Neutral sentiment is difficult to identify reliably. Accuracy alone can hide weaker minority-class performance, so Macro F1 and per-class metrics should also be considered.
- TF-IDF with traditional classifiers does not deeply understand context, sarcasm, or mixed sentiment. Predictions on short, ambiguous, or out-of-domain text may be unreliable.
- The Summary model is intended for review-body text. The Combined model is intended for Review headline plus Summary body. Supplying only one field to the Combined model is supported by the interface, but differs from its usual training input.
- Prediction probabilities are model confidence estimates, not guarantees of correctness.
- The saved scikit-learn pickle artefacts can be sensitive to library-version changes. If loading produces compatibility warnings or errors after installing dependencies, use the package versions from the environment in which the artefacts were trained, or regenerate the feature/model artefacts in the new environment.

## Reports and outputs

- `dataset/cleaned/cleaning_report.txt`
- `eda_outputs/eda_report.txt`
- `dataset/preprocessed/preprocessing_report.txt`
- `dataset/features/features_report.txt`
- `dataset/models/training_report.txt`
- `eda_outputs/` – EDA charts

## Acknowledgements

- Dataset: [Flipkart Product Customer Reviews Dataset on Kaggle](https://www.kaggle.com/datasets/niraliivaghani/flipkart-product-customer-reviews-dataset)
- Built with Python, Pandas, NumPy, SciPy, scikit-learn, Matplotlib, Seaborn, and Streamlit.
