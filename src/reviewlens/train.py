"""Train and evaluate baseline sentiment models using a leakage-aware split."""
from __future__ import annotations

import json
import sys
import warnings

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from reviewlens.config import (
    ARTIFACTS_DIR,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_CSV,
    TRAIN_CSV,
    VALIDATION_RESULTS_PATH,
)
from reviewlens.text_cleaning import clean_text

warnings.filterwarnings("ignore", category=UserWarning)


def build_pipeline(classifier) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    max_features=150_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            ("classifier", classifier),
        ]
    )


def calculate_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, pos_label="positive", zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, pos_label="positive", zero_division=0)
        ),
        "f1": float(f1_score(y_true, y_pred, pos_label="positive", zero_division=0)),
    }


def main() -> None:
    if not TRAIN_CSV.exists() or not TEST_CSV.exists():
        print("Dataset files not found. Run: python -m reviewlens.download_data")
        sys.exit(1)

    train_df = pd.read_csv(TRAIN_CSV).dropna(subset=["review", "sentiment"])
    test_df = pd.read_csv(TEST_CSV).dropna(subset=["review", "sentiment"])
    expected_labels = {"negative", "positive"}
    if set(train_df["sentiment"].unique()) != expected_labels:
        raise ValueError("Training CSV must contain 'negative' and 'positive' labels.")
    if set(test_df["sentiment"].unique()) != expected_labels:
        raise ValueError("Test CSV must contain 'negative' and 'positive' labels.")

    X_train_full = train_df["review"].astype(str)
    y_train_full = train_df["sentiment"].astype(str)
    X_test = test_df["review"].astype(str)
    y_test = test_df["sentiment"].astype(str)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_train_full,
    )

    model_factories = {
        "Logistic Regression": lambda: LogisticRegression(
            C=4.0, max_iter=1_000, solver="liblinear"
        ),
        "Multinomial Naive Bayes": lambda: MultinomialNB(alpha=0.5),
        "Linear SVM": lambda: LinearSVC(C=1.0),
    }

    validation_rows: list[dict[str, float | str]] = []
    best_name: str | None = None
    best_validation_f1 = -1.0

    print("Training and comparing models on the validation split...")
    for name, factory in model_factories.items():
        pipeline = build_pipeline(factory())
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_val)
        metrics = calculate_metrics(y_val, predictions)
        validation_rows.append({"model": name, **metrics})
        print(f"{name}: validation F1 = {metrics['f1']:.4f}")
        if metrics["f1"] > best_validation_f1:
            best_validation_f1 = metrics["f1"]
            best_name = name

    assert best_name is not None
    validation_df = pd.DataFrame(validation_rows).sort_values("f1", ascending=False)

    # Refit only the validation-selected model on the full official training split.
    # The official test set is kept untouched until this final evaluation.
    best_pipeline = build_pipeline(model_factories[best_name]())
    best_pipeline.fit(X_train_full, y_train_full)
    test_predictions = best_pipeline.predict(X_test)
    test_metrics = calculate_metrics(y_test, test_predictions)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    validation_df.to_csv(VALIDATION_RESULTS_PATH, index=False)

    report = classification_report(
        y_test, test_predictions, digits=4, zero_division=0
    )
    CLASSIFICATION_REPORT_PATH.write_text(report, encoding="utf-8")

    labels = ["negative", "positive"]
    matrix = confusion_matrix(y_test, test_predictions, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, interpolation="nearest")
    ax.figure.colorbar(image, ax=ax)
    ax.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted label",
        ylabel="True label",
        title=f"Test confusion matrix - {best_name}",
    )
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(
                col,
                row,
                f"{matrix[row, col]:,}",
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(CONFUSION_MATRIX_PATH, dpi=160)
    plt.close(fig)

    summary = {
        "selected_model": best_name,
        "selection_metric": "validation_f1",
        "validation_f1": float(best_validation_f1),
        "test_metrics": test_metrics,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "positive_label": "positive",
        "random_state": RANDOM_STATE,
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nValidation comparison:")
    print(
        validation_df.to_string(
            index=False, float_format=lambda value: f"{value:.4f}"
        )
    )
    print(f"\nSelected model: {best_name}")
    print("Held-out test metrics:")
    for metric_name, value in test_metrics.items():
        print(f"  {metric_name.capitalize()}: {value:.4f}")
    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved reports: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
