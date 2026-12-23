""" Train and evaluate baseline text classification models on train and validation splits.
   
    Fits a majority-class dummy baseline and a TF-IDF + Logistic Regression pipeline on
    train.csv, evaluates both on valid.csv, prints summary metrics to the console, and
    saves detailed metrics and dataset metadata to results/baseline_metrics.json.
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

from src.paths import PROCESSED_DIR, RESULTS_DIR

SPLITS = ("train", "valid")
LABELS = ("positive", "neutral", "negative")

def dummy_pipeline(train: pd.DataFrame, valid: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Fit a majority-class baseline classifier and generate validation predictions.

    Args:
        train (pd.DataFrame): Training dataset containing a ``label`` column.
        valid (pd.DataFrame): Validation dataset used to determine the number of predictions.

    Returns:
        np.ndarray: 1D NumPy array of predicted class labels for the validation split.
    """
    X_train = np.zeros((len(train), 1))
    y_train = train["label"]
    X_valid = np.zeros((len(valid), 1))
    pipe = Pipeline(steps=[("clf", DummyClassifier(strategy="most_frequent"))])
    
    pipe.fit(X_train, y_train)
    preds = np.asarray(pipe.predict(X_valid))
    params = pipe.get_params()
    return preds, params

def tfidf_logreg_pipeline(train: pd.DataFrame, valid: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Fit a TF-IDF + Logistic Regression pipeline and predict on validation text.

    Args:
        train (pd.DataFrame): Training dataset containing ``text`` and ``label`` columns.
        valid (pd.DataFrame): Validation dataset containing a ``text`` column.

    Returns:
        np.ndarray: 1D NumPy array of predicted class labels for the validation split.
    """
    X_train = train["text"]
    y_train = train["label"]
    X_valid = valid["text"]
    pipe = Pipeline(steps=[("tfidf", TfidfVectorizer()), 
                           ("clf", LogisticRegression(random_state=42, max_iter=1000))])
    
    pipe.fit(X_train, y_train)
    preds = np.asarray(pipe.predict(X_valid))
    params = pipe.get_params()
    return preds, params
    
def eval_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute overall and per-class classification metrics.

    Args:
        y_true (pd.Series): Ground-truth target labels.
        y_pred (np.ndarray): Predicted class labels matching ``y_true`` in length.

    Returns:
        dict[str, float]: Dictionary containing overall ``accuracy``, ``macro_f1``, and per-label
        precision, recall, and F1 scores for every class in ``LABELS``.
    """
    report = cast(dict[str, Any], 
             classification_report(y_true, y_pred, 
                                   labels= LABELS, zero_division=0, output_dict=True))
    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))        
    }
    for label in LABELS:
        class_metrics = report[label]
        metrics[f"{label}_precision"] = float(class_metrics["precision"])
        metrics[f"{label}_recall"] = float(class_metrics["recall"])
        metrics[f"{label}_f1"] = float(class_metrics["f1-score"])
    return metrics

def save_metrics(results: dict[str, Any], output_path: Path) -> None:
    """Serialize evaluation results and experiment metadata to a formatted JSON file.

    Args:
        results (dict[str, Any]): Nested dictionary of dataset metadata and model evaluation metrics.
        output_path (Path):  Destination file path for the output JSON file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    print(f"Saved metrics file in {output_path}")
    
def main() -> None:
    """Run the baseline training, evaluation, and metric logging workflow.
    """
    splits = {name: pd.read_csv(PROCESSED_DIR / f"{name}.csv") for name in SPLITS}
    train_class_proportion = splits["train"]["label"].value_counts(normalize=True).round(4).to_dict()
    print("timestamp: ", datetime.now().isoformat())
    print(f"Train class proportion: {train_class_proportion}")
     
    dummy_preds, dummy_params = dummy_pipeline(splits["train"], splits["valid"])
    log_reg_preds, log_reg_params = tfidf_logreg_pipeline(splits["train"], splits["valid"])
    
    dummy_metrics = eval_predictions(splits["valid"]["label"], dummy_preds)
    logreg_metrics = eval_predictions(splits["valid"]["label"], log_reg_preds)
    
    results = {
            "dataset": {
                "train_rows": len(splits["train"]),
                "valid_rows": len(splits["valid"]),
                "train_class_proportion": train_class_proportion,
                "labels": list(LABELS)
            },
            "config": {
                "random_state": log_reg_params["clf__random_state"],
                "dummy_strategy": dummy_params["clf__strategy"],
                "tfidf_max_iter": log_reg_params["clf__max_iter"]
            },
            "majority_class": dummy_metrics,
            "tfidf_logreg": logreg_metrics
            }
    print("Majority-class accuracy:", results["majority_class"]["accuracy"])
    print("Majority-class macro-f1:", results["majority_class"]["macro_f1"])
    print("Logistic regression + TF-IDF accuracy:", results["tfidf_logreg"]["accuracy"])
    print("Logistic regression + TF-IDF macro-f1:", results["tfidf_logreg"]["macro_f1"])
    
    output_path = RESULTS_DIR / "baseline_metrics.json"
    save_metrics(results, output_path)
    
if __name__ == "__main__":
    main()
