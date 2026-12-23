import json

import numpy as np
import pandas as pd
import pytest

from src.baseline import (
    LABELS,
    dummy_pipeline,
    eval_predictions,
    save_metrics,
    tfidf_logreg_pipeline,
)

def _sample_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.DataFrame(
        {
            "text": [
                "bagus sekali produk ini",
                "sangat puas dengan layanan",
                "mantap dan cepat",
                "jelek dan mengecewakan",
                "biasa saja tidak ada masalah",
                "lumayan oke lah",
            ],
            "label": [
                "positive",
                "positive",
                "positive",
                "negative",
                "neutral",
                "positive",
            ],
        }
    )
    valid = pd.DataFrame(
        {
            "text": ["bagus banget", "parah sekali"],
            "label": ["positive", "negative"],
        }
    )
    return train, valid


def test_dummy_pipeline_predicts_majority_class() -> None:
    train, valid = _sample_splits()
    preds, params = dummy_pipeline(train, valid)

    assert isinstance(preds, np.ndarray)
    assert isinstance(params, dict)
    assert preds.shape == (len(valid),)
    assert set(preds) == {"positive"}


def test_tfidf_logreg_pipeline_shape_and_labels() -> None:
    train, valid = _sample_splits()
    preds, params = tfidf_logreg_pipeline(train, valid)

    assert isinstance(preds, np.ndarray)
    assert isinstance(params, dict)
    assert preds.shape == (len(valid),)
    assert set(preds).issubset(set(LABELS))


def test_eval_predictions_schema_and_zero_division() -> None:
    y_true = pd.Series(["positive", "positive", "negative"])
    y_pred = np.array(["positive", "positive", "invalid"])

    metrics = eval_predictions(y_true, y_pred)

    assert metrics["accuracy"] == 2 / 3
    assert metrics["macro_f1"] == pytest.approx(1 / 3)
    for label in LABELS:
        for suffix in ("precision", "recall", "f1"):
            key = f"{label}_{suffix}"
            assert key in metrics
            assert not np.isnan(metrics[key])


def test_save_metrics_writes_json(tmp_path) -> None:
    out_file = tmp_path / "baseline_metrics.json"
    payload = {"random_state": 42, "majority_class": {"accuracy": 0.58}}

    save_metrics(payload, out_file)

    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded == payload