import pandas as pd

from src.data import clean_train


def test_clean_train_removes_repeats_and_forbidden_texts():
    # A tiny made-up dataset where we know the right answer by eye.
    train = pd.DataFrame(
        {
            "text": ["bagus", "mantap", "bagus", "buruk", "biasa", "jelek", "biasa"],
            "label": ["positive", "positive", "positive", "negative", "neutral", "negative", "neutral"],
        }
    )
    valid = pd.DataFrame({"text": ["biasa"], "label": ["neutral"]})
    test = pd.DataFrame({"text": ["bagus"], "label": ["positive"]})

    result = clean_train(train, valid, test)

    assert sorted(result["text"]) == ["buruk", "jelek","mantap"]
    assert list(result.columns) == ["text", "label"]
