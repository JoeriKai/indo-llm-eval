"""Download SmSA, clean it, and save the train, valid and test splits.

Run from the project folder:  python src/data.py
"""

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

# Paths are built from this file's location, not from wherever you run it.
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

# Pinned to one commit, so the data cannot change without us noticing.
BASE_URL = (
    "https://raw.githubusercontent.com/IndoNLP/indonlu/"
    "5ec863db9e04beeb5430e833e0ef26c7a47762bc/"
    "dataset/smsa_doc-sentiment-prosa/"
)
SPLITS = ("train", "valid", "test")
LABELS = {"positive", "neutral", "negative"}


def download(split: str) -> Path:
    """Fetch one raw file, unless we already have it."""
    path = RAW_DIR / f"{split}_preprocess.tsv"
    if not path.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        urlretrieve(BASE_URL + path.name, path)
    return path


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", header=None, names=["text", "label"])
    df["text"] = df["text"].str.strip()
    return df


def check(df: pd.DataFrame, name: str) -> None:
    """Stop the script if the data is not what we expect."""
    if df.isna().any().any() or (df["text"] == "").any():
        raise ValueError(f"{name}: found empty values")
    unknown = set(df["label"]) - LABELS
    if unknown:
        raise ValueError(f"{name}: unknown labels {unknown}")


def clean_train(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Return train without repeated texts and without texts found in valid and test.
       The order of operation is removing train duplicates while keeping the first found 
       instance (0 conflicting labels in this pinned snapshot) and then removing train texts found in valid and test with unionized mask.
       Prints the row number before cleaning, affected from cleaning, and after cleaning.
    Returns:
        pd.DataFrame: A cleaned train DataFrame with no text repetitions and no texts 
        found in valid and test DataFrame.
    """
    initial = len(train)
    train_noduplicate = train.drop_duplicates(subset=["text"], keep='first')
    print(f"train: removed {initial - len(train_noduplicate)} duplicated text rows")
    
    train_in_valid = train_noduplicate["text"].isin(valid["text"])
    print(f"train: found {train_in_valid.sum()} text rows overlap with valid")
    train_in_test = train_noduplicate["text"].isin(test["text"])
    print(f"train: found {train_in_test.sum()} text rows overlap with test")
    
    mask = ~train_in_valid & ~train_in_test
    print(f"train: {train_in_valid.sum() + train_in_test.sum() - (~mask).sum()}  rows found in both validation and test")
    
    train_clean = train_noduplicate[mask].reset_index(drop=True)
    print(f"train: removed {initial - len(train_clean)} rows after cleaning")
    
    return train_clean


def main() -> None:
    splits = {name: load(download(name)) for name in SPLITS}
    for name, df in splits.items():
        check(df, name)

    splits["train"] = clean_train(splits["train"], 
                                  splits["valid"], 
                                  splits["test"])
    
    valid_in_test = splits["valid"]["text"].isin(splits["test"]["text"]).sum()
    print(f"valid: found {valid_in_test} text rows overlap with test")
    
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        df.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
        print(f"{name}: saved {len(df)} rows")


if __name__ == "__main__":
    main()
