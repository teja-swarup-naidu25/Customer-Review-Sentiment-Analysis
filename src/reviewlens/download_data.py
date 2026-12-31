"""Download and prepare the official Large Movie Review Dataset (IMDb 50K)."""
from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

from reviewlens.config import RAW_DATA_DIR, TEST_CSV, TRAIN_CSV

DATA_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
ARCHIVE_PATH = RAW_DATA_DIR / "aclImdb_v1.tar.gz"
EXTRACT_DIR = RAW_DATA_DIR / "extracted"


def download_archive() -> None:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if ARCHIVE_PATH.exists():
        print(f"Archive already exists: {ARCHIVE_PATH}")
        return
    print("Downloading the IMDb Large Movie Review Dataset (~84 MB)...")
    urllib.request.urlretrieve(DATA_URL, ARCHIVE_PATH)
    print("Download complete.")


def safe_extract() -> None:
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    marker = EXTRACT_DIR / "aclImdb" / "train" / "pos"
    if marker.exists():
        print("Dataset archive has already been extracted.")
        return

    print("Extracting dataset...")
    with tarfile.open(ARCHIVE_PATH, "r:gz") as archive:
        # The data filter rejects paths that escape the extraction directory.
        archive.extractall(path=EXTRACT_DIR, filter="data")
    print("Extraction complete.")


def read_split(split: str) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for label_name, label in (("neg", "negative"), ("pos", "positive")):
        folder = EXTRACT_DIR / "aclimdb" / split / label_name
        if not folder.exists():
            raise FileNotFoundError(f"Expected dataset folder is missing: {folder}")
        for file_path in sorted(folder.glob("*.txt")):
            rows.append({"review": file_path.read_text(encoding="utf-8", errors="replace"), "sentiment": label})
    return pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)


def main() -> None:
    download_archive()
    safe_extract()
    train_df = read_split("train")
    test_df = read_split(	test")
    train_df.to_csv(TRAIN_CSV, index=False)
    test_df.to_csv(TEST_CSV, index=False)
    print(f"Saved {len(train_df):,} training reviews to {TRAIN_CSV}")
    print(f"Saved {len(test_df):,} test reviews to {TEST_CSV}")
    print("Label counts in training data:")
    print(train_df["sentiment"].value_counts().to_string())


if __name__ == "__main__":
    main()
