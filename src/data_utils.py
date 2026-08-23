"""
Shared data loading/inspection helpers used by both classification paths
(the local baseline and the IBM Watson few-shot pipeline) -- kept in one
place so the train/test split logic is identical regardless of which
model consumes it.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_feedback.csv"


def load_feedback(csv_path: str | Path = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Loads a feedback CSV with `feedback_text` and `category` columns."""
    df = pd.read_csv(csv_path)
    missing = {"feedback_text", "category"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required column(s): {sorted(missing)}")
    return df


def category_distribution(df: pd.DataFrame) -> pd.Series:
    """Class counts per category -- surfaces the imbalance the original
    report flagged as a real challenge (fewer Doctor/Administration rows)."""
    return df["category"].value_counts()


def stratified_split(df: pd.DataFrame, test_size: float = 0.3, random_state: int = 42):
    """70:30 split preserving class proportions, matching the methodology
    described in the original project report."""
    return train_test_split(
        df["feedback_text"],
        df["category"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["category"],
    )
