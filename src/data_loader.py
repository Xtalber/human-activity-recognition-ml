"""Data loader for Human Activity Recognition (UCI HAR)."""
from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_openml


def load_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, str]:
    ds = fetch_openml(name="har", version=1, as_frame=True, parser="auto")
    df = ds.frame.copy()
    target_col = ds.target.name if ds.target is not None else df.columns[-1]
    df[target_col] = pd.Categorical(df[target_col]).codes
    return df, target_col
