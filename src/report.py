"""Helpers to write aggregate result tables into results/."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import config


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    """Write an aggregate table to results/<name>.csv and return the path."""
    out = Path(config.RESULTS_DIR)
    out.mkdir(exist_ok=True)
    path = out / f"{name}.csv"
    df.to_csv(path, index=index)
    return path
