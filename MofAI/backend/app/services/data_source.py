"""
DB-less data source.

Instead of MongoDB, reads the raw lab CSVs in the 'data/' folder, normalizes the
column names and generates all derived features via compute_derived_features.
The result is a single pandas DataFrame used by the analytics functions.

The DataFrame is loaded once and cached (lru_cache).
"""
import os
import glob
from functools import lru_cache

import pandas as pd

from .csv_import import BA_RENAME, BPH_RENAME
from .preprocessing import compute_derived_features


# Location of the data/ folder: overridable via ENV, otherwise resolved relative to the repo root
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_DATA_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "..", "..", "data"))
DATA_DIR = os.getenv("DATA_DIR", _DEFAULT_DATA_DIR)


def _detect_mof_type(filename: str) -> str | None:
    """Infer mof_type from the file name: ...-BA.csv -> BA, ...-Bph.csv -> BPh."""
    name = os.path.basename(filename).lower()
    if name.endswith("ba.csv"):
        return "BA"
    if name.endswith("bph.csv"):
        return "BPh"
    return None


def _load_one(path: str, mof_type: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Some headers have leading/trailing spaces ("volume co-modulator ") -> strip them
    df.columns = [c.strip() for c in df.columns]

    rename_map = BPH_RENAME if mof_type == "BPh" else BA_RENAME
    df = df.rename(columns=rename_map)
    df["mof_type"] = mof_type

    keep = list(rename_map.values()) + ["mof_type"]
    df = df[[c for c in keep if c in df.columns]]
    df = df.where(pd.notna(df), None)

    rows = []
    for _, row in df.iterrows():
        rows.append(compute_derived_features(row.to_dict()))
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def load_dataset() -> pd.DataFrame:
    """Reads all CSVs and returns a merged DataFrame with derived features."""
    frames = []
    for path in sorted(glob.glob(os.path.join(DATA_DIR, "*.csv"))):
        mof_type = _detect_mof_type(path)
        if mof_type is None:
            continue
        frames.append(_load_one(path, mof_type))

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def get_df(mof_type: str | None = None) -> pd.DataFrame:
    """Returns a (copy of the) DataFrame filtered by mof_type."""
    df = load_dataset()
    if df.empty:
        return df
    if mof_type:
        df = df[df["mof_type"] == mof_type]
    return df.copy()


def reload_dataset() -> pd.DataFrame:
    """Clears the cache and reloads (useful during development)."""
    load_dataset.cache_clear()
    return load_dataset()
