"""
MongoDB-backed data source (single source of truth).

Reads experiment documents from the 'experiments' collection on MongoDB Atlas,
returns a single pandas DataFrame used by the analytics functions.

A SYNCHRONOUS pymongo client is used here (not motor) because get_df() is called
from synchronous FastAPI endpoints in analysis.py. The async motor client in
database/connection.py is used separately by the /experiments router.

The DataFrame is loaded once and cached (lru_cache); call reload_dataset() after
inserting new experiments to refresh it.

The CSV helpers below remain so the one-time seed script (seed_mongo.py) can reuse
the exact same parsing/feature logic to load the lab CSVs into MongoDB.
"""
import os
import glob
from functools import lru_cache

import numpy as np
import pandas as pd
from pymongo import MongoClient
from dotenv import load_dotenv

from .csv_import import BA_RENAME, BPH_RENAME
from .preprocessing import compute_derived_features

load_dotenv()

MONGO_URL  = os.getenv("MONGO_URL", "mongodb://localhost:27017")
DB_NAME    = os.getenv("MONGO_DB", "mof_datalab")
COLLECTION = "experiments"

# Synchronous client/collection for the read path. A short server-selection
# timeout means analytics endpoints fail fast (instead of hanging ~30s) if Atlas
# is unreachable.
_sync_client = MongoClient(MONGO_URL, serverSelectionTimeoutMS=8000)
sync_collection = _sync_client[DB_NAME][COLLECTION]


# ─────────────────────────────────────────────────────────────────────────────
# CSV helpers — reused by the seed script to populate MongoDB. Not used by the
# read path anymore.
# ─────────────────────────────────────────────────────────────────────────────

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


def _to_native(value):
    """Convert numpy scalars to native Python and NaN/NaT/Inf -> None (BSON-safe)."""
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    return value


def csv_records_for_file(path: str, mof_type: str) -> list[dict]:
    """Read one lab CSV and return a list of BSON-ready experiment dicts."""
    df = pd.read_csv(path)
    # Some headers have leading/trailing spaces ("volume co-modulator ") -> strip them
    df.columns = [c.strip() for c in df.columns]

    rename_map = BPH_RENAME if mof_type == "BPh" else BA_RENAME
    df = df.rename(columns=rename_map)
    df["mof_type"] = mof_type

    keep = list(rename_map.values()) + ["mof_type"]
    df = df[[c for c in keep if c in df.columns]]
    df = df.where(pd.notna(df), None)

    records = []
    for _, row in df.iterrows():
        data = compute_derived_features(row.to_dict())
        records.append({k: _to_native(v) for k, v in data.items()})
    return records


def load_csv_records() -> list[dict]:
    """Read every lab CSV in DATA_DIR and return all experiment dicts."""
    records: list[dict] = []
    for path in sorted(glob.glob(os.path.join(DATA_DIR, "*.csv"))):
        mof_type = _detect_mof_type(path)
        if mof_type is None:
            continue
        records.extend(csv_records_for_file(path, mof_type))
    return records


# ─────────────────────────────────────────────────────────────────────────────
# MongoDB read path
# ─────────────────────────────────────────────────────────────────────────────

def _load_from_csv() -> pd.DataFrame:
    """Fallback: read directly from CSV files in DATA_DIR."""
    records = load_csv_records()
    if not records:
        print(f">>> data_source: No CSV files found in {DATA_DIR}")
        return pd.DataFrame()
    print(f">>> data_source: Loaded {len(records)} records from CSV ({DATA_DIR})")
    return pd.DataFrame(records)


@lru_cache(maxsize=1)
def load_dataset() -> pd.DataFrame:
    """Reads from MongoDB; falls back to CSV if empty or unreachable."""
    try:
        docs = list(sync_collection.find({}, {"_id": 0}))
    except Exception as e:
        print(f">>> MongoDB failed ({type(e).__name__}: {e}) - falling back to CSV")
        return _load_from_csv()
    if not docs:
        print(">>> MongoDB empty - falling back to CSV. Run seed_mongo.py to populate.")
        return _load_from_csv()
    print(f">>> Loaded {len(docs)} records from MongoDB")
    return pd.DataFrame(docs)


def get_df(mof_type: str | None = None) -> pd.DataFrame:
    """Returns a (copy of the) DataFrame filtered by mof_type."""
    df = load_dataset()
    if df.empty:
        return df
    if mof_type:
        df = df[df["mof_type"] == mof_type]
    return df.copy()


def reload_dataset() -> pd.DataFrame:
    """Clears the cache and reloads from MongoDB (call after inserting experiments)."""
    load_dataset.cache_clear()
    return load_dataset()


def invalidate_cache() -> None:
    """Drops the cached DataFrame so the next get_df() re-reads from MongoDB.

    Lighter than reload_dataset(): no eager query, the reload happens lazily on
    the next analytics call. Used by the /experiments write endpoints."""
    load_dataset.cache_clear()
