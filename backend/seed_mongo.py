"""
One-time (idempotent) seed script: load the lab CSVs in data/ into MongoDB Atlas.

Each seeded document is tagged {"source": "csv_seed"}. Running the script again
deletes only the previously-seeded docs and re-inserts fresh ones, so it never
duplicates rows and never touches experiments added manually via the API.

Usage (from the backend/ directory, with the venv active):
    ../.venv/bin/python seed_mongo.py
"""
from app.services.data_source import load_csv_records, sync_collection, DATA_DIR

SEED_TAG = {"source": "csv_seed"}


def main() -> None:
    records = load_csv_records()
    if not records:
        print(f"No CSV rows found in {DATA_DIR}. Nothing to seed.")
        return

    for r in records:
        r["source"] = "csv_seed"

    deleted = sync_collection.delete_many(SEED_TAG).deleted_count
    inserted = len(sync_collection.insert_many(records).inserted_ids)

    total = sync_collection.count_documents({})
    by_type = {
        mof: sync_collection.count_documents({"mof_type": mof})
        for mof in sorted(sync_collection.distinct("mof_type"))
    }

    print(f"Source dir     : {DATA_DIR}")
    print(f"Removed (old)  : {deleted} seed docs")
    print(f"Inserted (new) : {inserted} seed docs")
    print(f"Collection now : {total} total docs  | by mof_type: {by_type}")


if __name__ == "__main__":
    main()
