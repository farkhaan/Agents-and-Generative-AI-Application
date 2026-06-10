from fastapi import APIRouter, HTTPException, UploadFile, File, Query
from typing import Optional, List
from bson import ObjectId
from ..database.connection import experiments_collection
from ..database.models import ExperimentDocument
from ..models.experiment import ExperimentCreate, ExperimentRead
from ..services.preprocessing import compute_derived_features
from ..services.csv_import import parse_csv
from ..services.data_source import invalidate_cache

router = APIRouter(prefix="/experiments", tags=["Experiments"])


@router.post("/", status_code=201)
async def create_experiment(exp: ExperimentCreate):
    data = exp.model_dump()
    data = compute_derived_features(data)
    result = await experiments_collection.insert_one(data)
    data["_id"] = str(result.inserted_id)
    invalidate_cache()  # so analytics picks up the new experiment
    return data


@router.get("/")
async def list_experiments(
    mof_type: Optional[str] = Query(None),
    success:  Optional[bool] = Query(None),
    skip: int = 0,
    limit: int = 100,
):
    query = {}
    if mof_type:
        query["mof_type"] = mof_type
    if success is not None:
        query["success"] = success

    cursor = experiments_collection.find(query).skip(skip).limit(limit)
    records = await cursor.to_list(length=limit)

    # Convert ObjectId to string
    for r in records:
        r["_id"] = str(r["_id"])

    return records


@router.get("/{exp_id}")
async def get_experiment(exp_id: str):
    try:
        oid = ObjectId(exp_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid ID")

    record = await experiments_collection.find_one({"_id": oid})

    if not record:
        raise HTTPException(status_code=404, detail="Experiment not found")

    record["_id"] = str(record["_id"])
    return record


@router.post("/import-csv")
async def import_csv(
    file: UploadFile = File(...),
    mof_type: str = Query(...),
):
    if not (file.filename and file.filename.endswith(".csv")):
        raise HTTPException(400, detail="Only receive .csv")

    contents = await file.read()
    records = parse_csv(contents, mof_type)

    if not records:
        raise HTTPException(400, detail="Can't sparse data from CSV")

    result = await experiments_collection.insert_many(records)
    invalidate_cache()  # so analytics picks up the imported rows
    return {
        "inserted": len(result.inserted_ids),
        "mof_type": mof_type
    }


@router.delete("/{exp_id}")
async def delete_experiment(exp_id: str):
    try:
        oid = ObjectId(exp_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid ID")

    result = await experiments_collection.delete_one({"_id": oid})

    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Experiment not found")

    invalidate_cache()  # so analytics reflects the deletion
    return {"deleted": exp_id}