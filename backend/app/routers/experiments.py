from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query
from sqlalchemy.orm import Session
from sqlalchemy import insert
from typing import Optional, List
from ..database.connection import get_db
from ..database.models import Experiment
from ..models.experiment import ExperimentCreate, ExperimentRead
from ..services.preprocessing import compute_derived_features
from ..services.csv_import import parse_csv

router = APIRouter(prefix="/experiments", tags=["Experiments"])

@router.post("/", response_model=ExperimentRead, status_code=201)
def create_experiment(exp: ExperimentCreate, db: Session = Depends(get_db)):
    data = exp.model_dump()
    data = compute_derived_features(data)  # server tự tính
    db_exp = Experiment(**data)
    db.add(db_exp)
    db.commit()
    db.refresh(db_exp)
    return db_exp

@router.get("/", response_model=List[ExperimentRead])
def list_experiments(
    mof_type: Optional[str] = Query(None),
    success:  Optional[bool] = Query(None),
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    q = db.query(Experiment)
    if mof_type: q = q.filter(Experiment.mof_type == mof_type)
    if success is not None: q = q.filter(Experiment.success == success) # haven't consider fail result
    return q.offset(skip).limit(limit).all()

@router.get("/{exp_id}", response_model=ExperimentRead)
def get_experiment(exp_id: int, db: Session = Depends(get_db)):
    exp = db.query(Experiment).filter(Experiment.id == exp_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return exp

@router.post("/import-csv")
async def import_csv(
    file: UploadFile = File(...),
    mof_type: str = Query(...),
    db: Session = Depends(get_db)
):
    if not (file.filename and file.filename.endswith(".csv")):
        raise HTTPException(400, detail="Chỉ nhận file .csv")
    contents = await file.read()
    records = parse_csv(contents, mof_type)
    db.execute(insert(Experiment), records)
    db.commit()
    return {"inserted": len(records), "mof_type": mof_type}