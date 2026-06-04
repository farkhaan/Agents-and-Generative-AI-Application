from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from .routers import experiments, analytics, predict
from .services.predictor import load_all_models


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Run when server start
    print("Loading ML models...")
    load_all_models()
    yield
    # Run when server is off (if cleanup is necessary)


app = FastAPI(
    title="MOF DataLab API",
    description="Backend cho MOF Synthesis platform",
    version="0.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(experiments.router)
app.include_router(analytics.router)
app.include_router(predict.router)


@app.get("/")
def root():
    return {"message": "MOF DataLab API is running 🚀"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}
