from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .database.connection import engine
from .database.models import Base
from .routers import experiments, analytics
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Run when server start
    Base.metadata.create_all(bind=engine)
    yield
    # Run when server end (if cleanup is necessary)
app = FastAPI(
    title="MOF DataLab API",
    description="Backend cho MOF Synthesis platform",
    version="0.1.0",
    lifespan=lifespan
)

# CORS: Allow frontend to call API from other domain
app.add_middleware(
    CORSMiddleware, # type: ignore
    allow_origins=["*"],  # limit this later
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(experiments.router)
app.include_router(analytics.router)

@app.get("/")
def root():
    return {"message": "MOF DataLab API is running 🚀"}

@app.get("/health")
def health_check():
    return {"status": "healthy"}

