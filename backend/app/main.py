import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from .routers import analytics, predict, chat, experiments, conversations, plot_render, documents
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
    description="Backend for the MOF Synthesis platform",
    version="0.1.0",
    lifespan=lifespan
)

# Restrict CORS to known origins. Override in production via the CORS_ORIGINS
# env var (comma-separated). Default covers local Streamlit / dev frontends.
# Set CORS_ORIGINS="*" to explicitly allow all (dev only).
_cors_env = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:8501,http://127.0.0.1:8501,http://localhost:3000",
)
_allow_origins = [o.strip() for o in _cors_env.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allow_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(analytics.router)
app.include_router(predict.router)
app.include_router(chat.router)
app.include_router(experiments.router)
app.include_router(conversations.router)
app.include_router(plot_render.router)
app.include_router(documents.router)


@app.get("/")
def root():
    return {"message": "MOF DataLab API is running 🚀"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}
