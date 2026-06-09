from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from .routers import analytics, predict, chat, conversations
from .services.predictor import load_all_models
from .database.sqlite_db import init_db


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Initialise SQLite conversations table
    init_db()
    print("Conversations DB ready.")
    # Load ML models
    print("Loading ML models...")
    load_all_models()
    yield


app = FastAPI(
    title="MOF DataLab API",
    description="Backend for the MOF Synthesis platform",
    version="0.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(analytics.router)
app.include_router(predict.router)
app.include_router(chat.router)
app.include_router(conversations.router)   # ← NEW


@app.get("/")
def root():
    return {"message": "MOF DataLab API is running 🚀"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}
