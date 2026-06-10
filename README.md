# MOF Analysis Assistant — Agents & Generative AI Application

An AI-powered analysis and prediction platform for NU-1000 (Zr6-based) MOF synthesis.
The user asks questions in natural language; the LLM (Google Gemini, **tool-calling**)
decides by itself which tool to run: prediction, correlation, feature importance, dataset summary.

## Architecture

```

- **frontend/** — Streamlit ChatGPT-style interface
- **backend/** — FastAPI; ML prediction + CSV-based analysis + Gemini chat
  - `services/predictor.py` — loads trained models and makes predictions
  - `services/preprocessing.py` — converts raw inputs into derived features
  - `services/data_source.py` — reads the CSVs (instead of MongoDB)
  - `services/analysis.py` — summary / correlation / feature importance
  - `services/tools.py` + `services/llm.py` — LLM tool-calling
- **data/** — lab CSV data  •  **backend/models_pkl/** — 6 trained models

## Setup

```bash
# 1) Virtual environment + packages (Python 3.10/3.11)
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt

# 2) Gemini API key (free: https://aistudio.google.com/apikey)
cp .env.example .env
#   write GEMINI_API_KEY=... into .env

# 3) Run (backend + frontend together)
./run.sh
```

## Run with Docker (backend + frontend, one command)

```bash
cp .env.example .env          # fill in GEMINI_API_KEY and MONGO_URL
docker compose up --build
```

- frontend → http://localhost:8501
- backend  → http://localhost:8000

The frontend reaches the backend over the compose network (`BACKEND_URL=http://backend:8000`).
First run only: if your MongoDB Atlas database is empty, seed it from the lab CSVs with
`python backend/seed_mongo.py` (reads `data/*.csv`).

## API endpoints (can also be used directly)

| Method | Path | Description |
|--------|------|-------------|
| POST | `/chat/` | LLM chat (tool-calling) |
| POST | `/predict/forward` | Prediction from synthesis inputs |
| GET  | `/analytics/summary` | Dataset summary |
| GET  | `/analytics/correlations` | Correlations |
| GET  | `/analytics/feature-importance` | Feature importance |
