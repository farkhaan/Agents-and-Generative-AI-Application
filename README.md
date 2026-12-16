# Agents & Generative AI Application

An AI-powered analysis and prediction platform for **Zr-based MOF synthesis**
(NU-1000 / NU-901 with BA and BPh modulators). A chemist describes a synthesis
in plain language and gets back a prediction, an interactive plot, and an
explanation — no forms, no buttons. The LLM (Claude, **tool-calling**) reads the
question and decides by itself which tool to run: prediction, correlation,
feature importance, plotting, dataset summary, or document retrieval (RAG).

> Natural language → the right tool → a real computation (or a retrieved passage) → a plain answer.

## Contributors

- [Berkay Bekci](https://www.linkedin.com/in/bekciberkay/)
- [Farkhan Mustafazade](https://www.linkedin.com/in/farkhan-mustafazade/)
- [Nigar Ismayilova](https://www.linkedin.com/in/nigar-ismay%C4%B1lova-38959621a/)
- [Minh Phuc Vu](https://www.linkedin.com/in/minh-ph%C3%BAc-v%C5%A9-8b13362a3/)

## The problem

MOFs (metal-organic frameworks) are porous crystal networks built from metal
nodes and organic linkers. This project focuses on **NU-1000-901 BA** and
**NU-1000-901 BPh** — polymorphs sharing the same Zr₆ node and H₄TBAPy linker,
where small synthesis changes can switch the crystal architecture or particle
size.

**The dataset:** 146 successful lab experiments (63 BA · 83 BPh) across 150
recorded rows; the BA CSV includes 4 unsuccessful experiments. The data covers 6
synthesis inputs (modulator amount, TFA, linker amount, volumes, temperature,
addition mode) and 3 measured outputs: **mean particle size**, **PXRD phase ratio**
(NU-1000 vs NU-901), and particle-size distribution (found largely
unpredictable from synthesis inputs and eliminated as a target).

### Related publication

The project dataset overlaps with the experimental data in Ramm et al.,
"Controlling Polymorphism and Particle Size in Zr-Based Metal-Organic Frameworks
Through Preformed Nodes and Machine-Learning-Assisted Synthesis," *Small* (2026),
[https://doi.org/10.1002/smll.76349](https://doi.org/10.1002/smll.76349). A row-level
comparison confirmed at least 107 matching experiments across the BA and BPh
datasets, based on synthesis conditions, mean particle size, and size
dispersity. The publication's phase proxy uses a different PXRD reflection ratio
than the `reflection ratio 2.6:5.2` field in the project CSVs; these phase values
are not directly interchangeable.

## Machine learning

Raw synthesis numbers are poor predictors on their own —
`compute_derived_features()` expands the 6 raw inputs into **~30
chemistry-informed features** (e.g. `eq_modulator`, `acidity_score`,
`mod_x_T`, `regime_score`, `is_likely_large`). 18 candidate models were
benchmarked per dataset × target with **Leave-One-Out cross-validation**;
**log-space training** of the targets (log10 particle size, log1p PXRD ratio)
consistently outperformed raw-space.

Winning configurations (shipped in `backend/models_pkl/`):

| Dataset | Target | Algorithm | LOO-R² | Features |
|---|---|---|---|---|
| BA (NU-901) | particle_size_nm | KernelRidge (Laplacian) | **0.674** | 13 |
| Merged | pxrd_ratio | KNN | 0.632 | 19 |
| Merged | particle_size_nm | SVR | 0.612 | 12 |
| BA (NU-901) | pxrd_ratio | ElasticNet | 0.556 | 6 |
| BPh (NU-1000) | particle_size_nm | SVR | 0.507 | 20 |
| BPh (NU-1000) | pxrd_ratio | SVR | 0.299 | 3 |

## Architecture

Layered structure — each part only talks to its neighbour:

```
FRONTEND                    BACKEND                     LLM
Streamlit · :8501     →     FastAPI · :8000       →     Anthropic Claude
chat interface              REST API routers            tool-calling +
digital-twin dashboard      LLM engine (llm.py)         extended thinking
interactive Plotly charts   ML · analysis · plots
                                  ↓
                            DATA & KNOWLEDGE
                            MongoDB Atlas · 6 models (.pkl)
                            documents + vectors (RAG)
```

- **frontend/** — Streamlit ChatGPT-style interface (+ `pages/digital_twin.py` explorer)
- **backend/** — FastAPI; routers validate & route, services do the real work
  - `services/predictor.py` — loads trained models and makes predictions
  - `services/preprocessing.py` — converts raw inputs into derived features
  - `services/data_source.py` — reads experiments from MongoDB (falls back to the CSVs)
  - `services/analysis.py` — summary / correlation / feature importance / PDP-ICE
  - `services/tools.py` + `services/llm.py` — LLM tool-calling
  - `services/rag.py` — document upload + vector search (RAG)
- **data/** — lab CSV data  •  **backend/models_pkl/** — 6 trained models

### The tool-calling loop

Claude receives every question together with the schemas of **12 tools**
(`TOOL_SPECS`). On each round it decides: *do I need a tool, or can I answer?*
A tool call is executed from `TOOL_REGISTRY` and the JSON result fed back — up
to 5 rounds — then the final text reply is returned.

`predict_target` · `suggest_synthesis_conditions` · `compare_experiments` ·
`get_summary` · `get_correlations` · `get_feature_importance` ·
`compare_factor_importance` · `analyze_interaction` · `compute_pdp_grid` ·
`generate_plot_code` · `get_feature_info` · `get_correlation_methods`

Adding a capability = write one Python function + register it in both lists
(`backend/app/services/tools.py`).

Design highlights:

- **Real ML, no made-up numbers** — predictions come from the 6 trained models
  and are reported with their R².
- **The LLM writes the plots** — Claude generates Plotly code, the backend
  executes it in `/plot/render` with the dataset injected as `df`; the figure
  returns as interactive JSON. Images are never sent back to the LLM (only a
  short "chart ready" note), keeping turns fast and cheap.
- **Safe by design** — generated code runs in a sandbox with restricted
  builtins and an import allow-list.
- **Persistent & resilient** — MongoDB stores chats, experiments and documents;
  a cache speeds reads; CSV fallback and fail-fast timeouts keep it standing.

## Setup

```bash
# 1) Virtual environment + packages (Python 3.10/3.11)
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt

# 2) ANTHROPIC_API_KEY
cp .env.example .env
#   write ANTHROPIC_API_KEY=... into .env

# 3) Run (backend + frontend together)
./run.sh
```

## Run with Docker (backend + frontend, one command)

```bash
cp .env.example .env          # fill in ANTHROPIC_API_KEY and MONGO_URL
docker compose up --build
```

- frontend → http://localhost:8501
- backend  → http://localhost:8000

The frontend reaches the backend over the compose network (`BACKEND_URL=http://backend:8000`).
First run only: if your MongoDB Atlas database is empty, seed it from the lab CSVs with
`python backend/seed_mongo.py` (reads `data/*.csv`).

## RAG (document upload)

Upload a PDF/TXT/MD/CSV/DOCX in the sidebar and the assistant will use its
content when answering. On upload the file is parsed, chunked, embedded and
stored; at chat time the question is embedded, Atlas Vector Search retrieves
the most relevant passages, and they are injected into the system prompt.
Stored documents persist in Atlas — tick them in the sidebar to activate,
no re-upload needed. Requirements:

1. `VOYAGE_API_KEY` in `.env` (embeddings via voyage-4-lite, 512 dims).
2. `MONGO_URL` must point to **MongoDB Atlas** — `$vectorSearch` is Atlas-only
   and does not work on the local `mongo:7` docker-compose service.
3. One-time: create a Search Index named `vector_index` on the `documents`
   collection (exact JSON in the docstring of `backend/app/services/rag.py` —
   `numDimensions: 512` plus a `doc_id` filter field).

If any of these are missing, chat still works — RAG is simply skipped.

## API endpoints (can also be used directly)

| Method | Path | Description |
|--------|------|-------------|
| POST | `/chat/` | LLM chat (tool-calling) |
| POST | `/predict/forward` | Prediction from synthesis inputs |
| POST | `/predict/batch` | Batch predictions (Digital Twin sweeps) |
| GET  | `/analytics/summary` | Dataset summary |
| GET  | `/analytics/correlations` | Correlations |
| GET  | `/analytics/feature-importance` | Feature importance |
| POST | `/documents/upload` | Upload a document for RAG |
| GET / DELETE | `/documents/…` | List / delete uploaded documents |
| CRUD | `/experiments/…` | Experiment records (MongoDB) |
| CRUD | `/conversations/…` | Persistent chat history |
| POST | `/plot/render` | Render generated Plotly/matplotlib code |
