<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-07 | Updated: 2026-06-07 -->

# api

## Purpose
FastAPI application that orchestrates the discovery pipeline and serves the visual dashboard. Owns the SQLite run history, the background-task runner, and the per-candidate fish-scoring endpoint.

## Key Files

| File | Description |
|------|-------------|
| `main.py` | FastAPI app. Routes, SQLite (`outputs/runs.db`) init, background pipeline runner, `_compute_scores` fish-scoring logic, twin init at startup |
| `__init__.py` | Package marker |

## Endpoints (in `main.py`)

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Serve dashboard `static/index.html` |
| `GET` | `/health` | Returns `status`, `twin_mode`, `data_ready` |
| `POST` | `/run` | Queue a pipeline run (body `{"goals", "top_k"}`); returns `run_id` |
| `GET` | `/run-status/{run_id}` | In-memory status of a background run |
| `GET` | `/candidates` | Rows from latest `outputs/candidates.csv` |
| `GET` | `/history` | Past runs from `runs.db` (newest first) |
| `GET` | `/api/fish-scores/{candidate_idx}` | Per-body-part nutritional scores for one candidate |

## Subdirectories

| Directory | Purpose |
|-----------|---------|
| `static/` | Dashboard HTML, JS, and vendored Three.js (see `static/AGENTS.md`) |

## For AI Agents

### Working In This Directory
- `POST /run` schedules `_run_pipeline` via `BackgroundTasks`; status lives in the in-memory `_run_status` dict (lost on restart). Completed runs persist to `runs.db`.
- `_compute_scores` re-derives nutrients by weighted-average over `data/processed/features.csv` and applies `fish_scoring.thresholds` from `config/settings.yaml` (green/yellow/red bands). Caches `_FEATURES_CACHE` / `_CANDIDATES_CACHE` (module globals — stale after a new run unless restarted).
- Project root is forced onto `sys.path` at the top so `src.*` imports resolve.
- `init_twin(config)` is called once at import; failures are logged, not fatal.

### Testing Requirements
- No dedicated API tests. Smoke-test manually: start uvicorn, `GET /health`, `POST /run`, poll `/run-status/{id}`, then `GET /candidates`.

### Common Patterns
- Heavy imports (`pandas`, `numpy`) are deferred inside handlers to keep startup light.
- Errors surface as `HTTPException`; 404 when artifacts (`candidates.csv`, `features.csv`) are absent — i.e. pipeline not yet run.

## Dependencies

### Internal
- `src.pipeline.discovery_engine.run_discovery` — the pipeline
- `src.models.digital_twin.init_twin` — twin setup
- `config/settings.yaml`, `data/processed/features.csv`, `outputs/candidates.csv`, `outputs/runs.db`

### External
- `fastapi`, `uvicorn`, `pydantic`, `sqlite3` (stdlib), `pandas`, `numpy`, `pyyaml`

<!-- MANUAL: -->
