<!-- Generated: 2026-06-07 | Updated: 2026-06-07 -->

# Novel_aquafeed_discovery

## Purpose
Aqua-Feed Discovery Engine — AI-powered feed formulation for juvenile rainbow trout. Optimises aquaculture feed blends to minimise cost and maximise protein digestibility using a generative model (VECT-GAN), multi-objective optimisation (NSGA-III), Bayesian suggestion (BoFire), and a Wisconsin-framework bioenergetics digital twin. A FastAPI app exposes the pipeline and a dashboard with an interactive 3D fish visualisation.

## Key Files

| File | Description |
|------|-------------|
| `README.md` | Full project documentation — pipeline steps, API, glossary (SGR/FCR/DP/MOGA), 3D fish scoring |
| `requirements.txt` | pip dependencies (torch, pymoo, bofire, fastapi, pandas, scikit-learn) |
| `environment.yml` | Conda env spec (`aqua-feed`, python 3.10) — note: diverges from `requirements.txt` versions |
| `Makefile` | `setup` / `run` / `test` / `test-quick` / `clean`. **PowerShell shell** (`SHELL = powershell.exe`) — Windows-oriented |
| `Dockerfile` | Multi-stage build on `python:3.14-slim`, runs uvicorn on port 8000 |

## Subdirectories

| Directory | Purpose |
|-----------|---------|
| `api/` | FastAPI app + dashboard (see `api/AGENTS.md`) |
| `config/` | `settings.yaml` — all hyperparameters and paths (see `config/AGENTS.md`) |
| `data/` | Raw source CSVs + pipeline-generated processed CSVs (see `data/AGENTS.md`) |
| `models/` | VECT-GAN checkpoints `vect_gan_epoch_*.pt` (see `models/AGENTS.md`) |
| `outputs/` | `candidates.csv` + `runs.db` (SQLite run history) (see `outputs/AGENTS.md`) |
| `src/` | Pipeline source: data, models, optimizer, pipeline (see `src/AGENTS.md`) |
| `tests/` | pytest suite for data, digital-twin, VECT-GAN (see `tests/AGENTS.md`) |

## For AI Agents

### Working In This Directory
- Entry point: `uvicorn api.main:app --host 0.0.0.0 --port 8000`. Dashboard at `http://localhost:8000/`.
- The full pipeline is orchestrated by `src/pipeline/discovery_engine.py::run_discovery`, triggered via `POST /run` (background task).
- Config is the single source of truth: `config/settings.yaml`. Paths in it are relative to project root; loaders resolve them to absolute at runtime.
- `Makefile` uses PowerShell syntax — on macOS/Linux run the underlying commands directly (e.g. `python -m pytest tests/ -v`).

### Testing Requirements
- `make test` → `python -m pytest tests/ -v --tb=short`. Fast subset: `make test-quick` (`-k "not vect_gan"`).
- VECT-GAN tests are slow (train a real GAN). Skip with env `SKIP_SLOW_TESTS=1` or the `-k "not vect_gan"` filter.
- Tests read real CSVs from `data/raw/` and write processed CSVs — they have data-layer side effects.

### Common Patterns
- Every module that needs project root injects it onto `sys.path` via `os.path.dirname(...)` chains.
- Logging via module-level `logger = logging.getLogger(__name__)`; no print except the summary table.
- Ingredient formulations are dicts of `"<index>" -> proportion` (string keys), proportions sum to ~1.

## Dependencies

### External
- `torch` — VECT-GAN generator/discriminator
- `pymoo` (0.6.1) — NSGA-III multi-objective GA
- `bofire` — Bayesian optimisation (optional; graceful fallback)
- `fastapi` + `uvicorn` — web app
- `pandas`, `numpy`, `scikit-learn` (KNNImputer) — data layer
- `pyyaml` — config
- Three.js + Chart.js — vendored/CDN frontend

<!-- MANUAL: Custom project notes can be added below -->
