<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-07 | Updated: 2026-06-07 -->

# outputs

## Purpose
Pipeline results. Holds the latest top-k formulations CSV and the SQLite database of run metadata.

## Key Files

| File | Description |
|------|-------------|
| `candidates.csv` | Top-k formulations from the most recent run. Columns: `rank`, all ingredient proportions, `cost`, `digestible_protein`, `SGR`, `FCR`, `Intake` |
| `runs.db` | SQLite DB, table `runs(run_id, timestamp, status, top_sgr, top_fcr, top_digestible_protein, output_path)` |

## For AI Agents

### Working In This Directory
- Generated artifacts. `candidates.csv` is overwritten every run by `discovery_engine.run_discovery`. `make clean` wipes this directory.
- `runs.db` is created/initialised by `api/main.py::_init_db` at startup and appended on each completed background run (`INSERT OR REPLACE`).
- `/candidates` and `/history` API endpoints read these files; `/api/fish-scores/{idx}` reads `candidates.csv` + `data/processed/features.csv`.
- Note: `top_sgr` is currently stored as `0.0` (placeholder) by the API writer.

### Testing Requirements
- Not directly tested. To verify, run the pipeline and confirm `candidates.csv` has `top_k` rows.

## Dependencies

### Internal
- Written by `src/pipeline/discovery_engine.py` (`candidates.csv`) and `api/main.py` (`runs.db`).

### External
- `sqlite3` (stdlib), `pandas`

<!-- MANUAL: -->
