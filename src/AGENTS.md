<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-07 | Updated: 2026-06-07 -->

# src

## Purpose
All pipeline source code, grouped into four stages: data preparation, models (generative + digital twin), optimisers, and the end-to-end orchestrator. Imported as the `src` package (project root is on `sys.path`).

## Key Files

| File | Description |
|------|-------------|
| `__init__.py` | Package marker |

## Subdirectories

| Directory | Purpose |
|-----------|---------|
| `data/` | CSV loading, cleaning/merging, feature engineering (see `data/AGENTS.md`) |
| `models/` | VECT-GAN, bioenergetics growth model, digital-twin dispatcher (see `models/AGENTS.md`) |
| `optimizer/` | NSGA-III MOGA + BoFire Bayesian suggestion (see `optimizer/AGENTS.md`) |
| `pipeline/` | `discovery_engine.py` — 8-step orchestrator (see `pipeline/AGENTS.md`) |

## For AI Agents

### Working In This Directory
- Data flow: `data/` produces `data/processed/features.csv` → consumed by `models/` (VECT-GAN + twin) and `optimizer/` (MOGA).
- The digital twin is module-level singleton state in `models/digital_twin.py`; call `init_twin(config)` once before predictions.
- Ingredient column detection is fuzzy/defensive throughout — code searches columns by substring (`"digestible_protein" in c.lower()`) rather than exact names.

### Testing Requirements
- Covered by `tests/test_data.py`, `tests/test_digital_twin.py`, `tests/test_vect_gan.py`.
- After changing column names or feature logic, re-run the data tests — downstream modules look up columns by substring.

### Common Patterns
- Config dict passed down explicitly; each function reads its own sub-section (`config["vect_gan"]`, `config["optimizer"]`, ...).
- Proportions normalised via softmax (`exp(x - x.max()) / sum`) so they sum to 1.

## Dependencies

### Internal
- `src/pipeline/discovery_engine.py` wires every other submodule together.

### External
- `pandas`, `numpy`, `torch`, `pymoo`, `bofire`, `scikit-learn`

<!-- MANUAL: -->
