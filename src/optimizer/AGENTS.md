<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-07 | Updated: 2026-06-07 -->

# src/optimizer

## Purpose
Multi-objective and Bayesian optimisation over ingredient proportions. MOGA finds the Pareto front (min cost, max digestible protein); the Bayesian step suggests the next physical trial.

## Key Files

| File | Description |
|------|-------------|
| `moga.py` | `run_moga(features_path, config, ...)` — pymoo NSGA-III, 2 objectives (cost ↓, digestible_protein ↑). Softmax-decodes variables to proportions. `_expand_pareto` pads the front to `min_solutions` using nearest-to-ideal-point near-Pareto solutions |
| `bayesian.py` | `suggest_experiment(pareto_front)` — BoFire `BayesOptStrategy`; on any failure (e.g. missing cvxpy) falls back to `_fallback_best` (top Pareto row). Result tagged with `strategy` |
| `__init__.py` | Package marker |

## For AI Agents

### Working In This Directory
- NSGA-III decision vars are bounded `[0, 5]` and converted to proportions via `softmax(x - x.max())` inside `_evaluate` — proportions always sum to 1, no explicit constraint needed.
- Objectives: `f1 = cost` (minimise), `f2 = -digestible_protein` (maximise). Results sorted by `digestible_protein` descending.
- Cost column lookup tries `cost_per_kg_usd_eur` then any `cost_per_kg`; DP falls back to `crude_protein_percent` if `digestible_protein` is all-zero or absent. Missing cost → zeros (logged).
- `_expand_pareto` only triggers when the true front is smaller than `min_solutions` (default `max(top_k_min, 5)`); it scores leftover population by Euclidean distance to the (min-cost, max-dp) ideal point.
- `bayesian.py` is fully optional — designed to degrade gracefully. Don't assume BoFire is installed/working; the fallback path is the common one.

### Testing Requirements
- No dedicated optimiser tests. Exercise via the full pipeline; verify `run_moga` returns ≥ `min_solutions` rows with `cost` + `digestible_protein` columns.

### Common Patterns
- pymoo imported lazily inside `run_moga` (raises a clear `ImportError` if absent).
- `seed=42` for reproducibility.

## Dependencies

### Internal
- Reads `data/processed/features.csv`. Output Pareto DF consumed by `src/pipeline/discovery_engine.py` and re-evaluated by the digital twin.

### External
- `pymoo` (NSGA-III, SBX, PM, reference directions), `bofire` (optional), `pandas`, `numpy`

<!-- MANUAL: -->
