<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-07 | Updated: 2026-06-07 -->

# src/pipeline

## Purpose
End-to-end orchestrator. Wires the data, model, and optimiser stages into a single `run_discovery` call that produces `outputs/candidates.csv`.

## Key Files

| File | Description |
|------|-------------|
| `discovery_engine.py` | `run_discovery(goals, top_k, config_path)` — the 8-step pipeline. Also `_load_config` (resolves root-relative paths to absolute) and `_print_summary` |
| `__init__.py` | Package marker |

## Pipeline steps (`run_discovery`)

1. Load + clean + feature-engineer data → `features.csv`
2. Train VECT-GAN (`vect_gan_epochs`, default 50)
3. Generate `n_candidates` (default 50) formulations (each with `cost` + `digestible_protein`)
4. Twin evaluation (done inside step 3's `generate_candidates`)
5. MOGA / NSGA-III → Pareto front (min `top_k` solutions)
6. Bayesian suggestion (BoFire or fallback)
7. **Pool** MOGA Pareto + VECT-GAN candidates (tagged `source`), then re-evaluate the whole pool with the digital twin → SGR/FCR/Intake
8. Rank pool by digestible protein, de-duplicate, take top-k, add `rank`, save CSV + print summary

> The VECT-GAN proposals now **compete** with the MOGA solutions for the final
> top-k. Each saved row carries a `source` column (`moga` | `vect_gan`).

## For AI Agents

### Working In This Directory
- `_load_config` makes `raw_dir`, `processed_dir`, `checkpoint_dir`, `candidates_file` absolute (root = three levels up from this file). `os.path.join` is absolute-path-safe, so a config with absolute values is fine. Other modules expect already-resolved paths.
- `goals` param is reserved/unused — objectives are hard-coded in MOGA. Don't rely on it changing behaviour.
- `init_twin(config)` is called first so steps 4 and 7 use the configured twin mode.
- The pool is re-evaluated by the twin via positional mapping `{str(i): row[ingr_cols[i]]}` → `features.csv` row `i`. `ingr_cols` is derived from the MOGA frame's column order (= `features.csv` order); the concatenated GAN columns align by name.
- Returns the absolute `candidates.csv` path; `api/main.py` uses that to populate `runs.db`.

### Testing Requirements
- No standalone pipeline test. Validate by running `run_discovery(top_k=5)` (or via `POST /run`) and checking the output CSV row count + columns (incl. `source`).

### Common Patterns
- Ingredient columns are everything except the reserved set `{rank, cost, digestible_protein, SGR, FCR, Intake, source}`.

## Dependencies

### Internal
- `src.data.{loader,cleaner,features}`, `src.models.{digital_twin,vect_gan}`, `src.optimizer.{moga,bayesian}`.

### External
- `pandas`, `pyyaml`

<!-- MANUAL: -->
