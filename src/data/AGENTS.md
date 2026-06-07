<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-07 | Updated: 2026-06-07 -->

# src/data

## Purpose
The data-preparation stage. Loads 4 raw CSVs, standardises and merges ingredient tables, imputes missing values, and engineers nutritional/cost/source features. Output `features.csv` is the contract consumed by the models and optimiser.

## Key Files

| File | Description |
|------|-------------|
| `loader.py` | `load_all(config)` — two-pass CSV parser for outer-quoted/inner-escaped rows. Returns dict: `ingredients`, `economics`, `adc`, `growth` |
| `cleaner.py` | `clean_and_merge(data, config)` — standardises names, fuzzy-maps ADC names (difflib, cutoff 0.35), merges A+B+C (left join), KNN-imputes numerics, fills categoricals with `"unknown"`. Saves `unified_ingredients.csv`, `growth_observations.csv` |
| `features.py` | `engineer_features(unified, growth, config)` — computes `protein_to_lipid_ratio`, `eaai`, `digestible_protein`, `cost_per_kg_protein`, `circular_flag`, source flags, growth lag features. Saves `features.csv`, `growth_features.csv` |
| `__init__.py` | Package marker |

## For AI Agents

### Working In This Directory
- `loader.py` exists because the raw CSVs wrap each whole row in outer quotes — a plain `pd.read_csv` mis-parses them. Pass 1 decodes outer quoting, pass 2 re-parses the inner content. All 4 files use this `malformed_keys` path.
- `digestible_protein` is the primary optimisation target: `crude_protein_percent * adc_protein / 100`. If the ADC column is missing it is NOT created — downstream MOGA then falls back to `crude_protein_percent`.
- Column names are normalised to `snake_case` (`_col_name_clean`); downstream lookups match by substring, so renames are tolerated but watch the exact targets the tests assert.
- `eaai` needs ≥10 `eaa_*` columns or it is skipped (logged warning).

### Testing Requirements
- `tests/test_data.py` asserts `digestible_protein`, `cost_per_kg_protein`, and the 4 source flags exist; verifies dedupe and train/val split.
- Re-run after changing any feature name.

### Common Patterns
- `_safe_div` returns NaN on divide-by-zero (no inf leaks).
- Defensive column discovery: `next((c for c in df.columns if "..." in c.lower()), None)`.

## Dependencies

### Internal
- Output `features.csv` consumed by `src/models/vect_gan.py`, `src/models/digital_twin.py`, `src/optimizer/moga.py`.

### External
- `pandas`, `numpy`, `scikit-learn` (`KNNImputer`), `difflib`, `csv` (stdlib)

<!-- MANUAL: -->
