<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-07 | Updated: 2026-06-07 -->

# tests

## Purpose
pytest suite covering the data layer, the digital twin, and VECT-GAN. Tests exercise real CSVs from `data/raw/` and run the actual cleaning/feature pipeline (not mocks), so they have filesystem side effects under `data/processed/` and `models/`.

## Key Files

| File | Description |
|------|-------------|
| `conftest.py` | Registers the `slow` marker (VECT-GAN training) |
| `test_data.py` | 8 tests: loader keys/non-empty/missing-file, cleaner dedupe + growth save, features required columns + source flags, train/val split |
| `test_digital_twin.py` | 6 tests: stub return shape/values/empty-vector/env, `validate_twin` runs + returns MAE keys |
| `test_vect_gan.py` | 4 tests: train smoke, generate N rows, proportions sum to 1, raises with no checkpoint. First 3 are `slow` |
| `__init__.py` | Package marker |

## For AI Agents

### Working In This Directory
- Each test file resolves project root and injects it onto `sys.path`, then loads `config/settings.yaml` and rewrites `raw_dir`/`processed_dir`/`checkpoint_dir` to absolute paths — mirror this pattern in new tests.
- `test_vect_gan.py` runs the full data pipeline at import time (`_ensure_features()`) and trains a real GAN (5 epochs) inside slow tests — expect minutes, not seconds.
- Slow tests are gated two ways: the `@pytest.mark.slow` marker AND a `skipif` on env `SKIP_SLOW_TESTS=1`.

### Testing Requirements
- Run all: `python -m pytest tests/ -v --tb=short`.
- Fast only: `python -m pytest tests/ -v -k "not vect_gan"` (Makefile `test-quick`) or set `SKIP_SLOW_TESTS=1`.
- Tests depend on the 4 raw CSVs existing in `data/raw/` — they will fail (FileNotFoundError) if those are missing.

### Common Patterns
- Assertions check column presence by name (`digestible_protein`, `cost_per_kg_protein`, source flags) — keep feature names stable or update tests.

## Dependencies

### Internal
- `src.data.loader`, `src.data.cleaner`, `src.data.features`
- `src.models.digital_twin`, `src.models.vect_gan`
- `config/settings.yaml`, `data/raw/*.csv`

### External
- `pytest`, `pyyaml`, `numpy`

<!-- MANUAL: -->
