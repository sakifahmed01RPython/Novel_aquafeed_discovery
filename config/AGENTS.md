<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-07 | Updated: 2026-06-07 -->

# config

## Purpose
Single source of truth for all paths and hyperparameters. Every pipeline module receives this config as a dict; path keys are relative to project root and resolved to absolute by the loaders at runtime.

## Key Files

| File | Description |
|------|-------------|
| `settings.yaml` | All settings — see sections below |

### `settings.yaml` sections

| Section | Controls |
|---------|----------|
| `data` | `raw_dir`, `processed_dir`, and the 4 source-file names (`ingredients`, `economics`, `adc`, `growth`) |
| `digital_twin` | `mode` (`stub` \| `bioenergetics`), `fish_weight_g`, `temperature_c` |
| `vect_gan` | `latent_dim`, `temperature`, `max_proportion`, `reward_weight`, `batch_size`, `learning_rate`, `steps_per_epoch`, `checkpoint_dir` |
| `optimizer` | NSGA-III `population_size`, `n_generations` |
| `pipeline` | `n_candidates`, `vect_gan_epochs`, `top_k_min` |
| `outputs` | `candidates_file` |
| `fish_scoring` | Per-body-part `thresholds` (green_min / yellow_min / higher_is_better) for the 3D fish |

## For AI Agents

### Working In This Directory
- The filename keys under `data.files` MUST match the actual CSVs in `data/raw/` — the loader raises `FileNotFoundError` otherwise.
- `digital_twin.mode: bioenergetics` requires `data/processed/features.csv` to exist; the twin silently falls back to `stub` (fixed SGR=1.2, FCR=1.05) if absent.
- `fish_scoring.thresholds` keys (`head`, `body`, `belly`, `dorsal_fin`, `tail`, `pectoral_fins`) are read by `api/main.py::_compute_scores`. `higher_is_better: false` inverts the green/yellow band logic (used by `tail` = cost).
- `max_proportion: 0.4` is the per-ingredient cap; note the Generator hard-codes `clamp(0.0, 0.4)` in `vect_gan.py` rather than reading this value.

### Testing Requirements
- Changing path keys affects every test (they all load this file). Run the full suite after edits.

### Common Patterns
- Loaders mutate a copy: `cfg["data"]["raw_dir"] = os.path.join(root, ...)`. Keep values root-relative here.

## Dependencies

### Internal
- Read by: `src/pipeline/discovery_engine.py`, `src/models/*`, `src/optimizer/*`, `api/main.py`, all tests.

### External
- Parsed with `pyyaml` (`yaml.safe_load`)

<!-- MANUAL: -->
