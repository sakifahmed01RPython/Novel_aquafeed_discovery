<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-07 | Updated: 2026-06-07 -->

# src/models

## Purpose
The generative and predictive models: a VECT-GAN that proposes novel formulations and a digital twin that predicts growth (SGR/FCR/Intake) either via a Wisconsin-framework bioenergetics model or a fixed stub.

## Key Files

| File | Description |
|------|-------------|
| `vect_gan.py` | `Generator` (latent → softmax proportions, clamped to 0.4), `Discriminator`, `train_vect_gan` (`steps_per_epoch` grad steps/epoch, BCE + reward term = `(1/FCR)·dp_score`), `generate_candidates` (loads latest checkpoint, evaluates via twin; emits `cost` + `digestible_protein`) |
| `digital_twin.py` | Dispatcher with module-level state. `init_twin(config)` sets mode + loads features. `fishmet_growth_predictor(vec, env)` → bioenergetics or stub. `validate_twin(growth_path)` → MAE vs observations |
| `bioenergetics.py` | `predict_growth(proportions, feature_df, fish_weight_g, temp_c)` — temperature factor, max consumption, maintenance, digestible energy, protein/lipid retention → SGR/FCR/Intake |
| `__init__.py` | Package marker |

## For AI Agents

### Working In This Directory
- `digital_twin.py` holds singleton state (`_twin_mode`, `_features`). **`init_twin(config)` must run before predictions**; otherwise mode defaults to `stub` (SGR=1.2, FCR=1.05, Intake=100.0).
- Bioenergetics mode requires `data/processed/features.csv`; if missing, `init_twin` logs a warning and silently downgrades to stub.
- Formulation input is `{ "<index_string>": proportion }`; `_weighted_nutrient` maps each string index to a row of `feature_df`. Non-integer keys are skipped.
- The reward in `train_vect_gan` calls the twin per fake sample every step — this is the main cost of GAN training (now `steps_per_epoch`× per epoch); tied to twin mode.
- `steps_per_epoch` (config `vect_gan.steps_per_epoch`, default 50) controls gradient steps per epoch. One step/epoch barely moves weights from init — keep this ≥ a few dozen for real training.
- Generator hard-codes `clamp(0.0, 0.4)` (does not read `config.vect_gan.max_proportion`).
- Checkpoints saved every 10 epochs **and at the final epoch** to `checkpoint_dir`; `generate_candidates` loads the highest epoch. (The final-epoch save is what makes `vect_gan_epochs < 10` runs usable.)

### Testing Requirements
- `tests/test_digital_twin.py` (stub shape + `validate_twin`) and `tests/test_vect_gan.py` (train/generate/sum-to-1, slow).
- `validate_twin` builds a representative **uniform diet** over all ingredients (per-trial formulations aren't recorded in the growth data). It no longer uses a `{"dummy": 1.0}` vector that silently produced an all-zero diet. MAE is still a coarse sanity baseline, not formulation-specific accuracy.

### Common Patterns
- Bioenergetics constants are module-level `_UPPER_CASE` (T_OPT, NPU, DE_PROTEIN, ...).
- `device = cuda if available else cpu`; CPU is fine.

## Dependencies

### Internal
- Reads `data/processed/features.csv`. `vect_gan.py` and `bioenergetics.py` both call into `digital_twin`/each other.

### External
- `torch`, `torch.nn`, `numpy`, `pandas`

<!-- MANUAL: -->
