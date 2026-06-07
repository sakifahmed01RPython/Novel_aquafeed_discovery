<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-07 | Updated: 2026-06-07 -->

# data/raw

## Purpose
The 4 hand-authored source datasets for rainbow-trout feed formulation. Version-controlled inputs — treat as read-only source of truth. Every row is outer-quoted with inner CSV escaping, so they require the two-pass parser in `src/data/loader.py` (a plain `pd.read_csv` mis-parses them).

## Key Files

| File | Config key | Description |
|------|-----------|-------------|
| `Novel-Circular-Ingredient-Database-.csv` | `ingredients` | Ingredient composition / nutrient profiles (FILE A) |
| `Process-_-Economic-Parameters-for-circular-aquafeed-ingredients.csv` | `economics` | Cost + processing parameters (FILE B) |
| `Rainbow-Trout-Feed-Ingredient-Composition-_-Apparent-Digestibility-Coefficients-_ADC_.csv` | `adc` | Apparent digestibility coefficients (FILE C) |
| `Rainbow-Trout-Nutritional-Requirements-_-Growth-Performance-Dataset.csv` | `growth` | Growth-performance observations (FILE D) |

## For AI Agents

### Working In This Directory
- Filenames MUST match `config/settings.yaml` → `data.files`; the loader raises `FileNotFoundError` on mismatch.
- A/B/C are merged by standardised ingredient name (left join on A); C's names are fuzzy-mapped to A via difflib (cutoff 0.35). D (growth) is cleaned separately, not merged.
- Files are read with `utf-8-sig` (BOM-tolerant).
- Do not "fix" the quoting — `loader.py` depends on the current outer-quoted format.

### Testing Requirements
- `tests/test_data.py` loads these directly; missing/renamed files break the whole suite.

## Dependencies

### Internal
- Read exclusively by `src/data/loader.py`.

<!-- MANUAL: -->
