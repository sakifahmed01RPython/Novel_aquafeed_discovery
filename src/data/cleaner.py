"""
Standardise ingredient names, merge A+B+C, impute missing values,
and save unified + growth tables.
"""

import os
import re
import difflib
import logging
from typing import Tuple, Dict

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

logger = logging.getLogger(__name__)

# Regex patterns to auto-detect the ingredient-name column
_NAME_PATTERNS = re.compile(
    r"^(ingredient|ingredient_name|name|material)$", re.IGNORECASE
)


def _find_name_column(df: pd.DataFrame) -> str:
    """Identify the ingredient-name column in *df*."""
    for col in df.columns:
        cleaned = col.strip().lower().replace(" ", "_").replace("-", "_")
        if _NAME_PATTERNS.match(cleaned):
            return col
    raise KeyError(
        f"No ingredient-name column found in {list(df.columns)}"
    )


def _standardise(name: str) -> str:
    """Lower-case, strip, and replace spaces/hyphens with underscores."""
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def _col_name_clean(col: str) -> str:
    """Normalise a column name to ``snake_case``."""
    c = col.strip().lower().replace(" ", "_").replace("-", "_").replace(".", "_")
    return re.sub(r"[^a-z0-9_]", "", c)


def _coerce_numeric(df: pd.DataFrame) -> None:
    """Convert object columns that look numeric to float64 in-place."""
    for col in df.columns:
        if df[col].dtype == object:
            try:
                coerced = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                continue
            df[col] = coerced
            logger.debug("Coerced '%s' to %s", col, coerced.dtype)


def _impute(
    unified: pd.DataFrame, growth: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """KNN-impute numeric columns; fill categoricals with ``"unknown"``."""

    for name, df in [("unified", unified), ("growth", growth)]:
        _coerce_numeric(df)

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

        if num_cols:
            missing_num = df[num_cols].isnull().sum()
            missing_num = missing_num[missing_num > 0]

            if not missing_num.empty:
                logger.info(
                    "[%s] Imputing %d numeric columns: %s",
                    name,
                    len(missing_num),
                    missing_num.to_dict(),
                )

                # Check for columns that are entirely NaN
                all_nan = [c for c in missing_num.index if missing_num[c] == len(df)]
                partial = [c for c in missing_num.index if missing_num[c] < len(df)]

                if all_nan:
                    logger.warning(
                        "[%s] %d columns are entirely NaN — filling with 0: %s",
                        name,
                        len(all_nan),
                        all_nan,
                    )
                    df[all_nan] = df[all_nan].fillna(0.0)

                if partial:
                    try:
                        imputer = KNNImputer(n_neighbors=min(5, len(df)))
                        imputed_arr = imputer.fit_transform(df[partial])
                        df[partial] = imputed_arr
                    except Exception as exc:
                        logger.warning(
                            "[%s] KNN imputation failed — falling back to median fill: %s",
                            name,
                            exc,
                        )
                        for col in partial:
                            df[col] = df[col].fillna(df[col].median())

        for col in cat_cols:
            n_fill = int(df[col].isnull().sum())
            if n_fill > 0:
                df[col] = df[col].fillna("unknown")
                logger.info(
                    "[%s] Filled %d NaN in categorical '%s'", name, n_fill, col
                )

    return unified, growth


def _fuzzy_map_names(
    names: np.ndarray, target_set: set, cutoff: float = 0.35
) -> dict:
    """Map each name to its closest match in target_set via difflib."""
    target_list = list(target_set)
    mapping: dict = {}
    for name in names:
        matches = difflib.get_close_matches(name, target_list, n=1, cutoff=cutoff)
        mapping[name] = matches[0] if matches else None
        if not matches:
            logger.debug("No fuzzy match for ADC name '%s'", name)
    return mapping


def clean_and_merge(
    data: Dict[str, pd.DataFrame], config: dict
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full cleaning pipeline.

    Returns
    -------
    unified : pd.DataFrame
        Merged A + B + C with imputed values.
    growth_clean : pd.DataFrame
        Cleaned FILE D (growth observations).
    """
    processed_dir: str = config["data"]["processed_dir"]
    os.makedirs(processed_dir, exist_ok=True)

    ingredients = data["ingredients"].copy()
    economics = data["economics"].copy()
    adc = data["adc"].copy()
    growth = data["growth"].copy()

    # ---------- step 1 — standardise ingredient names ----------
    _dfs = {"ingredients": ingredients, "economics": economics, "adc": adc}
    for label, df in _dfs.items():
        name_col = _find_name_column(df)
        df["_join_key"] = df[name_col].apply(_standardise)
        df.drop(columns=[name_col], inplace=True)
        logger.info(
            "[%s] Name column '%s' -> _join_key (%d rows)",
            label,
            name_col,
            len(df),
        )

    # Log overlap stats
    names_a = set(ingredients["_join_key"])
    names_b = set(economics["_join_key"])
    names_c = set(adc["_join_key"])
    logger.info("Name overlap A∩B=%d  A∩C=%d", len(names_a & names_b), len(names_a & names_c))
    missing_b = names_a - names_b
    missing_c = names_a - names_c
    if missing_b:
        logger.info("In A but missing in B: %s", missing_b)
    if missing_c:
        logger.info("In A but missing in C: %s", missing_c)

    if missing_c:
        logger.info(
            "Attempting fuzzy match for %d ADC names not in ingredients...",
            len(missing_c),
        )
        name_map = _fuzzy_map_names(adc["_join_key"].unique(), names_a, cutoff=0.35)
        mapped = sum(1 for v in name_map.values() if v is not None)
        logger.info("Fuzzy matched %d / %d ADC names", mapped, len(name_map))
        adc["_join_key"] = adc["_join_key"].map(name_map)

    # ---------- step 2 — merge ----------
    merged = pd.merge(ingredients, economics, on="_join_key", how="left")
    merged = pd.merge(merged, adc, on="_join_key", how="left")
    # Drop duplicate columns that may arise from suffix logic
    merged = merged.loc[:, ~merged.columns.duplicated()]
    # Promote join key to ingredient_name
    merged.rename(columns={"_join_key": "ingredient_name"}, inplace=True)

    logger.info(
        "After merge A+B+C: %d rows, %d columns", len(merged), len(merged.columns)
    )

    # ---------- clean growth data separately ----------
    growth_clean = growth.copy()
    # No ingredient-name merging needed — just standardise column names
    growth_clean.columns = [_col_name_clean(c) for c in growth_clean.columns]
    logger.info(
        "Growth columns after clean: %s", list(growth_clean.columns)
    )

    # Standardise merged column names
    merged.columns = [_col_name_clean(c) for c in merged.columns]
    # De-duplicate any remaining identical column names
    merged = merged.loc[:, ~merged.columns.duplicated()]

    # Drop duplicate ingredient rows (keep first occurrence)
    n_before = len(merged)
    merged.drop_duplicates(subset=["ingredient_name"], keep="first", inplace=True)
    if len(merged) < n_before:
        logger.info("Dropped %d duplicate ingredient rows", n_before - len(merged))

    # ---------- step 3 — imputation ----------
    unified, growth_final = _impute(merged, growth_clean)

    # ---------- step 4 — save ----------
    uni_path = os.path.join(processed_dir, "unified_ingredients.csv")
    gro_path = os.path.join(processed_dir, "growth_observations.csv")
    unified.to_csv(uni_path, index=False)
    growth_final.to_csv(gro_path, index=False)
    logger.info(
        "Saved %s (%d rows) and %s (%d rows)",
        uni_path,
        len(unified),
        gro_path,
        len(growth_final),
    )

    return unified, growth_final
