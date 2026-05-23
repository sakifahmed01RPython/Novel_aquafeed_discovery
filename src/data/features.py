"""
Feature engineering from the unified ingredient and growth tables.

Computes nutritional ratios, digestibility-adjusted targets,
cost features, source flags, and lag features for growth data.
"""

import os
import logging
from typing import Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    """Element-wise division; return NaN where *b* is 0 or NaN."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = a / b
    return result.where(np.isfinite(result), np.nan)


def engineer_features(
    unified: pd.DataFrame, growth: pd.DataFrame, config: dict
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Append computed features and save to ``processed_dir``.

    Returns
    -------
    features : pd.DataFrame
        Ingredient-level features (1 row per ingredient).
    growth_features : pd.DataFrame
        Growth table with time-series lag features added.
    """
    processed_dir: str = config["data"]["processed_dir"]
    os.makedirs(processed_dir, exist_ok=True)

    df = unified.copy()

    # ---------- nutritional ratios ----------
    if "crude_protein_percent" in df.columns and "crude_lipid_percent" in df.columns:
        df["protein_to_lipid_ratio"] = _safe_div(
            df["crude_protein_percent"], df["crude_lipid_percent"]
        )
        logger.info("Created protein_to_lipid_ratio")

    # ---------- EAAI (10 essential AAs) ----------
    eaa_cols = [c for c in df.columns if c.startswith("eaa_")]
    if len(eaa_cols) >= 10:
        df["eaai"] = df[eaa_cols].prod(axis=1) ** (1.0 / len(eaa_cols))
        logger.info("Created EAAI from %d amino-acid columns", len(eaa_cols))
    else:
        logger.warning(
            "Only %d EAA columns found (need ≥10) — skipping EAAI", len(eaa_cols)
        )

    # ---------- digestibility-adjusted protein ----------
    _adc_protein_col = next(
        (c for c in df.columns if "adc_protein" in c.lower()), None
    )
    if "crude_protein_percent" in df.columns and _adc_protein_col is not None:
        df["digestible_protein"] = (
            df["crude_protein_percent"] * df[_adc_protein_col] / 100.0
        )
        logger.info("Created digestible_protein — primary optimization target")
    else:
        logger.warning(
            "Missing crude_protein_percent or adc_protein —"
            " digestible_protein not created"
        )

    # ---------- cost features ----------
    cost_col = (
        "cost_per_kg_usd_eur" if "cost_per_kg_usd_eur" in df.columns else None
    )
    if cost_col is not None and "crude_protein_percent" in df.columns:
        df["cost_per_kg_protein"] = _safe_div(
            df[cost_col], df["crude_protein_percent"] / 100.0
        )
        logger.info("Created cost_per_kg_protein")

    # ---------- circular flag (from processing method) ----------
    if "processing_method" in df.columns:
        keywords = ["recycl", "circular", "waste", "byproduct"]
        pattern = "|".join(keywords)
        df["circular_flag"] = (
            df["processing_method"]
            .astype(str)
            .str.contains(pattern, case=False, na=False)
            .astype(int)
        )
        logger.info("Created circular_flag")

    # ---------- binary source flags from ingredient name ----------
    if "ingredient_name" in df.columns:
        name_lower = df["ingredient_name"].astype(str).str.lower()
        df["is_insect_meal"] = (
            name_lower.str.contains("insect|larvae|hermetia", na=False).astype(int)
        )
        df["is_algae"] = (
            name_lower.str.contains("algae|seaweed|spirulina", na=False).astype(int)
        )
        df["is_plant_protein"] = (
            name_lower.str.contains("soy|corn|barley|wheat|pea|plant", na=False).astype(int)
        )
        df["is_animal_byproduct"] = (
            name_lower.str.contains("fish meal|poultry|blood|bone|meat|menhaden", na=False).astype(int)
        )
        logger.info(
            "Created source flags: insect=%d  algae=%d  plant=%d  animal=%d",
            df["is_insect_meal"].sum(),
            df["is_algae"].sum(),
            df["is_plant_protein"].sum(),
            df["is_animal_byproduct"].sum(),
        )

    # ---------- save ----------
    features_path = os.path.join(processed_dir, "features.csv")
    df.to_csv(features_path, index=False)
    logger.info("Saved features.csv (%d rows, %d cols)", len(df), len(df.columns))

    # ---------- growth lag features ----------
    gf = growth.copy()
    if "duration_days" in gf.columns:
        gf = gf.sort_values("duration_days")
        logger.info("Sorted growth data by duration_days")
    else:
        logger.warning("No time column — using row order for lag features")
        gf = gf.sort_index()

    # Lag features (no true weight/feed_intake columns exist — use proxies)
    if "final_weight_sgr_percent_per_day" in gf.columns:
        gf["lag_1_weight"] = gf["final_weight_sgr_percent_per_day"].shift(1)
        gf["lag_2_weight"] = gf["final_weight_sgr_percent_per_day"].shift(2)
        logger.info(
            "Created lag_1_weight, lag_2_weight from SGR (no weight column available)"
        )
    else:
        logger.warning("No SGR column — skipping lag_1_weight, lag_2_weight")

    if "fcr" in gf.columns:
        gf["lag_1_feed_intake"] = gf["fcr"].shift(1)
        logger.info("Created lag_1_feed_intake from FCR (no feed_intake column)")
    else:
        logger.warning("No FCR column — skipping lag_1_feed_intake")

    # ----- time-aware train/val split -----
    split_idx = int(len(gf) * 0.8)
    if split_idx == 0 or split_idx == len(gf):
        logger.warning("Growth data too small for 80/20 split — using full set")
    else:
        train = gf.iloc[:split_idx]
        val = gf.iloc[split_idx:]
        logger.info("Train/val split: %d / %d rows", len(train), len(val))

    # ----- save growth features -----
    gf_path = os.path.join(processed_dir, "growth_features.csv")
    gf.to_csv(gf_path, index=False)
    logger.info("Saved growth_features.csv (%d rows)", len(gf))

    return df, gf
