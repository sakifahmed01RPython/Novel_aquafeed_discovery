"""
Digital-twin module — dispatches to bioenergetics model or stub.

Call ``init_twin(config)`` once at pipeline start to set the mode and
load ingredient nutrient data.
"""

import logging
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.models.bioenergetics import predict_growth

logger = logging.getLogger(__name__)

# Module-level state (set once by init_twin)
_twin_mode: str = "stub"
_features: Optional[pd.DataFrame] = None

# Fixed stub values for juvenile rainbow trout
_STUB_SGR = 1.2
_STUB_FCR = 1.05
_STUB_INTAKE = 100.0


def init_twin(config: dict) -> None:
    """Initialise the twin from project config.

    Reads ``digital_twin.mode`` and loads the features CSV when mode is
    ``"bioenergetics"``.
    """
    global _twin_mode, _features
    _twin_mode = config.get("digital_twin", {}).get("mode", "stub")

    if _twin_mode == "bioenergetics":
        features_path = os.path.join(
            config["data"]["processed_dir"], "features.csv"
        )
        if os.path.isfile(features_path):
            _features = pd.read_csv(features_path)
            logger.info(
                "Twin initialised: mode=%s  features=%d ingredients",
                _twin_mode,
                len(_features),
            )
        else:
            logger.warning(
                "features.csv not found at %s — falling back to stub",
                features_path,
            )
            _twin_mode = "stub"
    else:
        logger.info("Twin initialised: mode=%s (fixed values)", _twin_mode)


def fishmet_growth_predictor(
    ingredient_vector: Dict[str, float],
    env_conditions: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Predict growth metrics for a feed formulation.

    Parameters
    ----------
    ingredient_vector : dict
        Map of ingredient-index-string → proportion (should sum to 1).
    env_conditions : dict, optional
        Override defaults: ``fish_weight_g`` (default 100),
        ``temperature_c`` (default 15).

    Returns
    -------
    dict
        ``{"SGR": …, "FCR": …, "Intake": …}``
    """
    if _twin_mode == "bioenergetics" and _features is not None:
        params = env_conditions or {}
        return predict_growth(
            ingredient_vector,
            _features,
            fish_weight_g=params.get("fish_weight_g", 100.0),
            temp_c=params.get("temperature_c", 15.0),
        )

    logger.debug("Digital twin running in STUB mode")
    return {"SGR": _STUB_SGR, "FCR": _STUB_FCR, "Intake": _STUB_INTAKE}


def validate_twin(
    growth_path: str,
    n_samples: int = 50,
) -> Dict[str, float]:
    """Validate the twin against real growth observations.

    Loads the processed growth CSV, samples *n_samples* rows, calls
    the predictor for each, and computes MAE against actual SGR / FCR.
    """
    df = pd.read_csv(growth_path)
    n = min(n_samples, len(df))
    sample = df.sample(n=n, random_state=42)

    sgr_col = next((c for c in df.columns if "sgr" in c.lower()), None)
    fcr_col = "fcr" if "fcr" in df.columns else None

    if sgr_col is None:
        logger.warning("No SGR column found in %s", growth_path)
    if fcr_col is None:
        logger.warning("No FCR column found in %s", growth_path)

    # Per-trial ingredient formulations are NOT recorded in the growth
    # dataset, so we validate against a representative uniform diet over all
    # known ingredients.  This still exercises the real nutrient-weighted
    # bioenergetics model — the previous ``{"dummy": 1.0}`` used a non-integer
    # key that ``_weighted_nutrient`` silently skipped, yielding an all-zero
    # diet and a meaningless constant prediction.
    if _features is not None and len(_features) > 0:
        n_ing = len(_features)
        rep_diet = {str(i): 1.0 / n_ing for i in range(n_ing)}
    else:
        rep_diet = {}

    sgr_errors = []
    fcr_errors = []

    for _, row in sample.iterrows():
        pred = fishmet_growth_predictor(rep_diet)

        if sgr_col is not None and not pd.isna(row.get(sgr_col)):
            sgr_errors.append(abs(pred["SGR"] - float(row[sgr_col])))
        if fcr_col is not None and not pd.isna(row.get(fcr_col)):
            fcr_errors.append(abs(pred["FCR"] - float(row[fcr_col])))

    result = {}
    if sgr_errors:
        result["mae_sgr"] = float(np.mean(sgr_errors))
    if fcr_errors:
        result["mae_fcr"] = float(np.mean(fcr_errors))

    logger.info("Validate-twin results over %d samples: %s", n, result)
    return result
