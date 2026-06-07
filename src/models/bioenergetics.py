"""
Bioenergetics growth model for juvenile rainbow trout.

Based on the Wisconsin bioenergetics framework (Kitchell et al. 1977,
Hanson et al. 1997) with species-specific parameters calibrated for
juvenile rainbow trout (50–200 g, 10–18 °C).
"""

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Species-specific parameters for juvenile rainbow trout
_T_OPT = 16.0
_T_MAX = 24.0
_A_C = 0.05
_B_C = -0.20
_NPU_GOOD = 0.50
_NPU_POOR = 0.35
_MAINT_COEF = 0.015  # g feed / (g fish)^0.8 / day at 15 °C
_LIPID_RETENTION = 0.85
_PROTEIN_IN_WET_TISSUE = 0.175
_LIPID_IN_WET_TISSUE = 0.90
_DE_PROTEIN = 23.6
_DE_LIPID = 39.5
_DIGESTIBILITY_PROTEIN = 0.90
_DIGESTIBILITY_LIPID = 0.95
_PROTEIN_SYNTH_COST = 1.25
# Scale (kJ / g feed) controlling how feed acceptance rises with dietary
# energy density.  Tuned so realistic trout diets span ~0.6–0.97 acceptance
# instead of saturating at 1.0 for any diet with CP >= 40 %.
_ACCEPT_E_SCALE = 8.0


def _temp_factor(temp: float) -> float:
    """Temperature dependence of maximum consumption (0–1)."""
    if temp <= 0.0 or temp >= _T_MAX:
        return 0.0
    if temp <= _T_OPT:
        V = (temp - 0.0) / (_T_OPT - 0.0)
        return V * np.exp(1.0 - V)
    V = (_T_MAX - temp) / (_T_MAX - _T_OPT)
    return V * np.exp(1.0 - V)


def _weighted_nutrient(
    proportions: Dict[str, float],
    feature_df,
    nutrient_col: str,
    fallback: float = 0.0,
) -> float:
    """Compute weighted average of *nutrient_col* across the formulation."""
    total = 0.0
    for key, prop in proportions.items():
        try:
            idx = int(key)
        except (ValueError, TypeError):
            continue
        if idx < len(feature_df):
            val = feature_df.iloc[idx].get(nutrient_col, fallback)
            total += prop * (val if pd.notna(val) else fallback)
    return total


def _compute_diet_nutrients(
    proportions: Dict[str, float], feature_df,
) -> Dict[str, float]:
    cp = _weighted_nutrient(proportions, feature_df, "crude_protein_percent")
    cl = _weighted_nutrient(proportions, feature_df, "crude_lipid_percent")
    dp_col = next(
        (c for c in feature_df.columns if "digestible_protein" in c.lower()),
        None,
    )
    dp = (
        _weighted_nutrient(proportions, feature_df, dp_col)
        if dp_col else cp * 0.85
    )
    return {"crude_protein": cp, "crude_lipid": cl, "digestible_protein": dp}


def predict_growth(
    proportions: Dict[str, float],
    feature_df,
    fish_weight_g: float = 100.0,
    temp_c: float = 15.0,
) -> Dict[str, float]:
    """Predict SGR, FCR, and daily feed intake for a formulation.

    Parameters
    ----------
    proportions : dict
        Map of ingredient-index-string → proportion (sums to ~1).
    feature_df : pd.DataFrame
        Ingredient nutrient profiles with columns like
        ``crude_protein_percent``, ``crude_lipid_percent``.
    fish_weight_g : float
        Average fish weight in grams.
    temp_c : float
        Water temperature in °C.

    Returns
    -------
    dict
        ``{"SGR": …, "FCR": …, "Intake": …}``
    """
    nuts = _compute_diet_nutrients(proportions, feature_df)
    cp = nuts["crude_protein"]
    cl = nuts["crude_lipid"]
    dp = nuts["digestible_protein"]

    fT = _temp_factor(temp_c)

    # -- Max consumption (g/day) --
    Cmax = _A_C * (fish_weight_g ** _B_C) * fT * fish_weight_g

    # -- Palatability / feed acceptance --
    # Driven by dietary digestible-energy density (protein + lipid) so that
    # intake varies across formulations rather than saturating at Cmax for
    # every diet with CP >= 40 %.  Smoothly approaches Cmax for energy-dense
    # feeds; never drops below a 0.30 floor (fish still nibble poor feed).
    energy_density = (dp * _DE_PROTEIN + cl * _DE_LIPID) / 100.0  # kJ / g feed
    acceptance = 0.30 + 0.70 * (1.0 - np.exp(-energy_density / _ACCEPT_E_SCALE))
    acceptance = float(min(1.0, max(0.30, acceptance)))
    intake = Cmax * acceptance

    # -- Maintenance (g feed / day) --
    temp_q10 = 2.0 ** ((temp_c - 15.0) / 10.0)
    maint = _MAINT_COEF * (fish_weight_g ** 0.80) * temp_q10

    feed_for_growth = max(0.0, intake - maint)

    # -- Digestible energy (kJ / g feed) --
    de = (dp * _DIGESTIBILITY_PROTEIN * _DE_PROTEIN
          + cl * _DIGESTIBILITY_LIPID * _DE_LIPID) / 100.0

    # -- Protein retention --
    dp_intake = feed_for_growth * dp / 100.0
    npu = _NPU_GOOD if cp >= 30.0 else _NPU_POOR
    retained_protein = dp_intake * npu
    protein_energy = retained_protein * _DE_PROTEIN * _PROTEIN_SYNTH_COST

    # -- Lipid retention from remaining energy --
    de_available = feed_for_growth * de
    energy_for_lipid = max(0.0, de_available - protein_energy)
    retained_lipid = energy_for_lipid / _DE_LIPID * _LIPID_RETENTION

    # -- Weight gain --
    gain = (
        retained_protein / _PROTEIN_IN_WET_TISSUE
        + retained_lipid / _LIPID_IN_WET_TISSUE
    )

    # -- SGR, FCR --
    SGR = (np.log(fish_weight_g + max(gain, 0.0))
           - np.log(fish_weight_g)) * 100.0
    FCR = intake / max(gain, 0.01)

    logger.debug(
        "Bioenergetics: CP=%.1f CL=%.1f DP=%.1f | intake=%.2f gain=%.2f "
        "SGR=%.2f FCR=%.2f",
        cp, cl, dp, intake, gain, SGR, FCR,
    )

    return {"SGR": round(float(SGR), 4), "FCR": round(float(FCR), 4),
            "Intake": round(float(intake), 4)}
