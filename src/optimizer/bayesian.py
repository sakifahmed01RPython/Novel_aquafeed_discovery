"""
Bayesian optimisation — suggests the next physical trial via BoFire.

If BoFire or its dependencies (e.g. cvxpy) are unavailable, falls
back to returning the top-ranked Pareto candidate.
"""

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


def suggest_experiment(
    pareto_front: pd.DataFrame,
    config: Optional[dict] = None,
) -> dict:
    """Suggest the next formulation to test physically.

    Uses BoFire's ``BayesOptStrategy`` to propose a candidate that
    balances exploration and exploitation across the Pareto front.

    Parameters
    ----------
    pareto_front : pd.DataFrame
        MOGA output with ingredient columns, ``cost``, and
        ``digestible_protein``.
    config : dict, optional
        Not currently used.

    Returns
    -------
    dict
        A single formulation dict (ingredient → proportion), plus
        ``"strategy"`` indicating which method produced it.
    """
    # ---- try BoFire ----
    try:
        return _suggest_bofire(pareto_front)
    except Exception as exc:
        logger.warning(
            "BoFire suggestion failed (%s) — falling back to best Pareto", exc
        )

    return _fallback_best(pareto_front)


def _suggest_bofire(pareto_front: pd.DataFrame) -> dict:
    """Use BoFire BayesOptStrategy to propose the next trial."""
    try:
        from bofire.data_models.strategies.api import (
            BayesOptStrategy as StrategyModel,
        )
        from bofire.strategies.api import map as bofire_map
        from bofire.data_models.domain.api import (
            Domain,
            Inputs,
            Outputs,
        )
        from bofire.data_models.features.api import ContinuousInput, ContinuousOutput
    except ImportError as e:
        raise RuntimeError(f"BoFire import failed: {e}")

    ingr_cols = [
        c for c in pareto_front.columns if c not in ("cost", "digestible_protein")
    ]

    inputs = Inputs(
        features=[
            ContinuousInput(key=c, bounds=(0.0, 0.4)) for c in ingr_cols
        ]
    )
    outputs = Outputs(
        features=[
            ContinuousOutput(key="cost"),
            ContinuousOutput(key="digestible_protein"),
        ]
    )
    domain = Domain(inputs=inputs, outputs=outputs)

    # Train on existing Pareto observations
    experiments = pareto_front.copy()
    experiments["valid_y"] = True
    experiments["cost"] = experiments["cost"].astype(float)
    experiments["digestible_protein"] = experiments["digestible_protein"].astype(float)

    strategy_model = StrategyModel(domain=domain)
    strategy = bofire_map(strategy_model)
    strategy.tell(experiments)

    candidate = strategy.ask(candidate_count=1)
    result = candidate[ingr_cols].iloc[0].to_dict()
    result["strategy"] = "bofire"
    return result


def _fallback_best(pareto_front: pd.DataFrame) -> dict:
    """Return the top-ranked Pareto candidate."""
    best = pareto_front.iloc[0].to_dict()
    best["strategy"] = "pareto_best"
    return best
