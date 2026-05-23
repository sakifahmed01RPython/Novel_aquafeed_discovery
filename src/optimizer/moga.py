"""
MOGA — multi-objective genetic algorithm via pymoo NSGA-III.

Optimises ingredient proportions to minimise cost and maximise
digestible protein.  Returns normalised Pareto-optimal formulations.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _expand_pareto(
    res,
    n_ingredients: int,
    cost_arr: np.ndarray,
    dp_arr: np.ndarray,
    ingr_names: list,
    result: pd.DataFrame,
    min_solutions: int = 5,
) -> pd.DataFrame:
    """Pad Pareto front to *min_solutions* with best near-Pareto solutions."""
    if len(result) >= min_solutions:
        return result

    pop_X = res.pop.get("X")
    if pop_X is None or len(pop_X) == 0:
        logger.warning("No final population available — cannot expand Pareto front")
        return result

    # Build set of existing solutions to avoid duplicates
    existing = set(
        result["cost"].round(4).astype(str) + "_" + result["digestible_protein"].round(4).astype(str)
    )
    candidates: list[dict] = []

    for x in pop_X:
        exp_x = np.exp(x - x.max())
        props = exp_x / (exp_x.sum() + 1e-12)
        cost = float(np.dot(props, cost_arr[:n_ingredients]))
        dp = float(np.dot(props, dp_arr[:n_ingredients]))
        key = f"{cost:.4f}_{dp:.4f}"
        if key in existing:
            continue
        existing.add(key)
        row = dict(zip(ingr_names, props))
        row["cost"] = cost
        row["digestible_protein"] = dp
        candidates.append(row)

    if not candidates:
        return result

    # Normalize costs and dp values for distance-to-ideal scoring
    costs = np.array([c["cost"] for c in candidates])
    dps = np.array([c["digestible_protein"] for c in candidates])
    cost_min, cost_max = costs.min(), costs.max()
    dp_min, dp_max = dps.min(), dps.max()
    cost_rng = max(cost_max - cost_min, 1e-8)
    dp_rng = max(dp_max - dp_min, 1e-8)

    # Score = Euclidean distance from ideal point (min cost, max dp)
    ideal_cost, ideal_dp = cost_min, dp_max
    for c in candidates:
        c_norm = (c["cost"] - ideal_cost) / cost_rng
        d_norm = (ideal_dp - c["digestible_protein"]) / dp_rng
        c["_score"] = np.sqrt(c_norm**2 + d_norm**2)

    candidates.sort(key=lambda c: c["_score"])
    needed = min_solutions - len(result)
    for c in candidates[:needed]:
        row = {k: v for k, v in c.items() if k != "_score"}
        result = pd.concat([result, pd.DataFrame([row])], ignore_index=True)

    logger.info(
        "Expanded Pareto front: added %d near-Pareto solutions (total %d)",
        len(result) - (len(result) - needed),
        len(result),
    )
    return result


def run_moga(
    features_path: str,
    config: dict,
    n_generations: Optional[int] = None,
    population_size: Optional[int] = None,
    min_solutions: Optional[int] = None,
) -> pd.DataFrame:
    """Run NSGA-III on ingredient proportions.

    Parameters
    ----------
    features_path : str
        Path to ``features.csv`` (1 row per ingredient).
    config : dict
        Full project config (``optimizer.*`` keys used).
    n_generations : int, optional
        Override config value.
    population_size : int, optional
        Override config value.

    Returns
    -------
    pd.DataFrame
        Pareto-front formulations with normalised proportions
        (sum to 1 per row), plus ``cost`` and ``digestible_protein``.
    """
    opt_cfg = config.get("optimizer", {})
    if n_generations is None:
        n_generations = opt_cfg.get("n_generations", 50)
    if population_size is None:
        population_size = opt_cfg.get("population_size", 100)

    # ---- load per-ingredient cost & digestible protein ----
    feat = pd.read_csv(features_path)
    n_ingredients = len(feat)
    ingr_names = feat.get(
        "ingredient_name", pd.RangeIndex(n_ingredients)
    ).tolist()

    cost_col = next(
        (c for c in feat.columns if "cost_per_kg_usd_eur" in c.lower()),
        None,
    )
    if cost_col is None:
        cost_col = next(
            (c for c in feat.columns if "cost_per_kg" in c.lower()), None
        )
    if cost_col is None:
        logger.warning("No cost column found — using zeros")
        cost_arr = np.zeros(n_ingredients)
    else:
        cost_arr = feat[cost_col].fillna(0).values.astype(np.float64)

    dp_col = next(
        (c for c in feat.columns if "digestible_protein" in c.lower()),
        None,
    )
    if dp_col is not None:
        dp_arr = feat[dp_col].fillna(0).values.astype(np.float64)
        # Fall back to crude_protein_percent if digestible_protein has no variance
        if dp_arr.max() == 0:
            logger.warning("digestible_protein is all zero — falling back to crude_protein_percent")
            proxy = next(
                (c for c in feat.columns if "crude_protein_percent" in c.lower()),
                None,
            )
            if proxy is not None:
                dp_arr = feat[proxy].fillna(0).values.astype(np.float64)
    else:
        logger.warning("No digestible_protein column — using crude_protein_percent")
        proxy = next(
            (c for c in feat.columns if "crude_protein_percent" in c.lower()),
            None,
        )
        dp_arr = feat[proxy].fillna(0).values.astype(np.float64) if proxy else np.ones(n_ingredients)

    # ---- build pymoo problem ----
    try:
        from pymoo.core.problem import ElementwiseProblem
        from pymoo.algorithms.moo.nsga3 import NSGA3
        from pymoo.operators.crossover.sbx import SBX
        from pymoo.operators.mutation.pm import PM
        from pymoo.operators.sampling.rnd import FloatRandomSampling
        from pymoo.util.ref_dirs import get_reference_directions
        from pymoo.optimize import minimize
    except ImportError as e:
        raise ImportError(f"pymoo is required for MOGA: {e}") from e

    class FormulationProblem(ElementwiseProblem):
        def __init__(self, n_var: int):
            super().__init__(
                n_var=n_var,
                n_obj=2,
                xl=0.0,
                xu=5.0,
            )
            self._n_var = n_var

        def _evaluate(self, x, out, *args, **kwargs):
            # Softmax-normalise so proportions sum to 1
            exp_x = np.exp(x - x.max())
            props = exp_x / (exp_x.sum() + 1e-12)
            f1 = float(np.dot(props, cost_arr[: self._n_var]))
            f2 = -float(np.dot(props, dp_arr[: self._n_var]))
            out["F"] = [f1, f2]

    problem = FormulationProblem(n_ingredients)
    ref_dirs = get_reference_directions("uniform", 2, n_partitions=12)

    algorithm = NSGA3(
        ref_dirs=ref_dirs,
        pop_size=population_size,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(eta=20),
        eliminate_duplicates=True,
    )

    logger.info(
        "Starting NSGA-III: pop=%d, gens=%d, %d ingredients",
        population_size,
        n_generations,
        n_ingredients,
    )
    res = minimize(
        problem,
        algorithm,
        ("n_gen", n_generations),
        seed=42,
        verbose=False,
    )

    # ---- decode results (softmax-normalise) ----
    X = res.X
    if X is None:
        logger.warning("MOGA returned no feasible solutions")
        return pd.DataFrame()

    F = res.F

    rows = []
    for i in range(len(X)):
        x = X[i]
        exp_x = np.exp(x - x.max())
        props = exp_x / (exp_x.sum() + 1e-12)
        row = dict(zip(ingr_names, props))
        row["cost"] = -1.0  # use decoded values
        row["digestible_protein"] = -1.0
        # Recompute from decoded proportions for consistency
        row["cost"] = float(np.dot(props, cost_arr[:n_ingredients]))
        row["digestible_protein"] = float(np.dot(props, dp_arr[:n_ingredients]))
        rows.append(row)

    result = pd.DataFrame(rows)
    result.sort_values("digestible_protein", ascending=False, inplace=True)
    result.reset_index(drop=True, inplace=True)

    # ---- expand if Pareto front is too small ----
    if min_solutions is None:
        min_solutions = max(config.get("pipeline", {}).get("top_k_min", 3), 5)
    result = _expand_pareto(
        res, n_ingredients, cost_arr, dp_arr, ingr_names, result, min_solutions
    )

    logger.info(
        "MOGA complete: %d solutions (Pareto + near-Pareto)",
        len(result),
    )
    return result
