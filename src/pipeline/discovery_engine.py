"""
Discovery Engine — end-to-end pipeline orchestration.

Pipeline steps:
  1. Load features.csv
  2. Train VECT-GAN
  3. Generate candidate formulations
  4. Evaluate with FishMet digital twin
  5. Run MOGA (NSGA-III)
  6. Run Bayesian optimizer
  7. Select top-k by digestible_protein
  8. Save to outputs/candidates.csv
  9. Print summary table
"""

import os
import logging
import time
from typing import Optional

import pandas as pd
import yaml

from src.data.loader import load_all
from src.data.cleaner import clean_and_merge
from src.data.features import engineer_features
from src.models.digital_twin import init_twin
from src.models.vect_gan import train_vect_gan, generate_candidates
from src.optimizer.moga import run_moga
from src.optimizer.bayesian import suggest_experiment

logger = logging.getLogger(__name__)


def _load_config(path: str = "config/settings.yaml") -> dict:
    # Project root is two levels up from src/pipeline/
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    full_path = os.path.join(root, path)
    with open(full_path, "r") as f:
        cfg = yaml.safe_load(f)
    for key in ("raw_dir", "processed_dir"):
        cfg["data"][key] = os.path.join(root, cfg["data"][key])
    cfg["vect_gan"]["checkpoint_dir"] = os.path.join(
        root, cfg["vect_gan"]["checkpoint_dir"]
    )
    cfg["outputs"]["candidates_file"] = os.path.join(
        root, cfg["outputs"]["candidates_file"]
    )
    return cfg


def _log_step(step: int, name: str, t_start: float) -> float:
    elapsed = time.time() - t_start
    logger.info("Step %d (%s) done in %.2fs", step, name, elapsed)
    return time.time()


def run_discovery(
    goals: Optional[dict] = None,
    top_k: int = 5,
    config_path: str = "config/settings.yaml",
) -> str:
    """Execute the full Aqua-Feed discovery pipeline.

    Parameters
    ----------
    goals : dict, optional
        Not yet used (reserved for future objective overrides).
    top_k : int
        Number of top formulations to save.
    config_path : str
        Path to ``settings.yaml``.

    Returns
    -------
    str
        Absolute path to the saved ``candidates.csv``.
    """
    if goals is None:
        goals = {"maximize": "protein_digestibility", "minimize": "cost"}

    config = _load_config(config_path)
    t0 = time.time()

    # ---- Initialise digital twin ----
    init_twin(config)
    twin_mode = config.get("digital_twin", {}).get("mode", "stub")
    logger.info("Digital twin mode: %s", twin_mode)

    # ---- Step 1: Data pipeline ----
    logger.info("Step 1: Loading and processing data ...")
    data = load_all(config)
    unified, growth = clean_and_merge(data, config)
    features_df, growth_features = engineer_features(unified, growth, config)
    features_path = os.path.join(config["data"]["processed_dir"], "features.csv")
    t = _log_step(1, "Data pipeline", t0)

    # ---- Step 2: Train VECT-GAN ----
    gan_epochs = config.get("pipeline", {}).get("vect_gan_epochs", 50)
    logger.info("Step 2: Training VECT-GAN for %d epochs ...", gan_epochs)
    train_vect_gan(
        features_path=features_path,
        epochs=gan_epochs,
        config=config,
    )
    t = _log_step(2, "VECT-GAN training", t)

    # ---- Step 3: Generate candidates ----
    n_candidates = config.get("pipeline", {}).get("n_candidates", 50)
    logger.info("Step 3: Generating %d candidates ...", n_candidates)
    candidates = generate_candidates(n=n_candidates, config=config)
    t = _log_step(3, "Candidate generation", t)

    # ---- Step 4: Evaluate with digital twin (already done in generate_candidates) ----
    logger.info(
        "Step 4: Candidates evaluated (SGR=%.2f, FCR=%.2f via stub)",
        candidates["SGR"].mean(),
        candidates["FCR"].mean(),
    )
    t = _log_step(4, "Twin evaluation", t)

    # ---- Step 5: MOGA ----
    logger.info("Step 5: Running MOGA ...")
    pareto = run_moga(
        features_path=features_path,
        config=config,
        min_solutions=top_k,
    )
    t = _log_step(5, "MOGA", t)

    # ---- Step 6: Bayesian optimisation ----
    logger.info("Step 6: Bayesian optimisation ...")
    bo_suggestion = suggest_experiment(pareto)
    logger.info(
        "Next suggested trial: strategy=%s, cost=%.4f, dp=%.4f",
        bo_suggestion.get("strategy", "?"),
        bo_suggestion.get("cost", 0),
        bo_suggestion.get("digestible_protein", 0),
    )
    t = _log_step(6, "Bayesian optimisation", t)

    # ---- Step 7: Evaluate with digital twin ----
    logger.info("Step 7: Evaluating formulations with digital twin ...")
    from src.models.digital_twin import fishmet_growth_predictor

    # Use ingredient columns only (exclude cost, digestible_protein, rank)
    exclude = {"rank", "cost", "digestible_protein", "SGR", "FCR", "Intake"}
    ingr_cols = [c for c in pareto.columns if c not in exclude]
    sgr_list, fcr_list, intake_list = [], [], []
    for _, row in pareto.iterrows():
        prop = {str(i): row[c] for i, c in enumerate(ingr_cols)}
        twin_out = fishmet_growth_predictor(prop)
        sgr_list.append(twin_out.get("SGR", 0))
        fcr_list.append(twin_out.get("FCR", 0))
        intake_list.append(twin_out.get("Intake", 0))
    pareto = pareto.copy()
    pareto["SGR"] = sgr_list
    pareto["FCR"] = fcr_list
    pareto["Intake"] = intake_list
    t = _log_step(7, "Twin evaluation", t)

    # ---- Step 8 & 9: Select top-k and save ----
    logger.info("Step 8: Selecting top %d formulations ...", top_k)
    top = pareto.head(top_k).copy()
    top.insert(0, "rank", range(1, len(top) + 1))

    output_path = str(config["outputs"]["candidates_file"])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    top.to_csv(output_path, index=False)
    t = _log_step(7, "Save results", t)

    # ---- Step 9: Summary table ----
    _print_summary(top)
    total = time.time() - t0
    logger.info("Pipeline complete in %.2fs — results saved to %s", total, output_path)

    return output_path


def _print_summary(top: pd.DataFrame) -> None:
    """Print a human-readable summary of the top formulations."""
    # Determine which columns are available
    score_cols = [c for c in ("cost", "digestible_protein", "SGR", "FCR") if c in top.columns]
    print("\n" + "=" * 72)
    print("TOP 5 FORMULATIONS (ranked by digestible protein)")
    print("=" * 72)
    subset = top[["rank"] + score_cols].copy()
    subset.columns = [c.upper() for c in subset.columns]
    print(subset.to_string(index=False))
    print("=" * 72 + "\n")
