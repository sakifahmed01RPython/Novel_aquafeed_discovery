"""Smoke tests for VECT-GAN module."""

import os
import sys
import yaml

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.models.vect_gan import train_vect_gan, generate_candidates
from src.data.loader import load_all
from src.data.cleaner import clean_and_merge
from src.data.features import engineer_features


def _load_config() -> dict:
    cfg_path = os.path.join(_PROJECT_ROOT, "config", "settings.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    for key in ("raw_dir", "processed_dir"):
        cfg["data"][key] = os.path.join(_PROJECT_ROOT, cfg["data"][key])
    cfg["vect_gan"]["checkpoint_dir"] = os.path.join(
        _PROJECT_ROOT, "models"
    )
    return cfg


_CONFIG = _load_config()


def _ensure_features() -> str:
    """Run data pipeline and return features.csv path."""
    data = load_all(_CONFIG)
    unified, growth = clean_and_merge(data, _CONFIG)
    engineer_features(unified, growth, _CONFIG)
    return os.path.join(_CONFIG["data"]["processed_dir"], "features.csv")


FEATURES_PATH = _ensure_features()


@pytest.mark.slow
def test_vect_gan_smoke():
    """5 epochs, batch_size=8 — should complete without errors."""
    cfg = dict(_CONFIG)
    cfg["vect_gan"] = dict(_CONFIG["vect_gan"])
    cfg["vect_gan"]["batch_size"] = 8
    cfg["vect_gan"]["checkpoint_dir"] = os.path.join(
        _PROJECT_ROOT, "models"
    )
    train_vect_gan(FEATURES_PATH, epochs=5, config=cfg)


@pytest.mark.slow
def test_generate_candidates_returns_n_rows():
    cfg = dict(_CONFIG)
    cfg["vect_gan"] = dict(_CONFIG["vect_gan"])
    cfg["vect_gan"]["batch_size"] = 8
    cfg["vect_gan"]["checkpoint_dir"] = os.path.join(
        _PROJECT_ROOT, "models"
    )
    train_vect_gan(FEATURES_PATH, epochs=5, config=cfg)
    df = generate_candidates(n=10, config=cfg)
    assert len(df) == 10


@pytest.mark.slow
def test_generated_proportions_sum_to_one():
    cfg = dict(_CONFIG)
    cfg["vect_gan"] = dict(_CONFIG["vect_gan"])
    cfg["vect_gan"]["batch_size"] = 8
    cfg["vect_gan"]["checkpoint_dir"] = os.path.join(
        _PROJECT_ROOT, "models"
    )
    train_vect_gan(FEATURES_PATH, epochs=5, config=cfg)
    df = generate_candidates(n=10, config=cfg)
    # Ingredient columns are everything except the evaluation columns — the
    # GAN names them after real ingredients, not ``ingredient_*``.
    eval_cols = {"cost", "SGR", "FCR", "Intake", "digestible_protein"}
    prop_cols = [c for c in df.columns if c not in eval_cols]
    sums = df[prop_cols].sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-4), (
        f"Proportion sums out of range: min={sums.min()}, max={sums.max()}"
    )


def test_generate_candidates_raises_on_no_checkpoint():
    with pytest.raises(FileNotFoundError):
        generate_candidates(
            n=5,
            config={"vect_gan": {"checkpoint_dir": "/nonexistent"}},
        )


# Mark all slow tests
slow = pytest.mark.skipif(
    os.environ.get("SKIP_SLOW_TESTS", "0") == "1",
    reason="Skipping slow VECT-GAN tests",
)
test_vect_gan_smoke = slow(test_vect_gan_smoke)
test_generate_candidates_returns_n_rows = slow(test_generate_candidates_returns_n_rows)
test_generated_proportions_sum_to_one = slow(test_generated_proportions_sum_to_one)
