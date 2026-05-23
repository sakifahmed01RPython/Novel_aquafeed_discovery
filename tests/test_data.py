"""Tests for the data layer: loader, cleaner, features."""

import os
import sys
import yaml

import pytest

# Ensure project root is on sys.path
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.data.loader import load_all
from src.data.cleaner import clean_and_merge
from src.data.features import engineer_features


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _load_config() -> dict:
    cfg_path = os.path.join(_PROJECT_ROOT, "config", "settings.yaml")
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    # Resolve relative paths from project root
    for key in ("raw_dir", "processed_dir"):
        cfg["data"][key] = os.path.join(_PROJECT_ROOT, cfg["data"][key])
    return cfg


_CONFIG = _load_config()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_loader_raises_on_missing_file():
    bad = dict(_CONFIG)
    bad["data"] = dict(_CONFIG["data"])
    bad["data"]["files"] = dict(_CONFIG["data"]["files"])
    bad["data"]["files"]["ingredients"] = "nonexistent_file.csv"
    with pytest.raises(FileNotFoundError):
        load_all(bad)


def test_loader_returns_all_keys():
    data = load_all(_CONFIG)
    expected_keys = {"ingredients", "economics", "adc", "growth"}
    assert expected_keys == set(data.keys()), f"Got keys: {set(data.keys())}"


def test_loader_non_empty():
    data = load_all(_CONFIG)
    for key, df in data.items():
        assert len(df) > 0, f"DataFrame '{key}' is empty"


def test_cleaner_no_duplicate_ingredient_names():
    data = load_all(_CONFIG)
    unified, _ = clean_and_merge(data, _CONFIG)
    # After merge, ingredient_name should be unique (left-join on A)
    if "ingredient_name" in unified.columns:
        n_dupes = unified["ingredient_name"].duplicated().sum()
        assert n_dupes == 0, f"Found {n_dupes} duplicate ingredient names"


def test_cleaner_growth_observations_saved():
    data = load_all(_CONFIG)
    _, growth = clean_and_merge(data, _CONFIG)
    assert len(growth) > 0


def test_features_has_required_columns():
    data = load_all(_CONFIG)
    unified, growth = clean_and_merge(data, _CONFIG)
    features, _ = engineer_features(unified, growth, _CONFIG)
    assert "digestible_protein" in features.columns, (
        f"Missing digestible_protein. Columns: {list(features.columns)}"
    )
    assert "cost_per_kg_protein" in features.columns, (
        f"Missing cost_per_kg_protein. Columns: {list(features.columns)}"
    )


def test_features_has_source_flags():
    data = load_all(_CONFIG)
    unified, growth = clean_and_merge(data, _CONFIG)
    features, _ = engineer_features(unified, growth, _CONFIG)
    for flag in ("is_insect_meal", "is_algae", "is_plant_protein", "is_animal_byproduct"):
        assert flag in features.columns, f"Missing flag: {flag}"


def test_train_val_split_no_overlap():
    data = load_all(_CONFIG)
    unified, growth = clean_and_merge(data, _CONFIG)
    _, growth_features = engineer_features(unified, growth, _CONFIG)

    split_idx = int(len(growth_features) * 0.8)
    if split_idx > 0 and split_idx < len(growth_features):
        train_indices = set(growth_features.index[:split_idx])
        val_indices = set(growth_features.index[split_idx:])
        overlap = train_indices & val_indices
        assert len(overlap) == 0, (
            f"Train/val split has {len(overlap)} overlapping indices"
        )
