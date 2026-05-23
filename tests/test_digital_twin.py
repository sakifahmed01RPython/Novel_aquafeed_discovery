"""Tests for the digital-twin stub module."""

import os
import sys
import yaml
import tempfile

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.models.digital_twin import fishmet_growth_predictor, validate_twin
from src.data.loader import load_all
from src.data.cleaner import clean_and_merge


def _load_config() -> dict:
    cfg_path = os.path.join(_PROJECT_ROOT, "config", "settings.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["raw_dir"] = os.path.join(_PROJECT_ROOT, cfg["data"]["raw_dir"])
    cfg["data"]["processed_dir"] = os.path.join(
        _PROJECT_ROOT, cfg["data"]["processed_dir"]
    )
    return cfg


_CONFIG = _load_config()


def test_stub_returns_all_three_keys():
    result = fishmet_growth_predictor({"fishmeal": 0.5, "soy": 0.5})
    assert "SGR" in result
    assert "FCR" in result
    assert "Intake" in result


def test_stub_returns_float_values():
    result = fishmet_growth_predictor({"fishmeal": 1.0})
    for key in ("SGR", "FCR", "Intake"):
        assert isinstance(result[key], (int, float))


def test_stub_accepts_empty_vector():
    result = fishmet_growth_predictor({})
    assert result["SGR"] == 1.2


def test_stub_accepts_env_conditions():
    result = fishmet_growth_predictor(
        {"fishmeal": 0.5}, env_conditions={"temperature_c": 15.0}
    )
    assert result["SGR"] == 1.2


def test_validate_twin_runs_without_error():
    data = load_all(_CONFIG)
    _, growth = clean_and_merge(data, _CONFIG)

    # Write growth to a temp file for validate_twin
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as tmp:
        growth.to_csv(tmp.name, index=False)
        tmp_path = tmp.name

    try:
        result = validate_twin(tmp_path, n_samples=10)
        assert isinstance(result, dict)
    finally:
        os.unlink(tmp_path)


def test_validate_twin_returns_expected_keys():
    data = load_all(_CONFIG)
    _, growth = clean_and_merge(data, _CONFIG)

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as tmp:
        growth.to_csv(tmp.name, index=False)
        tmp_path = tmp.name

    try:
        result = validate_twin(tmp_path, n_samples=5)
        # Should have at least one of mae_sgr or mae_fcr
        assert "mae_sgr" in result or "mae_fcr" in result
    finally:
        os.unlink(tmp_path)
