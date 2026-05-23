"""
Load all 4 raw CSV files from config-defined paths.
Each file wraps every row in outer quotes with inner CSV escaping.
Uses two-pass csv.reader to decode correctly.
"""

import os
import csv
import logging
from typing import Dict

import pandas as pd

logger = logging.getLogger(__name__)


def _read_malformed_csv(filepath: str) -> pd.DataFrame:
    """Parse CSV where each row is a single outer-quoted string.

    Two-pass strategy:
      1. ``csv.reader`` decodes the outer quoting (handles ``""`` -> ``"``).
      2. The decoded content is re-parsed as standard CSV.
    """
    rows: list[list[str]] = []
    with open(filepath, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Pass 1: outer CSV quoting (whole line is one quoted field)
            outer = list(csv.reader([line]))[0]
            if not outer:
                continue
            inner_content = outer[0]
            # Pass 2: parse inner content with skipinitialspace so that
            # `, "quoted,field"` is handled correctly.
            inner = list(
                csv.reader([inner_content],
                           skipinitialspace=True)
            )[0]
            rows.append(inner)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows[1:], columns=rows[0])


def load_all(config: dict) -> Dict[str, pd.DataFrame]:
    """Load the 4 source files and return a dict of DataFrames.

    Keys returned:
        ``ingredients``  — FILE A (composition / nutrients)
        ``economics``    — FILE B (cost / processing)
        ``adc``          — FILE C (digestibility coefficients)
        ``growth``       — FILE D (growth-performance observations)
    """
    raw_dir: str = config["data"]["raw_dir"]
    files: dict = config["data"]["files"]

    malformed_keys = ["ingredients", "economics", "adc", "growth"]
    normal_keys = []

    result: Dict[str, pd.DataFrame] = {}

    for key in malformed_keys:
        path = os.path.join(raw_dir, files[key])
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Required file not found: {path} (key='{key}')"
            )
        df = _read_malformed_csv(path)
        logger.info(
            "Loaded '%s': %d rows, columns=%s",
            key,
            len(df),
            list(df.columns),
        )
        missing = df.isnull().sum()
        missing_cols = missing[missing > 0]
        if not missing_cols.empty:
            logger.info(
                "Missing values in '%s': %s", key, missing_cols.to_dict()
            )
        result[key] = df

    for key in normal_keys:
        path = os.path.join(raw_dir, files[key])
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Required file not found: {path} (key='{key}')"
            )
        df = pd.read_csv(path, encoding="utf-8-sig")
        logger.info(
            "Loaded '%s': %d rows, columns=%s",
            key,
            len(df),
            list(df.columns),
        )
        missing = df.isnull().sum()
        missing_cols = missing[missing > 0]
        if not missing_cols.empty:
            logger.info(
                "Missing values in '%s': %s", key, missing_cols.to_dict()
            )
        result[key] = df

    return result
