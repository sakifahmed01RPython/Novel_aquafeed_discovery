"""
FastAPI application — 4 routes for the Aqua-Feed Discovery Engine.

Start with::

    uvicorn api.main:app --reload --port 8000
"""

import os
import sys
import sqlite3
import uuid
import logging
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Ensure project root is on sys.path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import yaml

from src.models.digital_twin import init_twin
from src.pipeline.discovery_engine import run_discovery

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App initialisation
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Aqua-Feed Discovery Engine",
    version="0.1.0",
    description="AI-powered aquaculture feed formulation for juvenile rainbow trout.",
)

_DB_PATH = os.path.join(_PROJECT_ROOT, "outputs", "runs.db")
os.makedirs(os.path.dirname(_DB_PATH), exist_ok=True)

# In-memory status tracker for background runs
_run_status: dict[str, str] = {}


def _init_db() -> None:
    with sqlite3.connect(_DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                timestamp TEXT,
                status TEXT,
                top_sgr REAL,
                top_fcr REAL,
                top_digestible_protein REAL,
                output_path TEXT
            )
            """
        )
        conn.commit()


_init_db()

# Initialise digital twin from config (loads features.csv for bioenergetics)
_cfg_path = os.path.join(_PROJECT_ROOT, "config", "settings.yaml")
try:
    with open(_cfg_path) as f:
        _cfg = yaml.safe_load(f)
    init_twin(_cfg)
except Exception as exc:
    logger.warning("Could not initialise twin at startup: %s", exc)

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class RunRequest(BaseModel):
    goals: Optional[dict] = None
    top_k: int = 5


class RunResponse(BaseModel):
    status: str
    output_path: str
    run_id: str


class CandidateRow(BaseModel):
    rank: int
    cost: float
    digestible_protein: float
    # Ingredient proportions are included dynamically


class HistoryItem(BaseModel):
    run_id: str
    timestamp: str
    top_fcr: Optional[float] = None
    top_digestible_protein: Optional[float] = None


class HealthResponse(BaseModel):
    status: str
    twin_mode: str
    data_ready: bool


# ---------------------------------------------------------------------------
# Background task
# ---------------------------------------------------------------------------


def _run_pipeline(run_id: str, goals: dict, top_k: int) -> None:
    """Execute pipeline and store results in SQLite."""
    try:
        _run_status[run_id] = "running"
        output_path = run_discovery(goals=goals, top_k=top_k)
        _run_status[run_id] = "complete"

        # Read results for history
        import pandas as pd

        cand = pd.read_csv(output_path)
        top_dp = float(cand["digestible_protein"].max()) if "digestible_protein" in cand.columns else 0.0
        top_fcr = float(cand["FCR"].min()) if "FCR" in cand.columns else 0.0
        top_sgr = float(cand["SGR"].max()) if "SGR" in cand.columns else 0.0

        with sqlite3.connect(_DB_PATH) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs
                    (run_id, timestamp, status, top_sgr, top_fcr,
                     top_digestible_protein, output_path)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    datetime.now(timezone.utc).isoformat(),
                    "complete",
                    top_sgr,
                    top_fcr,
                    top_dp,
                    output_path,
                ),
            )
            conn.commit()
    except Exception as exc:
        logger.exception("Pipeline run %s failed: %s", run_id, exc)
        _run_status[run_id] = f"failed: {exc}"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


_API_DIR = os.path.dirname(os.path.abspath(__file__))
_INDEX_PATH = os.path.join(_API_DIR, "static", "index.html")
_STATIC_DIR = os.path.join(_API_DIR, "static")
app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index():
    """Serve the visual dashboard."""
    if os.path.isfile(_INDEX_PATH):
        with open(_INDEX_PATH, encoding="utf-8") as f:
            return f.read()
    return HTMLResponse("<h1>Aqua-Feed Discovery Engine</h1><p>Dashboard not found.</p>")


@app.get("/run-status/{run_id}")
async def get_run_status(run_id: str):
    """Return the status of a background pipeline run."""
    status = _run_status.get(run_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Run ID not found")
    return {"run_id": run_id, "status": status}


@app.post("/run", response_model=RunResponse)
async def post_run(body: RunRequest, background_tasks: BackgroundTasks):
    """Start a pipeline run in the background."""
    run_id = str(uuid.uuid4())
    goals = body.goals or {"maximize": "protein_digestibility", "minimize": "cost"}
    top_k = body.top_k

    background_tasks.add_task(_run_pipeline, run_id, goals, top_k)

    return RunResponse(
        status="queued",
        output_path="outputs/candidates.csv",
        run_id=run_id,
    )


@app.get("/candidates")
async def get_candidates():
    """Return the top formulations from the latest successful run."""
    candidates_path = os.path.join(_PROJECT_ROOT, "outputs", "candidates.csv")
    if not os.path.isfile(candidates_path):
        raise HTTPException(
            status_code=404,
            detail="No candidates yet — run POST /run first",
        )
    import pandas as pd

    df = pd.read_csv(candidates_path)
    # Round numeric columns for readability
    for col in df.select_dtypes(include="float").columns:
        df[col] = df[col].round(6)
    # Drop top-k if we have more than top_k
    return df.to_dict(orient="records")


@app.get("/history")
async def get_history():
    """Return metadata of all past runs."""
    with sqlite3.connect(_DB_PATH) as conn:
        rows = conn.execute(
            "SELECT run_id, timestamp, top_fcr, top_digestible_protein "
            "FROM runs ORDER BY timestamp DESC"
        ).fetchall()
    return [
        {
            "run_id": r[0],
            "timestamp": r[1],
            "top_fcr": r[2],
            "top_digestible_protein": r[3],
        }
        for r in rows
    ]


_FEATURES_CACHE: Optional[pd.DataFrame] = None
_CANDIDATES_CACHE: Optional[pd.DataFrame] = None


def _compute_scores(candidate_idx: int) -> dict:
    """Compute per-body-part nutritional scores for a formulation."""
    import numpy as np
    import pandas as pd
    import yaml

    global _FEATURES_CACHE, _CANDIDATES_CACHE

    cfg_path = os.path.join(_PROJECT_ROOT, "config", "settings.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    features_path = os.path.join(
        _PROJECT_ROOT, "data", "processed", "features.csv"
    )
    cand_path = os.path.join(_PROJECT_ROOT, "outputs", "candidates.csv")

    if not os.path.isfile(features_path) or not os.path.isfile(cand_path):
        raise HTTPException(status_code=404, detail="Run pipeline first")

    feat = _FEATURES_CACHE if _FEATURES_CACHE is not None else pd.read_csv(features_path)
    cand = _CANDIDATES_CACHE if _CANDIDATES_CACHE is not None else pd.read_csv(cand_path)

    if candidate_idx < 0 or candidate_idx >= len(cand):
        raise HTTPException(status_code=404, detail=f"Candidate index {candidate_idx} out of range")

    row = cand.iloc[candidate_idx]
    exclude = {"rank", "cost", "digestible_protein", "SGR", "FCR", "Intake", "source"}
    ingr_cols = [c for c in cand.columns if c not in exclude]

    # Weighted-average nutrients
    def _wavg(col: str) -> float:
        vals = feat[col].fillna(0).values if col in feat.columns else 0.0
        return float(np.dot(row[ingr_cols].values[:len(vals)], vals)) if isinstance(vals, np.ndarray) else 0.0

    cp = _wavg("crude_protein_percent")
    cl = _wavg("crude_lipid_percent")
    dp = _wavg("digestible_protein")
    o3 = _wavg("omega_3_percent")
    cpp = _wavg("cost_per_kg_protein")
    cost = float(row.get("cost", 0))
    pl_ratio = cp / cl if cl > 0 else 0
    ingr_diversity = sum(1 for c in ingr_cols if row[c] > 0.005)

    # Composite health index (0-100)
    prot_score = min(100, dp / 35.0 * 100) if dp > 0 else 0
    lipid_score = min(100, (cl / 15.0) * 100) if cl > 0 else 0
    cost_score = max(0, 100 - (cost / 20.0) * 100)
    composite = (prot_score * 0.5 + lipid_score * 0.2 + cost_score * 0.3)

    raw_values = {
        "head": {"value": round(o3, 2), "unit": "%", "label": "Omega-3"},
        "body": {"value": round(dp, 2), "unit": "%", "label": "Digestible Protein"},
        "belly": {"value": round(pl_ratio, 2), "unit": "", "label": "P:L Ratio"},
        "dorsal_fin": {"value": round(composite, 1), "unit": "", "label": "Health Index"},
        "tail": {"value": round(cpp, 2), "unit": "$/kg", "label": "Cost Efficiency"},
        "pectoral_fins": {"value": ingr_diversity, "unit": "sources", "label": "Diversity"},
    }

    thresholds = cfg.get("fish_scoring", {}).get("thresholds", {})
    parts = {}
    for part_name, raw in raw_values.items():
        th = thresholds.get(part_name, {})
        higher = th.get("higher_is_better", True)
        green = th.get("green_min", 70) if higher else th.get("green_min", 5)
        yellow = th.get("yellow_min", 40) if higher else th.get("yellow_min", 10)

        if higher:
            if raw["value"] >= green:
                score = 100
            elif raw["value"] >= yellow:
                score = 50 + 50 * (raw["value"] - yellow) / (green - yellow)
            else:
                score = max(0, 50 * raw["value"] / yellow)
        else:
            if raw["value"] <= green:
                score = 100
            elif raw["value"] <= yellow:
                score = 50 + 50 * (yellow - raw["value"]) / (yellow - green)
            else:
                score = max(0, 50 * (1 - (raw["value"] - yellow) / yellow))

        parts[part_name] = {**raw, "score": round(min(100, max(0, score)))}

    return {
        "formulation_rank": int(row.get("rank", candidate_idx + 1)),
        "cost": round(float(row.get("cost", 0)), 2),
        "digestible_protein": round(float(row.get("digestible_protein", 0)), 2),
        "parts": parts,
        "thresholds": {k: {kk: vv for kk, vv in v.items() if kk in ("green_min", "yellow_min", "higher_is_better")} for k, v in thresholds.items()},
    }


@app.get("/api/fish-scores/{candidate_idx:int}")
async def get_fish_scores(candidate_idx: int):
    """Per-body-part nutritional scores for a candidate formulation."""
    try:
        return _compute_scores(candidate_idx)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    import yaml
    cfg_path = os.path.join(_PROJECT_ROOT, "config", "settings.yaml")
    twin_mode = "stub"
    try:
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        twin_mode = cfg.get("digital_twin", {}).get("mode", "stub")
    except Exception:
        pass
    features_path = os.path.join(
        _PROJECT_ROOT, "data", "processed", "features.csv"
    )
    data_ready = os.path.isfile(features_path)
    return HealthResponse(
        status="ok",
        twin_mode=twin_mode,
        data_ready=data_ready,
    )
