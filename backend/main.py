"""
=============================================================================
backend/main.py  —  Landslide Susceptibility API
=============================================================================
Endpoints
  POST /api/predict-risk      → nearest-neighbor lookup + antecedent rainfall + ML + temporal forecast
  POST /api/predict-temporal  → dedicated time-series forecast endpoint
  POST /api/report-incident   → user incident submission → Neon DB
  GET  /health                → server health & active model features
=============================================================================
"""
import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config (Environment Variable with fallback)
# ---------------------------------------------------------------------------
DEFAULT_DB_URL = (
    "postgresql+psycopg2://neondb_owner:npg_eu3W1bYFTdqL"
    "@ep-empty-tree-avfhcwdo-pooler.c-11.us-east-1.aws.neon.tech"
    "/neondb?sslmode=require"
)
DB_URL = os.getenv("DATABASE_URL", DEFAULT_DB_URL)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "landslide_model.pkl"
FEATURES_PATH = BASE_DIR / "model_features.json"

OPEN_METEO_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude={lat}&longitude={lon}"
    "&daily=precipitation_sum,rain_sum"
    "&past_days=7&forecast_days=8&timezone=auto"
)

TIER_MAP = [
    (0.25, "Low"),
    (0.50, "Moderate"),
    (0.75, "High"),
    (1.00, "Critical"),
]

app_state: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Loading ML model from %s ...", MODEL_PATH)
    app_state["model"] = joblib.load(MODEL_PATH)

    with open(FEATURES_PATH) as f:
        meta = json.load(f)
    app_state["feature_names"] = meta["feature_names"]
    app_state["best_model"] = meta.get("best_model", "Unknown")
    log.info("Model loaded (%s). Features (%d): %s",
             app_state["best_model"], len(app_state["feature_names"]), app_state["feature_names"])

    log.info("Creating DB engine ...")
    app_state["engine"] = create_engine(
        DB_URL,
        pool_size=5,
        max_overflow=10,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 10},
    )
    with app_state["engine"].connect() as conn:
        conn.execute(text("SELECT 1"))
    log.info("Neon PostgreSQL connection verified.")

    yield

    app_state["engine"].dispose()
    log.info("DB engine disposed. Shutdown complete.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Landslide Susceptibility API",
    description="ML-powered landslide risk scoring with antecedent rainfall and temporal forecasting for Sikkim region.",
    version="2.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    latitude: float = Field(..., example=27.3139, description="Decimal degrees")
    longitude: float = Field(..., example=88.4441, description="Decimal degrees")
    scenario: Optional[str] = Field("live", description="live, moderate (35mm), or extreme (110mm)")


class AntecedentRainfall(BaseModel):
    rainfall_1d: float
    rainfall_3d: float
    rainfall_7d: float
    climatological_baseline_mm: Optional[float] = None


class TemporalPoint(BaseModel):
    date: str
    forecasted_rainfall_mm: float
    rainfall_3d_mm: float
    rainfall_7d_mm: float
    risk_score: float
    risk_tier: str


class PredictResponse(BaseModel):
    risk_score: float
    tier: str
    nearest_coordinate: Dict[str, float]
    live_rainfall_mm: Optional[float]
    weather_source: str
    season_note: Optional[str] = None
    antecedent_rainfall: AntecedentRainfall
    temporal_forecast: List[TemporalPoint]
    features: Dict[str, Any]


class ReportRequest(BaseModel):
    latitude: float = Field(..., example=27.31)
    longitude: float = Field(..., example=88.44)
    description: str = Field(..., example="Crack observed on hillside")
    severity: str = Field(..., example="High")


class ReportResponse(BaseModel):
    status: str
    id: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def classify_tier(prob: float) -> str:
    for threshold, label in TIER_MAP:
        if prob <= threshold:
            return label
    return "Critical"


async def fetch_weather_data(
    lat: float,
    lon: float,
    db_rainfall: Optional[float] = None,
    scenario: str = "live",
) -> Dict[str, Any]:
    """
    Fetch 7 past days + today + 7 forecast days.
    Supports scenarios:
      - 'live': Real-time Open-Meteo REST API
      - 'moderate': 35mm storm surge with 3-day active monsoon pattern
      - 'extreme': 110mm severe cloudburst pattern
    """
    today = datetime.utcnow()
    dates = [(today - timedelta(days=7 - i)).strftime("%Y-%m-%d") for i in range(15)]
    today_idx = 7

    # Scenario: Moderate Monsoon Shower (35mm daily, active 3-day rainfall)
    if scenario == "moderate":
        # 7 past days -> ramp up to 35mm -> tapering forecast
        precip = [12.0, 15.0, 18.0, 22.0, 28.0, 32.0, 30.0, 35.0, 42.0, 38.0, 25.0, 18.0, 10.0, 5.0, 0.0]
        return {
            "dates": dates,
            "precipitation": precip,
            "today_index": today_idx,
            "weather_source": "Simulated Active Monsoon Shower (35 mm/day)",
            "season_note": "Simulated monsoon precipitation surge over the past 3-7 days.",
        }

    # Scenario: Extreme Cloudburst (110mm daily, saturated antecedent soil)
    if scenario == "extreme":
        precip = [25.0, 35.0, 48.0, 65.0, 80.0, 95.0, 100.0, 110.0, 125.0, 90.0, 60.0, 40.0, 20.0, 10.0, 5.0]
        return {
            "dates": dates,
            "precipitation": precip,
            "today_index": today_idx,
            "weather_source": "Simulated Extreme Cloudburst (110 mm/day)",
            "season_note": "Severe torrential cloudburst with saturated antecedent soil.",
        }

    # Default Scenario: Real-time Live Open-Meteo REST API
    url = OPEN_METEO_URL.format(lat=lat, lon=lon)
    headers = {"User-Agent": "SikkimLandslideEarlyWarning/2.1"}

    try:
        async with httpx.AsyncClient(timeout=6.0) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            daily = data.get("daily", {})
            times = daily.get("time", [])
            precip = daily.get("precipitation_sum") or daily.get("rain_sum") or []

            if times and len(times) == len(precip):
                clean_precip = [float(p) if p is not None else 0.0 for p in precip]
                today_str = today.strftime("%Y-%m-%d")
                t_idx = times.index(today_str) if today_str in times else min(7, len(times) - 1)

                is_dry = sum(clean_precip[max(0, t_idx - 6) : t_idx + 1]) < 2.0
                season_note = (
                    "Post-monsoon dry season in Sikkim (0 mm rain). Use Scenario buttons above to test Monsoon storms."
                    if is_dry
                    else "Active live rainfall recorded by Open-Meteo."
                )

                return {
                    "dates": times,
                    "precipitation": clean_precip,
                    "today_index": t_idx,
                    "weather_source": "Open-Meteo Live API (Station Feed)",
                    "season_note": season_note,
                }
    except Exception as exc:
        log.warning("Open-Meteo fetch failed (%s). Using DB baseline fallback.", exc)

    # Graceful Fallback if Open-Meteo is unreachable
    base_val = float(db_rainfall) if db_rainfall is not None else 1250.0
    daily_est = round(base_val / 120.0, 2)
    synthetic_precip = [
        round(max(0.0, daily_est * (0.6 + 0.8 * np.sin(i * 0.8))), 2)
        for i in range(15)
    ]

    return {
        "dates": dates,
        "precipitation": synthetic_precip,
        "today_index": today_idx,
        "weather_source": "Climatological Baseline Fallback (Historical Mean)",
        "season_note": "Live weather feed unavailable; using regional baseline rainfall.",
    }


def compute_temporal_curve(
    weather_data: Dict[str, Any],
    base_features: Dict[str, Any],
    model: Any,
    feature_names: List[str],
) -> List[TemporalPoint]:
    """
    Iterate over today + upcoming forecast days, compute rolling antecedent
    rainfall windows (1D, 3D, 7D), run model inference, and output temporal curve.
    """
    dates = weather_data["dates"]
    precip = weather_data["precipitation"]
    today_idx = weather_data["today_index"]

    temporal_points: List[TemporalPoint] = []

    for idx in range(today_idx, len(dates)):
        day_date = dates[idx]
        forecast_rain = precip[idx]

        roll_1d = round(forecast_rain, 2)
        roll_3d = round(sum(precip[max(0, idx - 2) : idx + 1]), 2)
        roll_7d = round(sum(precip[max(0, idx - 6) : idx + 1]), 2)

        day_features = dict(base_features)
        day_features["RAINFALL_1D"] = roll_1d
        day_features["RAINFALL_3D"] = roll_3d
        day_features["RAINFALL_7D"] = roll_7d

        X_day = pd.DataFrame([[day_features[f] for f in feature_names]], columns=feature_names)

        proba = model.predict_proba(X_day)[0]
        day_risk_score = float(proba[1])
        day_tier = classify_tier(day_risk_score)

        temporal_points.append(
            TemporalPoint(
                date=day_date,
                forecasted_rainfall_mm=roll_1d,
                rainfall_3d_mm=roll_3d,
                rainfall_7d_mm=roll_7d,
                risk_score=round(day_risk_score, 4),
                risk_tier=day_tier,
            )
        )

    return temporal_points


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.post("/api/predict-risk", response_model=PredictResponse)
async def predict_risk(payload: PredictRequest):
    lat, lon = payload.latitude, payload.longitude
    scenario = (payload.scenario or "live").lower()
    engine = app_state["engine"]
    model = app_state["model"]
    feature_names = app_state["feature_names"]

    # Nearest neighbor query on Neon PostgreSQL
    nearest_sql = text("""
        SELECT *
        FROM location_features
        ORDER BY (("LATITUDE" - :lat)^2 + ("LONGITUDE" - :lon)^2)
        LIMIT 1;
    """)
    try:
        with engine.connect() as conn:
            row = conn.execute(nearest_sql, {"lat": lat, "lon": lon}).mappings().fetchone()
    except SQLAlchemyError as exc:
        log.error("DB query failed: %s", exc)
        raise HTTPException(status_code=503, detail="Database query failed.")

    if row is None:
        raise HTTPException(status_code=404, detail="No feature data found in DB.")

    row = dict(row)
    nearest_lat = float(row["LATITUDE"])
    nearest_lon = float(row["LONGITUDE"])
    db_rainfall = row.get("RAINFALL1")

    # Fetch weather data for the specified scenario
    weather = await fetch_weather_data(lat, lon, db_rainfall=db_rainfall, scenario=scenario)
    today_idx = weather["today_index"]
    precip = weather["precipitation"]

    # Antecedent totals for today
    rainfall_1d = round(float(precip[today_idx]), 2)
    rainfall_3d = round(float(sum(precip[max(0, today_idx - 2) : today_idx + 1])), 2)
    rainfall_7d = round(float(sum(precip[max(0, today_idx - 6) : today_idx + 1])), 2)

    # Base features from DB row
    base_features: Dict[str, Any] = {}
    for feat in feature_names:
        if feat in row:
            val = row.get(feat)
            base_features[feat] = float(val) if isinstance(val, (int, float, np.number)) else val

    # Inject dynamic antecedent rainfall
    base_features["RAINFALL_1D"] = rainfall_1d
    base_features["RAINFALL_3D"] = rainfall_3d
    base_features["RAINFALL_7D"] = rainfall_7d

    # Today's prediction
    X = pd.DataFrame([[base_features[f] for f in feature_names]], columns=feature_names)
    proba = model.predict_proba(X)[0]
    risk_score = float(proba[1])
    tier = classify_tier(risk_score)

    # Generate Temporal Prediction Curve for upcoming days
    temporal_curve = compute_temporal_curve(weather, base_features, model, feature_names)

    return PredictResponse(
        risk_score=round(risk_score, 4),
        tier=tier,
        nearest_coordinate={"latitude": nearest_lat, "longitude": nearest_lon},
        live_rainfall_mm=rainfall_1d,
        weather_source=weather.get("weather_source", "Open-Meteo Live API"),
        season_note=weather.get("season_note"),
        antecedent_rainfall=AntecedentRainfall(
            rainfall_1d=rainfall_1d,
            rainfall_3d=rainfall_3d,
            rainfall_7d=rainfall_7d,
            climatological_baseline_mm=round(float(db_rainfall), 1) if db_rainfall else None,
        ),
        temporal_forecast=temporal_curve,
        features={
            k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
            for k, v in base_features.items()
        },
    )


@app.post("/api/predict-temporal", response_model=List[TemporalPoint])
async def predict_temporal(payload: PredictRequest):
    """
    Dedicated endpoint returning strictly the temporal prediction curve array.
    """
    result = await predict_risk(payload)
    return result.temporal_forecast


@app.post("/api/report-incident", response_model=ReportResponse)
async def report_incident(payload: ReportRequest):
    engine = app_state["engine"]

    insert_sql = text("""
        INSERT INTO incident_reports (latitude, longitude, description, severity)
        VALUES (:lat, :lon, :desc, :sev)
        RETURNING id;
    """)
    try:
        with engine.begin() as conn:
            result = conn.execute(insert_sql, {
                "lat": payload.latitude,
                "lon": payload.longitude,
                "desc": payload.description,
                "sev": payload.severity,
            })
            new_id = result.fetchone()[0]
    except SQLAlchemyError as exc:
        log.error("Incident insert failed: %s", exc)
        raise HTTPException(status_code=503, detail="Failed to save incident report.")

    return ReportResponse(status="success", id=new_id)


@app.get("/health", tags=["Health"])
async def health():
    return {
        "status": "ok",
        "model": app_state.get("best_model", "Loaded"),
        "features_count": len(app_state.get("feature_names", [])),
        "features": app_state.get("feature_names", []),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
