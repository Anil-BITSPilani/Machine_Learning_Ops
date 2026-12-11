"""FastAPI service for the Iris model."""

import json
import pickle
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


ROOT_DIR = Path(__file__).parent.parent.parent.resolve()
CURRENT_BEST_PATH = ROOT_DIR / "current_best.json"
FEATURE_COLUMNS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "petal_length_width_ratio",
]


class PredictionRequest(BaseModel):
    sepal_length: float = Field(..., ge=0, allow_inf_nan=False)
    sepal_width: float = Field(..., ge=0, allow_inf_nan=False)
    petal_length: float = Field(..., ge=0, allow_inf_nan=False)
    petal_width: float = Field(..., gt=0, allow_inf_nan=False)


class PredictionResponse(BaseModel):
    species: str
    species_id: int
    model_version: str


app = FastAPI(
    title="Lab 13 MLOps Model Service",
    version="1.0.0",
    description="Serves the currently promoted Iris classifier.",
)


def load_model() -> tuple[object, dict]:
    if not CURRENT_BEST_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="No promoted model is available. Run pipelines/retrain_job.py first.",
        )
    catalog = json.loads(CURRENT_BEST_PATH.read_text(encoding="utf-8"))
    model_path = Path(catalog["path"])
    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path
    if not model_path.exists():
        raise HTTPException(status_code=503, detail="The promoted model file is missing.")
    with model_path.open("rb") as model_file:
        model = pickle.load(model_file)
    return model, catalog


@app.get("/health")
def health() -> dict:
    model_ready = CURRENT_BEST_PATH.exists()
    return {"status": "healthy" if model_ready else "degraded", "model_ready": model_ready}


@app.get("/model")
def model_info() -> dict:
    model, catalog = load_model()
    del model
    return catalog


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    model, catalog = load_model()
    petal_length_width_ratio = request.petal_length / request.petal_width
    features = pd.DataFrame(
        [[
            request.sepal_length,
            request.sepal_width,
            request.petal_length,
            request.petal_width,
            petal_length_width_ratio,
        ]],
        columns=FEATURE_COLUMNS,
    )
    species_id = int(model.predict(features)[0])
    species_names = ["setosa", "versicolor", "virginica"]
    if not 0 <= species_id < len(species_names):
        raise HTTPException(status_code=500, detail="Model returned an unknown species id")
    return PredictionResponse(
        species=species_names[species_id],
        species_id=species_id,
        model_version=catalog["version"],
    )