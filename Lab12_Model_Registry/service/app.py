import json
from pathlib import Path
from typing import List
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
BEST_MODEL_PATH = BASE_DIR / "current_best.json"

app = FastAPI(title="M12 Dynamic Model Serving API")

# Simple in-memory cache to avoid reloading from disk on every single request
_model_cache = {"version": None, "model": None, "metadata": None}


class PredictionRequest(BaseModel):
    features: List[float]


def get_active_model():
    if not BEST_MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="No promoted model found. Run the promotion script first.",
        )

    with open(BEST_MODEL_PATH, "r") as f:
        best_meta = json.load(f)

    # Reload model only if the promoted version changed
    if _model_cache["version"] != best_meta["version"]:
        full_model_path = BASE_DIR / best_meta["model_path"]
        if not full_model_path.exists():
            raise HTTPException(
                status_code=500, detail=f"Model artifact missing at {full_model_path}"
            )

        _model_cache["model"] = joblib.load(full_model_path)
        _model_cache["version"] = best_meta["version"]
        _model_cache["metadata"] = best_meta

    return _model_cache["model"], _model_cache["metadata"]


@app.get("/health")
def health_check():
    _, metadata = get_active_model()
    return {"status": "healthy", "active_model": metadata}


@app.post("/predict")
def predict(request: PredictionRequest):
    if len(request.features) != 4:
        raise HTTPException(
            status_code=400, detail="Expected exactly 4 numerical features."
        )

    model, metadata = get_active_model()
    prediction = model.predict([request.features])[0]

    return {
        "model_version": metadata["version"],
        "prediction": int(prediction),
    }