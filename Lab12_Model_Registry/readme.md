# M12 Model Registry Lab: Multi-Model Serving

This repository contains the lab materials for Module 12, covering the fundamentals of building a simple, file-based model registry and wiring it to a FastAPI service for dynamic, multi-model serving.

## Learning Objectives

By completing this lab, you will learn how to:
- Structure versioned machine learning model artifacts and metadata on disk.
- Build a centralized, file-based model registry (`registry.json`) to track trained models.
- Automate model promotion using evaluation metrics via a deployment pointer (`current_best.json`).
- Serve models dynamically in FastAPI with hot-reloading so updates require zero server downtime.

## Repository Structure

```text
Lab_12/
├── models/                         # Holds versioned model folders (v1, v2, etc.)
│   ├── v1/
│   │   ├── model.joblib            # Serialized scikit-learn model (v1)
│   │   └── metrics.json            # Evaluation metrics and hyperparameters (v1)
│   └── v2/
│       ├── model.joblib            # Serialized scikit-learn model (v2)
│       └── metrics.json            # Evaluation metrics and hyperparameters (v2)
├── service/
│   └── app.py                      # FastAPI service that loads from current_best.json
├── scripts/
│   ├── setup_models.py             # Creates dummy versioned models
│   ├── m12_l1_build_registry.py    # Lab 1: Builds the registry.json file
│   └── m12_l2_promote_best_model.py # Lab 2: Promotes the best model
├── registry.json                   # The model registry (created by Lab 1)
├── current_best.json               # The promoted model pointer (created by Lab 2)
├── README.md                       # This file
└── requirements.txt                # Python dependencies
```

## Getting Started

### 1. Install Dependencies

From the root `Lab_12/` directory, install the required Python packages (using a virtual environment is recommended):

```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Setup Versioned Models

Generate the initial dummy models (`v1` and `v2`) along with their evaluation metrics:

```bash
cd scripts
python setup_models.py
```

This creates `models/v1/` and `models/v2/` with model artifacts and metrics (`v1` is intentionally underfitted while `v2` achieves higher accuracy).

### 3. Lab 1: Build the Model Registry

Scan the `models/` directory and compile all available model versions and metrics into a central registry:

```bash
python m12_l1_build_registry.py
```

This generates `registry.json` in the `Lab_12/` root directory containing metadata, file paths, and registration status for every model version.

### 4. Lab 2: Promote the Best Model

Evaluate the registered models in `registry.json` and promote the top-performing model based on accuracy:

```bash
python m12_l2_promote_best_model.py
```

This creates `current_best.json` in the `Lab_12/` root directory, acting as the active deployment pointer for the serving layer.

### 5. Start the FastAPI Serving Service

Return to the root `Lab_12/` directory and launch the API server:

```bash
cd ..
uvicorn service.app:app --reload
```

The service dynamically inspects `current_best.json` and caches the loaded model in memory. Whenever `current_best.json` is updated to point to a different version, the service automatically hot-reloads the new artifact on the next request without restarting.

## API Reference

Once the server is running, interactive Swagger UI documentation is available at `http://127.0.0.1:8000/docs`.

### `GET /health`
Checks service availability and displays metadata for the currently active model.

**Example Request:**
```bash
curl -X GET "http://127.0.0.1:8000/health"
```

**Example Response:**
```json
{
  "status": "healthy",
  "active_model": {
    "promoted_at": "2026-12-02T05:28:00.000000+00:00",
    "version": "v2",
    "model_path": "models/v2/model.joblib",
    "accuracy": 0.91
  }
}
```

### `POST /predict`
Runs inference using the currently promoted model. Expects a JSON payload containing exactly 4 numerical features.

**Example Request:**
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"features": [0.5, -1.2, 0.3, 0.8]}'
```

**Example Response:**
```json
{
  "model_version": "v2",
  "prediction": 1
}
```

## Testing Dynamic Model Rollbacks & Promotions

To verify zero-downtime model switching while `uvicorn` is running:

1. Open `current_best.json` in your editor and manually change `"version"` to `"v1"` and `"model_path"` to `"models/v1/model.joblib"`.
2. Send another `POST /predict` or `GET /health` request—the response will immediately reflect `"model_version": "v1"`.
3. Re-run `python scripts/m12_l2_promote_best_model.py` to automatically restore `"v2"` as the active model.

## Troubleshooting

- **`503 Service Unavailable: No promoted model found`**: Ensure you ran `m12_l1_build_registry.py` followed by `m12_l2_promote_best_model.py` so `current_best.json` exists in `Lab_12/`.
- **`400 Bad Request: Expected exactly 4 numerical features`**: The dummy models are trained on 4 features; verify your JSON list has 4 floats/integers.
- **`ModuleNotFoundError: No module named 'service'`**: Make sure you run `uvicorn service.app:app --reload` from the root `Lab_12/` directory rather than inside `scripts/` or `service/`.
