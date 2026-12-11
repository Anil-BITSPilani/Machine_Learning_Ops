# M13 Capstone Lab: End-to-End MLOps Use Case

This lab demonstrates a complete, local MLOps flow:
data ingestion and feature engineering, model training and evaluation, model
registration and promotion, online inference, retraining, and CI validation.

The example uses the scikit-learn Iris dataset and a Random Forest classifier.
It is intentionally lightweight so the full lifecycle can run on a laptop.

## Repository Structure

```text
Lab13_ML_System_Design_Architecture/
├── data/
│   ├── raw/                     # Raw Iris CSV
│   └── processed/               # Features and metadata
├── features/
│   └── compute_features.py      # Feature pipeline
├── models/
│   └── v1/, v2/, ...            # Trained model artifacts
├── pipelines/
│   ├── train_pipeline.py        # Training and evaluation
│   └── retrain_job.py           # Candidate training and promotion
├── services/
│   └── api/
│       ├── app.py               # FastAPI model service
│       └── Dockerfile
├── .github/workflows/ci.yml     # CI validation
├── docs/architecture_diagram.png
├── registry.json                # Model catalog
├── current_best.json            # Promoted model pointer
├── requirements.txt
└── README.md
```

## Getting Started

Run all commands from the project root (`Lab13_ML_System_Design_Architecture`).
Python 3.11 or 3.12 is recommended.

### 1. Create and activate a virtual environment

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the project dependencies after activating the environment:

```bash
python -m pip install -r requirements.txt
```

### 2. Generate data and features

```bash
python features/compute_features.py
```

This creates `data/raw/iris.csv`, `data/processed/iris_features.csv`, and
`data/processed/metadata.json`.

### 3. Train, register, and promote a model

```bash
python pipelines/retrain_job.py
```

On a clean run, this creates `models/v1/model.pkl` and
`models/v1/metrics.json`, writes `registry.json`, and selects the best model in
`current_best.json`. Feature generation also runs automatically if the
processed dataset is missing.

To train another candidate later, run the job again:

```bash
python pipelines/retrain_job.py
```

Each run creates the next available model version (`v2`, `v3`, and so on)
without overwriting earlier versions. The registry stores model paths relative
to the project root, so moving the project does not invalidate those paths.

To train a model without updating the registry or promoted-model pointer, run
the training pipeline directly:

```bash
python pipelines/train_pipeline.py
```

### 4. Start the API

In a terminal with the virtual environment activated, run:

```bash
python -m uvicorn services.api.app:app --host 127.0.0.1 --port 8000 --reload
```

Keep this terminal open while using the API. Open
<http://127.0.0.1:8000/docs> for interactive API documentation. If port 8000
is already in use, stop the other server with Ctrl+C or choose a different
port in the command.

The main endpoints are:

- `GET /health` reports whether a promoted-model pointer is present.
- `GET /model` returns metadata for the promoted model.
- `POST /predict` classifies one Iris observation.

From a second terminal, check the service and promoted model:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/model
```

Send a sample prediction:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```

Expected response:

```json
{
  "species": "setosa",
  "species_id": 0,
  "model_version": "v1"
}
```

If you change API code, stop and restart Uvicorn so it loads the current code
and environment.

### 5. Run the tests

From the project root, with the virtual environment activated:

```bash
python -m unittest discover -s tests -v
```

### Run with Docker (optional)

```bash
docker build -t mlops-capstone-api -f services/api/Dockerfile .
docker run --rm -p 8000:8000 mlops-capstone-api
```

The Docker build installs dependencies, generates features, and trains and
promotes the initial model before starting Uvicorn. Open
<http://localhost:8000/docs> after the container starts.

## MLOps Lifecycle

1. **Data/M10:** feature generation writes raw and processed datasets.
2. **Features/M9:** `compute_features.py` creates derived petal features.
3. **Training/M4/M6:** `train_pipeline.py` splits, trains, evaluates, and saves a
   versioned model.
4. **Registry/M12:** `retrain_job.py` records candidate metrics and promotes the
   highest-accuracy model.
5. **Serving/M1-M3/M7-M8:** FastAPI and Docker load `current_best.json` at
   request time.
6. **CI/M4:** GitHub Actions validates dependencies, data generation, training,
   promotion, and Python syntax.

Monitoring boundaries are represented by the architecture diagram:

- model accuracy, macro F1, and data drift
- serving latency and error rate
- alerts that trigger a retraining candidate

These are design interfaces for the capstone. Extend the lab with a real metrics
store and scheduled job runner for production use.
