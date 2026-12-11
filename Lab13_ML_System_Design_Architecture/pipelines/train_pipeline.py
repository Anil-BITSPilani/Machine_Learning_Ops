"""Train an Iris classifier and register it in the local model catalog."""

import json
import pickle
import re
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).parent.parent.resolve()
MODELS_DIR = ROOT_DIR / "models"
PROCESSED_PATH = ROOT_DIR / "data" / "processed" / "iris_features.csv"
REGISTRY_PATH = ROOT_DIR / "registry.json"
CURRENT_BEST_PATH = ROOT_DIR / "current_best.json"

FEATURE_COLUMNS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "petal_length_width_ratio",
]
TARGET_COLUMN = "species"
VERSION_PATTERN = re.compile(r"v\d+\Z")


def main(version: str = "v1") -> dict:
    if not VERSION_PATTERN.fullmatch(version):
        raise ValueError("Model version must use the format 'v<number>'")

    if not PROCESSED_PATH.exists():
        from features.compute_features import main as compute_features

        compute_features()

    frame = pd.read_csv(PROCESSED_PATH)
    X = frame[FEATURE_COLUMNS]
    y = frame[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        random_state=42,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
    }

    version_dir = MODELS_DIR / version
    version_dir.mkdir(parents=True, exist_ok=True)
    model_path = version_dir / "model.pkl"
    with model_path.open("wb") as model_file:
        pickle.dump(model, model_file)
    (version_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(f"Trained {version}: accuracy={metrics['accuracy']:.4f}, "
          f"macro_f1={metrics['macro_f1']:.4f}")
    return {"version": version, "path": str(model_path), "metrics": metrics}