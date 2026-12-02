import json
from pathlib import Path
import joblib
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Define paths relative to the scripts/ folder
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


def create_dummy_data():
    X, y = make_classification(
        n_samples=500, n_features=4, n_informative=3, n_redundant=0, random_state=42
    )
    return train_test_split(X, y, test_size=0.2, random_state=42)


def train_and_save(version: str, n_estimators: int, max_depth: int):
    X_train, X_test, y_train, y_test = create_dummy_data()

    clf = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=42
    )
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    acc = round(float(accuracy_score(y_test, preds)), 4)

    # Create version directory
    version_dir = MODELS_DIR / version
    version_dir.mkdir(parents=True, exist_ok=True)

    # Save model artifact
    model_path = version_dir / "model.joblib"
    joblib.dump(clf, model_path)

    # Save metrics and metadata
    metrics = {
        "version": version,
        "algorithm": "RandomForestClassifier",
        "accuracy": acc,
        "params": {"n_estimators": n_estimators, "max_depth": max_depth},
    }
    metrics_path = version_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"Created {version} -> Accuracy: {acc} | Saved to {version_dir}")


if __name__ == "__main__":
    # v1: Underfitted model
    train_and_save(version="v1", n_estimators=5, max_depth=2)
    # v2: Better performing model
    train_and_save(version="v2", n_estimators=50, max_depth=5)