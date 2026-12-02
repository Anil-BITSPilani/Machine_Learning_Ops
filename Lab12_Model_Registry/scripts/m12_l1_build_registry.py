import json
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
REGISTRY_PATH = BASE_DIR / "registry.json"


def build_registry():
    registry = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "models": [],
    }

    if not MODELS_DIR.exists():
        print("Models directory not found. Run setup_models.py first.")
        return

    for version_dir in sorted(MODELS_DIR.iterdir()):
        if version_dir.is_dir():
            metrics_file = version_dir / "metrics.json"
            model_file = version_dir / "model.joblib"

            if metrics_file.exists() and model_file.exists():
                with open(metrics_file, "r") as f:
                    metrics_data = json.load(f)

                entry = {
                    "version": version_dir.name,
                    "model_path": str(model_file.relative_to(BASE_DIR)),
                    "metrics": metrics_data,
                    "status": "registered",
                }
                registry["models"].append(entry)

    with open(REGISTRY_PATH, "w") as f:
        json.dump(registry, f, indent=4)

    print(f"Registry built with {len(registry['models'])} models at {REGISTRY_PATH}")


if __name__ == "__main__":
    build_registry()