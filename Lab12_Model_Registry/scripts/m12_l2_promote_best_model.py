import json
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REGISTRY_PATH = BASE_DIR / "registry.json"
BEST_MODEL_PATH = BASE_DIR / "current_best.json"


def promote_best_model():
    if not REGISTRY_PATH.exists():
        print("registry.json not found. Run m12_l1_build_registry.py first.")
        return

    with open(REGISTRY_PATH, "r") as f:
        registry = json.load(f)

    models = registry.get("models", [])
    if not models:
        print("No models found in registry.")
        return

    # Find model with highest accuracy
    best_model = max(models, key=lambda m: m["metrics"].get("accuracy", 0.0))

    promoted_data = {
        "promoted_at": datetime.now(timezone.utc).isoformat(),
        "version": best_model["version"],
        "model_path": best_model["model_path"],
        "accuracy": best_model["metrics"]["accuracy"],
    }

    with open(BEST_MODEL_PATH, "w") as f:
        json.dump(promoted_data, f, indent=4)

    print(
        f"Promoted {best_model['version']} (Accuracy: {promoted_data['accuracy']}) to {BEST_MODEL_PATH}"
    )


if __name__ == "__main__":
    promote_best_model()