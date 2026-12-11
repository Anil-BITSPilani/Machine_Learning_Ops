from datetime import datetime, timezone
import json
import re
from pathlib import Path

# Running this file directly needs the repository root on sys.path.
import sys

ROOT_DIR = Path(__file__).parent.parent.resolve()
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipelines.train_pipeline import main as run_training

# Define paths
MODELS_DIR = ROOT_DIR / "models"
REGISTRY_PATH = ROOT_DIR / "registry.json"
CURRENT_BEST_PATH = ROOT_DIR / "current_best.json"
VERSION_PATTERN = re.compile(r"v(\d+)\Z")


def build_registry():
    print("--- Building Model Registry ---")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    version_dirs = sorted(
        [
            p for p in MODELS_DIR.iterdir()
            if p.is_dir()
            and VERSION_PATTERN.fullmatch(p.name)
            and (p / "model.pkl").is_file()
            and (p / "metrics.json").is_file()
        ],
        key=lambda p: int(p.name[1:]),
    )
    registry = {}
    for v_dir in version_dirs:
        model_path = v_dir / "model.pkl"
        with (v_dir / "metrics.json").open(encoding="utf-8") as f:
            metrics = json.load(f)
        registry[v_dir.name] = {
            "path": model_path.relative_to(ROOT_DIR).as_posix(),
            "metrics": metrics,
            "created_at": datetime.fromtimestamp(
                model_path.stat().st_mtime,
                timezone.utc,
            ).isoformat(),
        }
    with REGISTRY_PATH.open("w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
    return registry


def promote_best_model(registry):
    print("--- Promoting Best Model ---")
    if not registry:
        raise RuntimeError("No trained models are available for promotion")
    best_version = max(registry, key=lambda v: registry[v]["metrics"].get("accuracy", 0))
    best_info = registry[best_version]
    current_best = {
        "version": best_version,
        "path": best_info["path"],
        "promoted_at": datetime.now(timezone.utc).isoformat(),
        **best_info["metrics"],
    }
    with CURRENT_BEST_PATH.open("w", encoding="utf-8") as f:
        json.dump(current_best, f, indent=2)
    print(f"Promoted {best_version} as current best.")


def main():
    print("====== Starting Retraining & Promotion Job ======")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    version_numbers = [
        int(match.group(1))
        for path in MODELS_DIR.iterdir()
        if path.is_dir()
        if (match := VERSION_PATTERN.fullmatch(path.name))
    ]
    latest_version_num = max(version_numbers, default=0)
    new_version = f"v{latest_version_num + 1}"
    run_training(version=new_version)

    registry = build_registry()
    promote_best_model(registry)
    print("====== Job Finished ======")

if __name__ == "__main__":
    main()
