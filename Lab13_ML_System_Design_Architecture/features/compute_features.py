"""Create raw and processed feature datasets for the lab."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris


ROOT_DIR = Path(__file__).parent.parent.resolve()
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

FEATURE_COLUMNS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]
TARGET_COLUMN = "species"


def main() -> dict:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    iris = load_iris()
    feature_frame = pd.DataFrame(iris.data, columns=FEATURE_COLUMNS)
    feature_frame[TARGET_COLUMN] = iris.target

    raw_path = RAW_DIR / "iris.csv"
    processed_path = PROCESSED_DIR / "iris_features.csv"
    feature_frame.to_csv(raw_path, index=False)

    # A small, deterministic feature engineering step: add a derived ratio and
    # replace any invalid values so both training and serving use valid numbers.
    processed = feature_frame.copy()
    processed["petal_length_width_ratio"] = np.divide(
        processed["petal_length"],
        processed["petal_width"].replace(0, np.nan),
    )
    processed["petal_length_width_ratio"] = processed[
        "petal_length_width_ratio"
    ].fillna(0.0)
    processed = processed.replace([np.inf, -np.inf], 0.0)
    processed.to_csv(processed_path, index=False)

    metadata = {
        "raw_path": str(raw_path),
        "processed_path": str(processed_path),
        "feature_columns": FEATURE_COLUMNS + ["petal_length_width_ratio"],
        "target_column": TARGET_COLUMN,
        "rows": len(processed),
    }
    metadata_path = PROCESSED_DIR / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Created raw data: {raw_path}")
    print(f"Created processed data: {processed_path}")
    print(f"Rows: {len(processed)}")
    return metadata


if __name__ == "__main__":
    main()