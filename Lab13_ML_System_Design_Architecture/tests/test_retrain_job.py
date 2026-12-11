import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipelines import retrain_job


class RetrainJobTests(unittest.TestCase):
    def test_trains_one_next_version_and_ignores_incomplete_models(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            models_dir = root / "models"
            models_dir.mkdir()
            for version, accuracy in (("v2", 0.9), ("v10", 0.8)):
                version_dir = models_dir / version
                version_dir.mkdir()
                (version_dir / "model.pkl").write_bytes(b"model")
                (version_dir / "metrics.json").write_text(
                    json.dumps({"accuracy": accuracy}),
                    encoding="utf-8",
                )
            incomplete_dir = models_dir / "v12"
            incomplete_dir.mkdir()
            (incomplete_dir / "metrics.json").write_text(
                json.dumps({"accuracy": 1.0}),
                encoding="utf-8",
            )
            (models_dir / "vbroken").mkdir()

            def train_candidate(version):
                version_dir = models_dir / version
                version_dir.mkdir()
                (version_dir / "model.pkl").write_bytes(b"model")
                (version_dir / "metrics.json").write_text(
                    json.dumps({"accuracy": 0.7}),
                    encoding="utf-8",
                )

            with (
                patch.object(retrain_job, "MODELS_DIR", models_dir),
                patch.object(retrain_job, "ROOT_DIR", root),
                patch.object(retrain_job, "REGISTRY_PATH", root / "registry.json"),
                patch.object(
                    retrain_job,
                    "CURRENT_BEST_PATH",
                    root / "current_best.json",
                ),
                patch.object(
                    retrain_job,
                    "run_training",
                    side_effect=train_candidate,
                ) as train,
            ):
                retrain_job.main()

            train.assert_called_once_with(version="v13")
            registry = json.loads((root / "registry.json").read_text(encoding="utf-8"))
            self.assertEqual(set(registry), {"v2", "v10", "v13"})
            self.assertEqual(registry["v13"]["path"], "models/v13/model.pkl")
            current_best = json.loads(
                (root / "current_best.json").read_text(encoding="utf-8")
            )
            self.assertEqual(current_best["version"], "v2")


if __name__ == "__main__":
    unittest.main()
