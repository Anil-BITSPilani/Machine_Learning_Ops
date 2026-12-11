import unittest
from unittest.mock import patch

from pydantic import ValidationError

from services.api import app


class PredictionTests(unittest.TestCase):
    def test_prediction_uses_training_feature_names(self):
        class RecordingModel:
            def predict(self, features):
                self.features = features
                return [0]

        model = RecordingModel()
        request = app.PredictionRequest(
            sepal_length=5.1,
            sepal_width=3.5,
            petal_length=1.4,
            petal_width=0.2,
        )
        with patch.object(app, "load_model", return_value=(model, {"version": "v1"})):
            response = app.predict(request)

        self.assertEqual(response.species, "setosa")
        self.assertEqual(list(model.features.columns), app.FEATURE_COLUMNS)
        self.assertAlmostEqual(
            model.features.iloc[0]["petal_length_width_ratio"],
            7.0,
        )

    def test_prediction_request_rejects_non_finite_measurements(self):
        with self.assertRaises(ValidationError):
            app.PredictionRequest(
                sepal_length=5.1,
                sepal_width=3.5,
                petal_length=1.4,
                petal_width=float("inf"),
            )


if __name__ == "__main__":
    unittest.main()
