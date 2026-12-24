import importlib
import math
import unittest
from contextlib import redirect_stdout
from io import StringIO

from src.climcasting import processing
from src.climcasting.model import ClimCastingModel
from src.climcasting.processing import DataProcessor


class DataProcessorTests(unittest.TestCase):
    def test_load_data_separates_features_and_rain_amount(self):
        features, target = DataProcessor().load_data()

        self.assertNotIn("time", features.columns)
        self.assertNotIn("rain_sum", features.columns)
        self.assertEqual(target.name, "rain_sum")
        self.assertEqual(len(features), len(target))

    def test_importing_processing_has_no_output(self):
        output = StringIO()
        with redirect_stdout(output):
            importlib.reload(processing)

        self.assertEqual(output.getvalue(), "")


class ClimCastingModelTests(unittest.TestCase):
    def test_prepare_data_assigns_all_train_and_test_splits(self):
        model = ClimCastingModel()
        X_train, X_test, y_train, y_test = model.prepare_data()

        self.assertIs(model.y_train, y_train)
        self.assertIs(model.y_test, y_test)
        self.assertEqual(len(X_train), len(y_train))
        self.assertEqual(len(X_test), len(y_test))
        self.assertEqual(len(X_train) + len(X_test), len(model.X))
        self.assertEqual(set(model.y.unique()), {0, 1})
        self.assertEqual(model.y.name, "is_raining")
        self.assertNotIn("dry_days", model.X.columns)

    def test_classifier_trains_and_predicts_rain_status(self):
        model = ClimCastingModel()
        model.prepare_data()
        model.train_model()
        predictions = model.predict()
        probabilities = model.predict_proba()

        self.assertEqual(len(predictions), len(model.y_test))
        self.assertTrue(set(predictions).issubset({0, 1}))
        self.assertEqual(probabilities.shape, (len(model.y_test), 2))
        for probability_row in probabilities:
            self.assertTrue(
                all(math.isfinite(float(value)) for value in probability_row)
            )
            self.assertAlmostEqual(float(probability_row.sum()), 1.0)


if __name__ == "__main__":
    unittest.main()
