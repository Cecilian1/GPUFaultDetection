import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from gpufault.training.train_classical_baselines import (
    checkpoint_signature,
    evaluate,
    load_checkpoint,
    save_checkpoint,
)


class TrainingMetricsTests(unittest.TestCase):
    def test_missing_predicted_class_keeps_three_class_macro_denominator(self):
        result = evaluate([0, 1, 2], [0, 0, 2])
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 0 + 1) / 3)
        self.assertAlmostEqual(result["balanced_accuracy"], 2 / 3)
        self.assertEqual(result["per_class"]["SDC"]["recall"], 0)
        self.assertEqual(result["confusion_matrix"], [[1, 0, 0], [1, 0, 0], [0, 0, 1]])

    def test_checkpoint_reuses_only_matching_model_and_predictions(self):
        x = np.array([[0.0], [1.0], [2.0]], dtype=np.float32)
        y = np.array([0, 1, 2], dtype=np.int8)
        model = DecisionTreeClassifier(random_state=42).fit(x, y)
        expected = DecisionTreeClassifier(random_state=42)
        signature = checkpoint_signature("demo", "decision_tree", expected, False, "train", "validation", "features", 1)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            path = Path(tmp) / "decision_tree.joblib"
            save_checkpoint(path, signature, model, model.predict(x), 0.1)
            self.assertIsNotNone(load_checkpoint(path, signature, expected, x))
            self.assertIsNone(load_checkpoint(path, "stale", expected, x))
            self.assertFalse(path.with_name(path.name + ".tmp").exists())
            save_checkpoint(path, signature, model, np.zeros(3, dtype=np.int8), 0.1)
            self.assertIsNone(load_checkpoint(path, signature, expected, x))


if __name__ == "__main__":
    unittest.main()
