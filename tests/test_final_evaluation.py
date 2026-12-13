import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier

from gpufault.data.classical_features import ClassicalFeaturePreprocessor, prepare_rows
from gpufault.evaluation.evaluate_frozen_baselines import evaluate_program
from gpufault.training.train_classical_baselines import evaluate, evaluate_confusion, file_sha256


def row(input_id, label, inst_id):
    return {"input": input_id, "kernel_name": "kernel(int)", "kernel_index": "0",
            "instID": str(inst_id), "regNo": "1", "fip_pos": "2", "pcOffset": "0x10",
            "fip_tp": "01", "blockID": "0", "blockTID": "1", "inject_result": str(label)}


class FinalEvaluationTests(unittest.TestCase):
    def test_chunked_predictions_and_metrics_match_full_batch(self):
        train = pd.DataFrame([row("demo_1", i % 3, i) for i in range(12)]).astype("string")
        test = pd.DataFrame([row(f"demo_{16 + i // 3}", i % 3, i + 20) for i in range(6)]).astype("string")
        train_x, train_y, _ = prepare_rows(train, "train", "demo", {1})
        processor = ClassicalFeaturePreprocessor().fit(train_x)
        model = DecisionTreeClassifier(random_state=42).fit(processor.transform(train_x), train_y)
        full_x, full_y, _ = prepare_rows(test, "test", "demo", {16, 17})
        full_pred = model.predict(processor.transform(full_x))
        total = np.zeros((3, 3), dtype=np.int64)
        for chunk in (test.iloc[:2], test.iloc[2:5], test.iloc[5:]):
            x, y, _ = prepare_rows(chunk, "test", "demo", {16, 17})
            total += confusion_matrix(y, model.predict(processor.transform(x)), labels=[0, 1, 2])
        self.assertEqual(total.tolist(), confusion_matrix(full_y, full_pred, labels=[0, 1, 2]).tolist())
        self.assertEqual(evaluate_confusion(total), evaluate(full_y, full_pred))

    def test_completed_test_rejects_changed_model_hash(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            root = Path(tmp)
            test_path = root / "test.csv"
            test_path.write_text("placeholder\n", encoding="utf-8")
            config_path = root / "split.json"
            config_path.write_text("{}", encoding="utf-8")
            output = root / "output" / "demo"
            output.mkdir(parents=True)
            (output / "run_state.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
            (output / "test_metrics.json").write_text(json.dumps({
                "test_sha256": file_sha256(test_path), "model_sha256": "old",
                "input_split_config_sha256": file_sha256(config_path),
            }), encoding="utf-8")
            config = {"_path": str(config_path), "splits": {"test": {"input_numbers": [16]}}}
            audit = {"programs": {"demo": {"splits": {"test": {
                "rows": 1, "output_sha256": file_sha256(test_path),
            }}}}}
            with self.assertRaisesRegex(ValueError, "completed test differs"):
                evaluate_program("demo", {"model_sha256": "new"}, config, test_path,
                                 audit, root, root / "output", 2)


if __name__ == "__main__":
    unittest.main()
