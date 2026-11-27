import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.classical_features import (  # noqa: E402
    SOURCE_COLUMNS,
    ClassicalFeaturePreprocessor,
    load_split,
)


ROW = {
    "input": "demo_1",
    "kernel_name": "kernel(int)",
    "kernel_index": "1",
    "instID": "42",
    "regNo": "3",
    "fip_pos": "7",
    "pcOffset": "0x00A0",
    "fip_tp": "01",
    "blockID": "2",
    "blockTID": "8",
    "inject_result": "2",
}


class ClassicalFeatureTests(unittest.TestCase):
    def write_csv(self, path, rows, columns=SOURCE_COLUMNS):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    def test_validation_unknown_site_uses_train_only_state(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            root = Path(tmp)
            train_path, validation_path = root / "train.csv", root / "validation.csv"
            self.write_csv(train_path, [ROW])
            validation = {**ROW, "input": "demo_13", "pcOffset": "0xB0", "instID": "1000"}
            self.write_csv(validation_path, [validation])
            train, labels, _ = load_split(train_path, "demo", {1})
            val, val_labels, _ = load_split(validation_path, "demo", {13})
            self.assertEqual(labels.tolist(), [2])
            self.assertEqual(val_labels.tolist(), [2])
            self.assertEqual(train["instruction_site"].iloc[0], "kernel(int)|0xa0")

            preprocessor = ClassicalFeaturePreprocessor().fit(train)
            categories_before = [categories.copy() for categories in preprocessor.encoder.categories_]
            mean_before = preprocessor.scaler.mean_.copy()
            raw_train = preprocessor.transform(train)
            raw_val = preprocessor.transform(val)
            scaled_val = preprocessor.transform(val, scaled_numeric=True)
            self.assertEqual(raw_train.shape[1], raw_val.shape[1])
            self.assertEqual(raw_val.shape, scaled_val.shape)
            self.assertEqual(preprocessor.unseen_counts(val)["instruction_site"], 1)
            self.assertTrue(all(np.array_equal(a, b) for a, b in zip(categories_before, preprocessor.encoder.categories_)))
            np.testing.assert_array_equal(mean_before, preprocessor.scaler.mean_)
            self.assertFalse(any("inject_result" in name or "input_" in name for name in preprocessor.feature_names()))

    def test_bad_source_values_fail_clearly(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            path = Path(tmp) / "train.csv"
            cases = [
                ({"inject_result": "3"}, "invalid inject_result"),
                ({"fip_tp": "11"}, "invalid fip_tp"),
                ({"regNo": ""}, "empty values in regNo"),
            ]
            for change, error in cases:
                with self.subTest(change=change):
                    self.write_csv(path, [{**ROW, **change}])
                    with self.assertRaisesRegex(ValueError, error):
                        load_split(path, "demo", {1})
            columns = [name for name in SOURCE_COLUMNS if name != "pcOffset"]
            self.write_csv(path, [{name: ROW[name] for name in columns}], columns)
            with self.assertRaisesRegex(ValueError, "missing columns.*pcOffset"):
                load_split(path, "demo", {1})

    def test_numeric_text_alias_for_zero_to_one_direction(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            path = Path(tmp) / "test.csv"
            self.write_csv(path, [{**ROW, "fip_tp": "1"}])
            features, _, _ = load_split(path, "demo", {1})
            self.assertEqual(features["flip_0_to_1"].iloc[0], 1)


if __name__ == "__main__":
    unittest.main()
