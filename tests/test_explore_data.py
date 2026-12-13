import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("explore", Path(__file__).resolve().parents[1] / "gpufault/analysis/explore_data.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class AuditTests(unittest.TestCase):
    def test_wilson_extremes(self):
        self.assertAlmostEqual(module.wilson(0, 10)[0], 0)
        self.assertAlmostEqual(module.wilson(10, 10)[1], 1)
        self.assertAlmostEqual(module.wilson(5, 10)[0], 0.23659309)

    def test_audit_preserves_due_and_detects_overlap(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            root = Path(tmp)
            row = {key: "0" for key in module.REQUIRED}
            row.update(input="A", kernel_name="kernel", inject_result="2")
            for name, rows in [("dataset_train.csv", [row, row]), ("dataset_test_cleaned.csv", [row])]:
                with (root / name).open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=sorted(module.REQUIRED))
                    w.writeheader()
                    w.writerows(rows)
            summary, audit = module.analyze(root, include_final_test=True)
            self.assertEqual(audit["files"]["dataset_train.csv"]["duplicate_record_excess"], 1)
            self.assertEqual(next(iter(audit["overlaps"].values()))["shared_records"], 1)
            self.assertEqual(sum(r["count"] for r in summary if r["label"] == "DUE"), 3)


if __name__ == "__main__":
    unittest.main()
