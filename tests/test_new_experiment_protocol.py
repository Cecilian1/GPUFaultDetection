import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from gpufault.analysis.analyze_dynamic_inputs import read_dynamic, spearman
from gpufault.data.opcode_features import OpcodeFeaturePreprocessor
from gpufault.training.run_feature_robustness import FOLDS, jobs


class ExperimentProtocolTests(unittest.TestCase):
    def test_each_training_input_is_held_out_once_without_overlap(self):
        inputs = np.array([f"2mm_{i}" for i in range(1, 13)])
        features = pd.DataFrame({"row": range(12)})
        labels = np.array([i % 3 for i in range(12)])
        validation = pd.DataFrame({"row": range(3)})
        held = []
        for stage, fold, fit_x, fit_y, eval_x, eval_y, groups in jobs(
            "2mm", features, labels, inputs, validation, np.array([0, 1, 2]),
            np.array(["2mm_13", "2mm_14", "2mm_15"]),
        ):
            if stage == "validation":
                self.assertEqual(len(fit_x), 12)
                self.assertEqual(set(groups), {"2mm_13", "2mm_14", "2mm_15"})
                continue
            self.assertEqual(len(fit_x), 9)
            self.assertEqual(len(eval_x), 3)
            self.assertEqual(set(groups), {f"2mm_{n}" for n in FOLDS[fold - 1]})
            self.assertFalse(set(groups) & set(inputs[~np.isin(inputs, groups)]))
            held.extend(groups)
        self.assertEqual(set(held), set(inputs))
        self.assertEqual(len(held), len(inputs))

    def test_opcode_without_site_keeps_opcode_and_other_features(self):
        frame = pd.DataFrame({
            "kernel_name": ["kernel", "kernel"],
            "instruction_site": ["kernel|0x0", "kernel|0x10"],
            "kernel_index": [0, 0], "instID": [1, 2], "regNo": [1, 2],
            "fip_pos": [0, 31], "flip_0_to_1": [1, 0],
            "blockID": [0, 0], "blockTID": [0, 1],
        })
        mapping = {("kernel", "0x0"): "FFMA", ("kernel", "0x10"): "LDG.E.SYS"}
        with_site = OpcodeFeaturePreprocessor(mapping).fit(frame)
        without_site = OpcodeFeaturePreprocessor(mapping, include_instruction_site=False).fit(frame)
        names = without_site.feature_names()
        self.assertFalse(any(name.startswith("instruction_site_") for name in names))
        self.assertTrue(any(name.startswith("opcode_") for name in names))
        self.assertTrue(any(name.startswith("kernel_name_") for name in names))
        self.assertLess(without_site.transform(frame).shape[1], with_site.transform(frame).shape[1])

    def test_dynamic_counts_require_complete_unambiguous_mapping(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            instruction = root / "pc_extraction.txt"
            instruction.write_text("kernel_name:kernel\n0x0\tFFMA R1, R2, R3\t0\n", encoding="utf-8")
            counts = root / "inputs_di_count.csv"
            counts.write_text("input,kernel,kernel-0x0\np_1,1,10\n", encoding="utf-8")
            values, sites, kernels, rows = read_dynamic("p", counts, instruction, ["p_1"])
            self.assertEqual(int(values.loc["p_1", "kernel-0x0"]), 10)
            self.assertEqual(sites["kernel-0x0"], ("kernel", "0x0"))
            self.assertEqual(kernels, ["kernel"])
            self.assertEqual(rows, 1)
            counts.write_text("input,kernel,kernel-0x10\np_1,1,10\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_dynamic("p", counts, instruction, ["p_1"])

    def test_constant_descriptive_correlation_is_missing(self):
        self.assertIsNone(spearman([1, 1, 1, 1], [0.1, 0.2, 0.3, 0.4]))


if __name__ == "__main__":
    unittest.main()
