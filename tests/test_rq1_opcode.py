import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from gpufault.data.audit_instruction_mapping import read_instructions
from gpufault.analysis.analyze_input_sensitivity import entropy
from gpufault.data.opcode_features import OpcodeFeaturePreprocessor


def features(sites):
    n = len(sites)
    return pd.DataFrame({
        "kernel_name": ["k"] * n, "instruction_site": [f"k|{site}" for site in sites],
        "kernel_index": [0] * n, "instID": list(range(1, n + 1)),
        "regNo": [1] * n, "fip_pos": [3] * n,
        "flip_0_to_1": [1] * n, "blockID": [0] * n, "blockTID": [1] * n,
    })


class OpcodeAndRq1Checks(unittest.TestCase):
    def test_predicated_opcode_mapping_and_conflict(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pc_extraction.txt"
            path.write_text("kernel_name: k\n0x0\t@!P0 LDG.E.SYS R1, [R2] ;\t5\n"
                            "0x10\tFFMA R1, R2, R3, R4 ;\t7\n", encoding="utf-8")
            self.assertEqual(read_instructions(path), {("k", "0x0"): "LDG.E.SYS", ("k", "0x10"): "FFMA"})
            path.write_text(path.read_text(encoding="utf-8") + "0x0\tMOV R1, R2 ;\t5\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "conflicting opcode"):
                read_instructions(path)

    def test_validation_only_opcode_does_not_expand_training_vocabulary(self):
        processor = OpcodeFeaturePreprocessor({("k", "0x0"): "LDG.E.SYS", ("k", "0x10"): "FFMA"})
        train = features(["0x0", "0x0"])
        validation = features(["0x10"])
        processor.fit(train)
        before_mean = processor.scaler.mean_.copy()
        width = processor.transform(train).shape[1]
        self.assertEqual(processor.transform(validation).shape[1], width)
        self.assertEqual(processor.unseen_counts(validation)["opcode"], 1)
        np.testing.assert_array_equal(processor.scaler.mean_, before_mean)
        self.assertNotIn("FFMA", set(processor.encoder.categories_[-1]))

    def test_entropy_distinguishes_purity_from_mixture(self):
        self.assertAlmostEqual(float(entropy([10, 0, 0])), 0)
        self.assertAlmostEqual(float(entropy([10, 10, 10])), np.log2(3))
        # Two different pure labels have the same entropy, hence majority
        # consistency must be reported separately.
        self.assertEqual(float(entropy([10, 0, 0])), float(entropy([0, 10, 0])))


if __name__ == "__main__":
    unittest.main()
