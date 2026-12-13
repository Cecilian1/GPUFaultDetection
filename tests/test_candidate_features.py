import unittest
import numpy as np

from gpufault.data.candidate_features import (execution_scale, fit_scale, propagation_statistics,
                                       instruction_categories, validate_bits, CATEGORIES)


class CandidateFeatureTests(unittest.TestCase):
    def test_scale_only_training_inputs_and_preserves_absolute_size(self):
        counts = np.arange(1, 16, dtype=np.int64)[:, None]*np.array([[10, 20, 30]])
        values, audit = execution_scale(counts)
        self.assertNotEqual(values[0, 0], values[1, 0])
        changed = counts.copy(); changed[12:] *= 1000
        again, audit_again = execution_scale(changed)
        np.testing.assert_array_equal(values[:12], again[:12])
        self.assertEqual(audit['mean'], audit_again['mean'])
        self.assertEqual(audit['scale'], audit_again['scale'])
        self.assertEqual(audit['total_counts'][0], 60)
        self.assertEqual(audit['fit_rows'], 12)

    def test_constant_scale_uses_one_without_suppressing_unseen_difference(self):
        counts = np.ones((15, 3), dtype=np.int64)
        counts[12] *= 2
        values, audit = execution_scale(counts)
        self.assertEqual(audit['scale'], [1.])
        np.testing.assert_array_equal(values[:12], 0)
        self.assertGreater(values[12, 0], 0)

    def test_scaling_uses_training_fault_frequency_for_static_features(self):
        raw = np.array([[0., 3.], [6., 3.], [1000., 9.]])
        values, audit = fit_scale(raw, [0, 0, 1])
        self.assertEqual(audit['mean'], [2., 3.])
        self.assertEqual(audit['scale'][1], 1.)
        np.testing.assert_allclose(values[[0, 0, 1]].mean(0), 0, atol=1e-6)

    def test_closure_cycles_excludes_target_and_counts_exact_opcodes(self):
        nodes = [{'op': op, 'defs': defs} for op, defs in
                 [('MOV', []), ('LDG', []), ('STG', []), ('LDS', []), ('STS', []),
                  ('ISETP', ['P0']), ('LDGSTS', []), ('NOP', [])]]
        rdg = np.array([[0, 1, 2, 3, 4, 5, 6, 2], [1, 2, 3, 4, 5, 6, 0, 2]])
        raw, audit = propagation_statistics(nodes, rdg)
        np.testing.assert_array_equal(raw[0], [6, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(raw[1], [6, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(raw[7], 0)
        self.assertEqual(audit['unclassified_memory_opcodes'], {'LDGSTS': 1})

    def test_overwritten_register_only_follows_existing_rdg(self):
        nodes = [{'op': 'MOV', 'defs': ['R0']}, {'op': 'LDG', 'defs': ['R0']},
                 {'op': 'STG', 'defs': []}]
        # Source 0 has no dependency after a kill; do not manufacture 0->1/2.
        raw, _ = propagation_statistics(nodes, np.array([[1], [2]]))
        self.assertEqual(raw[0].sum(), 0)
        self.assertEqual(raw[1, 2], 1)

    def test_unknown_opcode_and_bit_boundaries(self):
        ids, audit = instruction_categories([{'op': 'FFMA'}, {'op': 'NOP'}, {'op': 'FUTURE_OP'}])
        np.testing.assert_array_equal(ids, [1, 9, 9])
        self.assertEqual(len(CATEGORIES), 10)
        self.assertEqual(audit['unknown_opcodes'], {'FUTURE_OP': 1})
        np.testing.assert_array_equal(validate_bits([0., 31.]), [0, 31])
        for bad in ([-1], [32], [.5], [np.nan]):
            with self.assertRaises(ValueError):
                validate_bits(bad)

    def test_empty_edges_are_valid_and_invalid_edges_fail(self):
        raw, _ = propagation_statistics([{'op': 'NOP'}], np.empty((2, 0), dtype=np.int64))
        np.testing.assert_array_equal(raw, np.zeros((1, 6)))
        with self.assertRaises(ValueError):
            propagation_statistics([{'op': 'NOP'}], np.array([[0], [1]]))


if __name__ == '__main__':
    unittest.main()
