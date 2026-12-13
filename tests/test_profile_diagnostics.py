"""Inference on synthetic graphs only; never execute real checkpoint diagnosis."""
import tempfile
from pathlib import Path
import unittest
from unittest import mock

import numpy as np
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'requires project .venv dependencies')
class ProfileDiagnosticTests(unittest.TestCase):
    def setUp(self):
        from gpufault.models.dual_flow_model import DualFlow, GraphBatches
        rng = np.random.default_rng(4)
        torch.manual_seed(3)
        self.config = {'hidden': 8, 'heads': 2, 'layers': 2, 'dropout': .2}
        self.arrays = {'embeddings': rng.random((6, 5)).astype('float32'),
                       'dynamic': rng.random((15, 6, 2)).astype('float32'),
                       'cfg': np.array([[0, 1, 2], [1, 2, 3]]),
                       'rdg': np.array([[0, 1], [2, 3]]),
                       'train_input': np.tile(np.arange(12), 2),
                       'train_context': np.zeros((24, 2), dtype='float32'),
                       'validation_input': np.repeat(np.arange(12, 15), 3),
                       'validation_node': np.tile([1, 2, 3], 3),
                       'validation_context': rng.random((9, 2)).astype('float32'),
                       'validation_label': np.tile(np.arange(3), 3)}
        self.model = DualFlow(5, 2, self.config, variant='dynamic').eval()
        with torch.no_grad():
            self.model.gate.weight.fill_(.5)
        self.graphs = GraphBatches(self.arrays, self.config, torch.device('cpu'))

    def test_swaps_have_no_fixed_inputs_and_change_no_fault_rows(self):
        from gpufault.evaluation.diagnose_input_profiles import MAPPINGS, replacement_profiles
        before = {k: v.copy() for k, v in self.arrays.items()}
        for condition, mapping in MAPPINGS.items():
            profiles = replacement_profiles(self.arrays, condition)
            np.testing.assert_array_equal(profiles, self.arrays['dynamic'][list(mapping)])
            if condition != 'correct':
                self.assertTrue(all(x != y for x, y in zip(mapping, [12, 13, 14])))
        for key, values in before.items():
            np.testing.assert_array_equal(self.arrays[key], values)

    def test_mean_excludes_validation_and_equal_weights_inputs(self):
        from gpufault.evaluation.diagnose_input_profiles import replacement_profiles
        expected = self.arrays['dynamic'][:12].astype('float64').mean(0).astype('float32')
        self.arrays['dynamic'][12:] = 100
        self.arrays['train_input'] = np.r_[np.repeat(0, 100), np.arange(1, 12)]
        actual = replacement_profiles(self.arrays, 'train_mean')
        np.testing.assert_array_equal(actual, np.repeat(expected[None], 3, axis=0))

    def test_inference_restores_profiles_and_keeps_weights_and_gradients(self):
        from gpufault.evaluation.diagnose_input_profiles import predict, replacement_profiles
        bank = self.graphs.dynamic
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        for condition in ('correct', 'swap_forward', 'swap_reverse', 'train_mean'):
            probs, _ = predict(self.model, self.graphs, self.arrays,
                               replacement_profiles(self.arrays, condition), 4)
            self.assertEqual(probs.shape, (9, 3))
            np.testing.assert_allclose(probs.sum(-1), 1, atol=1e-6)
            self.assertIs(self.graphs.dynamic, bank)
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_inference_exception_restores_profile_bank(self):
        from gpufault.evaluation.diagnose_input_profiles import predict, replacement_profiles
        bank = self.graphs.dynamic
        with mock.patch.object(self.model, 'forward', side_effect=ValueError('synthetic failure')):
            with self.assertRaisesRegex(ValueError, 'synthetic failure'):
                predict(self.model, self.graphs, self.arrays, replacement_profiles(self.arrays, 'train_mean'), 4)
        self.assertIs(self.graphs.dynamic, bank)

    def test_identical_profiles_give_identical_predictions_and_gates(self):
        from gpufault.evaluation.diagnose_input_profiles import predict, replacement_profiles, gate_rows, CONDITIONS
        from gpufault.models.dual_flow_model import GraphBatches
        self.arrays['dynamic'] = np.repeat(self.arrays['dynamic'][:1], 15, axis=0)
        graphs = GraphBatches(self.arrays, self.config, torch.device('cpu'))
        first = None
        for condition in CONDITIONS:
            probs, _ = predict(self.model, graphs, self.arrays, replacement_profiles(self.arrays, condition), 4)
            if first is None:
                first = probs
            np.testing.assert_array_equal(probs, first)
        rows = gate_rows(self.model, graphs, self.arrays, 'demo', 42)
        self.assertTrue(all(r['gate_max_abs_change'] == 0 and r['identical_profile'] for r in rows))

    def test_gate_changes_cover_targets_and_receptive_fields(self):
        from gpufault.evaluation.diagnose_input_profiles import gate_rows
        rows = gate_rows(self.model, self.graphs, self.arrays, 'demo', 42)
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(r['gate_max_abs_change'] == 0 for r in rows if r['condition'] == 'correct'))
        self.assertTrue(any(r['neighborhood_gate_mae'] > 0 for r in rows if r['condition'] == 'swap_forward'))

    def test_metric_change_detects_confidence_without_label_change(self):
        from gpufault.evaluation.diagnose_input_profiles import change_metrics
        correct = np.array([[.7, .2, .1], [.1, .7, .2]])
        changed = np.array([[.6, .3, .1], [.1, .6, .3]])
        result = change_metrics(changed, correct, np.array([0, 1]))
        self.assertEqual(result['prediction_change_rate'], 0.)
        self.assertGreater(result['probability_mean_abs_change'], 0.)

    def test_summary_averages_seeds_then_programs_not_rows(self):
        from gpufault.evaluation.diagnose_input_profiles import summarize, CONDITIONS, change_metrics
        reports = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for program in ['small', 'large']:
                for seed in [42, 43, 44]:
                    folder = root/program/f'seed_{seed}'
                    folder.mkdir(parents=True)
                    import pandas as pd
                    pd.DataFrame(gate_rows_stub(program, seed)).to_csv(folder/'gate_changes.csv', index=False)
                    outcomes = {}
                    for condition in CONDITIONS:
                        perfect = np.eye(3)
                        chosen = perfect if program == 'small' else np.roll(perfect, 1, axis=1)
                        detail = change_metrics(chosen, perfect, np.arange(3))
                        detail.update({f'delta_{k}': detail['metrics'][k]-1 for k in
                                       ('macro_f1', 'balanced_accuracy', 'accuracy')})
                        detail['per_input'] = {'13': change_metrics(chosen, perfect, np.arange(3))}
                        outcomes[condition] = detail
                    reports.append({'program': program, 'seed': seed, 'conditions': outcomes})
            result = summarize(reports, ['small', 'large'], [42, 43, 44], root)
            self.assertEqual(result['equal_program_means']['correct']['macro_f1'], .5)
            self.assertEqual(result['completed_checkpoints'], 6)

    def test_cli_dispatch_is_only_inference(self):
        import gpufault.evaluation.diagnose_input_profiles as script
        with mock.patch('sys.argv', ['diagnose', '--program', '2mm', '--seed', '42']), \
                mock.patch.object(script, 'load_prepared', return_value=self.arrays), \
                mock.patch.object(script, 'historical', return_value={}), \
                mock.patch.object(script, 'run', return_value={}) as run, \
                mock.patch.object(script, 'summarize', return_value={'status': 'complete'}), \
                mock.patch('torch.optim.Adam', side_effect=AssertionError('optimizer forbidden')):
            script.main()
        run.assert_called_once()

    def test_cached_outputs_recompute_metrics_and_reject_tampering(self):
        from gpufault.evaluation.diagnose_input_profiles import (validate_cached, digest, CONDITIONS,
                                                    change_metrics)
        from gpufault.data.audit_instruction_mapping import sha256
        probabilities = np.repeat(np.eye(3, dtype=np.float32)[None], 4, axis=0)
        probabilities = np.tile(probabilities, (1, 3, 1))
        identity = {'program': 'demo', 'seed': 42}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez_compressed(folder/'predictions.npz', conditions=np.array(CONDITIONS),
                                probabilities=probabilities, true_label=self.arrays['validation_label'],
                                input_number=self.arrays['validation_input']+1,
                                node_id=self.arrays['validation_node'])
            (folder/'gate_changes.csv').write_text('synthetic\n', encoding='utf-8')
            outcomes = {}
            for i, condition in enumerate(CONDITIONS):
                outcome = change_metrics(probabilities[i], probabilities[0], self.arrays['validation_label'])
                outcome['per_input'] = {}
                for inp in (12, 13, 14):
                    mask = self.arrays['validation_input'] == inp
                    outcome['per_input'][str(inp+1)] = change_metrics(
                        probabilities[i][mask], probabilities[0][mask], self.arrays['validation_label'][mask])
                outcomes[condition] = outcome
            report = {'status': 'complete', 'identity': identity, 'signature': digest(identity),
                      'weights_unchanged': True, 'optimizer_steps': 0, 'training_epochs': 0,
                      'conditions': outcomes, 'predictions_sha256': sha256(folder/'predictions.npz'),
                      'gates_sha256': sha256(folder/'gate_changes.csv')}
            validate_cached(folder, report, identity, self.arrays)
            report['conditions']['correct']['metrics']['macro_f1'] = .1
            with self.assertRaisesRegex(ValueError, 'stale cached metrics'):
                validate_cached(folder, report, identity, self.arrays)


def gate_rows_stub(program, seed):
    return [{'program': program, 'seed': seed, 'condition': 'correct', 'input': 13,
             'gate_mean_abs_change': 0., 'gate_max_abs_change': 0.}]


if __name__ == '__main__':
    unittest.main()
