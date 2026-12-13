"""Exercise the complete lifecycle on tiny synthetic data, never real training."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'requires project .venv dependencies')
class CandidateProtocolTests(unittest.TestCase):
    def setUp(self):
        from test_candidate_model import synthetic_arrays
        self.arrays = synthetic_arrays()
        self.config = {'hidden': 8, 'heads': 2, 'layers': 2, 'dropout': .2, 'epochs': 3,
                       'patience': 5, 'learning_rate': .001, 'batch_size': 4, 'micro_batch': 4,
                       'bootstrap_repetitions': 10000, 'bootstrap_seed': 20261206}
        self.env = {'packages': {}, 'gpu': None}

    def ident(self, method, program, variant, seed, config, stage, env, arrays, audit):
        return {'method': method, 'program': program, 'variant': variant, 'seed': seed,
                'config': config, 'stage': stage, 'environment': env, 'feature_audit': audit}

    def run_tiny(self, root, config=None):
        import gpufault.training.engine as runner
        with mock.patch.object(runner, 'identity', side_effect=self.ident), mock.patch('builtins.print'):
            runner.run_training('instruction_bit', root, 'demo', 'real_encoding', 42,
                                config or self.config, 'train', self.arrays, {}, torch.device('cpu'), self.env)
        return root/'real_encoding/demo/seed_42'

    def test_synthetic_training_artifacts_audit_and_corruption_rejected(self):
        from gpufault.evaluation.candidate_analysis import validate_run
        with tempfile.TemporaryDirectory() as tmp:
            folder = self.run_tiny(Path(tmp))
            report = json.loads((folder/'metrics.json').read_text())
            self.assertEqual(validate_run(folder, report['identity'], self.arrays), report)
            report['class_weights'][0] = 999
            (folder/'metrics.json').write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'class weights'):
                validate_run(folder, report['identity'], self.arrays)

    def test_interrupted_epoch_resumes_exactly_and_recovers_best_snapshot(self):
        import gpufault.training.engine as runner
        cfg = dict(self.config, epochs=3)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full = self.run_tiny(root/'full', cfg)
            original_save = runner.save_torch
            def interrupt_after_commit(path, value):
                original_save(path, value)
                if path.name == 'latest.pt' and value['epoch'] == 0:
                    raise RuntimeError('synthetic interruption after committed epoch')
            with mock.patch.object(runner, 'save_torch', side_effect=interrupt_after_commit):
                with self.assertRaisesRegex(RuntimeError, 'synthetic interruption'):
                    self.run_tiny(root/'resumed', cfg)
            resumed = root/'resumed/real_encoding/demo/seed_42'
            (resumed/'best_model.pt').write_bytes(b'uncommitted/corrupt later best')
            self.run_tiny(root/'resumed', cfg)
            a = torch.load(full/'best_model.pt', weights_only=True)
            b = torch.load(resumed/'best_model.pt', weights_only=True)
            self.assertEqual(a['epoch'], b['epoch'])
            for key in a['model']:
                torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
            # Verify final model AND optimizer, not only an early winning checkpoint.
            latest_a = torch.load(full/'latest.pt', weights_only=False)
            latest_b = torch.load(resumed/'latest.pt', weights_only=False)
            self.assertEqual(latest_a['epoch'], latest_b['epoch'])
            for key in latest_a['model']:
                torch.testing.assert_close(latest_a['model'][key], latest_b['model'][key], rtol=0, atol=0)
            for index, state in latest_a['optimizer']['state'].items():
                for key, value in state.items():
                    torch.testing.assert_close(value, latest_b['optimizer']['state'][index][key], rtol=0, atol=0)
            import pandas as pd
            pd.testing.assert_frame_equal(pd.read_csv(full/'validation_predictions.csv'),
                                          pd.read_csv(resumed/'validation_predictions.csv'))

    def test_completed_run_reused_and_mismatched_signature_rejected(self):
        import gpufault.training.engine as runner
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self.run_tiny(root)
            with mock.patch('torch.optim.Adam', side_effect=AssertionError('must reuse completed run')):
                self.run_tiny(root)
            changed = dict(self.config, learning_rate=.002)
            with self.assertRaisesRegex(ValueError, 'signature mismatch'):
                self.run_tiny(root, changed)
            self.assertTrue((folder/'best_model.pt').exists())

    def test_default_cli_no_training_and_no_other_method_dispatch(self):
        import gpufault.training.engine as runner
        for method in ('scale', 'propagation', 'rdg_direction', 'instruction_bit', 'combined'):
            with tempfile.TemporaryDirectory() as tmp, mock.patch('sys.argv', ['runner']), \
                    mock.patch.object(runner, 'prepare_features', return_value=(self.arrays, {})), \
                    mock.patch.object(runner, 'persist_features', return_value={}), \
                    mock.patch.object(runner, 'write_json'), \
                    mock.patch.object(runner, 'Path', wraps=Path) as path, \
                    mock.patch.object(runner, 'check_program') as check, \
                    mock.patch.object(runner, 'run_training') as train, \
                    mock.patch('torch.optim.Adam', side_effect=AssertionError('optimizer forbidden')), \
                    mock.patch('builtins.print'):
                # Use a real temporary output root, without writing real result folders.
                with mock.patch('sys.argv', ['runner', '--output-root', tmp]):
                    runner.main(method)
            self.assertEqual(check.call_count, 11)
            self.assertTrue(all(call.args[0] == method for call in check.call_args_list))
            train.assert_not_called()

    def test_smoke_defaults_to_two_programs_one_seed_and_train_total_429(self):
        import gpufault.training.engine as runner
        for stage, expected in [('smoke', [4, 4, 6, 4, 8]), ('train', [66, 66, 99, 66, 132])]:
            for method, number in zip(('scale', 'propagation', 'rdg_direction', 'instruction_bit', 'combined'), expected):
                with tempfile.TemporaryDirectory() as tmp, \
                        mock.patch('sys.argv', ['runner', '--stage', stage, '--output-root', tmp]), \
                        mock.patch.object(runner, 'prepare_features', return_value=(self.arrays, {})), \
                        mock.patch.object(runner, 'persist_features', return_value={}), \
                        mock.patch.object(runner, 'write_json'), \
                        mock.patch.object(runner, 'run_training') as train, \
                        mock.patch('builtins.print'):
                    runner.main(method)
                self.assertEqual(train.call_count, number)
                self.assertTrue(all(c.args[0] == method and c.args[6] == stage for c in train.call_args_list))

    def test_analyze_cli_never_dispatches_training(self):
        import gpufault.training.engine as runner
        import gpufault.evaluation.candidate_analysis as analysis
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch('sys.argv', ['runner', '--stage', 'analyze', '--output-root', tmp]), \
                mock.patch.object(analysis, 'analyze') as analyze, \
                mock.patch.object(runner, 'run_training') as train, \
                mock.patch.object(runner, 'prepare_features') as prepare, \
                mock.patch('torch.optim.Adam', side_effect=AssertionError('optimizer forbidden')):
            runner.main('scale')
        analyze.assert_called_once()
        train.assert_not_called(); prepare.assert_not_called()

    def test_feature_cache_reuse_and_changed_features_rejected(self):
        import gpufault.training.engine as runner
        from gpufault.data.candidate_features import array_digest
        a = {'candidate_scale': self.arrays['candidate_scale']}
        audit = {'feature_hashes': {'candidate_scale': array_digest(a['candidate_scale'])}}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(runner, 'sha256', return_value='fixed-source'):
            root = Path(tmp)
            first = runner.persist_features(root, 'demo', a, audit)
            self.assertEqual(first, runner.persist_features(root, 'demo', a, audit))
            altered = {'candidate_scale': a['candidate_scale']+1}
            with self.assertRaisesRegex(ValueError, 'feature arrays mismatch'):
                runner.persist_features(root, 'demo', altered, audit)


class BootstrapTests(unittest.TestCase):
    @unittest.skipIf(torch is None, 'requires project .venv dependencies')
    def test_bootstrap_is_reproducible_and_has_program_input_units(self):
        import pandas as pd
        from gpufault.evaluation.candidate_analysis import hierarchical_bootstrap
        pairs = pd.DataFrame([{'program': p, 'input': i, 'accuracy_delta': .02}
                              for p in ('a', 'b') for i in (13, 14, 15)])
        a = hierarchical_bootstrap(pairs, ['a', 'b'])
        b = hierarchical_bootstrap(pairs, ['a', 'b'])
        self.assertEqual(a, b)
        self.assertEqual(a['program_input_pairs'], 6)
        self.assertAlmostEqual(a['ci95_low'], .02)
        self.assertAlmostEqual(a['ci95_high'], .02)
        with self.assertRaisesRegex(ValueError, 'unique held-out'):
            hierarchical_bootstrap(pd.concat([pairs, pairs]), ['a', 'b'])

    @unittest.skipIf(torch is None, 'requires project .venv dependencies')
    def test_missing_seeds_excluded_and_sdc_tradeoff_reported(self):
        from gpufault.evaluation.candidate_analysis import summarize
        from gpufault.training.train_classical_baselines import evaluate
        with tempfile.TemporaryDirectory() as tmp:
            reports = []
            base = evaluate(np.array([0, 1, 2]), np.array([0, 1, 2]))
            for variant in ('zero_scale', 'real_scale'):
                for seed in (42, 43, 44):
                    if variant == 'real_scale' and seed == 44:
                        continue
                    reports.append({'program': 'demo', 'variant': variant, 'seed': seed, 'method': 'scale',
                                    'identity': {'config': {}}, 'metrics': base, 'class_weights': [1., 1., 1.],
                                    'per_input': {f'demo_{i}': base for i in (13, 14, 15)}})
            config = {'bootstrap_repetitions': 10000, 'bootstrap_seed': 20261206}
            totals = summarize('scale', reports, ['demo'], [42, 43, 44], Path(tmp), config)
            result = totals['real_scale_minus_zero_scale']
            self.assertEqual(result['complete_programs'], [])
            self.assertIsNone(result['accuracy_input_bootstrap'])
            from gpufault.evaluation.candidate_analysis import conclusion
            self.assertIn('取舍', conclusion(.01, {'ci95_low': .001}, -.02, True))

    @unittest.skipIf(torch is None, 'requires project .venv dependencies')
    def test_complete_comparisons_have_real_paired_accuracy_and_classes(self):
        from gpufault.evaluation.candidate_analysis import summarize
        from gpufault.training.train_classical_baselines import evaluate
        reports = []
        for program in ('a', 'b'):
            truth = np.array([0, 1, 2])
            for variant, pred in [('zero_scale', np.array([0, 0, 2])), ('real_scale', truth)]:
                metric = evaluate(truth, pred)
                for seed in (42, 43, 44):
                    reports.append({'program': program, 'variant': variant, 'seed': seed, 'method': 'scale',
                                    'identity': {'config': {'micro_batch': 4}}, 'metrics': metric,
                                    'class_weights': [1., 1., 1.],
                                    'per_input': {f'{program}_{i}': metric for i in (13, 14, 15)}})
        config = {'bootstrap_repetitions': 10000, 'bootstrap_seed': 20261206}
        with tempfile.TemporaryDirectory() as tmp:
            totals = summarize('scale', reports, ['a', 'b'], [42, 43, 44], Path(tmp), config)
            item = totals['real_scale_minus_zero_scale']
            self.assertEqual(item['complete_programs'], ['a', 'b'])
            self.assertAlmostEqual(item['pooled_metric_differences']['accuracy_delta'], 1/3)
            self.assertAlmostEqual(item['accuracy_input_bootstrap']['ci95_low'], 1/3)
            self.assertIn('支持改善', item['conclusion'])
            import pandas as pd
            self.assertEqual(len(pd.read_csv(Path(tmp)/'summary/paired_input_deltas.csv')), 18)
            self.assertEqual(len(pd.read_csv(Path(tmp)/'summary/confusion_matrices.csv')), 324)

    @unittest.skipIf(torch is None, 'requires project .venv dependencies')
    def test_invalid_analysis_writes_failure_audit_and_does_not_train(self):
        import gpufault.evaluation.candidate_analysis as analysis
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(analysis, 'prepare_features', side_effect=ValueError('synthetic source corruption')):
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'source corruption'):
                analysis.analyze('scale', root, ['2mm'])
            audit = json.loads((root/'audit.json').read_text())
            self.assertEqual(audit['status'], 'invalid')
            self.assertFalse(audit['test_labels_accessed'])


if __name__ == '__main__':
    unittest.main()
