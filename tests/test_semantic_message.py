"""Global initialization and the real-only lifecycle on synthetic data exclusively."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch.nn import functional as F

from test_candidate_model import synthetic_arrays
from gpufault.models.candidate_model import SPECS, CandidateBatches, make_model, specification
from gpufault.models.dual_flow_model import DualFlow
from gpufault.training import engine


def config():
    return {'hidden': 8, 'heads': 2, 'layers': 2, 'dropout': 0., 'learning_rate': .001,
            'batch_size': 4, 'micro_batch': 4, 'epochs': 2, 'patience': 5,
            'seeds': [42, 43, 44], 'bootstrap_seed': 20261206, 'bootstrap_repetitions': 10000,
            'semantic_message': {'encoder': {}}}


class SemanticMessageTests(unittest.TestCase):
    def setUp(self):
        self.arrays = synthetic_arrays()
        self.config = config()
        torch.set_num_threads(2)

    def model_batch(self, variant='wh_real', arrays=None):
        arrays = arrays or self.arrays
        spec = specification('semantic_message', variant)
        graphs = CandidateBatches(arrays, self.config, torch.device('cpu'), spec)
        model = make_model(arrays, self.config, spec).eval()
        return model, graphs, graphs.pack([2, 3], [0, 12], arrays['train_context'][:2])

    def test_d_exact_weights_rng_and_forward_for_both_semantic_choices(self):
        for variant in ('wd_real', 'td_real'):
            torch.manual_seed(42)
            reference = DualFlow(5, 2, self.config, variant='dynamic').eval()
            expected_rng = torch.get_rng_state()
            torch.manual_seed(42)
            model, _, batch = self.model_batch(variant)
            self.assertEqual(set(model.state_dict()), set(reference.state_dict()))
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, reference.state_dict()[name], rtol=0, atol=0)
            torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
            torch.testing.assert_close(model(*batch), reference(*batch[:-1]), rtol=0, atol=0)

    def test_h_initialization_uses_full_profile_once_without_marker_gate_or_relu(self):
        model, graphs, batch = self.model_batch()
        self.assertEqual(batch[-1].shape, (2, 6))
        torch.testing.assert_close(batch[-1][0], graphs.dynamic[0, :, 0])
        expected = model.initial(torch.cat([batch[0], model.fault_profile(torch.cat([batch[1], batch[-1]], -1))[batch[2]]], -1))
        torch.testing.assert_close(model.initialize(batch[0], batch[1], batch[2], batch[-1]), expected)
        self.assertFalse(hasattr(model, 'gate'))
        altered = list(batch)
        altered[-2] = torch.full_like(batch[-2], 123.)  # local two-channel bank is ignored by H
        torch.testing.assert_close(model(*batch), model(*altered), rtol=0, atol=0)
        seen = []
        for layer in model.layers:
            layer.register_forward_pre_hook(lambda module, args: seen.append(tuple(x.shape for x in args)))
        model(*batch)
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(len(args) == 3 and args[0][-1] == 8 for args in seen))

    def test_outside_subgraph_profile_coordinate_reaches_initial_state(self):
        model, graphs, _ = self.model_batch()
        batch = graphs.pack([0], [0], self.arrays['train_context'][:1])
        self.assertNotIn(5, graphs.subgraphs[0][0])
        # Construct a deterministic path from remote count coordinate to h0.
        with torch.no_grad():
            model.fault_profile.weight.zero_(); model.fault_profile.bias.zero_()
            model.initial.weight.zero_(); model.initial.bias.zero_()
            model.fault_profile.weight[0, 2+5] = 1
            model.initial.weight[0, 5] = 1
        before = model.initialize(batch[0], batch[1], batch[2], batch[-1])
        changed = batch[-1].clone(); changed[0, 5] += 2
        after = model.initialize(batch[0], batch[1], batch[2], changed)
        torch.testing.assert_close(after[:, 0]-before[:, 0], torch.full((len(after),), 2.))

    def test_h_semantic_variants_share_initialization(self):
        torch.manual_seed(43); first, _, _ = self.model_batch('wh_real')
        torch.manual_seed(43); second, _, _ = self.model_batch('th_real')
        for name in first.state_dict():
            torch.testing.assert_close(first.state_dict()[name], second.state_dict()[name], rtol=0, atol=0)

    def test_h_subgraph_full_gradients_batch_isolation_and_weighted_microbatches(self):
        model, graphs, batch = self.model_batch()
        local = graphs.pack([2], [0], self.arrays['train_context'][:1])
        def edges(e):
            return torch.tensor(sorted(set(map(tuple, e.T)) | {(i, i) for i in range(6)})).T
        full = (graphs.embedding, local[1], torch.zeros(6, dtype=torch.long), torch.tensor([2]),
                edges(self.arrays['cfg']), edges(self.arrays['rdg']), graphs.dynamic[0], local[-1])
        cloned = copy.deepcopy(model)
        model(*local).square().sum().backward()
        cloned(*full).square().sum().backward()
        for a, b in zip(model.parameters(), cloned.parameters()):
            torch.testing.assert_close(a.grad, b.grad, atol=2e-5, rtol=2e-4)
        combined = model(*batch)
        for i, (node, inp) in enumerate(zip([2, 3], [0, 12])):
            single = graphs.pack([node], [inp], self.arrays['train_context'][i:i+1])
            torch.testing.assert_close(combined[i:i+1], model(*single), atol=2e-6, rtol=2e-5)
        first, second = copy.deepcopy(model), copy.deepcopy(model)
        weights = np.array([.5, 2., 3.]); tensor = torch.tensor(weights, dtype=torch.float32)
        for m, micro in ((first, 4), (second, 1)):
            m.zero_grad()
            engine.batch_backward(m, graphs, self.arrays, np.arange(4), weights, tensor, micro)
        for a, b in zip(first.parameters(), second.parameters()):
            self.assertTrue(torch.isfinite(a.grad).all())
            torch.testing.assert_close(a.grad, b.grad, atol=2e-5, rtol=2e-4)

    def test_relation_softmax_sums_by_destination_and_relation(self):
        model, _, batch = self.model_batch()
        layer = model.layers[0]
        h = model.initialize(batch[0], batch[1], batch[2], batch[-1])
        q = layer.query(h).view(-1, 2, 4)
        for relation, edges in enumerate(batch[4:6]):
            _, alpha = layer.aggregate(h, q, edges, relation)
            totals = torch.zeros((len(h), 2)).index_add_(0, edges[1], alpha)
            torch.testing.assert_close(totals, torch.ones_like(totals))

    def test_cli_default_no_updates_train_132_smoke_8_and_analysis_no_dispatch(self):
        for stage, expected in (('check', 0), ('smoke', 8), ('train', 132)):
            with tempfile.TemporaryDirectory() as temp, \
                    mock.patch('sys.argv', ['main', '--stage', stage, '--output-root', temp]), \
                    mock.patch.object(engine, 'load_config', return_value=self.config), \
                    mock.patch.object(engine, 'select_programs', return_value=['p']*2 if stage == 'smoke' else ['p']*11), \
                    mock.patch.object(engine, 'read_json', return_value=[{}]*6), \
                    mock.patch('gpufault.data.semantic_data.load_embeddings'), \
                    mock.patch('gpufault.data.semantic_data.prepare_message_data', return_value=(self.arrays, {})), \
                    mock.patch.object(engine, 'check_program') as check, \
                    mock.patch.object(engine, 'run_training') as train:
                engine.main('semantic_message')
                self.assertEqual(train.call_count, expected)
                if stage == 'check':
                    self.assertEqual(check.call_count, 44)
        with mock.patch('sys.argv', ['main']), mock.patch.object(engine, 'load_config', return_value=self.config), \
                mock.patch.object(engine, 'select_programs', return_value=['p']), \
                mock.patch.object(engine, 'read_json', return_value=[{}]*6), \
                mock.patch('gpufault.data.semantic_data.load_embeddings', side_effect=ValueError('missing formal cache')), \
                mock.patch.object(engine, 'run_training') as train:
            with self.assertRaisesRegex(ValueError, 'missing formal cache'):
                engine.main('semantic_message')
            train.assert_not_called()

    def test_real_analysis_interaction_and_calibration(self):
        from gpufault.evaluation.semantic_message_analysis import compare, calibration
        scores = {'wd_real': .5, 'wh_real': .6, 'td_real': .55, 'th_real': .8}
        records = []
        for variant, score in scores.items():
            for seed in (42, 43, 44):
                records.append({'program': 'p', 'variant': variant, 'seed': seed,
                    'identity': {'config': self.config}, 'class_weights': [1, 1, 1],
                    'per_input': {f'p_{i}': {'accuracy': score, 'per_class': {'SDC': {'recall': score}}}
                                  for i in (13, 14, 15)}})
        comparisons, _ = compare(records, ['p'], self.config)
        self.assertAlmostEqual(comparisons['real_interaction']['accuracy_input_bootstrap']['mean_accuracy_delta'], .15)
        incomplete, _ = compare(records[:-1], ['p'], self.config)
        self.assertIsNone(incomplete['real_interaction']['accuracy_input_bootstrap'])
        values = calibration([0, 1, 2], np.eye(3))
        self.assertEqual(values['brier'], 0)
        self.assertEqual(values['ece_15'], 0)

    def test_shared_training_engine_accepts_h_and_audits_saved_predictions(self):
        from gpufault.evaluation.candidate_analysis import validate_run
        def ident(method, program, variant, seed, cfg, stage, env, arrays, audit):
            return {'method': method, 'program': program, 'variant': variant, 'seed': seed,
                    'config': cfg, 'stage': stage, 'environment': env, 'feature_audit': audit}
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(engine, 'identity', side_effect=ident), mock.patch('builtins.print'):
            root = Path(temp)
            engine.run_training('semantic_message', root, 'demo', 'wh_real', 42, self.config,
                                'train', self.arrays, {}, torch.device('cpu'), {})
            folder = root/'wh_real/demo/seed_42'
            report = json.loads((folder/'metrics.json').read_text())
            validate_run(folder, report['identity'], self.arrays)
            (folder/'validation_predictions.csv').write_text('corrupt')
            with self.assertRaisesRegex(ValueError, 'invalid'):
                validate_run(folder, report['identity'], self.arrays)

    def test_real_only_analysis_end_to_end_commits_four_versions_and_detects_missing_seed(self):
        from gpufault.evaluation import semantic_message_analysis as analysis
        from gpufault.data.candidate_features import array_digest
        from gpufault.models.candidate_model import spec_dict
        def ident(method, program, variant, seed, cfg, stage, env, arrays, audit):
            return {'method': method, 'program': program, 'variant': variant, 'seed': seed,
                    'config': cfg, 'stage': stage, 'environment': {'packages': {}}, 'feature_audit': audit,
                    'specification': spec_dict(specification(method, variant)),
                    'derived_rdg_sha256': array_digest(arrays['rdg'])}
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(engine, 'identity', side_effect=ident), \
                mock.patch('builtins.print'):
            root = Path(temp)
            for variant in SPECS['semantic_message']:
                for seed in self.config['seeds']:
                    engine.run_training('semantic_message', root, 'demo', variant, seed, self.config,
                                        'train', self.arrays, {}, torch.device('cpu'), {})
            with mock.patch.object(analysis, 'prepare_message_data', return_value=(self.arrays, {})), \
                    mock.patch('gpufault.evaluation.candidate_analysis.verify_snapshot_identity'), \
                    mock.patch('torch.optim.Adam', side_effect=AssertionError('analysis must not train')):
                result = analysis.analyze(root, ['demo'], self.config)
                self.assertEqual(result['completed_runs'], 12)
                self.assertEqual(result['dynamic_contribution'], 'not_evaluated')
                self.assertEqual(result['status'], 'complete')
                self.assertEqual(len(json.loads((root/'summary/per_input.json').read_text())), 36)
                (root/'td_real/demo/seed_43/metrics.json').unlink()
                with self.assertRaises(SystemExit) as raised:
                    analysis.analyze(root, ['demo'], self.config)
                self.assertEqual(raised.exception.code, 2)
                self.assertEqual(json.loads((root/'audit.json').read_text())['status'], 'incomplete')

    def test_analysis_cli_dispatches_no_preparation_or_training(self):
        with mock.patch('sys.argv', ['main', '--stage', 'analyze']), \
                mock.patch.object(engine, 'load_config', return_value=self.config), \
                mock.patch.object(engine, 'select_programs', return_value=['demo']), \
                mock.patch('gpufault.evaluation.semantic_message_analysis.analyze') as analyze, \
                mock.patch.object(engine, 'run_training') as train, \
                mock.patch('gpufault.data.semantic_data.prepare_message_data') as prepare:
            engine.main('semantic_message')
            analyze.assert_called_once()
            train.assert_not_called(); prepare.assert_not_called()
