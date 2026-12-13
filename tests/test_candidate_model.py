import copy
import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch = None


def synthetic_arrays():
    rng = np.random.default_rng(9)
    arrays = {'embeddings': rng.random((6, 5)).astype('float32'),
              'dynamic': rng.random((15, 6, 2)).astype('float32'),
              'cfg': np.array([[0, 1, 2, 3], [1, 2, 3, 4]]),
              'rdg': np.array([[0, 2, 3, 4], [2, 3, 4, 5]]),
              'candidate_scale': rng.random((15, 1)).astype('float32'),
              'candidate_propagation': rng.random((6, 6)).astype('float32'),
              'candidate_category': np.array([0, 1, 2, 3, 8, 9], dtype=np.int64)}
    for split, ids in [('train', np.tile(np.arange(12), 2)), ('validation', np.repeat([12, 13, 14], 4))]:
        n = len(ids)
        arrays[split+'_input'] = ids
        arrays[split+'_node'] = np.arange(n) % 6
        arrays[split+'_context'] = rng.random((n, 2)).astype('float32')
        arrays[split+'_label'] = (np.arange(n) % 3).astype(np.int64)
        arrays[split+'_bit'] = np.arange(n, dtype=np.int64) % 32
    return arrays


@unittest.skipIf(torch is None, 'requires project .venv dependencies')
class CandidateModelTests(unittest.TestCase):
    def setUp(self):
        self.arrays = synthetic_arrays()
        self.cfg = {'hidden': 8, 'heads': 2, 'layers': 2, 'dropout': 0.,
                    'batch_size': 4, 'micro_batch': 4}

    def test_only_one_factor_changes_in_each_single_experiment(self):
        from gpufault.models.candidate_model import SPECS
        for method in ('scale', 'propagation', 'instruction_bit'):
            a, b = SPECS[method].values()
            self.assertEqual(a.blocks, b.blocks)
            self.assertEqual(a.direction, b.direction)
            self.assertFalse(a.enabled); self.assertTrue(b.enabled)
        for spec in SPECS['rdg_direction'].values():
            self.assertFalse(spec.blocks)
        self.assertEqual(sum(len(v)*11*3 for k, v in SPECS.items() if k != 'semantic_message'), 429)
        self.assertEqual(len(SPECS['semantic_message'])*11*3, 132)

    def test_zero_projection_preserves_seeded_backbone_and_rng(self):
        from gpufault.models.dual_flow_model import DualFlow
        from gpufault.models.candidate_model import SPECS, make_model, CandidateBatches
        torch.manual_seed(42)
        original = DualFlow(5, 2, self.cfg, variant='dynamic').eval()
        expected_rng = torch.get_rng_state().clone()
        for method, variants in SPECS.items():
            if method == 'semantic_message':
                continue  # H is a distinct architecture; tested separately.
            for spec in variants.values():
                torch.manual_seed(42)
                model = make_model(self.arrays, self.cfg, spec).eval()
                torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
                for key, value in original.state_dict().items():
                    torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
                if spec.direction == 'original':
                    graphs = CandidateBatches(self.arrays, self.cfg, torch.device('cpu'), spec)
                    batch = graphs.pack([2], [0], self.arrays['train_context'][:1], [31])
                    torch.testing.assert_close(model(*batch), original(*batch[:-1]))

    def test_direction_copies_deduplicates_and_rebuilds_neighborhood(self):
        from gpufault.models.candidate_model import directed_rdg, CandidateBatches, Spec
        before = self.arrays['rdg'].copy()
        backward = directed_rdg(before, 'reversed')
        self.assertEqual(set(map(tuple, backward.T)), set(map(tuple, before[::-1].T)))
        bidir = directed_rdg(np.array([[0, 1, 1], [1, 0, 0]]), 'bidirectional')
        self.assertEqual(bidir.shape, (2, 2))
        incoming = CandidateBatches(self.arrays, self.cfg, torch.device('cpu'), Spec())
        outgoing = CandidateBatches(self.arrays, self.cfg, torch.device('cpu'), Spec(direction='reversed'))
        self.assertNotIn(4, incoming.subgraphs[2][0])
        self.assertIn(4, outgoing.subgraphs[2][0])
        np.testing.assert_array_equal(before, self.arrays['rdg'])

    def test_actual_features_controls_and_exact_bit_onehot(self):
        from gpufault.models.candidate_model import CandidateBatches, SPECS
        for method in ('scale', 'propagation', 'instruction_bit', 'combined'):
            variants = list(SPECS[method].values())
            zero = CandidateBatches(self.arrays, self.cfg, torch.device('cpu'), variants[0])
            real = CandidateBatches(self.arrays, self.cfg, torch.device('cpu'), variants[1])
            z = zero.pack([1, 5], [0, 12], self.arrays['train_context'][:2], [0, 31])[-1]
            r = real.pack([1, 5], [0, 12], self.arrays['train_context'][:2], [0, 31])[-1]
            torch.testing.assert_close(z, torch.zeros_like(z))
            self.assertGreater(float(r.abs().sum()), 0)
            if method == 'instruction_bit':
                self.assertEqual(tuple(r.shape), (2, 330))
                self.assertEqual(float(r[0, 1]), 1.)
                self.assertEqual(float(r[0, 10+32]), 1.)
                self.assertEqual(float(r[1, 10+9*32+31]), 1.)
                torch.testing.assert_close(r.sum(1), torch.full((2,), 2.))

    def test_full_graph_and_subgraph_match_for_all_13_variants(self):
        from gpufault.models.candidate_model import CandidateBatches, SPECS, make_model, directed_rdg
        for variants in SPECS.values():
            for spec in variants.values():
                graphs = CandidateBatches(self.arrays, self.cfg, torch.device('cpu'), spec)
                model = make_model(self.arrays, self.cfg, spec).eval()
                local = graphs.pack([2], [0], self.arrays['train_context'][:1], [31])
                def edges(value):
                    pairs = set(map(tuple, value.T.tolist())) | {(i, i) for i in range(6)}
                    return torch.tensor(sorted(pairs), dtype=torch.long).T
                full = model(graphs.embedding, local[1], torch.zeros(6, dtype=torch.long), torch.tensor([2]),
                             edges(self.arrays['cfg']), edges(directed_rdg(self.arrays['rdg'], spec.direction)),
                             graphs.dynamic[0], local[-1])
                torch.testing.assert_close(model(*local), full)

    def test_combination_direction_never_recomputes_static_statistics(self):
        from gpufault.models.candidate_model import CandidateBatches, SPECS
        original = self.arrays['candidate_propagation'].copy()
        packed = []
        for spec in list(SPECS['combined'].values())[1:]:
            graphs = CandidateBatches(self.arrays, self.cfg, torch.device('cpu'), spec)
            packed.append(graphs.pack([2], [0], self.arrays['train_context'][:1], [4])[-1])
        for value in packed[1:]:
            torch.testing.assert_close(value, packed[0])
        np.testing.assert_array_equal(original, self.arrays['candidate_propagation'])

    def test_gradient_accumulation_and_batch_isolation(self):
        from gpufault.models.candidate_model import CandidateBatches, SPECS, make_model
        from gpufault.training.engine import batch_backward
        spec = SPECS['combined']['combined_original']
        graphs = CandidateBatches(self.arrays, self.cfg, torch.device('cpu'), spec)
        model = make_model(self.arrays, self.cfg, spec).eval()
        with torch.no_grad():
            for layer in model.extra_project.values():
                layer.weight.fill_(.01)
        full = graphs.pack([2, 3], [0, 1], self.arrays['train_context'][:2], [0, 31])
        output = model(*full)
        for i, target in enumerate([2, 3]):
            one = graphs.pack([target], [i], self.arrays['train_context'][i:i+1], [[0, 31][i]])
            torch.testing.assert_close(output[i:i+1], model(*one))
        other = copy.deepcopy(model)
        weights = np.array([.5, 2., 3.]); wt = torch.tensor(weights, dtype=torch.float32)
        batch_backward(model, graphs, self.arrays, np.arange(4), weights, wt, 4)
        batch_backward(other, graphs, self.arrays, np.arange(4), weights, wt, 1)
        for a, b in zip(model.parameters(), other.parameters()):
            if a.grad is not None:
                self.assertTrue(torch.isfinite(a.grad).all())
                torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
