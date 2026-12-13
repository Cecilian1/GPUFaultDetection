"""MLM, contrastive pretraining, caches and recovery use static synthetic code."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch.nn import functional as F

from gpufault.data.semantic_data import (build_corpus, load_embeddings, seed_folder,
                                        verify_semantic_artifacts)
from gpufault.models.instruction_encoder import InstructionEncoder, mask_tokens, contrastive_loss
from gpufault.training import semantic_encoder as trainer


class InstructionEncoderTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.config = {'hidden': 8, 'heads': 2, 'layers': 1, 'ffn': 16, 'dropout': .1,
                       'dimension': 5, 'max_length': 16, 'batch_size': 2, 'mlm_epochs': 2,
                       'contrastive_epochs': 2, 'learning_rate': .001, 'weight_decay': .01,
                       'gradient_clip': 1., 'temperature': .1}
        self.corpus = build_corpus({'demo': [{'text': text} for text in
            ['MOV R1, 1;', 'MOV R1, 2;', 'IADD3 R2, R1, R3;', 'LDG R4, [R2];']]}, 16)

    def run_tiny(self, root, stage='train'):
        return trainer.run_pretraining(self.corpus, root, self.config, 42, stage,
                                       torch.device('cpu'), source_identity={})

    def test_dedup_tokenization_mapping_length_and_no_singleton_contrastive_batch(self):
        self.assertEqual(self.corpus['unique_sequences'], 3)
        self.assertEqual(self.corpus['normalization_collisions'], 1)
        mapping = self.corpus['node_mapping']['demo']
        self.assertEqual(mapping[0], mapping[1])
        self.assertEqual([len(g) for g in trainer.batches(np.arange(5), 2)], [2, 3])
        with self.assertRaisesRegex(ValueError, 'truncation'):
            build_corpus({'demo': [{'text': 'MOV R1, R2;'}, {'text': 'LDG R1, [R2];'}]}, 1)

    def test_padding_mask_mlm_labels_shared_projection_gradient_and_contrastive_formula(self):
        ids = torch.tensor(self.corpus['ids'])
        model = InstructionEncoder(len(self.corpus['vocabulary']), self.config)
        masked, labels = mask_tokens(ids, model.token.num_embeddings, probability=0)
        self.assertTrue((labels.ne(-100).sum(1) == 1).all())
        self.assertTrue(labels[ids == 0].eq(-100).all())
        loss = F.cross_entropy(model.mlm_logits(masked).flatten(0, 1), labels.flatten())
        loss.backward()
        self.assertGreater(float(model.output.weight.grad.abs().sum()), 0.)
        self.assertTrue(torch.isfinite(model.output.weight.grad).all())
        model.eval()
        trimmed = ids[:, :max(int(row.ne(0).sum()) for row in ids)]
        torch.testing.assert_close(model(ids), model(trimmed), atol=1e-6, rtol=1e-5)
        first = torch.randn(3, 5, requires_grad=True)
        second = torch.randn(3, 5, requires_grad=True)
        z = F.normalize(torch.cat([first, second]), dim=-1)
        logits = z @ z.T/.1
        logits.fill_diagonal_(-torch.inf)
        expected = F.cross_entropy(logits, torch.tensor([3, 4, 5, 0, 1, 2]))
        torch.testing.assert_close(contrastive_loss(first, second), expected)
        with self.assertRaises(ValueError):
            contrastive_loss(first[:1], second[:1])

    def test_cache_roundtrip_formal_prerequisite_corruption_and_source_change(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch('builtins.print'):
            root = Path(temp)
            with self.assertRaisesRegex(ValueError, 'Missing formal T cache'):
                load_embeddings(root, 'demo', 42, 4, self.config)
            report = self.run_tiny(root)
            folder = seed_folder(root, 42)
            self.assertEqual(report['completed_epochs'], 4)
            self.assertFalse(report['labels_accessed'])
            with mock.patch('gpufault.provenance.verify_snapshot_identity', return_value=True):
                vectors, provenance = load_embeddings(root, 'demo', 42, 4, self.config)
            self.assertEqual(vectors.shape, (4, 5))
            np.testing.assert_array_equal(vectors[0], vectors[1])
            corpus = json.loads((folder/'corpus.json').read_text())
            saved = torch.load(folder/'encoder.pt', weights_only=True)
            model = InstructionEncoder(len(corpus['vocabulary']), self.config).eval()
            model.load_state_dict(saved['model'])
            with torch.no_grad():
                expected = model(torch.tensor(corpus['ids'])).numpy()[corpus['node_mapping']['demo']]
            np.testing.assert_allclose(expected, vectors, rtol=1e-5, atol=1e-6)
            with mock.patch('torch.optim.AdamW', side_effect=AssertionError('must reuse completed pretraining')):
                self.assertEqual(self.run_tiny(root), report)
            changed = dict(self.config, temperature=.2)
            with self.assertRaisesRegex(ValueError, 'source changed'):
                trainer.run_pretraining(self.corpus, root, changed, 42, 'train', torch.device('cpu'), {})
            (folder/'embeddings.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'corrupt'):
                verify_semantic_artifacts(folder)

    def test_recovery_exactly_matches_uninterrupted_across_both_phase_boundaries(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch('builtins.print'):
            root = Path(temp)
            self.run_tiny(root/'full')
            expected = torch.load(seed_folder(root/'full', 42)/'encoder.pt', weights_only=True)['model']
            for stop_after in (1, 2, 3):
                target = root/f'resume_{stop_after}'
                original = trainer.write_json
                committed = 0
                def interrupted(path, value):
                    nonlocal committed
                    original(path, value)
                    if path.name == 'latest.json':
                        committed += 1
                        if committed == stop_after:
                            raise RuntimeError('synthetic epoch commit interruption')
                with mock.patch.object(trainer, 'write_json', side_effect=interrupted):
                    with self.assertRaisesRegex(RuntimeError, 'synthetic epoch'):
                        self.run_tiny(target)
                self.run_tiny(target)
                actual = torch.load(seed_folder(target, 42)/'encoder.pt', weights_only=True)['model']
                for key in expected:
                    torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def test_uncommitted_slot_does_not_destroy_previous_epoch_and_corrupt_commit_fails(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch('builtins.print'):
            root = Path(temp)
            original = trainer.write_json
            count = 0
            def interrupted(path, value):
                nonlocal count
                if path.name == 'latest.json':
                    count += 1
                    if count == 2:
                        raise RuntimeError('before marker')
                original(path, value)
            with mock.patch.object(trainer, 'write_json', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'before marker'):
                    self.run_tiny(root)
            folder = seed_folder(root, 42)
            signature = json.loads((folder/'run_state.json').read_text())['signature']
            self.assertEqual(trainer.checked_latest(folder, signature)['completed'], 1)
            marker = json.loads((folder/'latest.json').read_text())
            (folder/marker['file']).write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'corrupt'):
                trainer.checked_latest(folder, signature)

    def test_check_no_optimizer_default_cli_no_training_and_smoke_not_formal(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch('torch.optim.AdamW', side_effect=AssertionError('optimizer forbidden')):
            trainer.check(self.corpus, self.config, torch.device('cpu'), temp, 42)
        project_config = {'semantic_message': {'encoder': self.config}}
        with mock.patch('sys.argv', ['main']), mock.patch.object(trainer, 'read_json', return_value=project_config), \
                mock.patch.object(trainer, 'load_corpus', return_value=self.corpus), \
                mock.patch('gpufault.reproduction.require_environment'), \
                mock.patch.object(trainer, 'check') as check, \
                mock.patch.object(trainer, 'run_pretraining') as train:
            trainer.main()
            check.assert_called_once(); train.assert_not_called()
        with tempfile.TemporaryDirectory() as temp, mock.patch('builtins.print'):
            self.run_tiny(temp, 'smoke')
            self.assertTrue((seed_folder(temp, 42, 'smoke')/'metrics.json').exists())
            with self.assertRaisesRegex(ValueError, 'Missing formal'):
                load_embeddings(temp, 'demo', 42, 4, self.config)
