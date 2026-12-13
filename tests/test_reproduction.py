"""Delivery, provenance and command boundaries; no real model training."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

from gpufault import cli, io, reproduction as r


class ReproductionTests(unittest.TestCase):
    def test_zip_paths_reject_windows_and_posix_traversal(self):
        for name in ('../secret', '/etc/file', 'C:/secret', 'a/../../file', '..\\secret'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                r.checked_member(name)
        self.assertEqual(r.checked_member('datasets/p/a.csv'), 'datasets/p/a.csv')

    def test_manifest_detects_missing_and_changed_payloads(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'a').write_bytes(b'abc')
            manifest = root/'manifest.json'
            r.write_json(manifest, {'files': {'a': {'sha256': io.sha256(root/'a'), 'bytes': 3}}})
            self.assertEqual(r.verify_manifest(manifest, root)['status'], 'passed')
            (root/'a').write_bytes(b'abd')
            self.assertEqual(r.verify_manifest(manifest, root)['changed'], ['a'])
            (root/'a').unlink()
            self.assertEqual(r.verify_manifest(manifest, root)['missing'], ['a'])

    def test_data_import_rejects_traversal_before_writing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root/'bad.zip'
            with zipfile.ZipFile(archive, 'w') as saved:
                saved.writestr('../escape.txt', b'unsafe')
            r.write_json(root/'reproducibility/public_dataset.json',
                         {'archive_sha256': io.sha256(archive), 'files': {}})
            with mock.patch.object(r, 'ROOT', root), self.assertRaisesRegex(ValueError, 'Unsafe'):
                r.import_data(archive)
            self.assertFalse((root/'escape.txt').exists())

    def test_data_import_uses_manifest_and_preserves_existing_different_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root/'public.zip'
            name = 'datasets/datasets/p/a.csv'
            with zipfile.ZipFile(archive, 'w') as saved:
                saved.writestr('datasets/p/a.csv', b'abc')
            manifest = {'archive_sha256': io.sha256(archive),
                        'files': {name: {'bytes': 3, 'sha256': hashlib.sha256(b'abc').hexdigest()}}}
            r.write_json(root/'reproducibility/public_dataset.json', manifest)
            # verify_manifest's default root is bound at definition time; import uses explicit root.
            with mock.patch.object(r, 'ROOT', root), mock.patch('builtins.print'):
                r.import_data(archive)
                self.assertEqual((root/name).read_bytes(), b'abc')
                (root/name).write_bytes(b'xyz')
                with self.assertRaisesRegex(ValueError, 'Refusing'):
                    r.import_data(archive)
            self.assertEqual((root/name).read_bytes(), b'xyz')

    def test_source_snapshot_is_stable_and_detects_payload_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ('main.py', 'pyproject.toml', 'uv.lock', 'config/experiments.json',
                         'config/input_split.json', 'config/data_exclusions.json', 'gpufault/a.py'):
                path = root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name)
            with mock.patch.object(io, 'ROOT', root):
                first = io.snapshot_source()
                self.assertEqual(first, io.snapshot_source())
                path = root/first['path']
                with zipfile.ZipFile(path) as archive:
                    content = {name: archive.read(name) for name in archive.namelist()}
                content['main.py'] = b'tampered'
                with zipfile.ZipFile(path, 'w') as archive:
                    for name, data in content.items():
                        archive.writestr(name, data)
                with self.assertRaisesRegex(ValueError, 'damaged'):
                    io.snapshot_source()

    def test_package_includes_ignored_checkpoints_but_not_environments_or_raw_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ('main.py', 'uv.lock', 'gpufault/cli.py', 'results/model/best_model.pt',
                         'datasets/raw.csv', '.venv/private', 'tmp/private',
                         'results/reproductions/old/private', 'gpufault/__pycache__/a.pyc'):
                path = root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('sample')
            with mock.patch.object(r, 'ROOT', root), mock.patch('builtins.print'):
                r.package(root/'release/delivery.zip')
            with zipfile.ZipFile(root/'release/delivery.zip') as archive:
                names = set(archive.namelist())
                self.assertIn('uv.lock', names)
                self.assertIn('results/model/best_model.pt', names)
                self.assertNotIn('datasets/raw.csv', names)
                self.assertNotIn('.venv/private', names)
                self.assertNotIn('results/reproductions/old/private', names)
                self.assertNotIn('gpufault/__pycache__/a.pyc', names)
                manifest = json.loads(archive.read('DELIVERY_MANIFEST.json'))
                for name, entry in manifest['files'].items():
                    self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), entry['sha256'])

    def test_cli_routes_default_without_adding_training(self):
        import gpufault.training.engine as engine
        captured = []
        def call(method):
            import sys
            captured.append((method, list(sys.argv[1:])))
        with mock.patch.object(engine, 'main', side_effect=call), mock.patch('os.chdir'):
            cli.main(['run', 'scale'])
            cli.main(['analyze', 'rdg-direction', '--program', '2mm'])
        self.assertEqual(captured, [('scale', []), ('rdg_direction', ['--stage', 'analyze', '--program', '2mm'])])

    def test_final_test_requires_explicit_flag_and_analyze_cannot_train(self):
        with mock.patch('os.chdir'), mock.patch('sys.stderr'):
            with self.assertRaises(SystemExit):
                cli.main(['task', 'final-test'])
            with self.assertRaises(SystemExit):
                cli.main(['analyze', 'scale', '--stage', 'train'])


if __name__ == '__main__':
    unittest.main()
