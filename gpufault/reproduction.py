"""Portable data/result verification, delivery bundles and isolated historical replay."""
from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import zipfile

from gpufault.io import ROOT, read_json, sha256
from gpufault.provenance import LEGACY, archive_manifest


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def checked_member(name):
    """Reject Windows and POSIX zip traversal before writing anything."""
    name = name.replace('\\', '/')
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or ':' in name or not p.parts:
        raise ValueError(f'Unsafe archive member: {name}')
    return p.as_posix()


def verify_manifest(path, root=ROOT):
    manifest = read_json(path)
    missing, changed = [], []
    for name, entry in manifest['files'].items():
        name = checked_member(name)
        file = root/name
        if not file.is_file():
            missing.append(name)
        elif file.stat().st_size != entry['bytes'] or sha256(file) != entry['sha256']:
            changed.append(name)
    return {'status': 'passed' if not missing and not changed else 'failed',
            'expected_files': len(manifest['files']), 'missing': missing, 'changed': changed}


def import_data(archive_path):
    archive_path = Path(archive_path).resolve()
    manifest = read_json(ROOT/'reproducibility/public_dataset.json')
    if sha256(archive_path) != manifest['archive_sha256']:
        raise ValueError('Dataset archive SHA-256 differs from the frozen public release')
    expected = manifest['files']
    with zipfile.ZipFile(archive_path) as archive:
        # Validate every name and payload before extraction. Ignore harmless folder entries.
        members = {}
        for item in archive.infolist():
            name = checked_member(item.filename)
            if item.is_dir():
                continue
            destination = 'datasets/'+name
            if destination not in expected or destination in members:
                raise ValueError(f'Unexpected/duplicate dataset entry: {name}')
            members[destination] = item
        if set(members) != set(expected):
            raise ValueError('Dataset archive has missing files')
        import hashlib
        for name, item in members.items():
            entry = expected[name]
            if item.file_size != entry['bytes'] or hashlib.sha256(archive.read(item)).hexdigest() != entry['sha256']:
                raise ValueError(f'Dataset payload differs: {name}')
            target = ROOT/name
            if target.exists() and sha256(target) != entry['sha256']:
                raise ValueError(f'Refusing to overwrite changed data: {target}')
        for name, item in members.items():
            target = ROOT/name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item) as source, target.open('wb') as output:
                    shutil.copyfileobj(source, output)
    print(json.dumps(verify_manifest(ROOT/'reproducibility/public_dataset.json', ROOT), ensure_ascii=False))


def verify_splits():
    audit = read_json(ROOT/'results/input_split_audit.json')
    checked = 0
    for program, record in audit['programs'].items():
        for split, item in record['splits'].items():
            path = ROOT/'datasets/splits'/program/(split+'.csv')
            if not path.is_file() or sha256(path) != item['output_sha256']:
                raise ValueError(f'Split differs or missing: {path}')
            checked += 1
    return checked


def audit(scope='all', metrics=False):
    report = {'schema_version': 1, 'status': 'passed', 'scope': scope,
              'test_label_values_read': False}
    archive_manifest.cache_clear()
    manifest = archive_manifest()
    import hashlib
    with zipfile.ZipFile(LEGACY/'source.zip') as archive:
        for name, entry in manifest['files'].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != entry['sha256']:
                raise ValueError(f'Historical source entry damaged: {name}')
    report['historical_source_files'] = len(manifest['files'])
    if scope in ('all', 'data'):
        report['data'] = verify_manifest(ROOT/'reproducibility/public_dataset.json')
        report['splits_verified'] = verify_splits()
    if scope in ('all', 'results'):
        report['original_results'] = verify_manifest(ROOT/'reproducibility/original_results.json')
    if metrics:
        from gpufault.provenance import validate_historical
        count = 0
        for folder in ('static_dual_flow', 'input_aware_dual_flow', 'global_count_comparison', 'module_ablations'):
            for file in (ROOT/'results'/folder).rglob('metrics.json'):
                if 'smoke' in file.relative_to(ROOT/'results'/folder).parts:
                    continue
                validate_historical(file.parent)
                count += 1
        report['historical_training_metrics_verified'] = count
        from gpufault.evaluation.candidate_analysis import frozen_features, load_record
        from gpufault.training.engine import load_config
        candidate_count, semantic_count = 0, 0
        prepared = {}
        for file in (ROOT/'results/candidates').rglob('metrics.json'):
            if 'smoke' in file.parts:
                continue
            item = read_json(file)
            if 'corpus_signature' in item.get('identity', {}):
                from gpufault.data.semantic_data import verify_semantic_artifacts
                from gpufault.provenance import verify_snapshot_identity
                verify_semantic_artifacts(file.parent)
                verify_snapshot_identity(item['identity'])
                corpus = read_json(file.parent/'corpus.json')
                for name, expected in corpus['sources'].items():
                    if sha256(ROOT/name) != expected:
                        raise ValueError(f'Semantic corpus source differs: {name}')
                semantic_count += 1
                continue
            if item.get('method') not in ('scale', 'propagation', 'rdg_direction', 'instruction_bit', 'combined', 'semantic_message'):
                continue
            method, program = item['method'], item['program']
            # variant/program/seed/metrics.json -> experiment root
            root = file.parents[3]
            config = load_config(method)
            if method == 'semantic_message':
                from gpufault.data.semantic_data import prepare_message_data
                arrays, feature_audit = prepare_message_data(program, item['variant'], item['seed'], root,
                                                             config['semantic_message']['encoder'])
            else:
                key = (root, program, method)
                if key not in prepared:
                    prepared[key] = frozen_features(root, program, method)
                arrays, feature_audit = prepared[key]
            load_record(method, root, program, item['variant'], item['seed'], arrays, feature_audit, config)
            candidate_count += 1
        report['candidate_training_metrics_verified'] = candidate_count
        report['semantic_pretraining_runs_verified'] = semantic_count
    for item in report.values():
        if isinstance(item, dict) and item.get('status') == 'failed':
            report['status'] = 'failed'
    write_json(ROOT/'results/current/verification/project_audit.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report['status'] != 'passed':
        raise SystemExit(1)
    return report


# Recipes use the unchanged source snapshot, so old model pickle module paths,
# preprocessing behavior and settings remain available without active duplicate code.
RECIPES = {
    'tests': ('current', None),
    'statistics': ('historical-classical', 'scripts.explore_data'),
    'sensitivity': ('historical-classical', 'scripts.analyze_input_sensitivity'),
    'dynamic-analysis': ('historical-classical', 'scripts.analyze_dynamic_inputs'),
    'prepare-classical': ('historical-classical', 'scripts.prepare_classical_features'),
    'classical': ('historical-classical', 'scripts.train_classical_baselines'),
    'week1-report': ('historical-classical', 'scripts.build_week1_report'),
    'freeze': ('historical-classical', 'scripts.freeze_classical_baselines'),
    'final-test': ('historical-classical', 'scripts.evaluate_frozen_baselines'),
    'prepare-opcode': ('historical-classical', 'scripts.prepare_opcode_features'),
    'robustness': ('historical-classical', 'scripts.run_feature_robustness'),
    'instruction-audit': ('current', 'scripts.audit_instruction_mapping'),
    'graph': ('current', 'scripts.run_graph_experiment'),
    'graph-audit': ('current', 'scripts.audit_graph_results'),
    'graph-report': ('current', 'scripts.build_graph_report'),
    'global': ('current', 'scripts.run_global_count_experiment'),
    'global-report': ('current', 'scripts.analyze_global_count_results'),
    'ablations': ('current', 'scripts.run_module_ablations'),
    'ablation-report': ('current', 'scripts.analyze_module_ablations'),
    'profiles': ('current', 'scripts.diagnose_input_profiles'),
}


def environment_expected(profile):
    if profile == 'current':
        import tomllib
        config = tomllib.loads((ROOT/'pyproject.toml').read_text(encoding='utf-8'))
        return dict(item.split('==', 1) for item in config['project']['dependencies'])
    return read_json(LEGACY/'classical-installed.json')


def require_environment(profile):
    differences = []
    for name, expected in environment_expected(profile).items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        if actual != expected:
            differences.append(f'{name}: expected {expected}, got {actual}')
    if differences:
        raise ValueError('\n'.join(differences)+f'\nRun: uv run --no-sync python main.py env --profile {profile}')


def switch_environment(profile):
    """Explicitly replace the one .venv; never create a parallel scientific environment."""
    if profile == 'current':
        project = ROOT
    else:
        project = ROOT/'tmp/historical-classical-profile'
        project.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(LEGACY/'source.zip') as archive:
            for name in ('pyproject.toml', 'uv.lock', '.python-version'):
                (project/name).write_bytes(archive.read(name))
    env = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(ROOT/'.venv'))
    # Do not execute uv from inside a locked Python interpreter on Windows.
    command = ['uv', 'sync', '--locked', '--project', str(project)]
    print(' '.join(command), flush=True)
    raise SystemExit(subprocess.call(command, cwd=ROOT, env=env))


def prepare_replay(directory, include_data=True):
    directory = Path(directory).resolve()
    # A fresh destination prevents mixing original evidence with new output.
    if directory == ROOT or ROOT.is_relative_to(directory):
        raise ValueError('Use a fresh reproduction subdirectory, never the project root/ancestor')
    marker = directory/'reproduction.json'
    manifest = archive_manifest()
    if marker.exists():
        if read_json(marker)['source_archive_sha256'] != manifest['archive_sha256']:
            raise ValueError('Reproduction snapshot mismatch')
        if include_data and not (directory/'datasets/datasets').is_dir():
            raise ValueError('This replay directory has no data; prepare a fresh directory after importing data')
        return directory
    if include_data and not (ROOT/'datasets/datasets').is_dir():
        raise ValueError('Import the public data before preparing a historical experiment replay')
    if directory.exists() and any(directory.iterdir()):
        raise ValueError('Reproduction destination must be empty')
    directory.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(LEGACY/'source.zip') as archive:
        for name, entry in manifest['files'].items():
            target = directory/checked_member(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))
    # Independent copies prevent historical writers from modifying frozen data.
    (directory/'datasets').mkdir()
    source = ROOT/'datasets/datasets'
    if include_data and source.is_dir():
        shutil.copytree(source, directory/'datasets/datasets')
    if include_data and (ROOT/'datasets/splits').is_dir():
        shutil.copytree(ROOT/'datasets/splits', directory/'datasets/splits')
    # Only the split manifest is copied. Every model is trained in this workspace.
    for name in ('input_split_audit.json',):
        source = ROOT/'results'/name
        destination = directory/'results'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination)
        elif source.is_file():
            shutil.copy2(source, destination)
    write_json(marker, {'source_archive_sha256': manifest['archive_sha256'],
                        'training_outputs_copied': False,
                        'raw_data_copied': include_data and (ROOT/'datasets/datasets').is_dir(), 'commands': []})
    return directory


def replay(recipe, directory, arguments=(), allow_final_test=False):
    if recipe not in RECIPES:
        raise ValueError(f'Unknown recipe: {recipe}')
    if recipe in ('final-test', 'statistics') and not allow_final_test:
        raise ValueError('This historical recipe reads final-test labels; pass --allow-final-test explicitly')
    profile, module = RECIPES[recipe]
    require_environment(profile)
    directory = prepare_replay(directory, include_data=recipe != 'tests')
    manifest = archive_manifest()
    # Refuse silently edited replay sources; use active code for new experiments.
    for name, entry in manifest['files'].items():
        if name.startswith('notes/'):
            continue  # Historical report builders legitimately rewrite their reports.
        if sha256(directory/name) != entry['sha256']:
            raise ValueError(f'Replay source changed: {name}; prepare a fresh directory')
    if recipe == 'graph-audit':
        # The old audit hardcodes hashes of the author's frozen classical result
        # files, which include run timings. Fresh runs need semantic verification.
        from gpufault.provenance import validate_historical
        programs = read_json(directory/'config/input_split.json')['programs']
        verified, missing = [], []
        for variant, folder in (('static', 'static_dual_flow'), ('dynamic', 'input_aware_dual_flow')):
            for program in programs:
                for seed in (42, 43, 44):
                    run = directory/'results'/folder/program/f'seed_{seed}'
                    if not (run/'metrics.json').is_file():
                        missing.append(str(run.relative_to(directory)))
                    else:
                        report = validate_historical(run, artifact_root=directory)
                        if (report['variant'], report['program'], report['seed']) != (variant, program, seed):
                            raise ValueError('Replayed run identity differs')
                        verified.append(str(run.relative_to(directory)))
        result = {'status': 'complete' if not missing else 'incomplete', 'completed_runs': len(verified),
                  'expected_runs': 66, 'missing': missing,
                  'checks': 'archived sources, actual data, saved probabilities, metrics and best epochs',
                  'fresh_classical_bytes_compared_with_original': False}
        write_json(directory/'results/graph_comparison/audit.json', result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        status = 0 if not missing else 2
    elif module is None:
        command = [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', *arguments]
    else:
        command = [sys.executable, '-m', module, *arguments]
    if recipe != 'graph-audit':
        env = dict(os.environ)
        env.pop('PYTHONPATH', None)
        print('Replay:', ' '.join(command), '\nWorking directory:', directory, flush=True)
        status = subprocess.call(command, cwd=directory, env=env)
    record = read_json(directory/'reproduction.json')
    record['commands'].append({'recipe': recipe, 'arguments': list(arguments), 'return_code': status,
                               'environment_profile': profile})
    write_json(directory/'reproduction.json', record)
    raise SystemExit(status)


def package(destination, include_results=True):
    """Include ignored checkpoints explicitly; exclude envs, caches and third-party data."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError('Package already exists; use a new filename')
    allowed_dirs = ('gpufault', 'config', 'tests', 'notes', 'docs', 'reproducibility')
    paths = [ROOT/name for name in ('main.py', 'README.md', 'AGENTS.md', 'pyproject.toml',
                                  'uv.lock', '.python-version', '.gitignore')]
    for name in allowed_dirs + (('results',) if include_results else ()):
        paths.extend(p for p in (ROOT/name).rglob('*') if p.is_file() and
                     '__pycache__' not in p.parts and not p.name.endswith('.lock') and
                     'reproductions' not in p.relative_to(ROOT/name).parts)
    # uv.lock at root is intentionally included; run.lock files are not.
    paths = sorted(set(p for p in paths if p.is_file()))
    entries = {p.relative_to(ROOT).as_posix(): {'sha256': sha256(p), 'bytes': p.stat().st_size} for p in paths}
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.tmp')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for p in paths:
            archive.write(p, p.relative_to(ROOT).as_posix())
        archive.writestr('DELIVERY_MANIFEST.json', json.dumps({'includes_results': include_results,
                          'public_data_included': False, 'files': entries}, ensure_ascii=False, indent=2))
    temporary.replace(destination)
    write_json(destination.with_suffix('.sha256.json'), {'file': destination.name,
               'sha256': sha256(destination), 'files': len(entries), 'bytes': destination.stat().st_size})
    print(f'Saved {destination} ({len(entries)} files); data: main.py data import --archive <Sera-DI.zip>')


def doctor(require_cuda=False):
    require_environment('current')
    import platform
    import torch
    def portable(path):
        try:
            return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            return '<external interpreter>'
    report = {'python': platform.python_version(), 'executable': portable(sys.executable),
              'prefix': portable(sys.prefix), 'packages': environment_expected('current'),
              'cuda_available': torch.cuda.is_available(), 'cuda_build': torch.version.cuda,
              'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              'single_project_environment': not (ROOT/'.venv-graph').exists()}
    if require_cuda and not report['cuda_available']:
        raise ValueError('CUDA was requested but is unavailable')
    if require_cuda:
        with torch.no_grad():
            values = torch.ones((2, 2), device='cuda')
            product = values @ values
            target = torch.zeros_like(product)
            target.index_add_(0, torch.tensor([0, 1], device='cuda'), product)
            if not torch.isfinite(target).all():
                raise ValueError('CUDA operator check failed')
            torch.cuda.synchronize()
        report['cuda_operators_verified'] = True
    write_json(ROOT/'results/current/verification/environment.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report
