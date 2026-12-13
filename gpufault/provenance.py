"""Explicit historical-source verification, separate from active-code provenance.

Historical code hashes refer to bytes in the immutable migration archive, NOT to
the refactored implementation. Original result metadata is never rewritten.
"""
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import zipfile

from gpufault.io import ROOT, read_json, sha256

LEGACY = ROOT/'reproducibility/legacy/2026-12-06'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_snapshot_identity(identity, artifact_root=ROOT):
    """Verify recorded source bytes, never substitute today's code for an old run."""
    snapshot = identity['source_snapshot']
    relative = relative_recorded_path(snapshot['path'], artifact_root)
    path = Path(artifact_root)/relative
    require(path.is_file() and sha256(path) == snapshot['sha256'], 'Source snapshot damaged/missing')
    with zipfile.ZipFile(path) as archive:
        files = json.loads(archive.read('SOURCE_MANIFEST.json'))
        signature = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        require(signature == snapshot['content_signature'], 'Source content signature mismatch')
        for name, expected in files.items():
            require(not Path(name).is_absolute() and '..' not in Path(name).parts,
                    'Unsafe archived source path')
            require(hashlib.sha256(archive.read(name)).hexdigest() == expected, f'Damaged source: {name}')
        for name, expected in identity.get('code', {}).items():
            require(files.get(name) == expected, f'Unrecorded source: {name}')
        for name, expected in identity.get('sources', {}).items():
            relative = relative_recorded_path(name, artifact_root)
            if relative in files:
                require(files[relative] == expected, f'Archived configuration differs: {relative}')
            else:
                actual = Path(artifact_root)/relative
                require(actual.is_file() and sha256(actual) == expected, f'Artifact source differs: {relative}')
    return True


@lru_cache(maxsize=1)
def archive_manifest():
    manifest = read_json(LEGACY/'manifest.json')
    require(sha256(LEGACY/'source.zip') == manifest['archive_sha256'], 'Historical source archive corrupted')
    return manifest


def relative_recorded_path(value, artifact_root=ROOT):
    value = str(value).replace('\\', '/')
    current = ROOT.as_posix()
    old_root = 'E:/files/code_pycharm/GPUFaultDetection'
    for prefix in (Path(artifact_root).as_posix(), current, old_root):
        if value.lower().startswith(prefix.lower()+'/'):
            return value[len(prefix)+1:]
    if ':' in value or value.startswith('/') or '..' in Path(value).parts:
        raise ValueError(f'Unrecognized external recorded path: {value}')
    return value


def verify_recorded_file(name, expected, artifact_root=ROOT):
    relative = relative_recorded_path(name, artifact_root)
    path = Path(artifact_root)/relative
    if path.is_file() and sha256(path) == expected:
        return 'working_artifact'
    # Dataset policy and artifacts must match actual working files, never an old copy.
    archived_source = relative.startswith('scripts/') or relative in {
        'pyproject.toml', 'uv.lock', 'requirements-graph.txt', 'requirements-graph.lock.txt',
        'config/graph_experiment.json', 'config/global_count_experiment.json',
        'config/module_ablations.json', 'config/candidate_experiments.json'}
    if archived_source:
        manifest = archive_manifest()
        entry = manifest['files'].get(relative)
        require(entry is not None and entry['sha256'] == expected, f'Unknown historical source: {relative}')
        with zipfile.ZipFile(LEGACY/'source.zip') as archive:
            require(hashlib.sha256(archive.read(relative)).hexdigest() == expected,
                    f'Historical source differs: {relative}')
        return 'archived_source'
    require(path.is_file() and sha256(path) == expected, f'Historical data/artifact differs: {relative}')
    return 'working_artifact'


def validate_historical(folder, expected_identity=None, arrays=None, artifact_root=ROOT):
    """Recompute validation metrics; verify saved sources against the snapshot."""
    import numpy as np
    import pandas as pd
    from gpufault.training.train_classical_baselines import evaluate
    folder = Path(folder)
    report = read_json(folder/'metrics.json')
    ident = report['identity']
    if expected_identity is not None:
        require(ident == expected_identity, f'{folder}: historical identity mismatch')
    signature = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()
    require(report['signature'] == signature, f'{folder}: invalid historical signature')
    state = read_json(folder/'run_state.json')
    require(state['status'] == 'complete' and state['signature'] == signature, f'{folder}: incomplete historical run')
    for key in ('code', 'sources'):
        for name, expected in ident.get(key, {}).items():
            verify_recorded_file(name, expected, artifact_root)
    program = report['program']
    if 'data' in ident:
        verify_recorded_file(f'results/graph_preparation/{program}/data.npz', ident['data'], artifact_root)
        verify_recorded_file(f'results/graph_preparation/{program}/audit.json', ident['audit'], artifact_root)
    for file, field in [('best_model.pt', 'checkpoint_sha256'), ('validation_predictions.csv', 'predictions_sha256'),
                        ('epochs.json', 'epochs_sha256')]:
        if field in report:
            require(sha256(folder/file) == report[field], f'{folder}: damaged {file}')
    frame = pd.read_csv(folder/'validation_predictions.csv')
    probabilities = frame[['p_0', 'p_1', 'p_2']].to_numpy()
    require(np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all() and
            np.allclose(probabilities.sum(1), 1, atol=1e-6), f'{folder}: invalid probabilities')
    require(np.array_equal(probabilities.argmax(1), frame.predicted_label), f'{folder}: wrong argmax')
    if arrays is not None:
        require(np.array_equal(frame.true_label, arrays['validation_label']) and
                np.array_equal(frame.input_number, arrays['validation_input']+1) and
                np.array_equal(frame.node_id, arrays['validation_node']), f'{folder}: different validation rows')
    require(evaluate(frame.true_label.to_numpy(), frame.predicted_label.to_numpy()) == report['metrics'],
            f'{folder}: historical metrics mismatch')
    for inp, group in frame.groupby('input_number'):
        require(evaluate(group.true_label.to_numpy(), group.predicted_label.to_numpy()) ==
                report['per_input'][f'{program}_{inp}'], f'{folder}: input metrics mismatch')
    logs = read_json(folder/'epochs.json')
    require(len(logs) == report['completed_epochs'], f'{folder}: epoch count mismatch')
    best = max(logs, key=lambda row: row['validation_macro_f1'])
    require(best['epoch'] == report['best_epoch'] and best['validation_macro_f1'] == report['metrics']['macro_f1'],
            f'{folder}: wrong best epoch')
    return report


def historical(program, variant, seed, arrays):
    root = ROOT/'results'/('static_dual_flow' if variant == 'static' else 'input_aware_dual_flow')/program/f'seed_{seed}'
    if not all((root/name).exists() for name in ('metrics.json', 'best_model.pt', 'validation_predictions.csv')):
        return None
    report = validate_historical(root, arrays=arrays)
    require(report['program'] == program and report['variant'] == variant and report['seed'] == seed,
            f'{root}: wrong historical reference')
    return report


def recorded_identity(program, variant, seed, config, stage, environment, arrays):
    # Transitional adapter for reading frozen simple-concat results. No synthetic
    # current-code identity is substituted for their original identity.
    path = ROOT/'results/module_ablations'/variant/program/f'seed_{seed}'/'metrics.json'
    identity = read_json(path)['identity']
    require(identity['program'] == program and identity['variant'] == variant and identity['seed'] == seed,
            'Wrong recorded reference')
    return identity
