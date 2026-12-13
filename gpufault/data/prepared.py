"""Read and audit prepared graphs; never rebuild implicitly or read final-test labels."""
from pathlib import Path
import json
import numpy as np
from gpufault.data.audit_instruction_mapping import sha256
from gpufault.analysis.analyze_dynamic_inputs import read_dynamic
from gpufault.data.graph_data import normalize_counts


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def training_profile_mean(arrays):
    ids = np.unique(arrays['train_input'])
    if not np.array_equal(ids, np.arange(12)):
        raise ValueError('Expected training input indices 0..11')
    return arrays['dynamic'][ids].astype(np.float64).mean(axis=0).astype(np.float32)


def load_prepared(program):
    """Read existing artifacts and verify their canonical ordering, not rebuild them."""
    folder = Path('results/graph_preparation') / program
    audit = read_json(folder / 'audit.json')
    if sha256(folder / 'data.npz') != audit['data_sha256']:
        raise ValueError(f'{program}: prepared data hash mismatch')
    arrays = dict(np.load(folder / 'data.npz', allow_pickle=False))
    nodes = read_json(folder / 'nodes.json')
    keys = [(n['kernel'], n['pc']) for n in nodes]
    n = len(nodes)
    if len(set(keys)) != n or n != audit['nodes'] or len(arrays['embeddings']) != n:
        raise ValueError(f'{program}: inconsistent/ambiguous node table')
    if arrays['dynamic'].shape != (15, n, 2):
        raise ValueError(f'{program}: bad dynamic shape')
    for split, expected in [('train', set(range(12))), ('validation', {12, 13, 14})]:
        labels, ids = arrays[split + '_label'], arrays[split + '_input']
        targets, context = arrays[split + '_node'], arrays[split + '_context']
        if (set(ids) != expected or not set(labels) <= {0, 1, 2}
                or len(labels) != len(ids) or len(labels) != len(targets)
                or len(labels) != len(context) or context.ndim != 2
                or (targets < 0).any() or (targets >= n).any()):
            raise ValueError(f'{program}: bad {split} grouping/rows/targets')
        if sha256(Path('datasets/splits', program, split + '.csv')) != audit['splits'][split]['sha256']:
            raise ValueError(f'{program}: source split changed')
    for name, value in arrays.items():
        if not np.isfinite(value).all(): raise ValueError(f'{program}: nonfinite {name}')
    for name in ('cfg', 'rdg'):
        e = arrays[name]
        if e.ndim != 2 or e.shape[0] != 2 or (e < 0).any() or (e >= n).any():
            raise ValueError(f'{program}: invalid {name} edges')
    source = Path('datasets/datasets') / program
    for name, expected in audit['sources'].items():
        if sha256(source / name) != expected: raise ValueError(f'{program}: source changed: {name}')
    values, columns, _, _ = read_dynamic(program, source / 'inputs_di_count.csv',
                                        source / 'pc_extraction.txt',
                                        [f'{program}_{i}' for i in range(1, 16)])
    lookup = {k: i for i, k in enumerate(keys)}
    counts = np.zeros((15, n), dtype=np.float32)
    for column, key in columns.items(): counts[:, lookup[key]] = values[column].to_numpy()
    if not np.array_equal(normalize_counts(counts), arrays['dynamic']):
        raise ValueError(f'{program}: global count ordering differs from node ordering')
    training_profile_mean(arrays)
    return arrays
