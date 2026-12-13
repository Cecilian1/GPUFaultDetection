"""Train-fitted candidate features; no test split loading, no graph rebuild."""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import re

import numpy as np
import pandas as pd

from gpufault.analysis.analyze_dynamic_inputs import read_dynamic
from gpufault.data.prepared import load_prepared, read_json


CATEGORIES = (
    ('integer', ('IADD3', 'IMAD', 'IABS')),
    ('floating', ('FFMA', 'FMUL', 'FADD', 'DFMA', 'DADD', 'DMUL', 'MUFU')),
    ('compare_select', ('ISETP', 'FSETP', 'DSETP', 'FCHK', 'SEL', 'FSEL')),
    ('logical_shift', ('LOP3', 'PLOP3', 'SHF', 'PRMT')),
    ('move_convert', ('MOV', 'BMOV', 'S2R', 'CS2R', 'P2R', 'SHFL', 'F2F', 'I2F', 'F2I')),
    ('global_memory', ('LDG', 'STG')),
    ('shared_memory', ('LDS', 'STS')),
    ('control_sync', ('BRA', 'BAR', 'BSSY', 'BSYNC', 'EXIT', 'RET', 'BREAK', 'CALL')),
    ('address', ('LEA',)),
    ('other', ('NOP',)),
)
OP_CATEGORY = {op: i for i, (_, ops) in enumerate(CATEGORIES) for op in ops}
PROPAGATION_NAMES = ('reachable', 'LDG', 'STG', 'LDS', 'STS', 'predicate_defs')
BLOCK_DIMS = {'scale': 1, 'propagation': 6, 'instruction_bit': 330}


def array_digest(value):
    a = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(a.dtype).encode())
    digest.update(str(a.shape).encode())
    digest.update(a.tobytes())
    return digest.hexdigest()


def fit_scale(raw, training_indices):
    raw = np.asarray(raw, dtype=np.float64)
    selected = raw[np.asarray(training_indices, dtype=np.int64)]
    if selected.ndim != 2 or not len(selected) or not np.isfinite(raw).all():
        raise ValueError('Invalid scaling source')
    mean, scale = selected.mean(0), selected.std(0)
    scale = np.where(scale == 0, 1., scale)
    transformed = ((raw-mean)/scale).astype(np.float32)
    if not np.isfinite(transformed).all():
        raise ValueError('Nonfinite scaled features')
    return transformed, {'mean': mean.tolist(), 'scale': scale.tolist(), 'fit_rows': len(selected)}


def execution_scale(counts):
    """Counts already ordered by complete kernel/PC; only twelve INPUTS fit scale."""
    counts = np.asarray(counts)
    if counts.ndim != 2 or counts.shape[0] != 15 or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError('Expected nonnegative counts for inputs 1..15')
    if (counts != np.floor(counts)).any():
        raise ValueError('Expected integer counts')
    totals = [sum(int(v) for v in row) for row in counts]
    if max(totals) > 2**53:
        raise ValueError('Count totals exceed exact float64 integer range')
    values = np.log1p(np.array(totals, dtype=np.float64))[:, None]
    scaled, audit = fit_scale(values, np.arange(12))
    return scaled, audit | {'total_counts': totals, 'fit_inputs': list(range(1, 13))}


def propagation_statistics(nodes, rdg):
    """Conservative static closure on ORIGINAL producer->consumer RDG only."""
    n = len(nodes)
    successors = [set() for _ in range(n)]
    edges = np.asarray(rdg)
    if edges.ndim != 2 or edges.shape[0] != 2 or (edges < 0).any() or (edges >= n).any():
        raise ValueError('Invalid original RDG')
    for src, dst in edges.T:
        successors[int(src)].add(int(dst))
    predicates = [any(re.fullmatch(r'(?:UP|P)\d+', r) for r in node.get('defs', [])) for node in nodes]
    raw = np.zeros((n, 6), dtype=np.float64)
    for target in range(n):
        visited, pending = {target}, list(successors[target])
        while pending:
            node = pending.pop()
            if node not in visited:
                visited.add(node)
                pending.extend(successors[node]-visited)
        visited.remove(target)
        raw[target, 0] = len(visited)
        for j, op in enumerate(('LDG', 'STG', 'LDS', 'STS'), 1):
            raw[target, j] = sum(nodes[i]['op'] == op for i in visited)
        raw[target, 5] = sum(predicates[i] for i in visited)
    observed = Counter(node['op'] for node in nodes)
    unclassified_memory = {op: count for op, count in observed.items()
                           if op.startswith(('LD', 'ST', 'ATOM', 'RED')) and op not in ('LDG', 'STG', 'LDS', 'STS')}
    return raw, {'feature_names': list(PROPAGATION_NAMES),
                 'unclassified_memory_opcodes': unclassified_memory,
                 'closure_policy': 'original RDG, full reachability, unique nodes, excludes target; not a dynamic trace'}


def instruction_categories(nodes):
    ids = np.array([OP_CATEGORY.get(node['op'], 9) for node in nodes], dtype=np.int64)
    unknown = Counter(node['op'] for node in nodes if node['op'] not in OP_CATEGORY)
    return ids, {'categories': [{'name': name, 'opcodes': list(ops)} for name, ops in CATEGORIES],
                 'unknown_opcodes': dict(unknown), 'NOP_count': sum(node['op'] == 'NOP' for node in nodes),
                 'joint_encoding': 'category one-hot (10), category*32 + raw bit one-hot (320)'}


def validate_bits(bits):
    a = np.asarray(bits)
    if not np.isfinite(a).all() or (a != np.floor(a)).any() or ((a < 0) | (a > 31)).any():
        raise ValueError('Raw fip_pos must be an integer in 0..31')
    return a.astype(np.int64)


def prepare_features(program, method):
    """Only train/validation sources are opened; prepared legacy arrays stay intact."""
    arrays = load_prepared(program)
    folder = Path('results/graph_preparation')/program
    nodes = read_json(folder/'nodes.json')
    blocks = {'scale': ('scale',), 'propagation': ('propagation',),
              'rdg_direction': (), 'instruction_bit': ('instruction_bit',),
              'combined': ('scale', 'propagation', 'instruction_bit')}[method]
    data = dict(arrays)
    audit = {'program': program, 'method': method, 'blocks': list(blocks),
             'fit_inputs': list(range(1, 13)), 'validation_inputs': [13, 14, 15],
             'test_labels_accessed': False}
    if 'scale' in blocks:
        source = Path('datasets/datasets')/program
        values, mapping, _, _ = read_dynamic(program, source/'inputs_di_count.csv', source/'pc_extraction.txt',
                                             [f'{program}_{i}' for i in range(1, 16)])
        lookup = {(node['kernel'], node['pc']): i for i, node in enumerate(nodes)}
        counts = np.zeros((15, len(nodes)), dtype=np.int64)
        for column, key in mapping.items():
            counts[:, lookup[key]] = values[column].to_numpy()
        data['candidate_scale'], audit['scale'] = execution_scale(counts)
    if 'propagation' in blocks:
        raw, policy = propagation_statistics(nodes, arrays['rdg'])
        transformed, scaler = fit_scale(np.log1p(raw), arrays['train_node'])
        data['candidate_propagation'] = transformed
        audit['propagation'] = policy | {'scaler': scaler, 'raw_statistics_sha256': array_digest(raw),
                                         'original_rdg_sha256': array_digest(arrays['rdg'])}
    if 'instruction_bit' in blocks:
        data['candidate_category'], audit['instruction_bit'] = instruction_categories(nodes)
        for split in ('train', 'validation'):
            path = Path('datasets/splits')/program/f'{split}.csv'
            bits = validate_bits(pd.to_numeric(pd.read_csv(path, usecols=['fip_pos'], dtype='string')['fip_pos'],
                                               errors='raise').to_numpy(dtype=np.float64))
            if len(bits) != len(arrays[split+'_label']):
                raise ValueError(f'{program}: bit feature rows differ from prepared data')
            data[split+'_bit'] = bits
    feature_arrays = {k: v for k, v in data.items() if k.startswith('candidate_') or k.endswith('_bit')}
    audit['feature_hashes'] = {k: array_digest(v) for k, v in feature_arrays.items()}
    return data, audit
