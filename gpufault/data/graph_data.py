"""Audited static possible-dependency graphs; no test-label loading."""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from gpufault.data.audit_instruction_mapping import normalize_offset, sha256
from gpufault.data.classical_features import load_split, NUMERIC_COLUMNS
from gpufault.analysis.analyze_dynamic_inputs import read_dynamic


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def instruction_texts(path):
    result = {}
    kernel = None
    for raw in Path(path).read_text(encoding='utf-8-sig').splitlines():
        if raw.startswith('kernel_name:'):
            kernel = raw.split(':', 1)[1].strip()
        elif raw.strip():
            pc, text, *_ = raw.split('\t')
            key = (kernel, normalize_offset(pc))
            if key in result and result[key] != text:
                raise ValueError(f'ambiguous instruction {key}')
            result[key] = text.strip()
    return result


def tokens(text):
    text = re.sub(r'(?<!\w)-?(?:0x[0-9a-fA-F]+|\d+(?:\.\d+)?)(?!\w)', ' IMM ', text)
    return re.findall(r'!?[A-Za-z_][A-Za-z_0-9]*|[@.\[\]]', text)


def reaching_edges(nodes, cfg):
    """Conservative reaching definitions, including loops and predicated writes."""
    preds = defaultdict(list)
    for a, b in cfg:
        preds[b].append(a)
    incoming = [set() for _ in nodes]
    outgoing = [set() for _ in nodes]
    changed = True
    while changed:
        changed = False
        for i, node in enumerate(nodes):
            new_in = set().union(*(outgoing[p] for p in preds[i]))
            old = new_in if node['predicated'] else {(r, w) for r, w in new_in if r not in node['defs']}
            new_out = old | {(r, i) for r in node['defs']}
            if new_out != outgoing[i]:
                changed = True
            incoming[i], outgoing[i] = new_in, new_out
    return sorted({(w, i) for i, node in enumerate(nodes) for r, w in incoming[i] if r in node['uses']})


def control_edges(nodes, labels):
    edges, returns, breaks = set(), defaultdict(list), defaultdict(set)
    # BSSY establishes a reconvergence target, not an immediate jump.
    for i, node in enumerate(nodes):
        if node['op'] == 'BSSY':
            barrier = re.search(r'\bB\d+\b', node['text']).group()
            breaks[barrier].add(labels[node['target']])
        if node['op'] == 'CALL':
            if i + 1 == len(nodes):
                raise ValueError('call without return continuation')
            returns[node['target']].append(i + 1)
    for i, node in enumerate(nodes):
        op, target = node['op'], node['target']
        fallthrough = i + 1 < len(nodes)
        # RET's annotation names the caller kernel, not the continuation address.
        if op == 'RET':
            candidates = returns[node['function']]
            if not candidates:
                raise ValueError(f'unresolved RET in {node["function"]}')
            edges.update((i, j) for j in candidates)
            fallthrough = node['predicated'] and fallthrough
        elif op in {'BRA', 'JMP', 'CALL'}:
            if target not in labels:
                raise ValueError(f'unresolved {op} target: {node["text"]}')
            edges.add((i, labels[target]))
            fallthrough = node['predicated'] and fallthrough
        elif op == 'BREAK':
            barrier = re.search(r'\bB\d+\b', node['text']).group()
            if not breaks[barrier]:
                raise ValueError(f'unresolved BREAK {barrier}')
            edges.update((i, j) for j in breaks[barrier])
            fallthrough = (node['predicated'] or bool(re.search(r'BREAK\s+!?P\d+', node['text']))) and fallthrough
        elif op in {'EXIT', 'KILL'}:
            fallthrough = node['predicated'] and fallthrough
        if fallthrough:
            # Functions laid out after EXIT must not accidentally connect.
            if nodes[i + 1]['function'] == node['function']:
                edges.add((i, i + 1))
    return sorted(edges)


def parse_lrm(path, texts):
    """Read nvdisasm LRM markers: ^ writes, v reads, x read/write.

    Column positions come from each function's register header, not operand
    heuristics. This includes wide registers and predicate registers.
    """
    kernels = sorted({k for k, _ in texts})
    groups, current = {}, None
    header = None
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        code, _, comment = line.partition('//')
        if re.search(r'\.global\s+', code):
            symbol = re.search(r'\.global\s+(\S+)', code).group(1)
            matches = [k for k in kernels if re.match(r'_Z\d+' + re.escape(k.split('(')[0]), symbol)]
            if len(matches) != 1:
                raise ValueError(f'ambiguous global {symbol}: {matches}')
            current = matches[0]
            groups[current] = {'nodes': [], 'labels': {}, 'pending': [], 'function': symbol}
        if '# ' in comment and re.search(r'#\s+0', comment):
            header = []
            for section, part in enumerate(comment.split('|')[1:-1]):
                m = re.search(r'#\s+(\d+)', part)
                if m:
                    header.append((section, m.start(1), len(m.group(1)), 'R' if section == 0 else 'P'))
        if current is None:
            continue
        g = groups[current]
        lab = re.match(r'^([\w.$]+):', code.strip())
        if lab:
            label = lab.group(1)
            g['pending'].append(label)
            if label.startswith('$_Z'):
                g['function'] = label
        m = re.search(r'/\*([0-9a-fA-F]+)\*/\s*(.*?)\s*;', code)
        if not m:
            continue
        if header is None:
            raise ValueError(f'missing LRM register header {path}')
        text, pc = m.group(2), normalize_offset('0x' + m.group(1))
        parts = comment.split('|')[1:-1]
        defs, uses = set(), set()
        for section, start, size, prefix in header:
            for reg, mark in enumerate(parts[section][start:start + size]):
                if mark in '^x': defs.add(f'{prefix}{reg}')
                if mark in 'vx': uses.add(f'{prefix}{reg}')
        op = re.sub(r'^@!?\w+\s+', '', text).split()[0].split('.')[0]
        target = re.search(r'`\(([^)]+)\)', text)
        pred = re.match(r'^@(!?\w+)\s+', text)
        if pred and pred.group(1) not in {'PT', '!PT'}:
            uses.add(pred.group(1).lstrip('!'))
        node = {'kernel': current, 'pc': pc, 'text': text, 'op': op,
                'target': target.group(1) if target else None,
                'defs': sorted(defs), 'uses': sorted(uses),
                'predicated': bool(pred and pred.group(1) not in {'PT', '!PT'}),
                'function': g['function']}
        for label in g['pending']:
            g['labels'][label] = len(g['nodes'])
        g['pending'] = []
        g['nodes'].append(node)
    nodes, cfg, rdg = [], [], []
    for kernel, g in groups.items():
        offset = len(nodes)
        c = control_edges(g['nodes'], g['labels'])
        d = reaching_edges(g['nodes'], c)
        nodes.extend(g['nodes'])
        cfg.extend((a + offset, b + offset) for a, b in c)
        rdg.extend((a + offset, b + offset) for a, b in d)
    keys = [(n['kernel'], n['pc']) for n in nodes]
    # nvdisasm's cleaned LRM omits trailing alignment NOPs that remain in
    # pc_extraction/counts. Retain them as isolated static nodes, never invent
    # execution edges to them. prepare_all requires their observed counts = 0.
    for kernel, pc in sorted(set(texts) - set(keys)):
        if texts[(kernel, pc)].replace(';', '').strip() != 'NOP':
            raise ValueError(f'non-padding instruction absent from LRM: {(kernel, pc)}')
        nodes.append({'kernel': kernel, 'pc': pc, 'text': 'NOP', 'op': 'NOP',
                      'target': None, 'defs': [], 'uses': [], 'predicated': False,
                      'function': 'unmapped_padding', 'padding': True})
    keys = [(n['kernel'], n['pc']) for n in nodes]
    if len(set(keys)) != len(keys) or set(texts) != set(keys):
        raise ValueError(f'LRM/PC mismatch: missing {set(texts)-set(keys)}, extra {set(keys)-set(texts)}')
    return nodes, cfg, rdg


def normalize_counts(counts):
    counts = np.asarray(counts, dtype=np.float32)
    lo, hi = counts.min(axis=-1, keepdims=True), counts.max(axis=-1, keepdims=True)
    normalized = np.divide(counts-lo, hi-lo, out=np.zeros_like(counts), where=hi!=lo)
    return np.stack([normalized, (counts > 0).astype(np.float32)], axis=-1)


def prepare_all(source_root=Path('datasets/datasets'), split_root=Path('datasets/splits'), out=Path('results/graph_preparation')):
    from gensim.models import Word2Vec
    config = json.loads(Path('config/input_split.json').read_text())
    exp = json.loads(Path('config/experiments.json').read_text())
    programs = config['programs']
    corpus = []
    graphs = {}
    started = time.perf_counter()
    graph_seconds = {}
    for p in programs:
        tick = time.perf_counter()
        texts = instruction_texts(source_root/p/'pc_extraction.txt')
        nodes, cfg, rdg = parse_lrm(source_root/p/f'{p}_lrm_clean.txt', texts)
        graphs[p] = nodes, cfg, rdg
        graph_seconds[p] = time.perf_counter()-tick
        corpus.extend(tokens(n['text']) for n in nodes)
        print(p, 'nodes', len(nodes), 'cfg', len(cfg), 'rdg', len(rdg), flush=True)
    s = exp['semantic']
    tick = time.perf_counter()
    semantic = Word2Vec(sentences=corpus, vector_size=s['dimension'], window=s['window'],
                        negative=s['negative'], epochs=s['epochs'], seed=s['seed'], workers=1,
                        min_count=1, sg=1, sorted_vocab=1, sample=0,
                        hashfxn=lambda word: int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], 'little'))
    semantic_seconds = time.perf_counter()-tick
    out.mkdir(parents=True, exist_ok=True)
    # Persist plain vocabulary/vectors rather than a pickle containing hashfxn.
    np.savez_compressed(out/'word_vectors.npz', vocabulary=np.array(semantic.wv.index_to_key), vectors=semantic.wv.vectors)
    for p, (nodes, cfg, rdg) in graphs.items():
        tick = time.perf_counter()
        dest = out/p
        dest.mkdir(parents=True, exist_ok=True)
        lookup = {(n['kernel'], n['pc']): i for i, n in enumerate(nodes)}
        embeddings = np.stack([np.mean([semantic.wv[t] for t in tokens(n['text'])], axis=0) for n in nodes])
        inputs = [f'{p}_{i}' for i in range(1, 16)]
        values, keys, _, _ = read_dynamic(p, source_root/p/'inputs_di_count.csv', source_root/p/'pc_extraction.txt', inputs)
        counts = np.zeros((15, len(nodes)), dtype=np.float32)
        for column, key in keys.items(): counts[:, lookup[key]] = values[column].to_numpy()
        padding = [i for i, n in enumerate(nodes) if n.get('padding')]
        if padding and (counts[:, padding] != 0).any():
            raise ValueError(f'{p}: LRM-missing padding executed; graph incomplete')
        arrays = {'embeddings': embeddings, 'cfg': np.asarray(cfg, dtype=np.int64).T,
                  'rdg': np.asarray(rdg, dtype=np.int64).T, 'dynamic': normalize_counts(counts)}
        scaler = StandardScaler()
        audit = {'program': p, 'nodes': len(nodes), 'cfg_edges': len(cfg), 'rdg_edges': len(rdg),
                 'isolated_zero_count_padding_nodes': padding,
                 'semantics': s, 'sources': {}, 'policy': 'static possible dependencies; directed producer to consumer; no inter-thread/memory alias edges',
                 'special_cases': {'BSSY_BREAK': 'conservative barrier target union', 'RET': 'all matching call continuations'}, 'splits': {}}
        for split, numbers in [('train', set(range(1,13))), ('validation', {13,14,15})]:
            path = split_root/p/f'{split}.csv'
            features, labels, observed = load_split(path, p, numbers)
            sites = features['instruction_site'].str.split('|', n=1, regex=False)
            indices = np.array([lookup[(k, pc)] for k, pc in zip(sites.str[0], sites.str[1])])
            context = features[list(NUMERIC_COLUMNS)].to_numpy(dtype=np.float32)
            if split == 'train': scaler.fit(context)
            arrays[split+'_context'] = scaler.transform(context).astype(np.float32)
            arrays[split+'_node'] = indices
            arrays[split+'_label'] = labels
            raw = pd.read_csv(path, usecols=['input'], dtype='string')
            arrays[split+'_input'] = raw['input'].str.rsplit('_', n=1).str[1].astype(int).to_numpy() - 1
            audit['splits'][split] = {'rows': len(labels), 'inputs': observed, 'mapped_rows': len(indices), 'sha256': sha256(path)}
        arrays['scaler_mean'], arrays['scaler_scale'] = scaler.mean_, scaler.scale_
        np.savez_compressed(dest/'data.npz', **arrays)
        for f in ['pc_extraction.txt', f'{p}_lrm_clean.txt', 'inputs_di_count.csv']:
            audit['sources'][f] = sha256(source_root/p/f)
        audit['data_sha256'] = sha256(dest/'data.npz')
        audit['dynamic_distinct_vectors'] = int(len(np.unique(arrays['dynamic'].reshape(15,-1),axis=0)))
        audit['graph_build_seconds'] = graph_seconds[p]
        audit['feature_prepare_seconds'] = time.perf_counter()-tick
        write_json(dest/'nodes.json', nodes)
        write_json(dest/'audit.json', audit)
    write_json(out/'manifest.json', {'programs': programs, 'config': exp, 'corpus_instructions': len(corpus),
                                   'semantic_training_seconds': semantic_seconds, 'total_prepare_seconds': time.perf_counter()-started,
                                   'vocabulary_size': len(semantic.wv), 'word_vectors_sha256': sha256(out/'word_vectors.npz')})


if __name__ == '__main__':
    prepare_all()
