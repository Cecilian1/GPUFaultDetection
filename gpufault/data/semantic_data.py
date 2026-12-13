"""Static-only corpus and checked per-seed embeddings. Never reads FI labels."""
import hashlib
import json
from pathlib import Path

import numpy as np

from gpufault.data.graph_data import tokens
from gpufault.io import read_json, sha256

DEFAULT_ROOT = Path('results/candidates/semantic_message/real_global_init_v1')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def build_corpus(nodes_by_program, max_length=32, sources=None):
    sequences = {p: [tuple(tokens(n['text'])) for n in nodes] for p, nodes in nodes_by_program.items()}
    unique = sorted({s for seqs in sequences.values() for s in seqs})
    if len(unique) < 2 or any(not s or len(s) > max_length for s in unique):
        raise ValueError('Need two unique, nonempty instructions within max_length; no silent truncation')
    vocabulary = ['<PAD>', '<MASK>', '<UNK>', *sorted({t for seq in unique for t in seq})]
    lookup = {t: i for i, t in enumerate(vocabulary)}
    order = {s: i for i, s in enumerate(unique)}
    ids = np.zeros((len(unique), max_length), dtype=np.int64)
    for i, seq in enumerate(unique):
        ids[i, :len(seq)] = [lookup[t] for t in seq]
    result = {'vocabulary': vocabulary, 'sequences': [list(s) for s in unique],
              'ids': ids.tolist(), 'node_mapping': {p: [order[s] for s in seqs] for p, seqs in sequences.items()},
              'sources': sources or {}, 'node_count': sum(map(len, sequences.values())),
              'unique_sequences': len(unique), 'max_length': max_length,
              'normalization_collisions': len({n['text'] for nodes in nodes_by_program.values() for n in nodes})
                                           - len(unique), 'labels_accessed': False}
    result['signature'] = digest(result)
    return result


def load_corpus(max_length=32):
    programs = read_json('config/input_split.json')['programs']
    nodes, sources = {}, {}
    for program in programs:
        path = Path('results/graph_preparation')/program/'nodes.json'
        nodes[program] = read_json(path)
        sources[path.as_posix()] = sha256(path)
    return build_corpus(nodes, max_length, sources)


def seed_folder(root, seed, stage='train'):
    return Path(root)/'semantic'/('smoke' if stage == 'smoke' else 'formal')/f'seed_{seed}'


def verify_semantic_artifacts(folder, expected_signature=None, allow_running=False):
    folder = Path(folder)
    report = read_json(folder/'metrics.json')
    if digest(report['identity']) != report['signature']:
        raise ValueError('Semantic identity signature mismatch')
    if expected_signature is not None and report['signature'] != expected_signature:
        raise ValueError('Semantic source changed; use a new --output-root')
    state = read_json(folder/'run_state.json')
    if state['signature'] != report['signature'] or (state['status'] != 'complete' and not allow_running):
        raise ValueError('Semantic run is not committed complete')
    for name, expected in report['artifacts'].items():
        path = folder/name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'Semantic artifact corrupted/missing: {path}')
    return report


def load_embeddings(root, program, seed, nodes, semantic_config):
    folder = seed_folder(root, seed)
    if not (folder/'metrics.json').exists():
        raise ValueError(f'Missing formal T cache: {folder}; explicitly run task semantic-encoder --stage train')
    report = verify_semantic_artifacts(folder)
    ident = report['identity']
    from gpufault.provenance import verify_snapshot_identity
    verify_snapshot_identity(ident)
    if ident['stage'] != 'train' or ident['seed'] != seed or ident['config'] != semantic_config:
        raise ValueError('Incompatible formal semantic configuration/seed')
    corpus = read_json(folder/'corpus.json')
    unsigned = {k: v for k, v in corpus.items() if k != 'signature'}
    if digest(unsigned) != corpus['signature'] or corpus['signature'] != ident['corpus_signature']:
        raise ValueError('Semantic corpus signature mismatch')
    for name, expected in corpus['sources'].items():
        if sha256(name) != expected:
            raise ValueError(f'Semantic node ordering/source changed: {name}')
    with np.load(folder/'embeddings.npz', allow_pickle=False) as saved:
        vectors = saved[program].copy()
    if vectors.shape != (nodes, semantic_config['dimension']) or not np.isfinite(vectors).all():
        raise ValueError('Invalid semantic embeddings')
    return vectors, {'seed': seed, 'signature': report['signature'], 'checkpoint_sha256':
                     report['artifacts']['encoder.pt'], 'embeddings_sha256': report['artifacts']['embeddings.npz'],
                     'folder': (Path('semantic')/'formal'/f'seed_{seed}').as_posix()}


def prepare_message_data(program, variant, seed, root, encoder_config):
    from gpufault.data.prepared import load_prepared
    from gpufault.data.candidate_features import array_digest
    from gpufault.models.candidate_model import specification
    spec = specification('semantic_message', variant)
    arrays = load_prepared(program)
    folder = Path('results/graph_preparation')/program
    audit = {'program': program, 'method': 'semantic_message', 'profile': 'real',
             'prepared_source_sha256': sha256(folder/'data.npz'),
             'nodes_sha256': sha256(folder/'nodes.json'),
             'global_profile_sha256': array_digest(arrays['dynamic'][:, :, 0]),
             'initialization': 'global_concat_initial_only' if spec.architecture == 'H' else 'original_D_gate',
             'test_labels_accessed': False}
    if spec.semantic == 'transformer':
        vectors, audit['semantic_cache'] = load_embeddings(root, program, seed, len(arrays['embeddings']), encoder_config)
        arrays = dict(arrays, embeddings=vectors)
    audit['embeddings_sha256'] = array_digest(arrays['embeddings'])
    return arrays, audit
