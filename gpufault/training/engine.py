"""Shared candidate runner. Default CHECK never starts training."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from gpufault.data.audit_instruction_mapping import sha256
from gpufault.data.graph_data import write_json
from gpufault.data.candidate_features import prepare_features, array_digest
from gpufault.models.candidate_model import (CandidateBatches, make_model, parameter_counts,
                                     SPECS, specification, spec_dict, directed_rdg)
from gpufault.io import save_torch, synchronize
from gpufault.training.train_classical_baselines import evaluate

CONFIG = Path('config/experiments.json')
from gpufault.io import code_files, snapshot_source
CODE = code_files()



def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode('utf-8')).hexdigest()


def environment(device):
    import platform
    return {'platform': platform.system(), 'python': platform.python_version(),
            'device': str(device), 'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
            'cuda': torch.version.cuda,
            'packages': {p: importlib.metadata.version(p) for p in
                         ('torch', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'gensim')},
            'determinism': 'fixed seeds/order; GPU scatter need not be bitwise deterministic'}


def identity(method, program, variant, seed, config, stage, env, arrays, feature_audit):
    folder = Path('results/graph_preparation')/program
    return {'schema_version': 1, 'method': method, 'program': program, 'variant': variant, 'seed': seed,
            'source_snapshot': snapshot_source(),
            'config': config, 'stage': stage, 'environment': env,
            'sources': {str(p): sha256(p) for p in
                        [folder/'data.npz', folder/'nodes.json', folder/'audit.json',
                         CONFIG, Path('config/input_split.json'), Path('config/data_exclusions.json'),
                         Path('uv.lock'), Path('config/experiments.json')]},
            'code': {p: sha256(Path(p)) for p in CODE},
            'specification': spec_dict(specification(method, variant)),
            'feature_audit': feature_audit,
            'derived_rdg_sha256': array_digest(directed_rdg(arrays['rdg'], specification(method, variant).direction))}


def output_dir(root, program, variant, seed, stage):
    return (root/'smoke' if stage == 'smoke' else root)/variant/program/f'seed_{seed}'


def require_signature(folder, signature):
    for name in ('run_state.json', 'metrics.json'):
        path = folder / name
        if path.exists() and read_json(path).get('signature') != signature:
            raise ValueError(f'{folder}: signature mismatch; preserve this run and use a fresh experiment copy')


def predictions(model, graphs, arrays, micro):
    model.eval()
    while True:
        try:
            outputs = []
            with torch.no_grad():
                for start in range(0, len(arrays['validation_label']), micro):
                    ix = slice(start, start + micro)
                    batch = graphs.pack(arrays['validation_node'][ix], arrays['validation_input'][ix],
                                        arrays['validation_context'][ix],
                                        arrays['validation_bit'][ix] if 'validation_bit' in arrays else None)
                    outputs.append(model(*batch).cpu())
            return torch.cat(outputs).softmax(-1).numpy(), micro
        except torch.cuda.OutOfMemoryError:
            if micro == 1: raise
            micro = max(1, micro // 2)
            outputs.clear()
            if 'batch' in locals(): del batch
            torch.cuda.empty_cache()


def batch_backward(model, graphs, arrays, ids, weights, weight_tensor, micro):
    """Accumulate the SAME weighted effective-batch objective across microbatches."""
    denominator = float(weights[arrays['train_label'][ids]].sum())
    loss_total = 0.
    for start in range(0, len(ids), micro):
        ix = ids[start:start + micro]
        batch = graphs.pack(arrays['train_node'][ix], arrays['train_input'][ix], arrays['train_context'][ix],
                            arrays['train_bit'][ix] if 'train_bit' in arrays else None)
        y = torch.as_tensor(arrays['train_label'][ix], dtype=torch.long, device=graphs.device)
        loss = F.cross_entropy(model(*batch), y, weight=weight_tensor, reduction='sum') / denominator
        if not torch.isfinite(loss): raise ValueError('nonfinite loss')
        loss.backward()
        loss_total += float(loss.detach())
    return loss_total


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def checked_artifacts(folder, signature):
    path = folder / 'metrics.json'
    if not path.exists(): return None
    report = read_json(path)
    state = read_json(folder / 'run_state.json')
    if report['signature'] != signature: raise ValueError('incompatible completed report')
    for name, field in [('best_model.pt', 'checkpoint_sha256'),
                        ('validation_predictions.csv', 'predictions_sha256'),
                        ('epochs.json', 'epochs_sha256')]:
        if not (folder/name).exists() or sha256(folder/name) != report[field]:
            raise ValueError(f'{folder}: corrupt/missing {name}')
    if state['status'] != 'complete':
        # A crash after committing the report but before its completion marker.
        write_json(folder/'run_state.json', {'status': 'complete', 'signature': signature})
    return report


def run_training(method, root, program, variant, seed, config, stage, arrays, feature_audit, device, env):
    """One process per run; release the lock even when interrupted by an exception."""
    from contextlib import contextmanager
    @contextmanager
    def lock_run():
        folder = output_dir(root, program, variant, seed, stage)
        folder.mkdir(parents=True, exist_ok=True)
        lock_path = folder/'run.lock'
        # msvcrt/flock releases the OS lock after a crash; the tiny file may remain.
        stream = lock_path.open('a+b')
        locked = False
        try:
            if os.name == 'nt':
                import msvcrt
                if stream.seek(0, 2) == 0:
                    stream.write(b'0'); stream.flush()
                stream.seek(0)
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as error:
                    raise ValueError(f'{folder}: another process holds this run') from error
            else:
                import fcntl
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as error:
                    raise ValueError(f'{folder}: another process holds this run') from error
            locked = True
            yield
        finally:
            if locked:
                if os.name == 'nt':
                    stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            stream.close()
    with lock_run():
        return _run_training(method, root, program, variant, seed, config, stage, arrays, feature_audit, device, env)


def _run_training(method, root, program, variant, seed, config, stage, arrays, feature_audit, device, env):
    ident = identity(method, program, variant, seed, config, stage, env, arrays, feature_audit)
    signature = digest(ident)
    folder = output_dir(root, program, variant, seed, stage)
    require_signature(folder, signature)
    if folder.exists() and checked_artifacts(folder, signature) is not None:
        print(program, variant, seed, 'already complete', flush=True); return
    folder.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
    graphs = CandidateBatches(arrays, config, device, specification(method, variant))
    data = arrays
    if stage == 'smoke':
        data = dict(arrays)
        for split in ('train', 'validation'):
            ids = np.concatenate([np.flatnonzero(arrays[split+'_input'] == i)[:32]
                                  for i in np.unique(arrays[split+'_input'])])
            for name in arrays:
                if name.startswith(split+'_'): data[name] = arrays[name][ids]
    model = make_model(arrays, config, specification(method, variant)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    sizes = np.bincount(data['train_label'], minlength=3)
    weights = np.divide(len(data['train_label']), 3*sizes, out=np.zeros(3), where=sizes > 0)
    wt = torch.as_tensor(weights, dtype=torch.float32, device=device)
    start, best, bad, logs, micro, prior_wall = 0, -1., 0, [], config['micro_batch'], 0.
    latest, best_path = folder/'latest.pt', folder/'best_model.pt'
    if latest.exists():
        saved = torch.load(latest, map_location=device, weights_only=False)
        if saved.get('signature') != signature: raise ValueError(f'{folder}: latest checkpoint signature mismatch')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        start, best, bad, logs = saved['epoch']+1, saved['best'], saved['bad'], saved['logs']
        micro, prior_wall = saved['micro'], saved['wall_seconds']
        torch.set_rng_state(saved['torch_rng'].cpu())
        if device.type == 'cuda': torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
        # Recover best atomically from the committed epoch snapshot, not an
        # uncommitted best file left by an interrupted later epoch.
        best_state, best_epoch = saved['best_model'], saved['best_epoch']
    else:
        best_state, best_epoch = None, None
    write_json(folder/'run_state.json', {'status': 'running', 'signature': signature, 'identity': ident})
    begin = time.perf_counter()
    epochs = 2 if stage == 'smoke' else config['epochs']
    for epoch in range(start, epochs):
        if bad >= config['patience']: break
        order = np.random.default_rng(seed+epoch*1009).permutation(len(data['train_label']))
        model.train(); total_loss = 0.
        synchronize(device); tick = time.perf_counter()
        for a in range(0, len(order), config['batch_size']):
            ids = order[a:a+config['batch_size']]
            rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state_all() if device.type == 'cuda' else []
            while True:
                optimizer.zero_grad(set_to_none=True)
                try:
                    value = batch_backward(model, graphs, data, ids, weights, wt, micro)
                    break
                except torch.cuda.OutOfMemoryError:
                    optimizer.zero_grad(set_to_none=True)
                    if micro == 1: raise
                    micro = max(1, micro//2)
                    torch.cuda.empty_cache(); torch.set_rng_state(rng)
                    torch.cuda.set_rng_state_all(cuda_rng)
                    print('reducing micro batch to', micro, flush=True)
            optimizer.step()  # An optimizer failure is never replayed as if atomic.
            total_loss += value*len(ids)
        synchronize(device); train_seconds = time.perf_counter()-tick
        tick = time.perf_counter()
        probs, micro = predictions(model, graphs, data, micro)
        metric = evaluate(data['validation_label'], probs.argmax(1))
        validation_seconds = time.perf_counter()-tick
        if metric['macro_f1'] > best:
            best, bad, best_epoch = metric['macro_f1'], 0, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else: bad += 1
        row = {'epoch': epoch+1, 'loss': total_loss/len(order), 'validation_macro_f1': metric['macro_f1'],
               'train_seconds': train_seconds, 'validation_seconds': validation_seconds, 'micro_batch': micro}
        logs.append(row)
        save_torch(latest, {'signature': signature, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                           'epoch': epoch, 'best': best, 'bad': bad, 'best_model': best_state, 'best_epoch': best_epoch,
                           'logs': logs, 'micro': micro, 'wall_seconds': prior_wall+time.perf_counter()-begin,
                           'torch_rng': torch.get_rng_state(),
                           'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []})
        save_torch(best_path, {'model': best_state, 'epoch': best_epoch, 'signature': signature, 'identity': ident})
        write_json(folder/'epochs.json', logs)
        print(program, variant, seed, json.dumps(row), flush=True)
    if best_state is None: raise ValueError('No completed epoch; no best checkpoint')
    save_torch(best_path, {'model': best_state, 'epoch': best_epoch, 'signature': signature, 'identity': ident})
    write_json(folder/'epochs.json', logs)
    model.load_state_dict(best_state)
    synchronize(device); tick = time.perf_counter()
    probs, micro = predictions(model, graphs, data, micro)
    synchronize(device); inference_seconds = time.perf_counter()-tick
    reloaded = make_model(arrays, config, specification(method, variant)).to(device)
    reloaded.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)['model'])
    repeated, micro = predictions(reloaded, graphs, data, micro)
    if not np.allclose(probs, repeated, rtol=1e-5, atol=1e-6): raise ValueError('reload prediction mismatch')
    pred = probs.argmax(1)
    per_input = {f'{program}_{i+1}': evaluate(data['validation_label'][data['validation_input']==i],
                                           pred[data['validation_input']==i])
                 for i in np.unique(data['validation_input'])}
    pd.DataFrame({'input_number': data['validation_input']+1, 'node_id': data['validation_node'],
                  'true_label': data['validation_label'], 'predicted_label': pred,
                  **{f'p_{i}': probs[:, i] for i in range(3)}}).to_csv(folder/'validation_predictions.csv', index=False)
    report = {'signature': signature, 'identity': ident, 'program': program, 'variant': variant, 'seed': seed, 'method': method,
              'metrics': evaluate(data['validation_label'], pred), 'per_input': per_input,
              'best_epoch': best_epoch+1, 'completed_epochs': len(logs), 'class_weights': weights.tolist(),
              'actual_micro_batch': micro, 'reload_verified': True, **parameter_counts(model),
              'inference_includes': 'subgraph collation, forward, device transfer; excludes disk input',
              'training_seconds': sum(r['train_seconds'] for r in logs),
              'inference_seconds': inference_seconds, 'run_wall_seconds': prior_wall+time.perf_counter()-begin,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
              'checkpoint_sha256': sha256(best_path), 'predictions_sha256': sha256(folder/'validation_predictions.csv'),
              'epochs_sha256': sha256(folder/'epochs.json')}
    write_json(folder/'metrics.json', report)
    write_json(folder/'run_state.json', {'status': 'complete', 'signature': signature})


def check_program(method, root, program, arrays, feature_audit, config, device, env, variants, seed=42):
    """Fixed forward/backward batch, no optimizer and no training epochs."""
    results = []
    ids = np.arange(min(config['batch_size'], len(arrays['train_label'])))
    for variant in variants:
        micro = config['micro_batch']
        while True:
            try:
                seed_all(seed)
                if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
                graphs = CandidateBatches(arrays, config, device, specification(method, variant))
                model = make_model(arrays, config, specification(method, variant)).to(device)
                before = {k: p.detach().clone() for k, p in model.named_parameters()}
                sizes = np.bincount(arrays['train_label'], minlength=3)
                weights = np.divide(len(arrays['train_label']), 3*sizes, out=np.zeros(3), where=sizes > 0)
                wt = torch.as_tensor(weights, dtype=torch.float32, device=device)
                model.eval()  # Deterministic fixed-batch validation, still with gradients.
                synchronize(device); tick = time.perf_counter()
                loss = batch_backward(model, graphs, arrays, ids, weights, wt, micro)
                synchronize(device); seconds = time.perf_counter()-tick
                if any(not torch.equal(before[k], p.detach()) for k, p in model.named_parameters()):
                    raise ValueError('check must not update parameters')
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise ValueError('nonfinite gradient')
                results.append({'variant': variant, 'loss': loss, 'micro_batch': micro,
                                'fixed_batch_forward_backward_seconds': seconds,
                                'peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                                'parameters_updated': False, **parameter_counts(model)})
                del model, graphs, before
                break
            except torch.cuda.OutOfMemoryError:
                if micro == 1: raise
                micro = max(1, micro//2)
                if 'model' in locals(): del model
                if 'graphs' in locals(): del graphs
                if 'before' in locals(): del before
                torch.cuda.empty_cache()
    result = {'program': program, 'nodes': len(arrays['embeddings']), 'config': config,
              'environment': env, 'feature_audit': feature_audit,
              'source_identity': identity(method, program, variants[0], seed, config, 'check', env, arrays, feature_audit),
              'optimizer_steps': 0, 'training_epochs': 0, 'checks': results}
    write_json(root/'checks'/f'{program}.json', result)
    print(program, 'check passed; no training or parameter updates', flush=True)


def load_config(method=None):
    config = read_json(CONFIG)
    extension = config.pop('semantic_message', None)
    if method == 'semantic_message':
        if extension is None:
            raise ValueError('Missing semantic_message configuration')
        config['semantic_message'] = extension
    if config['label_order'] != ['Masked', 'SDC', 'DUE'] or config['seeds'] != [42, 43, 44]:
        raise ValueError('Unexpected label order or seeds')
    if config['hidden'] % config['heads'] or config['layers'] != 2:
        raise ValueError('Invalid backbone configuration')
    if config['bootstrap_repetitions'] != 10000 or config['bootstrap_seed'] != 20261206:
        raise ValueError('Unexpected bootstrap configuration')
    return config


def persist_features(root, program, arrays, audit):
    """Persist only new features, not a second copy of the original dataset."""
    folder = root/'preparation'/program
    path = folder/'audit.json'
    prep = Path('results/graph_preparation')/program
    audit = audit | {'prepared_source_sha256': sha256(prep/'data.npz'),
                     'feature_code_sha256': sha256(Path('gpufault/data/candidate_features.py'))}
    features = {k: v for k, v in arrays.items() if k.startswith('candidate_') or k.endswith('_bit')}
    if path.exists():
        old = read_json(path)
        if {k: v for k, v in old.items() if k != 'features_file_sha256'} != audit:
            raise ValueError(f'{folder}: feature preparation changed; use a new --output-root')
        if sha256(folder/'features.npz') != old['features_file_sha256']:
            raise ValueError(f'{folder}: feature file corrupted')
        with np.load(folder/'features.npz', allow_pickle=False) as saved:
            if set(saved.files) != set(features) or any(array_digest(saved[k]) != array_digest(v) for k, v in features.items()):
                raise ValueError(f'{folder}: feature arrays mismatch')
        return old
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder/'features.tmp.npz'
    np.savez_compressed(tmp, **features)
    tmp.replace(folder/'features.npz')
    audit['features_file_sha256'] = sha256(folder/'features.npz')
    write_json(path, audit)
    return audit


def select_programs(method, args):
    programs = read_json('config/input_split.json')['programs']
    excluded = {x['program'] for x in read_json('config/data_exclusions.json')['exclusions']}
    if set(programs) & excluded:
        raise ValueError('Input configuration includes excluded program')
    if args.program is not None and args.program != 'all':
        requested = args.program.split(',')
        if len(set(requested)) != len(requested) or not set(requested) <= set(programs):
            raise ValueError('Unknown/duplicate/excluded program')
        return requested
    return ['2mm', 'nw'] if args.stage == 'smoke' and args.program is None else programs


def main(method):
    if method not in SPECS:
        raise ValueError(f'Unknown method: {method}')
    parser = argparse.ArgumentParser(description=f'{method}: independent D candidate; default CHECK never trains')
    parser.add_argument('--stage', choices=['check', 'smoke', 'train', 'analyze'], default='check')
    parser.add_argument('--program', default=None, help='all or comma-separated names; smoke defaults to 2mm,nw')
    parser.add_argument('--variant', choices=['all', *SPECS[method]], default='all')
    parser.add_argument('--seed', type=int, choices=[42, 43, 44])
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--micro-batch', type=int)
    from gpufault.data.semantic_data import DEFAULT_ROOT
    parser.add_argument('--output-root', type=Path, default=DEFAULT_ROOT if method == 'semantic_message'
                        else Path('results/candidates')/method)
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = load_config(method)
    if args.micro_batch is not None:
        config['micro_batch'] = args.micro_batch
    if not 1 <= config['micro_batch'] <= config['batch_size']:
        parser.error('micro-batch must be between 1 and effective batch size')
    programs = select_programs(method, args)
    if args.stage == 'analyze':
        if args.variant != 'all' or args.seed is not None:
            parser.error('analyze checks ALL variants and three seeds for the requested programs')
        if method == 'semantic_message':
            from gpufault.evaluation.semantic_message_analysis import analyze
            return analyze(args.output_root, programs, config)
        from gpufault.evaluation.candidate_analysis import analyze
        analyze(method, args.output_root, programs)
        return
    device = torch.device(args.device)
    env = environment(device)
    variants = tuple(SPECS[method]) if args.variant == 'all' else (args.variant,)
    seeds = [args.seed] if args.seed is not None else ([42] if args.stage == 'smoke' else config['seeds'])
    if method == 'semantic_message':
        from gpufault.data.semantic_data import prepare_message_data, load_embeddings
        selected_seeds = [args.seed or 42] if args.stage == 'check' else seeds
        # Explicit T prerequisite, checked before any requested graph training.
        if any(specification(method, v).semantic == 'transformer' for v in variants):
            for program in programs:
                nodes = len(read_json(Path('results/graph_preparation')/program/'nodes.json'))
                for seed in selected_seeds:
                    load_embeddings(args.output_root, program, seed, nodes, config['semantic_message']['encoder'])
        for program in programs:
            for variant in variants:
                for seed in selected_seeds:
                    arrays, audit = prepare_message_data(program, variant, seed, args.output_root,
                                                         config['semantic_message']['encoder'])
                    if args.stage == 'check':
                        check_root = args.output_root/'check_runs'/variant/f'seed_{seed}'
                        check_program(method, check_root, program, arrays, audit, config, device, env, [variant], seed)
                    else:
                        run_training(method, args.output_root, program, variant, seed, config, args.stage,
                                     arrays, audit, device, env)
        return
    for program in programs:
        tick = time.perf_counter()
        arrays, audit = prepare_features(program, method)
        preparation_seconds = time.perf_counter()-tick
        audit = persist_features(args.output_root, program, arrays, audit)
        timing = args.output_root/'preparation'/program/'timing.json'
        if not timing.exists():
            write_json(timing, {'feature_prepare_seconds': preparation_seconds,
                                'includes': 'source auditing, legacy array loading and new feature fitting; excludes training'})
        if args.stage == 'check':
            check_program(method, args.output_root, program, arrays, audit, config, device, env, variants,
                          42 if args.seed is None else args.seed)
        else:
            for variant in variants:
                for seed in seeds:
                    run_training(method, args.output_root, program, variant, seed, config, args.stage,
                                 arrays, audit, device, env)
    print(f'{method}: requested {args.stage} finished successfully.', flush=True)
