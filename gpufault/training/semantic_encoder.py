"""Explicit static MLM/contrastive lifecycle, separate from FI classification."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from gpufault.data.graph_data import write_json
from gpufault.data.semantic_data import (DEFAULT_ROOT, digest, load_corpus, seed_folder,
                                        verify_semantic_artifacts)
from gpufault.io import (read_json, sha256, save_torch, snapshot_source, synchronize,
                         experiment_lock)
from gpufault.models.instruction_encoder import InstructionEncoder, mask_tokens, contrastive_loss
from gpufault.training.engine import seed_all, environment


def batches(order, size):
    if size < 2 or len(order) < 2:
        raise ValueError('Need batch size and corpus size >= 2')
    result = [order[i:i+size] for i in range(0, len(order), size)]
    if len(result) > 1 and len(result[-1]) == 1:
        tail = result.pop()
        result[-1] = np.concatenate([result[-1], tail])
    return result


def objective(model, ids, phase, config):
    if phase == 'mlm':
        masked, labels = mask_tokens(ids, model.token.num_embeddings)
        return F.cross_entropy(model.mlm_logits(masked).flatten(0, 1), labels.flatten())
    return contrastive_loss(model(ids), model(ids), config['temperature'])


def checked_latest(folder, signature):
    marker = folder/'latest.json'
    if not marker.exists():
        return None
    commit = read_json(marker)
    if commit['file'] not in ('latest_0.pt', 'latest_1.pt'):
        raise ValueError('Invalid semantic checkpoint slot')
    path = folder/commit['file']
    if not path.exists() or sha256(path) != commit['sha256']:
        raise ValueError('Semantic latest checkpoint corrupted/incompletely committed')
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved['signature'] != signature:
        raise ValueError('Semantic latest signature mismatch')
    return saved


def run_pretraining(corpus, root, config, seed, stage, device, source_identity=None):
    """Accepts a synthetic corpus/source identity for tests; never called on import."""
    ident = {'schema_version': 1, 'seed': seed, 'stage': stage, 'config': config,
             'corpus_signature': corpus['signature'], 'environment': environment(device),
             'source_snapshot': source_identity if source_identity is not None else snapshot_source()}
    signature = digest(ident)
    folder = seed_folder(root, seed, stage)
    with experiment_lock(folder):
        state_path = folder/'run_state.json'
        if state_path.exists() and read_json(state_path)['signature'] != signature:
            raise ValueError('Semantic source changed; use a new --output-root')
        if (folder/'metrics.json').exists():
            report = verify_semantic_artifacts(folder, signature, allow_running=True)
            write_json(state_path, {'status': 'complete', 'signature': signature})
            return report
        seed_all(seed)
        model = InstructionEncoder(len(corpus['vocabulary']), config).to(device)
        ids = torch.tensor(corpus['ids'], dtype=torch.long, device=device)
        latest = checked_latest(folder, signature)
        logs, completed, elapsed = [], 0, 0.
        if latest is not None:
            model.load_state_dict(latest['model'])
            logs, completed, elapsed = latest['logs'], latest['completed'], latest['wall_seconds']
        write_json(state_path, {'status': 'running', 'signature': signature, 'identity': ident})
        write_json(folder/'corpus.json', corpus)
        begin = time.perf_counter()
        schedule = (['mlm']*(1 if stage == 'smoke' else config['mlm_epochs']) +
                    ['contrastive']*(1 if stage == 'smoke' else config['contrastive_epochs']))
        optimizer, previous_phase = None, None
        for epoch, phase in enumerate(schedule):
            if epoch < completed:
                continue
            if optimizer is None or phase != previous_phase:
                optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                                             weight_decay=config['weight_decay'])
                if latest is not None and latest['phase'] == phase and epoch == completed:
                    optimizer.load_state_dict(latest['optimizer'])
            if latest is not None and epoch == completed:
                torch.set_rng_state(latest['torch_rng'])
                if device.type == 'cuda':
                    torch.cuda.set_rng_state_all(latest['cuda_rng'])
            previous_phase = phase
            model.train()
            order = np.random.default_rng(seed+1009*epoch).permutation(len(ids))
            groups = batches(order, config['batch_size'])
            if stage == 'smoke':
                groups = groups[:2]
            loss_total, rows = 0., 0
            synchronize(device); tick = time.perf_counter()
            for index in groups:
                optimizer.zero_grad(set_to_none=True)
                loss = objective(model, ids[index], phase, config)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite semantic loss')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'], error_if_nonfinite=True)
                optimizer.step()
                loss_total += float(loss.detach())*len(index); rows += len(index)
            synchronize(device)
            logs.append({'epoch': epoch+1, 'phase': phase, 'loss': loss_total/rows,
                         'seconds': time.perf_counter()-tick, 'sequences': rows,
                         'gradient_norm_last_batch': float(norm)})
            saved = {'signature': signature, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                     'phase': phase, 'completed': epoch+1, 'logs': logs,
                     'wall_seconds': elapsed+time.perf_counter()-begin,
                     'torch_rng': torch.get_rng_state(),
                     'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []}
            # Write the inactive slot, then atomically commit its marker. A crash
            # before the marker leaves the previous epoch fully recoverable.
            slot = f'latest_{(epoch+1) % 2}.pt'
            save_torch(folder/slot, saved)
            write_json(folder/'latest.json', {'file': slot, 'sha256': sha256(folder/slot)})
            print('semantic', seed, logs[-1], flush=True)
        save_torch(folder/'encoder.pt', {'model': model.state_dict(), 'identity': ident, 'signature': signature})
        write_json(folder/'epochs.json', logs)
        model.eval()
        with torch.no_grad():
            vectors = torch.cat([model(ids[i:i+config['batch_size']]).cpu()
                                 for i in range(0, len(ids), config['batch_size'])]).numpy()
        if not np.isfinite(vectors).all():
            raise ValueError('Nonfinite semantic cache')
        temporary = folder/'embeddings.tmp.npz'
        np.savez_compressed(temporary, **{p: vectors[np.asarray(mapping)]
                                         for p, mapping in corpus['node_mapping'].items()})
        temporary.replace(folder/'embeddings.npz')
        report = {'signature': signature, 'identity': ident,
                  'completed_epochs': len(logs), 'unique_sequences': len(ids),
                  'wall_seconds': elapsed+time.perf_counter()-begin,
                  'artifacts': {name: sha256(folder/name) for name in
                                ('encoder.pt', 'corpus.json', 'epochs.json', 'embeddings.npz')},
                  'labels_accessed': False, 'graph_training_started': False}
        write_json(folder/'metrics.json', report)
        write_json(state_path, {'status': 'complete', 'signature': signature})
        return report


def check(corpus, config, device, root, seed):
    seed_all(seed)
    model = InstructionEncoder(len(corpus['vocabulary']), config).to(device)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    ids = torch.tensor(corpus['ids'][:config['batch_size']], device=device)
    for phase in ('mlm', 'contrastive'):
        model.zero_grad(set_to_none=True)
        loss = objective(model, ids, phase, config)
        loss.backward()
        if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all()
                                          for p in model.parameters()):
            raise ValueError('Semantic check nonfinite loss/gradient')
    if any(not torch.equal(v, before[k]) for k, v in model.state_dict().items()):
        raise ValueError('Semantic check updated weights')
    write_json(Path(root)/'semantic/checks'/f'seed_{seed}.json',
               {'optimizer_steps': 0, 'parameters_updated': False, 'corpus_signature': corpus['signature']})


def main():
    parser = argparse.ArgumentParser(description='Static semantic encoder; default check never trains')
    parser.add_argument('--stage', choices=('check', 'smoke', 'train'), default='check')
    parser.add_argument('--seed', type=int, choices=(42, 43, 44))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output-root', type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    from gpufault.reproduction import require_environment
    require_environment('current')
    torch.set_num_threads(2)
    config = read_json('config/experiments.json')['semantic_message']['encoder']
    corpus = load_corpus(config['max_length'])
    seeds = [args.seed] if args.seed is not None else ([42] if args.stage != 'train' else [42, 43, 44])
    for seed in seeds:
        if args.stage == 'check':
            check(corpus, config, torch.device(args.device), args.output_root, seed)
        else:
            run_pretraining(corpus, args.output_root, config, seed, args.stage, torch.device(args.device))
