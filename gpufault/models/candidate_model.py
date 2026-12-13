"""Matched D backbones with independent extra channels and RDG direction controls."""
from dataclasses import dataclass, asdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gpufault.data.candidate_features import BLOCK_DIMS
from gpufault.models.dual_flow_model import DualFlow, GraphBatches, incoming_mean


@dataclass(frozen=True)
class Spec:
    blocks: tuple = ()
    enabled: bool = False
    direction: str = 'original'


@dataclass(frozen=True)
class SemanticMessageSpec(Spec):
    semantic: str = 'word2vec'
    architecture: str = 'D'
    profile: str = 'real'
    revision: str = 'global_initial_v1'


SPECS = {
    'semantic_message': {
        'wd_real': SemanticMessageSpec(),
        'wh_real': SemanticMessageSpec(architecture='H'),
        'td_real': SemanticMessageSpec(semantic='transformer'),
        'th_real': SemanticMessageSpec(semantic='transformer', architecture='H'),
    },
    'scale': {'zero_scale': Spec(('scale',)), 'real_scale': Spec(('scale',), True)},
    'propagation': {'zero_propagation': Spec(('propagation',)),
                    'real_propagation': Spec(('propagation',), True)},
    'rdg_direction': {'original': Spec(), 'reversed': Spec(direction='reversed'),
                      'bidirectional': Spec(direction='bidirectional')},
    'instruction_bit': {'zero_encoding': Spec(('instruction_bit',)),
                        'real_encoding': Spec(('instruction_bit',), True)},
    'combined': {'combined_control': Spec(('scale', 'propagation', 'instruction_bit')),
                 'combined_original': Spec(('scale', 'propagation', 'instruction_bit'), True),
                 'combined_reversed': Spec(('scale', 'propagation', 'instruction_bit'), True, 'reversed'),
                 'combined_bidirectional': Spec(('scale', 'propagation', 'instruction_bit'), True, 'bidirectional')},
}


def specification(method, variant):
    try:
        return SPECS[method][variant]
    except KeyError as error:
        raise ValueError(f'Unknown candidate {method}/{variant}') from error


def directed_rdg(edges, direction):
    if direction not in ('original', 'reversed', 'bidirectional'):
        raise ValueError(f'Unknown direction: {direction}')
    edges = np.asarray(edges, dtype=np.int64)
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError('RDG must have shape (2,E)')
    if direction == 'original':
        return edges.copy()
    changed = edges[::-1] if direction == 'reversed' else np.concatenate([edges, edges[::-1]], axis=1)
    pairs = sorted(set(map(tuple, changed.T.tolist())))
    return np.array(pairs, dtype=np.int64).reshape(-1, 2).T


class CandidateBatches(GraphBatches):
    def __init__(self, arrays, config, device, spec):
        changed = dict(arrays, rdg=directed_rdg(arrays['rdg'], spec.direction))
        # Recompute exact receptive fields from each version's actual edges.
        super().__init__(changed, config, device)
        self.spec = spec
        self.full_profile = (torch.as_tensor(arrays['dynamic'][:, :, 0], device=device)
                             if isinstance(spec, SemanticMessageSpec) and spec.architecture == 'H' else None)
        self.extra = {block: torch.as_tensor(arrays['candidate_'+block], device=device)
                      for block in spec.blocks if block != 'instruction_bit'}
        self.categories = (torch.as_tensor(arrays['candidate_category'], device=device)
                           if 'instruction_bit' in spec.blocks else None)

    def pack(self, node_ids, input_ids, contexts, bits=None):
        legacy = super().pack(node_ids, input_ids, contexts)
        if self.full_profile is not None:
            return (*legacy, self.full_profile[torch.as_tensor(input_ids, device=self.device)])
        values = []
        for block in self.spec.blocks:
            if not self.spec.enabled:
                value = legacy[0].new_zeros((len(node_ids), BLOCK_DIMS[block]))
            elif block == 'instruction_bit':
                if bits is None:
                    raise ValueError('Missing raw fip_pos for candidate')
                cat = self.categories[torch.as_tensor(node_ids, device=self.device)]
                bit = torch.as_tensor(bits, dtype=torch.long, device=self.device)
                if ((bit < 0) | (bit > 31)).any():
                    raise ValueError('Invalid raw fip_pos')
                value = torch.cat([F.one_hot(cat, 10), F.one_hot(cat*32+bit, 320)], -1).float()
            else:
                key = input_ids if block == 'scale' else node_ids
                value = self.extra[block][torch.as_tensor(key, device=self.device)]
            values.append(value)
        return (*legacy, torch.cat(values, -1) if values else legacy[0].new_zeros((len(node_ids), 0)))


class CandidateDualFlow(DualFlow):
    def __init__(self, semantic_dim, context_dim, config, blocks):
        super().__init__(semantic_dim, context_dim, config, variant='dynamic')
        self.blocks = tuple(blocks)
        # Creating new modules must not shift the backbone or training RNG stream.
        with torch.random.fork_rng(devices=[]):
            self.extra_project = nn.ModuleDict({b: nn.Linear(BLOCK_DIMS[b], config['hidden'], bias=False)
                                               for b in self.blocks})
            for layer in self.extra_project.values():
                nn.init.zeros_(layer.weight)

    def forward(self, embedding, context, node_batch, targets, cfg, rdg, dynamic, extra):
        marker = embedding.new_zeros((len(embedding), 1))
        marker[targets] = 1
        initial = self.project(torch.cat([embedding, context[node_batch], marker], -1))
        start = 0
        for block in self.blocks:
            width = BLOCK_DIMS[block]
            initial = initial + self.extra_project[block](extra[:, start:start+width])[node_batch]
            start += width
        initial = F.relu(initial) * (2*torch.sigmoid(self.gate(dynamic)))
        hc = hd = initial
        for c, d in zip(self.gcn, self.gat):
            hc = self.dropout(F.relu(incoming_mean(c(hc), cfg)))
            hd = self.dropout(F.relu(d(hd, rdg)))
        streams = torch.stack([hc[targets], hd[targets]], 1)
        scores = self.attention(torch.tanh(self.query(context)[:, None]+self.key(streams)))
        return self.classifier((scores.softmax(1)*streams).sum(1))


def make_model(arrays, config, spec):
    if isinstance(spec, SemanticMessageSpec):
        from gpufault.models.semantic_message import RealDualFlow, GlobalInitialH
        dimensions = (arrays['embeddings'].shape[1], arrays['train_context'].shape[1])
        if spec.architecture == 'D':
            return RealDualFlow(*dimensions, config)
        return GlobalInitialH(*dimensions, len(arrays['embeddings']), config)
    return CandidateDualFlow(arrays['embeddings'].shape[1], arrays['train_context'].shape[1], config, spec.blocks)


def parameter_counts(model):
    return {'total_parameters': sum(p.numel() for p in model.parameters()),
            'forward_parameters': sum(p.numel() for name, p in model.named_parameters()
                                      if not name.startswith('concat.'))}


def spec_dict(spec):
    value = asdict(spec)
    value['blocks'] = list(value['blocks'])
    return value
