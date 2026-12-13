"""Global-profile initialization followed by sparse, hidden-state-only attention."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from gpufault.models.dual_flow_model import DualFlow


class RealDualFlow(DualFlow):
    """Batch-interface adapter; D parameters and forward computation are unchanged."""
    def __init__(self, semantic_dim, context_dim, config):
        super().__init__(semantic_dim, context_dim, config, variant='dynamic')

    def forward(self, embedding, context, owner, targets, cfg, rdg, dynamic, extra):
        return super().forward(embedding, context, owner, targets, cfg, rdg, dynamic)


class RelationLayer(nn.Module):
    def __init__(self, hidden, heads, dropout):
        super().__init__()
        if hidden % heads:
            raise ValueError('hidden must be divisible by heads')
        self.heads, self.width = heads, hidden // heads
        self.query = nn.Linear(hidden, hidden)
        self.keys = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(2)])
        self.values = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(2)])
        self.fuse = nn.Linear(2*hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def aggregate(self, h, q, edges, relation):
        src, dst = edges
        k = self.keys[relation](h).view(-1, self.heads, self.width)
        v = self.values[relation](h).view(-1, self.heads, self.width)
        scores = (q[dst]*k[src]).sum(-1) / math.sqrt(self.width)
        index = dst[:, None].expand_as(scores)
        maxima = scores.new_full((len(h), self.heads), -torch.inf)
        maxima.scatter_reduce_(0, index, scores.detach(), reduce='amax', include_self=True)
        exp = (scores-maxima[dst]).exp()
        denominator = torch.zeros_like(maxima).scatter_add_(0, index, exp)
        alpha = exp/denominator[dst].clamp_min(1e-12)
        message = torch.zeros_like(v).index_add_(0, dst, alpha[:, :, None]*v[src])
        return message.flatten(1), alpha

    def forward(self, h, cfg, rdg):
        q = self.query(h).view(-1, self.heads, self.width)
        messages = [self.dropout(F.relu(self.aggregate(h, q, e, r)[0]))
                    for r, e in enumerate((cfg, rdg))]
        return self.norm(h + F.relu(self.fuse(torch.cat(messages, -1))))


class GlobalInitialH(nn.Module):
    def __init__(self, semantic_dim, context_dim, nodes, config):
        super().__init__()
        width = context_dim + nodes
        self.fault_profile = nn.Linear(width, width)
        self.initial = nn.Linear(semantic_dim + width, config['hidden'])
        self.layers = nn.ModuleList([RelationLayer(config['hidden'], config['heads'], config['dropout'])
                                     for _ in range(config['layers'])])
        self.classifier = nn.Linear(config['hidden'], 3)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def initialize(self, embedding, context, owner, full_profile):
        encoded = self.fault_profile(torch.cat([context, full_profile], -1))
        return self.initial(torch.cat([embedding, encoded[owner]], -1))

    def forward(self, embedding, context, owner, targets, cfg, rdg, dynamic, full_profile):
        h = self.initialize(embedding, context, owner, full_profile)
        for layer in self.layers:
            h = layer(h, cfg, rdg)
        return self.classifier(h[targets])
