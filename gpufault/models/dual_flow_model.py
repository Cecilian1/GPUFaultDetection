"""Sparse CFG-GCN / RDG-GAT, with an optional per-node input gate."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def incoming_mean(h, edges):
    src, dst = edges
    out = torch.zeros_like(h).index_add_(0, dst, h[src])
    degree = torch.bincount(dst, minlength=len(h)).clamp_min(1).to(h.dtype)
    return out / degree[:, None]


class SparseGAT(nn.Module):
    def __init__(self, hidden, heads):
        super().__init__()
        self.heads, self.width = heads, hidden // heads
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, self.width))
        self.a_dst = nn.Parameter(torch.empty(heads, self.width))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

    def forward(self, h, edges):
        src, dst = edges
        z = self.proj(h).view(-1, self.heads, self.width)
        score = F.leaky_relu((z[src]*self.a_src).sum(-1)+(z[dst]*self.a_dst).sum(-1), 0.2)
        index = dst[:, None].expand_as(score)
        maxima = torch.full((len(h), self.heads), -torch.inf, device=h.device)
        maxima.scatter_reduce_(0, index, score.detach(), reduce='amax', include_self=True)
        exp = torch.exp(score - maxima[dst])
        denom = torch.zeros_like(maxima).scatter_add_(0, index, exp)
        alpha = exp / denom[dst].clamp_min(1e-12)
        out = torch.zeros_like(z).index_add_(0, dst, alpha[:, :, None]*z[src])
        return out.flatten(1)


class DualFlow(nn.Module):
    def __init__(self, semantic_dim, context_dim, config, variant='static', relations='both', semantic=True):
        super().__init__()
        h = config['hidden']
        self.variant, self.relations, self.semantic = variant, relations, semantic
        self.project = nn.Linear(semantic_dim+context_dim+1, h)
        self.gate = nn.Linear(2, h)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.gcn = nn.ModuleList([nn.Linear(h, h) for _ in range(config['layers'])])
        self.gat = nn.ModuleList([SparseGAT(h, config['heads']) for _ in range(config['layers'])])
        self.query = nn.Linear(context_dim, h)
        self.key = nn.Linear(h, h)
        self.attention = nn.Linear(h, 1, bias=False)
        self.classifier = nn.Linear(h, 3)
        self.concat = nn.Linear(h+2, h)
        self.dropout = nn.Dropout(config['dropout'])

    def forward(self, embedding, context, node_batch, targets, cfg, rdg, dynamic):
        if not self.semantic:
            embedding = torch.zeros_like(embedding)
        marker = torch.zeros((len(embedding), 1), device=embedding.device)
        marker[targets] = 1
        initial = F.relu(self.project(torch.cat([embedding, context[node_batch], marker], -1)))
        if self.variant == 'dynamic':
            initial = initial * (2*torch.sigmoid(self.gate(dynamic)))
        hc = hd = initial
        for c, d in zip(self.gcn, self.gat):
            if self.relations != 'rdg': hc = self.dropout(F.relu(incoming_mean(c(hc), cfg)))
            if self.relations != 'cfg': hd = self.dropout(F.relu(d(hd, rdg)))
        if self.relations == 'cfg': fused = hc[targets]
        elif self.relations == 'rdg': fused = hd[targets]
        else:
            streams = torch.stack([hc[targets], hd[targets]], 1)
            scores = self.attention(torch.tanh(self.query(context)[:, None]+self.key(streams)))
            fused = (scores.softmax(1)*streams).sum(1)
        if self.variant == 'concat':
            fused = F.relu(self.concat(torch.cat([fused, dynamic[targets]], -1)))
        return self.classifier(fused)


def neighborhoods(count, cfg, rdg, layers):
    """Exact L-hop incoming closures; no sampling or label-dependent pruning."""
    predecessors = [set() for _ in range(count)]
    for edges in (cfg, rdg):
        for a, b in edges.T: predecessors[b].add(int(a))
    result = []
    for target in range(count):
        selected = {target}
        for _ in range(layers): selected |= set().union(*(predecessors[i] for i in selected))
        ids = np.array(sorted(selected), dtype=np.int64)
        mapping = {int(i): j for j, i in enumerate(ids)}
        relations = []
        for edges in (cfg, rdg):
            local = {(mapping[int(a)], mapping[int(b)]) for a,b in edges.T if int(a) in selected and int(b) in selected}
            local |= {(i,i) for i in range(len(ids))}
            relations.append(np.asarray(sorted(local), dtype=np.int64).T)
        result.append((ids, mapping[target], *relations))
    return result


class GraphBatches:
    def __init__(self, arrays, config, device):
        self.device = device
        self.embedding = torch.tensor(arrays['embeddings'], device=device)
        self.dynamic = torch.tensor(arrays['dynamic'], device=device)
        self.subgraphs = neighborhoods(len(self.embedding), arrays['cfg'], arrays['rdg'], config['layers'])

    def pack(self, node_ids, input_ids, contexts):
        ids, owners, targets, c_edges, d_edges, count = [], [], [], [], [], 0
        for batch, target in enumerate(node_ids):
            local_ids, local_target, cfg, rdg = self.subgraphs[int(target)]
            ids.append(local_ids)
            owners.append(np.full(len(local_ids), batch, dtype=np.int64))
            targets.append(count + local_target)
            c_edges.append(cfg+count)
            d_edges.append(rdg+count)
            count += len(local_ids)
        index = torch.as_tensor(np.concatenate(ids), device=self.device)
        owner = torch.as_tensor(np.concatenate(owners), device=self.device)
        input_index = torch.as_tensor(input_ids, device=self.device)
        return (self.embedding[index], torch.as_tensor(contexts, device=self.device), owner,
                torch.as_tensor(targets, device=self.device),
                torch.as_tensor(np.concatenate(c_edges, 1), device=self.device),
                torch.as_tensor(np.concatenate(d_edges, 1), device=self.device),
                self.dynamic[input_index[owner], index])
