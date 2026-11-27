"""Phase 4 models. Every model exposes the same interface used by train.py and evaluate.py:

    prepare_eval(data)                      -> called once before scoring held-out queries
    prepare_step(batch_groups)              -> called before each training step (R-GCN only)
    score(direction, q_ent, rel)            -> [B, n_ent] scores; direction in {"tail", "head"}
                                               tail: (q_ent, rel, ?)   head: (?, rel, q_ent)
    reg(q_ent, rel, ans)                    -> scalar regulariser (0 if none)

Inputs are learnable entity embeddings (+ an entity-type embedding for the GNN encoders) and
relation ids only. No text, provenance, or degree features are used.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__version__ = "2026-11-19c"


class Popularity(nn.Module):
    """Relation-aware frequency baseline: score(e) = #training facts with e in this slot of this
    relation, plus a tiny global-degree tie-breaker. No learning."""

    def __init__(self, data, device):
        super().__init__()
        n, R = data.n_ent, data.n_rel
        tail = np.zeros((R, n), np.float32)
        head = np.zeros((R, n), np.float32)
        tr = data.train_all
        np.add.at(tail, (tr[:, 1], tr[:, 2]), 1.0)
        np.add.at(head, (tr[:, 1], tr[:, 0]), 1.0)
        for r in data.symmetric:
            both = tail[r] + head[r]
            tail[r] = head[r] = both
        deg = np.bincount(np.concatenate([tr[:, 0], tr[:, 2]]), minlength=n).astype(np.float32)
        tie = 1e-4 * deg / max(deg.max(), 1.0)
        self.register_buffer("tail_pop", torch.tensor(tail + tie))
        self.register_buffer("head_pop", torch.tensor(head + tie))
        self.to(device)

    def prepare_eval(self, data):
        pass

    def prepare_step(self, batch_groups):
        pass

    def score(self, direction, q_ent, rel):
        return (self.tail_pop if direction == "tail" else self.head_pop)[rel]

    def reg(self, q_ent, rel, ans):
        return torch.zeros((), device=self.tail_pop.device)


class DistMult(nn.Module):
    def __init__(self, n_ent, n_rel, dim=200, dropout=0.0, n3=0.0):
        super().__init__()
        self.E = nn.Embedding(n_ent, dim)
        self.R = nn.Embedding(n_rel, dim)
        nn.init.xavier_normal_(self.E.weight)
        nn.init.xavier_normal_(self.R.weight)
        self.drop, self.n3 = nn.Dropout(dropout), n3

    def entities(self):
        return self.E.weight

    def prepare_eval(self, data):
        pass

    def prepare_step(self, batch_groups):
        pass

    def score(self, direction, q_ent, rel):
        X = self.entities()
        q = self.drop(X[q_ent] * self.R(rel))          # DistMult is symmetric in head/tail
        return q @ X.t()

    def reg(self, q_ent, rel, ans):
        if not self.n3:
            return torch.zeros((), device=self.E.weight.device)
        X = self.entities()
        terms = [X[q_ent], self.R(rel), X[ans]]
        return self.n3 * sum((t.abs() ** 3).sum() for t in terms) / len(q_ent)


class TransE(nn.Module):
    """TransE with the L2 norm, scored against all entities (1-N).

    Distances use ||q - e||^2 = ||q||^2 + ||e||^2 - 2 q.e, which needs only a [B, n_ent]
    matrix. The L1 norm is not supported: exact 1-N L1 scoring materialises a [B, n_ent, dim]
    tensor (1024 x 27,945 x 200 floats = 21.3 GiB), which OOMs on a T4. Chunking with
    recomputation would cost ~1 min per epoch, so p=1 was removed from the grid (2026-11-19).
    """

    def __init__(self, n_ent, n_rel, dim=200, dropout=0.0, p=2):
        super().__init__()
        if p != 2:
            raise ValueError("TransE supports only p=2 (L1 1-N scoring does not fit in GPU memory)")
        self.E = nn.Embedding(n_ent, dim)
        self.R = nn.Embedding(n_rel, dim)
        bound = 6 / dim ** 0.5
        nn.init.uniform_(self.E.weight, -bound, bound)
        nn.init.uniform_(self.R.weight, -bound, bound)
        self.drop, self.p = nn.Dropout(dropout), p

    def prepare_eval(self, data):
        pass

    def prepare_step(self, batch_groups):
        pass

    def score(self, direction, q_ent, rel):
        X, r = self.E.weight, self.R(rel)
        q = X[q_ent] + r if direction == "tail" else X[q_ent] - r     # h + r ≈ t  <=>  t - r ≈ h
        q = self.drop(q)
        d2 = (q * q).sum(1, keepdim=True) + (X * X).sum(1) - 2.0 * (q @ X.t())
        return -d2.clamp_min(1e-9).sqrt()

    def reg(self, q_ent, rel, ans):
        return torch.zeros((), device=self.E.weight.device)


class RGCNLinkPredictor(nn.Module):
    """R-GCN encoder (basis decomposition) + DistMult decoder (Schlichtkrull et al., 2018).

    Message graph = training facts only, with a distinct reverse-relation id per relation.
    `typed=False` collapses all edge types into one (homogeneous-GCN ablation, same decoder).
    During training, the facts of the current batch and every other training fact in the same
    alias-pair group are removed from the message graph, mirroring evaluation where held-out
    groups are never in the graph.
    """

    def __init__(self, n_ent, n_rel, n_types=3, dim=200, layers=2, bases=8, dropout=0.2, typed=True):
        super().__init__()
        from torch_geometric.nn import RGCNConv
        self.n_ent, self.n_rel, self.typed, self.layers_n = n_ent, n_rel, typed, layers
        self.E = nn.Embedding(n_ent, dim)
        self.T = nn.Embedding(n_types, dim)
        nn.init.xavier_normal_(self.E.weight)
        nn.init.zeros_(self.T.weight)
        n_msg_rel = 2 * n_rel if typed else 1
        nb = bases if (typed and bases and bases < n_msg_rel) else None
        self.convs = nn.ModuleList([RGCNConv(dim, dim, n_msg_rel, num_bases=nb) for _ in range(layers)])
        self.R = nn.Embedding(n_rel, dim)
        nn.init.xavier_normal_(self.R.weight)
        self.drop = nn.Dropout(dropout)
        self.X = None

    def set_graph(self, data, device):
        graph = data.train_all if getattr(data, "graph_all", None) is None else data.graph_all
        groups = data.train_group if getattr(data, "graph_group", None) is None else data.graph_group
        tr = torch.as_tensor(graph, device=device)
        h, r, t = tr[:, 0], tr[:, 1], tr[:, 2]
        self.edge_index = torch.cat([torch.stack([h, t]), torch.stack([t, h])], 1)
        et = torch.cat([r, r + self.n_rel]) if self.typed else torch.zeros(2 * len(tr), dtype=torch.long, device=device)
        self.edge_type = et
        g = torch.as_tensor(groups, device=device)
        self.edge_group = torch.cat([g, g])
        self.etype = torch.as_tensor(data.etype, device=device)
        self.to(device)

    def encode(self, keep=None):
        ei, et = self.edge_index, self.edge_type
        if keep is not None:
            ei, et = ei[:, keep], et[keep]
        x = self.E.weight + self.T(self.etype)
        for i, conv in enumerate(self.convs):
            x = conv(self.drop(x), ei, et)
            if i < len(self.convs) - 1:
                x = F.relu(x)
        return x

    def prepare_step(self, batch_groups):
        keep = ~torch.isin(self.edge_group, batch_groups)
        self.X = self.encode(keep)

    def prepare_eval(self, data):
        self.X = self.encode()

    def entities(self):
        return self.X

    def score(self, direction, q_ent, rel):
        X = self.X
        return self.drop(X[q_ent] * self.R(rel)) @ X.t()

    def reg(self, q_ent, rel, ans):
        return torch.zeros((), device=self.E.weight.device)


def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def build(name: str, data, cfg: dict, device):
    if name == "popularity":
        return Popularity(data, device)
    if name == "distmult":
        return DistMult(data.n_ent, data.n_rel, cfg["dim"], cfg["dropout"], cfg.get("n3", 0.0)).to(device)
    if name == "transe":
        return TransE(data.n_ent, data.n_rel, cfg["dim"], cfg["dropout"], cfg.get("p", 2)).to(device)
    if name in ("rgcn", "gcn"):
        m = RGCNLinkPredictor(data.n_ent, data.n_rel, 3, cfg["dim"], cfg["layers"], cfg.get("bases", 8),
                              cfg["dropout"], typed=(name == "rgcn"))
        m.set_graph(data, device)
        return m
    raise ValueError(name)
