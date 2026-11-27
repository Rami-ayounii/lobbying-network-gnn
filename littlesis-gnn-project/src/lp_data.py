"""Phase 4: link-prediction data for one split (seed x alias-grouping variant).

Everything a model or the evaluator needs is derived here from the Phase 2 artifacts, so all
models see byte-identical inputs:

* train_all : all training facts (targets + context) -> supervision for every model and the
              R-GCN message-passing graph. Valid/test facts never enter it (asserted).
* valid/test: held-out *target* facts only (context facts in held-out groups are dropped).
* known     : filter set = all asserted facts (all splits) + canonical inferred triples,
              with both orientations for symmetric relations.
* candidates: per relation and slot, entities with >= 1 training edge whose type was observed
              in that slot in training (>= 1% of the slot's typed endpoints). 'Both'-typed
              entities are always type-compatible. Declared ontology domains/ranges are NOT used:
              Phase 1 showed they are violated (e.g. 7,508 Collective memberOf subjects).
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__version__ = "ls-2026-11-27a"

SYMMETRIC = {"hasPartner", "associatedWith"}
ETYPES = {"Person": 0, "Collective": 1, "Both": 2}
MIN_TYPE_SHARE = 0.01


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@dataclass
class LPData:
    seed: int
    variant: str
    n_ent: int
    rel_names: list
    targets: list                      # rel ids that are scored
    symmetric: set                     # rel ids
    etype: np.ndarray                  # [n_ent] 0 Person, 1 Collective, 2 Both
    train_all: np.ndarray              # [n, 3] h, r, t (canonical orientation)
    train_group: np.ndarray            # [n] int group id (alias pair) per training fact
    valid: np.ndarray                  # [n, 3] target facts
    test: np.ndarray                   # [n, 3] target facts
    tails_of: dict = field(repr=False)  # (h, r) -> np.array of known true tails
    heads_of: dict = field(repr=False)  # (r, t) -> np.array of known true heads
    cand_tail: np.ndarray = field(repr=False)   # [n_rel, n_ent] bool
    cand_head: np.ndarray = field(repr=False)   # [n_rel, n_ent] bool
    seen: np.ndarray = field(repr=False)        # [n_ent] bool: has a training edge
    info: dict = field(default_factory=dict)
    # Optional message graph for GNN encoders; None -> use train_all / train_group.
    graph_all: np.ndarray | None = field(default=None, repr=False)
    graph_group: np.ndarray | None = field(default=None, repr=False)

    @property
    def n_rel(self):
        return len(self.rel_names)


def load(project: str, seed: int, variant: str = "full", verify: bool = True) -> LPData:
    proc, splits = f"{project}/data/processed", f"{project}/data/splits"
    prep = json.load(open(f"{proc}/PREPARATION_MANIFEST.json"))
    files = ["data/processed/nodes.parquet", "data/processed/asserted_edges.parquet",
             "data/processed/inferred_edges_canonical.parquet", f"data/splits/seed_{seed}_{variant}.parquet"]
    if verify:
        for rel in files:
            assert _sha(f"{project}/{rel}") == prep["outputs"][rel]["sha256"], f"checksum mismatch: {rel}"
    nodes = pd.read_parquet(f"{proc}/nodes.parquet").sort_values("entity_id")
    edges = pd.read_parquet(f"{proc}/asserted_edges.parquet")
    inferred = pd.read_parquet(f"{proc}/inferred_edges_canonical.parquet")
    relmap = json.load(open(f"{proc}/relation_mapping.json"))["relations"]
    split = pd.read_parquet(f"{splits}/seed_{seed}_{variant}.parquet")

    rel_names = [r["relation"] for r in sorted(relmap, key=lambda r: r["rel_id"])]
    rel2id = {r: i for i, r in enumerate(rel_names)}
    targets = [rel2id[r["relation"]] for r in relmap if r["role"] == "target"]
    sym = {rel2id[r["relation"]] for r in relmap if r.get("symmetric")} | {rel2id[r] for r in SYMMETRIC if r in rel2id}
    n_ent = len(nodes)
    assert (nodes.entity_id.to_numpy() == np.arange(n_ent)).all()
    etype = nodes.etype.map(ETYPES).to_numpy()

    e = edges.merge(split, on="fact_id", validate="one_to_one")
    assert (e.rel_id == e.relation.map(rel2id)).all()
    group_col = f"pair_{variant}"
    gid = {g: i for i, g in enumerate(sorted(e[group_col].unique()))}
    tr = e[e.split == "train"]
    train_all = tr[["head_id", "rel_id", "tail_id"]].to_numpy(dtype=np.int64)
    train_group = tr[group_col].map(gid).to_numpy(dtype=np.int64)
    ho = lambda s: e[(e.split == s) & e.is_target][["head_id", "rel_id", "tail_id"]].to_numpy(dtype=np.int64)  # noqa: E731
    valid, test = ho("valid"), ho("test")

    # --- leakage guards (re-checked here so every model run asserts them) ---
    held_groups = set(e[e.split != "train"][group_col])
    assert not (set(tr[group_col]) & held_groups), "held-out group present in training"
    pairs = lambda a: {(min(h, t), max(h, t)) for h, _, t in a}  # noqa: E731
    assert not (pairs(train_all) & (pairs(valid) | pairs(test))), "held-out entity pair in training"

    # --- filter set: all asserted + canonical inferred (+ symmetric reversals) ---
    iri2id = dict(zip(nodes.iri, nodes.entity_id))
    inf = inferred[inferred.relation.isin(rel2id)]
    known = set(map(tuple, e[["head_id", "rel_id", "tail_id"]].to_numpy()))
    known |= {(iri2id[h], rel2id[r], iri2id[t]) for h, r, t in inf.itertuples(index=False)
              if h in iri2id and t in iri2id}
    known |= {(t, r, h) for h, r, t in list(known) if r in sym}
    tails, heads = defaultdict(list), defaultdict(list)
    for h, r, t in known:
        tails[(h, r)].append(t)
        heads[(r, t)].append(h)
    tails_of = {k: np.array(v, dtype=np.int64) for k, v in tails.items()}
    heads_of = {k: np.array(v, dtype=np.int64) for k, v in heads.items()}

    # --- candidate masks from training-observed type signatures ---
    seen = np.zeros(n_ent, bool)
    seen[train_all[:, 0]] = True
    seen[train_all[:, 2]] = True
    n_rel = len(rel_names)
    cand_tail = np.zeros((n_rel, n_ent), bool)
    cand_head = np.zeros((n_rel, n_ent), bool)
    allowed = {}
    for r in range(n_rel):
        f = train_all[train_all[:, 1] == r]
        for slot, col, mask in [("head", 0, cand_head), ("tail", 2, cand_tail)]:
            ends = f[:, col]
            if r in sym:                                   # both orientations are true
                ends = np.concatenate([f[:, 0], f[:, 2]])
            ty = etype[ends]
            ty = ty[ty != 2]
            ok = {k for k in (0, 1) if len(ty) and (ty == k).mean() >= MIN_TYPE_SHARE} or {0, 1}
            allowed[(rel_names[r], slot)] = sorted({"Person" if k == 0 else "Collective" for k in ok})
            mask[r] = seen & (np.isin(etype, list(ok)) | (etype == 2))

    def outside(facts):
        return int(sum(not cand_tail[r, t] for _, r, t in facts) + sum(not cand_head[r, h] for h, r, _ in facts))

    info = {
        "n_entities": n_ent, "n_entities_seen_in_train": int(seen.sum()),
        "n_relations": n_rel, "targets": [rel_names[r] for r in targets],
        "train_facts_all": len(train_all), "train_facts_target": int(np.isin(train_all[:, 1], targets).sum()),
        "valid_facts": len(valid), "test_facts": len(test), "known_true_triples_for_filtering": len(known),
        "allowed_types": {f"{r}/{s}": v for (r, s), v in allowed.items()},
        "valid_true_answers_outside_type_mask": outside(valid),
        "test_true_answers_outside_type_mask": outside(test),
        "mean_candidates_tail_targets": float(cand_tail[targets].sum(1).mean()),
        "mean_candidates_head_targets": float(cand_head[targets].sum(1).mean()),
    }
    return LPData(seed, variant, n_ent, rel_names, targets, sym, etype, train_all, train_group, valid, test,
                  tails_of, heads_of, cand_tail, cand_head, seen, info)


def subset_for_overfit(d: LPData, n: int, rng_seed: int = 0) -> LPData:
    """Tiny-subset sanity check: train on n training target facts and evaluate on the same facts.

    The GNN message graph is the REST of the training graph with every alias-pair group of the
    subset removed, so the subset facts are absent from the graph both while training and while
    evaluating (same conditions as the real experiment). Using only the subset as the graph would
    make the check meaningless on sparse data: each fact's edge is removed while it is trained on
    but present when it is evaluated, so the encoder sees different inputs at test time.
    """
    rng = np.random.default_rng(rng_seed)
    tgt = np.flatnonzero(np.isin(d.train_all[:, 1], d.targets))
    idx = rng.choice(tgt, size=min(n, len(tgt)), replace=False)
    import copy
    s = copy.copy(d)
    s.train_all, s.train_group = d.train_all[idx], d.train_group[idx]
    rest = ~np.isin(d.train_group, s.train_group)
    s.graph_all, s.graph_group = d.train_all[rest], d.train_group[rest]
    s.valid = s.test = d.train_all[idx]
    s.info = {**d.info, "overfit_subset": int(len(idx))}
    return s
