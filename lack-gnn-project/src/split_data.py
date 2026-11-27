"""Phase 2: leakage-safe, group-level, relation-stratified splits and leakage checks.

Unit of splitting = a *pair group*: the unordered pair of alias components of a fact's endpoints.
All facts between the same two (alias-resolved) actors land in the same split, which blocks
inverse / symmetric / sub-property leakage (all LACK entailments relate the same entity pair)
and duplicate-under-alias leakage.

Protocol:
* Groups containing >= 1 target fact are stratified by their rarest target relation and split
  ~80/10/10 by number of target facts, with a seeded shuffle.
* Groups with no target fact (context-only) always go to train.
* Transductive constraint: a valid/test group whose target facts mention an entity with no train
  edge is moved to train (iterated to a fixpoint); the number moved is reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import rdf_audit as ra

__version__ = "2026-11-12a"

SPLITS = ("train", "valid", "test")


def pair_key(comp_h: str, comp_t: str) -> str:
    a, b = sorted((comp_h, comp_t))
    return f"{a}||{b}"


def assign_splits(edges: pd.DataFrame, is_target: pd.Series, group_col: str, seed: int,
                  ratios=(0.8, 0.1, 0.1)):
    assert abs(sum(ratios) - 1) < 1e-9
    e = edges[["fact_id", "relation", "head_id", "tail_id", group_col]].copy()
    e["is_target"] = is_target.to_numpy()
    tgt = e[e.is_target]
    freq = tgt.relation.value_counts()
    t2 = tgt.assign(freq=tgt.relation.map(freq)).sort_values(["freq", "relation"])
    stratum = t2.groupby(group_col, sort=True).relation.first()          # rarest target relation
    n_target = tgt.groupby(group_col).size()

    rng = np.random.default_rng(seed)
    split_of = {}
    for s in sorted(stratum.unique()):
        gs = np.array(sorted(stratum.index[stratum == s]))
        rng.shuffle(gs)
        sizes = n_target.loc[gs].to_numpy(dtype=float)
        mid = (np.cumsum(sizes) - sizes / 2) / sizes.sum()
        for gid, m in zip(gs, mid):
            split_of[gid] = "train" if m < ratios[0] else ("valid" if m < ratios[0] + ratios[1] else "test")
    split = e[group_col].map(split_of).fillna("train").to_numpy(dtype=object)
    initial = pd.Series(split[e.is_target.to_numpy()]).value_counts().to_dict()

    moved_groups = 0
    while True:
        tr = split == "train"
        seen = set(e.head_id[tr]) | set(e.tail_id[tr])
        bad_mask = (~tr) & e.is_target.to_numpy() & ~(e.head_id.isin(seen) & e.tail_id.isin(seen)).to_numpy()
        bad = set(e[group_col][bad_mask])
        if not bad:
            break
        moved_groups += len(bad)
        split[e[group_col].isin(bad).to_numpy()] = "train"
    info = {"seed": seed, "group_col": group_col, "target_facts_initial": initial,
            "groups_moved_to_train_unseen_entity": moved_groups}
    return pd.Series(split, index=edges.index, name="split"), info


def leakage_checks(edges: pd.DataFrame, split: pd.Series, sch_local: dict, group_cols=()) -> dict:
    """All returned counts must be zero for a valid split."""
    tr = edges[split == "train"]
    ho = edges[split != "train"]
    trip = lambda d: set(zip(d.head_id, d.relation, d.tail_id))  # noqa: E731
    pairs = lambda d: {frozenset(p) for p in zip(d.head_id, d.tail_id)}  # noqa: E731
    T, H = trip(tr), trip(ho)
    out = {
        "exact_triple_overlap": len(T & H),
        "unordered_entity_pair_overlap": len(pairs(tr) & pairs(ho)),
        "train_entails_heldout (inverse/symmetric/superproperty)": len(ra.closure(T, sch_local) & H),
        "heldout_entails_train (inverse/symmetric/superproperty)": len(ra.closure(H, sch_local) & T),
        "facts_in_multiple_splits": int(edges.fact_id.duplicated().sum()),
    }
    for c in group_cols:
        out[f"group_overlap[{c}]"] = len(set(tr[c]) & set(ho[c]))
    return out


def split_summary(edges: pd.DataFrame, split: pd.Series, is_target: pd.Series) -> pd.DataFrame:
    d = edges.assign(split=split.to_numpy(), is_target=is_target.to_numpy())
    tab = d[d.is_target].pivot_table(index="relation", columns="split", values="fact_id",
                                     aggfunc="count", fill_value=0)
    for s in SPLITS:
        if s not in tab:
            tab[s] = 0
    tab = tab[list(SPLITS)]
    tab["total"] = tab.sum(axis=1)
    for s in SPLITS:
        tab[f"{s}_%"] = (100 * tab[s] / tab.total).round(1)
    tab.loc["ALL TARGETS"] = tab[list(SPLITS) + ["total"]].sum()
    for s in SPLITS:
        tab.loc["ALL TARGETS", f"{s}_%"] = round(100 * tab.loc["ALL TARGETS", s] / tab.loc["ALL TARGETS", "total"], 1)
    ctx = d[~d.is_target].split.value_counts()
    tab.loc["(context facts)"] = [ctx.get(s, 0) for s in SPLITS] + [int(ctx.sum())] + [np.nan] * 3
    return tab
