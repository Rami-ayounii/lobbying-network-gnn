# %% [markdown]
# # LittleSis GNN · 03 — Apply the subset rule, prepare facts and leakage-safe splits (Kaggle, CPU)
#
# Applies the pre-registered rule in `docs/SUBSET_RULE.md` (approved before any model ran):
# seeds = entities tagged corporate-mapping-project / fracking / fossil-fuel-industry;
# facts = non-donation facts with >= 1 seed endpoint; graph = 3-core (primary) and 2-core (robustness).
#
# Preparation choices (fixed here, before any model runs):
# * **Targets** = relation types with >= 500 facts in the 3-core, except the catch-all `Generic`
#   (same reasoning as LACK's associatedWith). The same target list is used for the 2-core.
# * **Symmetric** relations (Family, Social, Professional, Generic) get a sorted head/tail;
#   all others keep LittleSis's entity1 -> entity2 direction.
# * **Duplicate groups**: LittleSis has no "same as" links, so entities with the same normalised
#   name *and* type are treated as possible duplicates. This only makes splitting more cautious.
# * **Split unit** = unordered pair of duplicate groups: all facts between two actors stay together.
# * Relationship description sentences state the fact and are never used.

# %%
import glob, hashlib, json, os, re, sys, unicodedata
from datetime import datetime, timezone

import numpy as np
import pandas as pd

SRC = os.path.dirname(sorted(glob.glob("/kaggle/input/**/split_data.py", recursive=True))[0])
sys.path.insert(0, SRC)
import split_data as sd, lp_data
assert sd.__version__ == "ls-2026-11-27a" and lp_data.__version__ == "ls-2026-11-27a", "stale src dataset"
RAW = os.path.dirname(sorted(glob.glob("/kaggle/input/**/entities.parquet", recursive=True))[0])
OUT = "/kaggle/working"
print("src:", SRC, "| raw:", RAW)
STARTED = datetime.now(timezone.utc).isoformat(timespec="seconds")

CAT = {1: "Position", 2: "Education", 3: "Membership", 4: "Family", 5: "Donation", 6: "Transaction", 7: "Lobbying",
       8: "Social", 9: "Professional", 10: "Ownership", 11: "Hierarchy", 12: "Generic"}
SEED_TAGS = ["corporate-mapping-project", "fracking", "fossil-fuel-industry"]
SYMMETRIC = {"Family", "Social", "Professional", "Generic"}
CATCH_ALL = {"Generic"}
MIN_TARGET = 500
EXPECTED = {3: (12843, 60856), 2: (27169, 88773)}          # from notebook 02, written into SUBSET_RULE.md
SEEDS = [0, 1, 2, 3, 4]

# %% [markdown]
# ## 1. Clean, merge repeats, apply the rule

# %%
ent = pd.read_parquet(f"{RAW}/entities.parquet", columns=["id", "name", "primary_ext", "tags", "blurb"])
rel = pd.read_parquet(f"{RAW}/relationships.parquet", columns=["id", "entity1_id", "entity2_id", "category_id", "start_date", "end_date"])
ids = set(ent.id)
rel = rel[(rel.entity1_id != rel.entity2_id) & rel.entity1_id.isin(ids) & rel.entity2_id.isin(ids)]
facts = rel.groupby(["entity1_id", "entity2_id", "category_id"]).agg(n_records=("id", "size")).reset_index()
ent["tag_list"] = ent.tags.map(lambda v: json.loads(v) if isinstance(v, str) and v.startswith("[") else [])
seeds = set(ent.id[ent.tag_list.map(lambda L: any(t in L for t in SEED_TAGS))])
f0 = facts[(facts.category_id != 5) & (facts.entity1_id.isin(seeds) | facts.entity2_id.isin(seeds))]
print(f"seeds {len(seeds):,} | non-donation facts touching a seed {len(f0):,}")


def kcore(f, k):
    while True:
        d = pd.concat([f.entity1_id, f.entity2_id]).value_counts()
        low = set(d.index[d < k])
        if not low:
            return f
        f = f[~f.entity1_id.isin(low) & ~f.entity2_id.isin(low)]


cores = {}
for k in (3, 2):
    f = kcore(f0, k).copy()
    n_ent = len(pd.unique(pd.concat([f.entity1_id, f.entity2_id])))
    print(f"{k}-core: {n_ent:,} entities, {len(f):,} facts (expected {EXPECTED[k]})")
    assert (n_ent, len(f)) == EXPECTED[k], "rule output differs from the pre-registered sizes"
    cores[k] = f

# %% [markdown]
# ## 2. Relations: targets, symmetric orientation

# %%
counts3 = cores[3].category_id.map(CAT).value_counts()
TARGETS = sorted(r for r, n in counts3.items() if n >= MIN_TARGET and r not in CATCH_ALL)
print(counts3.to_string())
print("targets:", TARGETS)


def norm_name(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def prepare(k):
    f = cores[k].assign(relation=lambda d: d.category_id.map(CAT))
    sym = f.relation.isin(SYMMETRIC)
    a, b = f.entity1_id.to_numpy().copy(), f.entity2_id.to_numpy().copy()
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    f["h"], f["t"] = np.where(sym, lo, a), np.where(sym, hi, b)
    f = f.groupby(["h", "relation", "t"], as_index=False).n_records.sum()         # merge A-B / B-A of symmetric types
    ents = np.sort(pd.unique(pd.concat([f.h, f.t])))
    e = ent.set_index("id").loc[ents]
    nodes = pd.DataFrame({"entity_id": np.arange(len(ents)), "littlesis_id": ents, "iri": [f"ls:{i}" for i in ents],
                          "label": e.name.to_numpy(), "etype": np.where(e.primary_ext.to_numpy() == "Person", "Person", "Collective"),
                          "seed": np.isin(ents, list(seeds))})
    nid = dict(zip(ents, nodes.entity_id))
    key = [f"{t}|{norm_name(n)}" for t, n in zip(nodes.etype, nodes.label)]
    gid = {k_: i for i, k_ in enumerate(sorted(set(key)))}
    nodes["dup_group"] = [gid[k_] for k_ in key]
    rel_names = sorted(f.relation.unique())
    rel2id = {r: i for i, r in enumerate(rel_names)}
    edges = pd.DataFrame({"fact_id": np.arange(len(f)), "head_id": f.h.map(nid).to_numpy(), "relation": f.relation.to_numpy(),
                          "tail_id": f.t.map(nid).to_numpy(), "n_records": f.n_records.to_numpy()})
    edges["rel_id"] = edges.relation.map(rel2id)
    edges["head_iri"], edges["tail_iri"] = "ls:" + f.h.astype(str).to_numpy(), "ls:" + f.t.astype(str).to_numpy()
    edges["self_loop"] = False
    edges["is_target"] = edges.relation.isin(TARGETS)
    g = nodes.dup_group.to_numpy()
    edges["pair_full"] = [sd.pair_key(str(g[h]), str(g[t])) for h, t in zip(edges.head_id, edges.tail_id)]
    relmap = {"relations": [{"rel_id": rel2id[r], "relation": r, "role": "target" if r in TARGETS else "context",
                             "symmetric": r in SYMMETRIC, "facts": int((edges.relation == r).sum())} for r in rel_names]}
    dup = nodes.groupby("dup_group").size()
    info = {"entities": len(nodes), "facts": len(edges), "target_facts": int(edges.is_target.sum()),
            "seed_entities": int(nodes.seed.sum()), "persons": int((nodes.etype == "Person").sum()),
            "duplicate_groups_size_gt_1": int((dup > 1).sum()), "entities_in_duplicate_groups": int(dup[dup > 1].sum())}
    return nodes, edges, relmap, info


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

# %% [markdown]
# ## 3. Splits (5 seeds) and leakage checks, for both graphs

# %%
summary = {"started_utc": STARTED, "targets": TARGETS, "symmetric": sorted(SYMMETRIC), "graphs": {}}
for k in (3, 2):
    root = f"{OUT}/core{k}"
    P, S = f"{root}/data/processed", f"{root}/data/splits"
    os.makedirs(P, exist_ok=True); os.makedirs(S, exist_ok=True)
    nodes, edges, relmap, info = prepare(k)
    nodes.to_parquet(f"{P}/nodes.parquet", index=False)
    edges.to_parquet(f"{P}/asserted_edges.parquet", index=False)
    pd.DataFrame({"head_iri": pd.Series(dtype=str), "relation": pd.Series(dtype=str), "tail_iri": pd.Series(dtype=str)}
                 ).to_parquet(f"{P}/inferred_edges_canonical.parquet", index=False)
    json.dump(relmap, open(f"{P}/relation_mapping.json", "w"), indent=2)
    print(f"\n=== {k}-core === {json.dumps(info)}")
    print(pd.DataFrame(relmap["relations"]).to_string(index=False))
    split_rows, outs = [], {}
    for s in SEEDS:
        split, sinfo = sd.assign_splits(edges, edges.is_target, "pair_full", s)
        chk = sd.leakage_checks(edges, split, None, group_cols=["pair_full"])
        assert all(v == 0 for v in chk.values()), chk
        rel_path = f"data/splits/seed_{s}_full.parquet"
        pd.DataFrame({"fact_id": edges.fact_id, "split": split.to_numpy()}).to_parquet(f"{root}/{rel_path}", index=False)
        tab = sd.split_summary(edges, split, edges.is_target)
        split_rows.append({"seed": s, **{f"{c}": int(tab.loc["ALL TARGETS", c]) for c in ("train", "valid", "test")},
                           **{f"{c}_%": float(tab.loc["ALL TARGETS", f"{c}_%"]) for c in ("train", "valid", "test")},
                           "groups_moved_unseen": sinfo["groups_moved_to_train_unseen_entity"]})
        if s == 0:
            print(tab.to_string())
    sp = pd.DataFrame(split_rows)
    sp.to_csv(f"{S}/split_log.csv", index=False)
    print(sp.to_string(index=False))
    files = ["data/processed/nodes.parquet", "data/processed/asserted_edges.parquet",
             "data/processed/inferred_edges_canonical.parquet"] + [f"data/splits/seed_{s}_full.parquet" for s in SEEDS]
    json.dump({"rule": "docs/SUBSET_RULE.md", "k": k, "outputs": {p: {"sha256": sha(f"{root}/{p}")} for p in files}},
              open(f"{P}/PREPARATION_MANIFEST.json", "w"), indent=2)
    summary["graphs"][f"core{k}"] = {**info, "splits": split_rows}

# %% [markdown]
# ## 4. Load every split the way the models will (re-asserts checksums and leakage guards)

# %%
for k in (3, 2):
    for s in SEEDS:
        d = lp_data.load(f"{OUT}/core{k}", s, "full")
        if s == 0:
            print(f"core{k} seed 0:", json.dumps({x: d.info[x] for x in ("n_entities", "n_entities_seen_in_train", "train_facts_all",
                  "valid_facts", "test_facts", "test_true_answers_outside_type_mask", "mean_candidates_tail_targets",
                  "mean_candidates_head_targets")}))
            print("  allowed candidate types:", d.info["allowed_types"])
        # test-set bias: smaller-end training degree of test facts vs train target facts
        deg = np.bincount(np.concatenate([d.train_all[:, 0], d.train_all[:, 2]]), minlength=d.n_ent)
        tgt = d.train_all[np.isin(d.train_all[:, 1], d.targets)]
        bias = {"median_min_deg_test": float(np.median(np.minimum(deg[d.test[:, 0]], deg[d.test[:, 2]]))),
                "median_min_deg_train": float(np.median(np.minimum(deg[tgt[:, 0]], deg[tgt[:, 2]])))}
        summary["graphs"][f"core{k}"].setdefault("degree_bias", {})[s] = bias
    print(f"core{k} degree bias (seed: test vs train median smaller-end degree):", summary["graphs"][f"core{k}"]["degree_bias"])

summary["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
json.dump(summary, open(f"{OUT}/preparation_summary.json", "w"), indent=2, default=str)
print("saved preparation_summary.json")
