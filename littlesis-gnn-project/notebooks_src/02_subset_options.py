# %% [markdown]
# # LittleSis GNN · 02 — Measure candidate climate / energy subsets (Kaggle, CPU)
#
# Input: notebook 01's output (entities.parquet, relationships.parquet).
# This notebook only **measures** candidate subset rules. No model is trained and nothing is
# split. The rule is chosen from these numbers, written down, and fixed before any model runs.
#
# Cleaning applied before measuring (same for every option):
# * drop self-loops and relationships whose endpoints are missing;
# * merge repeated relationships: one fact per (entity1, entity2, category).

# %%
import glob, json, os
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

OUT = "/kaggle/working"
src = sorted(glob.glob("/kaggle/input/**/entities.parquet", recursive=True))
assert src, "notebook 01 output not attached"
IN = os.path.dirname(src[0])
print("input:", IN)
ent = pd.read_parquet(f"{IN}/entities.parquet", columns=["id", "name", "primary_ext", "types", "tags", "blurb"])
rel = pd.read_parquet(f"{IN}/relationships.parquet", columns=["id", "entity1_id", "entity2_id", "category_id", "amount", "start_date"])
print(ent.shape, rel.shape)
CAT = {1: "Position", 2: "Education", 3: "Membership", 4: "Family", 5: "Donation", 6: "Transaction", 7: "Lobbying",
       8: "Social", 9: "Professional", 10: "Ownership", 11: "Hierarchy", 12: "Generic"}

# %% [markdown]
# ## 1. Clean and merge repeated relationships

# %%
ids = set(ent.id)
before = len(rel)
rel = rel[(rel.entity1_id != rel.entity2_id) & rel.entity1_id.isin(ids) & rel.entity2_id.isin(ids)]
facts = (rel.groupby(["entity1_id", "entity2_id", "category_id"])
            .agg(n_records=("id", "size"), total_amount=("amount", "sum")).reset_index())
print(f"relationships {before:,} -> valid {len(rel):,} -> unique facts (e1, e2, category) {len(facts):,}")
etype = ent.set_index("id").primary_ext

# %% [markdown]
# ## 2. Seed tags

# %%
ent["tag_list"] = ent.tags.map(lambda v: json.loads(v) if isinstance(v, str) and v.startswith("[") else [])
SEED_TAGS = ["corporate-mapping-project", "fracking", "fossil-fuel-industry"]
seeds = {t: set(ent.id[ent.tag_list.map(lambda L: t in L)]) for t in SEED_TAGS}
for t, s in seeds.items():
    print(f"{t:28s} {len(s):7,} entities | persons {int((etype.loc[list(s)] == 'Person').sum()):,}")
print("overlaps:", {f"{a} & {b}": len(seeds[a] & seeds[b]) for i, a in enumerate(SEED_TAGS) for b in SEED_TAGS[i + 1:]})
deg_all = Counter(facts.entity1_id) + Counter(facts.entity2_id)
for t, s in seeds.items():
    d = np.array([deg_all.get(e, 0) for e in s])
    print(f"{t}: seeds with no fact at all {int((d == 0).sum()):,}; median degree in full graph {np.median(d):.0f}")

# %% [markdown]
# ## 3. Measure each option

# %%
def describe(name, f, note):
    nodes = pd.Index(pd.unique(pd.concat([f.entity1_id, f.entity2_id])))
    a, b = nodes.get_indexer(f.entity1_id), nodes.get_indexer(f.entity2_id)
    deg = np.bincount(np.concatenate([a, b]), minlength=len(nodes))
    ncomp, lab = connected_components(sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(len(nodes),) * 2), directed=False)
    cats = f.category_id.value_counts()
    t = etype.reindex(nodes)
    row = {"option": name, "rule": note, "entities": len(nodes), "persons": int((t == "Person").sum()), "orgs": int((t == "Org").sum()),
           "facts": len(f), "mean_degree": round(float(deg.mean()), 2), "median_degree": float(np.median(deg)),
           "degree_1_share": round(float((deg == 1).mean()), 3), "max_degree": int(deg.max()),
           "largest_component_share": round(float(np.bincount(lab).max() / len(nodes)), 3),
           "donation_share": round(float((f.category_id == 5).mean()), 3),
           "categories_with_500+": int((cats >= 500).sum())}
    row.update({f"n_{CAT[c]}": int(cats.get(c, 0)) for c in CAT})
    return row

S_all = set().union(*seeds.values())
S_cmp = seeds["corporate-mapping-project"]
S_ff = seeds["fracking"] | seeds["fossil-fuel-industry"]
both_in = lambda S: facts[facts.entity1_id.isin(S) & facts.entity2_id.isin(S)]          # noqa: E731
one_in = lambda S: facts[facts.entity1_id.isin(S) | facts.entity2_id.isin(S)]           # noqa: E731
rows = [
    describe("A", both_in(S_all), "facts between two seed entities (all three tags)"),
    describe("A-cmp", both_in(S_cmp), "facts between two corporate-mapping-project entities"),
    describe("A-ff", both_in(S_ff), "facts between two fracking / fossil-fuel-industry entities"),
    describe("B", one_in(S_all), "facts with at least one seed entity"),
    describe("B-nodon", one_in(S_all)[lambda d: d.category_id != 5], "facts with at least one seed entity, donations excluded"),
]
def kcore(f, k):
    """Repeatedly drop entities with fewer than k facts (the standard k-core)."""
    while True:
        d = pd.concat([f.entity1_id, f.entity2_id]).value_counts()
        low = set(d.index[d < k])
        if not low:
            return f
        f = f[~f.entity1_id.isin(low) & ~f.entity2_id.isin(low)]

for base, f0 in [("A", both_in(S_all)), ("A-ff", both_in(S_ff)), ("B-nodon", one_in(S_all)[lambda d: d.category_id != 5]),
                 ("B", one_in(S_all))]:
    for k in (2, 3, 5):
        rows.append(describe(f"{base} {k}-core", kcore(f0, k), f"{base}, keeping only entities with >= {k} facts (iterated)"))
opts = pd.DataFrame(rows).set_index("option")
print(opts.T.to_string())

# %% [markdown]
# ## 4. Reference: the full graph, and what dominates option B

# %%
full = describe("FULL", facts, "all of LittleSis")
print(json.dumps({k: full[k] for k in ("entities", "facts", "mean_degree", "degree_1_share", "donation_share")}, indent=1))
fb = one_in(S_all)
nb = pd.concat([fb.entity1_id, fb.entity2_id])
outside = nb[~nb.isin(S_all)].value_counts().head(15)
print("most-connected non-seed entities in option B:")
print(pd.DataFrame({"links_to_seeds": outside, "name": ent.set_index("id").name.reindex(outside.index)}).to_string())

# %% [markdown]
# ## 5. Examples of seed entities (to judge whether the tags fit the theme)

# %%
for t in SEED_TAGS:
    s = ent[ent.id.isin(seeds[t])].assign(deg=lambda d: d.id.map(deg_all).fillna(0)).sort_values("deg", ascending=False)
    print(f"\n{t}: 15 most-connected")
    print(s[["name", "primary_ext", "blurb", "deg"]].head(15).to_string(index=False))

# %%
summary = {"finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "relationships_valid": int(len(rel)),
           "unique_facts": int(len(facts)), "seed_sizes": {t: len(s) for t, s in seeds.items()}, "full": full,
           "options": json.loads(opts.reset_index().to_json(orient="records"))}
json.dump(summary, open(f"{OUT}/subset_options.json", "w"), indent=2)
print("saved subset_options.json")
