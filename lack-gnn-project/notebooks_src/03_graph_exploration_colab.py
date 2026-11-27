# %% [markdown]
# # 03 — Exploratory analysis of the asserted LACK graph (Phase 3, Google Colab)
#
# **Run:** CPU runtime, Runtime → Run all, allow Drive access. ~3 min.
#
# Descriptive only: nothing here feeds a model. Statistics are computed on the **canonical
# asserted graph** (all splits) to describe the dataset, plus a characterisation of the
# seed-0 held-out set to expose biases introduced by the transductive split rule.
# Community structure is reported with caution: modularity communities are an artefact of the
# algorithm and of what the two source corpora chose to document, not proof of coordination.

# %%
from google.colab import drive
drive.mount("/content/drive")

import os, sys, json, hashlib
from datetime import datetime, timezone
import numpy as np, pandas as pd, networkx as nx
import matplotlib.pyplot as plt

PROJECT = "/content/drive/MyDrive/lack-gnn-project"
PROC, SPLITS = f"{PROJECT}/data/processed", f"{PROJECT}/data/splits"
FIG, EXP = f"{PROJECT}/artifacts/figures", f"{PROJECT}/artifacts/metrics/exploration"
for d in [FIG, EXP]:
    os.makedirs(d, exist_ok=True)

prep = json.load(open(f"{PROC}/PREPARATION_MANIFEST.json"))
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
for rel in ["data/processed/nodes.parquet", "data/processed/asserted_edges.parquet",
            "data/processed/evidence.parquet", "data/splits/seed_0_full.parquet"]:
    assert sha(f"{PROJECT}/{rel}") == prep["outputs"][rel]["sha256"], rel
nodes = pd.read_parquet(f"{PROC}/nodes.parquet")
edges = pd.read_parquet(f"{PROC}/asserted_edges.parquet")
evidence = pd.read_parquet(f"{PROC}/evidence.parquet")
TARGETS, CONTEXT = prep["targets"], prep["context"]
print(len(nodes), "entities |", len(edges), "canonical facts |", len(evidence), "evidence records")
RUN = {"notebook": "03_graph_exploration_colab", "networkx": nx.__version__,
       "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}

# Figure style: reference palette (light), recessive axes, thin marks.
S1, S2, S3, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29b"
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 10, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "lines.linewidth": 2,
    "legend.frameon": False, "figure.dpi": 110,
})
def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{FIG}/{name}.png", dpi=150)
    plt.show()

# %% [markdown]
# ## 1. Relation frequencies (targets vs context)

# %%
rc = edges.relation.value_counts()
fig, ax = plt.subplots(figsize=(7, 4.2))
colors = [S1 if r in TARGETS else GREY for r in rc.index]
ax.barh(rc.index[::-1], rc.values[::-1], color=colors[::-1], height=0.65)
for y, v in enumerate(rc.values[::-1]):
    ax.text(v, y, f" {v:,}", va="center", color=INK2, fontsize=9)
ax.set_xscale("log"); ax.set_xlabel("canonical asserted facts (log scale)")
ax.set_title("Asserted facts per relation")
ax.grid(axis="y", visible=False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=S1, label="prediction target"), Patch(color=GREY, label="context only")],
          loc="lower right")
save(fig, "03_relation_frequencies")
rc.rename("facts").to_csv(f"{EXP}/relation_frequencies.csv")

# %% [markdown]
# ## 2. Evidence and source corpora

# %%
ev_per_fact = edges.n_evidence.value_counts().sort_index()
corp = edges.assign(corpus=edges.corpora.replace("", "(none)")).groupby(["relation", "corpus"]).size().unstack(fill_value=0)
corp_share = corp.div(corp.sum(axis=1), axis=0).round(3)
corp_share.to_csv(f"{EXP}/corpus_share_by_relation.csv")
print("Evidence records per fact (head):", ev_per_fact.head(6).to_dict(), "| max", edges.n_evidence.max())
print("Facts with >1 evidence record:", int((edges.n_evidence > 1).sum()))
print("\nTop facts by evidence count:")
lab = dict(zip(nodes.entity_id, nodes.label))
top_ev = edges.nlargest(5, "n_evidence")
for r in top_ev.itertuples():
    print(f"  {r.n_evidence:>4}  {lab[r.head_id]} —{r.relation}→ {lab[r.tail_id]}")
corp_share

# %% [markdown]
# ## 3. Degree distribution (undirected asserted graph, all canonical facts)

# %%
G = nx.Graph()
G.add_nodes_from(nodes.entity_id)
G.add_edges_from(zip(edges.head_id, edges.tail_id))
deg = pd.Series(dict(G.degree()))
et = nodes.set_index("entity_id").etype
DEG = {"isolated_entities (no asserted fact)": int((deg == 0).sum()),
       "degree_1": int((deg == 1).sum()), "median_degree_nonisolated": float(deg[deg > 0].median()),
       "max_degree": int(deg.max())}
print(json.dumps(DEG, indent=1))
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for t, c in [("Person", S1), ("Collective", S2)]:
    d = np.sort(deg[(et == t) & (deg > 0)].values)
    ccdf = 1 - np.arange(len(d)) / len(d)
    ax.loglog(d, ccdf, color=c, label=f"{t} (n={len(d):,})")
ax.set_xlabel("degree k"); ax.set_ylabel("P(degree ≥ k)")
ax.set_title("Degree distribution (CCDF)"); ax.legend()
save(fig, "03_degree_ccdf")
print("Top-10 entities by degree:")
print(pd.DataFrame({"label": [lab[i] for i in deg.nlargest(10).index], "type": et[deg.nlargest(10).index].values,
                    "degree": deg.nlargest(10).values}).to_string(index=False))

# %% [markdown]
# ## 4. Connected components

# %%
comps = sorted(nx.connected_components(G), key=len, reverse=True)
sizes = pd.Series([len(c) for c in comps])
lcc = G.subgraph(comps[0]).copy()
COMP = {"components_incl_isolated": len(comps), "lcc_nodes": lcc.number_of_nodes(),
        "lcc_share_of_nonisolated": round(lcc.number_of_nodes() / int((deg > 0).sum()), 4),
        "lcc_edges": lcc.number_of_edges(), "second_largest": int(sizes.iloc[1]),
        "components_size_2": int((sizes == 2).sum())}
print(json.dumps(COMP, indent=1))
sizes.value_counts().sort_index().rename("components").to_csv(f"{EXP}/component_sizes.csv")

# %% [markdown]
# ## 5. Communities in the largest component (Louvain, seed 0) — descriptive only

# %%
comms = nx.community.louvain_communities(lcc, seed=0)
comms = sorted(comms, key=len, reverse=True)
mod = nx.community.modularity(lcc, comms)
COMM = {"louvain_communities": len(comms), "modularity": round(mod, 4),
        "largest_community_sizes": [len(c) for c in comms[:10]]}
print(json.dumps(COMM, indent=1))
rows = []
for i, c in enumerate(comms[:10]):
    top = sorted(c, key=lambda n: -deg[n])[:5]
    rows.append({"community": i, "size": len(c), "persons_%": round(100 * (et[list(c)] == "Person").mean(), 1),
                 "top_degree_members": "; ".join(lab[n] for n in top)})
comm_df = pd.DataFrame(rows)
comm_df.to_csv(f"{EXP}/louvain_top_communities.csv", index=False)
comm_df

# %%
# Sketch of the 300 highest-degree entities, coloured by the 3 largest communities (others grey).
# Layout positions are arbitrary; distances do not encode anything beyond the force layout.
top_nodes = deg.nlargest(300).index
H = lcc.subgraph([n for n in top_nodes if n in lcc]).copy()
cid = {n: i for i, c in enumerate(comms) for n in c}
palette = {0: S1, 1: S2, 2: S3}
pos = nx.spring_layout(H, seed=0, k=0.35)
fig, ax = plt.subplots(figsize=(8, 7))
ax.set_axis_off()
nx.draw_networkx_edges(H, pos, ax=ax, edge_color="#c3c2b7", width=0.4, alpha=0.6)
nx.draw_networkx_nodes(H, pos, ax=ax, node_size=[8 + 0.25 * deg[n] for n in H],
                       node_color=[palette.get(cid.get(n), GREY) for n in H],
                       edgecolors=SURF, linewidths=0.8)
for n in sorted(H, key=lambda n: -deg[n])[:12]:
    ax.annotate(lab[n][:28], pos[n], fontsize=7.5, color=INK, xytext=(4, 4), textcoords="offset points")
ax.legend(handles=[Patch(color=palette[i], label=f"community {i} ({len(comms[i]):,} entities)") for i in range(3)]
          + [Patch(color=GREY, label="other communities")], loc="lower left", fontsize=8)
ax.set_title("Top-300 entities by degree (asserted graph), Louvain communities")
save(fig, "03_top300_communities")

# %% [markdown]
# ## 6. Held-out set characterisation (bias of the transductive split rule)
# Compare each target fact's endpoint degree in the *training graph* across splits.
# Held-out facts can only involve entities with a train edge, so they skew toward
# better-connected entities — this must be stated when interpreting results.

# %%
per_rel_rows, char_rows = [], []
for variant in ["full", "strict"]:
    for seed in range(5):
        sp = pd.read_parquet(f"{SPLITS}/seed_{seed}_{variant}.parquet")
        e = edges.merge(sp, on="fact_id")
        t = e[e.is_target]
        for rel, grp in t.groupby("relation"):
            vc = grp.split.value_counts()
            per_rel_rows.append({"variant": variant, "seed": seed, "relation": rel,
                                 **{s: int(vc.get(s, 0)) for s in ["train", "valid", "test"]}})
        if variant == "full":
            tr = e[e.split == "train"]
            tdeg = pd.concat([tr.head_id, tr.tail_id]).value_counts()
            for s in ["train", "valid", "test"]:
                x = t[t.split == s]
                d = np.minimum(x.head_id.map(tdeg).fillna(0), x.tail_id.map(tdeg).fillna(0))
                char_rows.append({"seed": seed, "split": s, "facts": len(x),
                                  "median_min_endpoint_train_degree": float(d.median()),
                                  "share_min_degree_le_2": round(float((d <= 2).mean()), 3)})
per_rel = pd.DataFrame(per_rel_rows)
per_rel.to_csv(f"{EXP}/split_counts_per_relation.csv", index=False)
char = pd.DataFrame(char_rows)
char.to_csv(f"{EXP}/split_degree_characterisation.csv", index=False)
print(char.groupby("split")[["facts", "median_min_endpoint_train_degree", "share_min_degree_le_2"]].mean().round(2))
per_rel[per_rel.variant == "full"].groupby("relation")[["train", "valid", "test"]].agg(["mean", "min"]).round(0)

# %%
sp0 = pd.read_parquet(f"{SPLITS}/seed_0_full.parquet")
e0 = edges.merge(sp0, on="fact_id")
tr0 = e0[e0.split == "train"]
tdeg0 = pd.concat([tr0.head_id, tr0.tail_id]).value_counts()
t0 = e0[e0.is_target]
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for s, c in [("train", S1), ("test", S2)]:
    x = t0[t0.split == s]
    d = np.sort(np.minimum(x.head_id.map(tdeg0), x.tail_id.map(tdeg0)).values)
    ax.loglog(d, 1 - np.arange(len(d)) / len(d), color=c, label=f"{s} target facts (n={len(d):,})")
ax.set_xlabel("min endpoint degree in seed-0 training graph"); ax.set_ylabel("P(≥ k)")
ax.set_title("Held-out facts involve better-connected entities"); ax.legend()
save(fig, "03_split_degree_bias")

# %% [markdown]
# ## 7. Save summary

# %%
RUN["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
json.dump({"run": RUN, "degree": DEG, "components": COMP, "communities": COMM},
          open(f"{EXP}/exploration_summary.json", "w"), indent=2)
print("Saved figures to", FIG, "and tables to", EXP)
