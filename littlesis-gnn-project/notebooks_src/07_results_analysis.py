# %% [markdown]
# # LittleSis GNN · 07 — Results analysis: where R-GCN helps, hard questions, examples (Kaggle, CPU)
#
# Definitions fixed in src/analysis.py before looking at these numbers: degree = number of training
# facts an entity appears in; query entity = the known side of a question; buckets 1, 2-3, 4-7, 8-15,
# 16-31, 32+; "hard" = every model ranks the answer worse than 100. Examples link to the LittleSis
# entity pages so they can be checked by hand. Candidates not in this graph are UNVERIFIED, not wrong.

# %%
import glob, json, os, shutil, subprocess, sys

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch_geometric"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-2000:]

def find(slug, rel):
    hits = [p for p in glob.glob(f"/kaggle/input/**/{rel}", recursive=True) if slug in p]
    assert hits, f"missing input: {slug} / {rel}"
    return hits[0]

SRC = os.path.dirname(find("littlesis-gnn-src", "experiments.py"))
sys.path.insert(0, SRC)
import lp_data, models, experiments as ex, compare as cp, analysis as an
assert (ex.__version__, cp.__version__, an.__version__) == ("2026-11-22a", "2026-11-22b", "2026-11-22a"), "stale src dataset"

PREP = os.path.dirname(os.path.dirname(os.path.dirname(find("littlesis-gnn-03-prepare", "core3/data/processed/nodes.parquet"))))
ART = os.path.dirname(os.path.dirname(find("littlesis-gnn-05-rgcn", "core3/artifacts/metrics/all_models_summary.csv")))
PROJECT = "/kaggle/working/core3"
shutil.copytree(f"{PREP}/data", f"{PROJECT}/data", dirs_exist_ok=True)
shutil.copytree(ART, f"{PROJECT}/artifacts", dirs_exist_ok=True)

import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
pd.set_option("display.width", 220, "display.max_colwidth", 70)
OUT = "/kaggle/working/analysis"
os.makedirs(OUT, exist_ok=True)
MODELS = ["popularity", "transe", "distmult", "gcn", "rgcn"]
LABEL = {"popularity": "Popularity", "transe": "TransE", "distmult": "DistMult", "gcn": "GCN (untyped)", "rgcn": "R-GCN"}
COLOR = {"popularity": "#d66a98", "transe": "#17a589", "distmult": "#e8833a", "gcn": "#e0a100", "rgcn": "#2a78d6"}
d0 = ex.get_data(PROJECT, 0, "full")
REL = d0.rel_names
nodes = pd.read_parquet(f"{PROJECT}/data/processed/nodes.parquet").set_index("entity_id")
URL = lambda i: f"https://littlesis.org/entities/{int(nodes.littlesis_id[i])}"   # noqa: E731

# %% [markdown]
# ## 1. Test MRR by how well-connected the query and answer entities are

# %%
pb = an.per_bucket_mrr(PROJECT, MODELS, by="q_bucket"); pb.to_csv(f"{OUT}/mrr_by_query_degree.csv", index=False)
pa = an.per_bucket_mrr(PROJECT, MODELS, by="a_bucket"); pa.to_csv(f"{OUT}/mrr_by_answer_degree.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, tab, title in [(axes[0], pb, "query entity"), (axes[1], pa, "answer entity")]:
    for mname in MODELS:
        g = tab[tab.model == mname]
        ax.errorbar(g.bucket.astype(str), g.MRR_mean, yerr=g.MRR_std, marker="o", ms=4, capsize=2, color=COLOR[mname], label=LABEL[mname])
    ax.set_xlabel(f"training degree of the {title}"); ax.grid(alpha=0.3)
axes[0].set_ylabel("test MRR (mean ± std, 5 seeds)"); axes[1].legend(frameon=False)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_mrr_by_degree.png", dpi=150); plt.show()
print(pb.pivot(index="bucket", columns="model", values="MRR_mean")[MODELS].round(4).join(
    pb[pb.model == "rgcn"].set_index("bucket").questions_per_seed.rename("questions/seed")).to_string())

# %% [markdown]
# ## 2. R-GCN minus DistMult by degree (paired bootstrap), overall and for Position only

# %%
pr = an.paired_with_degree(PROJECT, "rgcn", "distmult")
rows = [cp.bootstrap_diff(pr, by=c).assign(by=c) for c in ("q_bucket", "a_bucket")]
pos = pr[pr.rel == REL.index("Position")]
rows.append(cp.bootstrap_diff(pos, by="q_bucket").assign(by="q_bucket, Position only"))
rows.append(cp.bootstrap_diff(pr[pr.rel != REL.index("Position")], by="q_bucket").assign(by="q_bucket, all except Position"))
dd = pd.concat(rows, ignore_index=True); dd["group"] = dd.group.astype(str)
dd.to_csv(f"{OUT}/rgcn_minus_distmult_by_degree.csv", index=False)
print(dd[["by", "group", "queries_per_seed", "diff_MRR", "ci95_low", "ci95_high", "share_A_better", "share_B_better"]].round(4).to_string(index=False))

# %% [markdown]
# ## 3. Head vs tail questions, and hard questions

# %%
dr = pd.DataFrame([{"model": m, "seed": s, "direction": k, "MRR": v["MRR"]} for m in MODELS for s, rec in cp.finals(PROJECT, m).items()
                   for k, v in rec["test"]["per_direction"].items()]).groupby(["model", "direction"]).MRR.agg(["mean", "std"]).unstack("direction").round(4)
dr.to_csv(f"{OUT}/mrr_by_direction.csv"); print(dr.loc[MODELS].to_string())
hq, hard_rel, hard_deg = an.hard_questions(PROJECT, MODELS, REL)
hard_rel.to_csv(f"{OUT}/hard_questions_by_relation.csv"); hard_deg.to_csv(f"{OUT}/hard_questions_by_degree.csv")
print(f"\n{hq.hard.mean():.1%} of seed-0 test questions are hard for every model")
print(hard_rel.round(3).to_string()); print(hard_deg.round(3).to_string())

# %% [markdown]
# ## 4. Spot checks: R-GCN vs DistMult disagreements (seed 0), with LittleSis links

# %%
s0 = pr[pr.seed == 0]
a_w, b_w = s0[(s0.rank_A <= 3) & (s0.rank_B >= 50)], s0[(s0.rank_B <= 3) & (s0.rank_A >= 50)]
print({"rgcn_right_distmult_wrong": len(a_w), "distmult_right_rgcn_wrong": len(b_w), "questions": len(s0)})
spots = pd.concat([a_w.sample(min(8, len(a_w)), random_state=0).assign(case="R-GCN top 3, DistMult 50+"),
                   b_w.sample(min(8, len(b_w)), random_state=0).assign(case="DistMult top 3, R-GCN 50+")])
spots = spots.assign(relation=spots.rel.map(lambda i: REL[int(i)]), head_label=spots["head"].map(nodes.label),
                     tail_label=spots["tail"].map(nodes.label), head_url=spots["head"].map(URL), tail_url=spots["tail"].map(URL))
spots = spots[["case", "direction", "head_label", "relation", "tail_label", "rank_A", "rank_B", "q_degree", "a_degree", "head_url", "tail_url"]]
spots.to_csv(f"{OUT}/spot_checks_seed0.csv", index=False)
print(spots.to_string(index=False))

# %% [markdown]
# ## 5. Top-5 suggestions for a few held-out questions (seed 0)

# %%
DEV = torch.device("cpu")
mods = {n: an.load_model(PROJECT, cp.finals(PROJECT, n)[0], d0, DEV) for n in ("rgcn", "distmult")}
qs = []
sub = pd.concat([a_w.sample(min(3, len(a_w)), random_state=0), b_w.sample(min(3, len(b_w)), random_state=0)])
for _, row in sub.iterrows():
    h, t, r = int(row["head"]), int(row["tail"]), int(row["rel"])
    qs.append((row.direction, h, r, t) if row.direction == "tail" else (row.direction, t, r, h))
tk = pd.concat([an.top_k(m, d0, PROJECT, qs).assign(model=LABEL[n]) for n, m in mods.items()], ignore_index=True)
tk["status"] = tk.status.str.replace("not in LACK (unverified)", "not in this graph (unverified)").str.replace("already in LACK", "already in the graph")
tk["candidate_url"] = tk.candidate_iri.map(lambda s: f"https://littlesis.org/entities/{s.split(':')[1]}")
tk.drop(columns="candidate_iri").to_csv(f"{OUT}/top5_examples_seed0.csv", index=False)
print(tk.drop(columns="candidate_iri").to_string(index=False))
print(tk.groupby(["model", "status"]).size().unstack(fill_value=0).to_string())
