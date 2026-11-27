# %% [markdown]
# # 07 — Results analysis: where R-GCN helps, hard questions, spot checks (Phase 6, **CPU**)
#
# **Run:** normal CPU runtime, Runtime → Run all (≈ 5–10 min). Trains nothing.
#
# Definitions are fixed in `src/analysis.py` (written before looking at these numbers):
# * **Degree** = number of training facts an entity appears in. *Query entity* = the known side
#   of a question; *answer entity* = the hidden side. Buckets 1, 2–3, 4–7, 8–15, 16–31, 32+.
# * **Hard question** = every model ranks the true answer worse than 100.
# * **Spot checks** (seed 0): questions where one model has the answer in its top 3 and the other
#   ranks it 50 or worse, shown with LACK provenance so they can be checked by hand.
# * **Top-5 predictions** list what the model would suggest; candidates that are not in LACK are
#   *unverified* — neither right nor wrong until someone checks the sources.

# %%
from google.colab import drive
drive.mount("/content/drive")

import os, sys, json, subprocess, importlib
PROJECT = "/content/drive/MyDrive/lack-gnn-project"
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch_geometric"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-2000:]
sys.path.insert(0, f"{PROJECT}/src")
import lp_data, models, experiments as ex, compare as cp, analysis as an
for m in (lp_data, models, ex, cp, an):
    importlib.reload(m)
assert (ex.__version__, cp.__version__, an.__version__) == ("2026-11-22a", "2026-11-22b", "2026-11-22a"), "stale src/ on Drive"

import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
pd.set_option("display.max_colwidth", 80)
OUT = f"{PROJECT}/artifacts/metrics/analysis"; FIG = f"{PROJECT}/artifacts/figures"
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
MODELS = ["popularity", "transe", "distmult", "gcn", "rgcn"]
LABEL = {"popularity": "Popularity", "transe": "TransE", "distmult": "DistMult", "gcn": "GCN (untyped)", "rgcn": "R-GCN"}
COLOR = {"popularity": "#a3a29b", "transe": "#1baf7a", "distmult": "#eb6834", "gcn": "#8a5cc7", "rgcn": "#2a78d6"}
d0 = ex.get_data(PROJECT, 0, "full")
REL = d0.rel_names

# %% [markdown]
# ## 1. Test MRR by how well-connected the query entity is

# %%
pb = an.per_bucket_mrr(PROJECT, MODELS, by="q_bucket")
pb.to_csv(f"{OUT}/mrr_by_query_degree.csv", index=False)
pa = an.per_bucket_mrr(PROJECT, MODELS, by="a_bucket")
pa.to_csv(f"{OUT}/mrr_by_answer_degree.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, tab, title in [(axes[0], pb, "query entity (known side)"), (axes[1], pa, "answer entity (hidden side)")]:
    for mname in MODELS:
        g = tab[tab.model == mname]
        ax.errorbar(g.bucket.astype(str), g.MRR_mean, yerr=g.MRR_std, marker="o", ms=4, capsize=2,
                    color=COLOR[mname], label=LABEL[mname])
    ax.set_xlabel(f"training degree of the {title}"); ax.grid(alpha=0.3)
axes[0].set_ylabel("test MRR (mean ± std, 5 seeds)"); axes[1].legend(frameon=False)
plt.suptitle("Accuracy vs. how many training facts the entity has", fontsize=11)
plt.tight_layout(); plt.savefig(f"{FIG}/07_mrr_by_degree.png", dpi=150); plt.show()
pb.pivot(index="bucket", columns="model", values="MRR_mean")[MODELS].round(4).join(
    pb[pb.model == "rgcn"].set_index("bucket").questions_per_seed.rename("questions/seed"))

# %% [markdown]
# ## 2. Does R-GCN's advantage over DistMult depend on degree? (paired bootstrap per bucket)

# %%
pr = an.paired_with_degree(PROJECT, "rgcn", "distmult")
rows = []
for col in ("q_bucket", "a_bucket"):
    b = cp.bootstrap_diff(pr, by=col).assign(by=col)
    rows.append(b)
mem = pr[pr.rel == REL.index("memberOf")]
rows.append(cp.bootstrap_diff(mem, by="q_bucket").assign(by="q_bucket, memberOf only"))
nonmem = pr[pr.rel != REL.index("memberOf")]
rows.append(cp.bootstrap_diff(nonmem, by="q_bucket").assign(by="q_bucket, all except memberOf"))
deg_diff = pd.concat(rows, ignore_index=True)
deg_diff["group"] = deg_diff.group.astype(str)
deg_diff.to_csv(f"{OUT}/rgcn_minus_distmult_by_degree.csv", index=False)
deg_diff[["by", "group", "queries_per_seed", "diff_MRR", "ci95_low", "ci95_high", "share_A_better", "share_B_better"]].round(4)

# %% [markdown]
# ## 3. Head vs tail questions

# %%
dir_rows = []
for mname in MODELS:
    for s, rec in cp.finals(PROJECT, mname).items():
        for dname, v in rec["test"]["per_direction"].items():
            dir_rows.append({"model": mname, "seed": s, "direction": dname, "MRR": v["MRR"]})
dr = pd.DataFrame(dir_rows).groupby(["model", "direction"]).MRR.agg(["mean", "std"]).unstack("direction").round(4)
dr.to_csv(f"{OUT}/mrr_by_direction.csv")
dr.loc[MODELS]

# %% [markdown]
# ## 4. Hard questions (every model ranks the answer worse than 100; seed 0)

# %%
hq, hard_rel, hard_deg = an.hard_questions(PROJECT, MODELS, REL)
hard_rel.to_csv(f"{OUT}/hard_questions_by_relation.csv"); hard_deg.to_csv(f"{OUT}/hard_questions_by_degree.csv")
print(f"{hq.hard.mean():.1%} of seed-0 test questions are hard for every model")
display(hard_rel.round(3), hard_deg.round(3))

# %% [markdown]
# ## 5. Spot checks: disagreements between R-GCN and DistMult, with LACK provenance (seed 0)

# %%
spots, counts = an.spot_checks(PROJECT)
print(counts)
spots.to_csv(f"{OUT}/spot_checks_seed0.csv", index=False)
spots

# %% [markdown]
# ## 6. What would the models suggest? Top-5 candidates for a few held-out questions (seed 0)
#
# Questions are the first spot-check cases of each kind. "already in LACK" = a true fact the
# filtered evaluation ignores; "not in LACK (unverified)" = a candidate missing link.

# %%
DEV = torch.device("cpu")
recs = {n: cp.finals(PROJECT, n)[0] for n in ("rgcn", "distmult")}
mods = {n: an.load_model(PROJECT, rec, d0, DEV) for n, rec in recs.items()}
qs = []
iri2id = pd.read_parquet(f"{PROJECT}/data/processed/nodes.parquet").set_index("iri").entity_id
for case in spots.case.unique():
    for _, row in spots[spots.case == case].head(2).iterrows():
        h, t, r = int(iri2id[row.head_iri]), int(iri2id[row.tail_iri]), REL.index(row.relation)
        qs.append((row.direction, h, r, t) if row.direction == "tail" else (row.direction, t, r, h))
tk = pd.concat([an.top_k(m, d0, PROJECT, qs).assign(model=LABEL[n]) for n, m in mods.items()], ignore_index=True)
tk.to_csv(f"{OUT}/top5_examples_seed0.csv", index=False)
tk.pivot_table(index=["question", "position"], columns="model", values=["candidate", "status"], aggfunc="first")

# %%
print("Status counts across these top-5 lists:")
tk.groupby(["model", "status"]).size().unstack(fill_value=0)
