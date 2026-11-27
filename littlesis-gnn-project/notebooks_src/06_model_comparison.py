# %% [markdown]
# # LittleSis GNN · 06 — Model comparison, robustness, experiment log (Kaggle, CPU)
#
# Trains nothing. Reads the 3-core runs (notebook 05) and the 2-core runs (notebook 06a).
# Pre-registered analysis, same as the LACK study (src/compare.py):
# * Primary: R-GCN vs the best baseline, chosen by mean VALIDATION micro-MRR on the 3-core.
# * Secondary: R-GCN vs untyped GCN.
# * Seed-level paired t-tests (seeds 0-4) with Holm correction over the two; query-level paired bootstrap.
# * Robustness: the same comparisons on the 2-core.

# %%
import glob, json, os, shutil, sys

def find(slug, rel):
    hits = [p for p in glob.glob(f"/kaggle/input/**/{rel}", recursive=True) if slug in p]
    assert hits, f"missing input: {slug} / {rel}"
    return hits[0]

SRC = os.path.dirname(find("littlesis-gnn-src", "experiments.py"))
sys.path.insert(0, SRC)
import experiments as ex, compare as cp
assert (ex.__version__, cp.__version__) == ("2026-11-22a", "2026-11-22b"), "stale src dataset"

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
P = {}
for core, slug in (("core3", "littlesis-gnn-05-rgcn"), ("core2", "littlesis-gnn-06a-core2-robustness")):
    fname = "all_models_summary_core2.csv" if core == "core2" else "all_models_summary.csv"
    art = os.path.dirname(os.path.dirname(find(slug, f"{core}/artifacts/metrics/{fname}")))      # .../<core>/artifacts
    prep = os.path.dirname(os.path.dirname(os.path.dirname(find("littlesis-gnn-03-prepare", f"{core}/data/processed/nodes.parquet"))))
    P[core] = f"/kaggle/working/{core}"
    shutil.copytree(f"{prep}/data", f"{P[core]}/data", dirs_exist_ok=True)
    for sub in ("metrics/runs", "ranks"):
        shutil.copytree(f"{art}/{sub}", f"{P[core]}/artifacts/{sub}", dirs_exist_ok=True)
OUT = "/kaggle/working/comparison"
os.makedirs(OUT, exist_ok=True)
MODELS = ["popularity", "transe", "distmult", "gcn", "rgcn"]
LABEL = {"popularity": "Popularity", "transe": "TransE", "distmult": "DistMult", "gcn": "GCN (untyped)", "rgcn": "R-GCN"}
COLOR = {"popularity": "#d66a98", "transe": "#17a589", "distmult": "#e8833a", "gcn": "#e0a100", "rgcn": "#2a78d6"}
REL = ex.get_data(P["core3"], 0, "full").rel_names

# %% [markdown]
# ## 1. Main results (3-core, test, mean ± std over seeds 0-4)

# %%
summ, per_rel = ex.summarise(P["core3"], MODELS)
cols = ["model", "seeds", "n_params", "train_s_mean", "peak_gpu_MB"] + [f"test_{a}_{k}" for a in ("micro", "macro") for k in ("MRR", "H@1", "H@3", "H@10")]
summ[cols].to_csv(f"{OUT}/main_results_core3.csv", index=False)
print(summ[cols].to_string(index=False))

# %% [markdown]
# ## 2. Pre-registered comparisons (seed-level paired tests)

# %%
best, val_scores = cp.best_baseline(P["core3"])
print("Best baseline by mean validation micro-MRR:", best, {k: round(v, 4) for k, v in val_scores.items()})
rows = []
for core in ("core3", "core2"):
    t = [cp.paired_seeds(P[core], "rgcn", best), cp.paired_seeds(P[core], "rgcn", "gcn")]
    for x, a, role in zip(t, cp.holm([x["p_value"] for x in t]), ("primary", "secondary")):
        rows.append({**x, "graph": core, "role": role, "p_holm": a})
    for extra in (cp.paired_seeds(P[core], "rgcn", "transe"), cp.paired_seeds(P[core], "gcn", best),
                  cp.paired_seeds(P[core], "rgcn", best, agg="macro"), cp.paired_seeds(P[core], "rgcn", best, metric="H@10"),
                  cp.paired_seeds(P[core], "rgcn", best, metric="H@1")):
        rows.append({**extra, "graph": core, "role": "descriptive (not corrected)"})
tests = pd.DataFrame(rows)
tests.to_csv(f"{OUT}/paired_seed_tests.csv", index=False)
print(tests[["graph", "role", "A", "B", "metric", "A_mean", "B_mean", "diff_mean", "seeds_A_wins", "p_value", "p_holm", "per_seed_diff"]].round(5).to_string(index=False))

# %% [markdown]
# ## 3. Query-level paired bootstrap (95% CI of the MRR difference), overall and per relation

# %%
boots = []
for core in ("core3", "core2"):
    for a, b in [("rgcn", best), ("rgcn", "gcn"), ("gcn", best)]:
        pr = cp.paired_ranks(P[core], a, b)
        boots.append(cp.bootstrap_diff(pr).assign(A=a, B=b, graph=core))
        r = cp.bootstrap_diff(pr, by="rel").assign(A=a, B=b, graph=core)
        r["group"] = r.group.map(lambda i: REL[int(i)])
        boots.append(r)
boot = pd.concat(boots, ignore_index=True)[["graph", "A", "B", "group", "queries_per_seed", "diff_MRR", "ci95_low", "ci95_high", "share_A_better", "share_B_better"]]
boot.to_csv(f"{OUT}/bootstrap_diffs.csv", index=False)
print(boot.round(4).to_string(index=False))

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, b in zip(axes, [best, "gcn"]):
    g = boot[(boot.graph == "core3") & (boot.A == "rgcn") & (boot.B == b)].iloc[::-1]
    y = np.arange(len(g))
    ax.errorbar(g.diff_MRR, y, xerr=[g.diff_MRR - g.ci95_low, g.ci95_high - g.diff_MRR], fmt="o", color=COLOR["rgcn"], ecolor="#7f7f7f", capsize=3)
    ax.axvline(0, color="#444", lw=0.8); ax.set_yticks(y, g.group); ax.grid(axis="x", alpha=0.3)
    ax.set_xlabel(f"MRR difference: R-GCN - {LABEL[b]}"); ax.set_title(f"R-GCN vs {LABEL[b]} (3-core, 95% CI)", fontsize=11)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_bootstrap_diffs.png", dpi=150); plt.show()

# %% [markdown]
# ## 4. Per-relation test MRR, and robustness table (3-core vs 2-core)

# %%
piv = per_rel.pivot(index="relation", columns="model", values="test_MRR_mean")[MODELS]
piv.round(4).to_csv(f"{OUT}/per_relation_mrr_core3.csv")
print(piv.round(4).to_string())
s2, _ = ex.summarise(P["core2"], MODELS)
k = ["model", "seeds", "test_micro_MRR", "test_macro_MRR", "test_micro_H@10"]
rob = summ[k].merge(s2[k], on="model", how="left", suffixes=("_core3", "_core2"))
rob.to_csv(f"{OUT}/robustness_core3_vs_core2.csv", index=False)
print(rob.to_string(index=False))

# %% [markdown]
# ## 5. Tuning sensitivity, grid-boundary check, experiment log, failed runs

# %%
for name in ("distmult", "transe", "rgcn"):
    t = cp.tuning_table(P["core3"], name)
    t.to_csv(f"{OUT}/tuning_{name}.csv", index=False)
    print(f"\n{name}:"); print(t.round(4).to_string(index=False))
gb = cp.grid_boundary(P["core3"]); gb.to_csv(f"{OUT}/grid_boundary.csv", index=False); print(gb.to_string(index=False))
log = pd.concat([cp.experiment_log(P[c]).assign(graph=c) for c in ("core3", "core2")], ignore_index=True)
log.to_csv(f"{OUT}/experiment_log.csv", index=False)
print(log.groupby(["graph", "phase", "model"]).agg(runs=("run_id", "count"), gpu_minutes=("train_s", lambda s: round(s.sum() / 60, 1))).to_string())
fails = pd.concat([cp.failed_runs(P[c]).assign(graph=c) for c in ("core3", "core2")], ignore_index=True)
fails.to_csv(f"{OUT}/failed_runs.csv", index=False)
print(f"{len(fails)} failed attempts"); print(fails.to_string(index=False))
