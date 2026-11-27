# %% [markdown]
# # 06 — Model comparison, robustness and experiment log (Phase 5, Google Colab, **CPU**)
#
# **Run:** a normal **CPU** runtime is enough (no GPU quota used). Runtime → Run all; allow Drive.
# Reads the run records and saved test ranks; trains nothing. Re-run after notebook 06a finishes
# to fill in the strict-split robustness sections.
#
# Pre-registered analysis (see `src/compare.py`):
# * **Primary:** R-GCN vs the best baseline, chosen by mean *validation* micro-MRR (not test).
# * **Secondary:** R-GCN vs untyped GCN (does relation typing matter?).
# * Seed-level paired t-test (seeds 0–4, same split per seed) with Holm correction over the two;
#   query-level paired bootstrap 95% CIs (overall and per relation).
# * Robustness: same configs on the `strict` alias split.

# %%
from google.colab import drive
drive.mount("/content/drive")

import os, sys, json, importlib
PROJECT = "/content/drive/MyDrive/lack-gnn-project"
sys.path.insert(0, f"{PROJECT}/src")
import experiments as ex, compare as cp
for m in (ex, cp):
    importlib.reload(m)
assert ex.__version__ == "2026-11-22a" and cp.__version__ == "2026-11-22b", "stale src/ on Drive"

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
OUT = f"{PROJECT}/artifacts/metrics/comparison"
FIG = f"{PROJECT}/artifacts/figures"
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
MODELS = ["popularity", "transe", "distmult", "gcn", "rgcn"]
LABEL = {"popularity": "Popularity", "transe": "TransE", "distmult": "DistMult", "gcn": "GCN (untyped)", "rgcn": "R-GCN"}
COLOR = {"popularity": "#a3a29b", "transe": "#1baf7a", "distmult": "#eb6834", "gcn": "#8a5cc7", "rgcn": "#2a78d6"}
rel_names = ex.get_data(PROJECT, 0, "full").rel_names

# %% [markdown]
# ## 1. Main results (`full` split, test, mean ± std over seeds 0–4)

# %%
summ, per_rel = ex.summarise(PROJECT, MODELS, "full")
cols = ["model", "seeds", "n_params", "train_s_mean", "peak_gpu_MB"] + \
       [f"test_{a}_{k}" for a in ("micro", "macro") for k in ("MRR", "H@1", "H@3", "H@10")]
summ[cols].to_csv(f"{OUT}/main_results_full.csv", index=False)
summ[cols]

# %% [markdown]
# ## 2. Pre-registered comparisons: seed-level paired tests

# %%
best, val_scores = cp.best_baseline(PROJECT)
print("Best baseline by mean validation micro-MRR:", best, {k: round(v, 4) for k, v in val_scores.items()})
tests = [cp.paired_seeds(PROJECT, "rgcn", best), cp.paired_seeds(PROJECT, "rgcn", "gcn")]
adj = cp.holm([t["p_value"] for t in tests])
for t, a in zip(tests, adj):
    t["p_holm"] = a
    t["role"] = "primary" if t["B"] == best else "secondary"
extra = [cp.paired_seeds(PROJECT, "rgcn", "transe"), cp.paired_seeds(PROJECT, "distmult", "transe"),
         cp.paired_seeds(PROJECT, "gcn", best),
         cp.paired_seeds(PROJECT, "rgcn", best, agg="macro"), cp.paired_seeds(PROJECT, "rgcn", best, metric="H@10"),
         cp.paired_seeds(PROJECT, "rgcn", best, metric="H@1")]
for t in extra:
    t["role"] = "descriptive (not corrected)"
seed_tests = pd.DataFrame(tests + extra)
seed_tests.to_csv(f"{OUT}/paired_seed_tests.csv", index=False)
seed_tests[["role", "A", "B", "metric", "A_mean", "B_mean", "diff_mean", "diff_std", "seeds_A_wins", "t", "p_value", "p_holm", "per_seed_diff"]].round(5)

# %% [markdown]
# ## 3. Query-level paired bootstrap (95% CI of the MRR difference)
#
# Each test question is answered by both models on the same split, so we compare them question
# by question. Resampling questions (2,000 times, within each seed) shows how much the
# difference could move with a different sample of questions.

# %%
boots = []
for a, b in [("rgcn", best), ("rgcn", "gcn"), ("gcn", best)]:
    pr = cp.paired_ranks(PROJECT, a, b)
    o = cp.bootstrap_diff(pr).assign(A=a, B=b)
    r = cp.bootstrap_diff(pr, by="rel").assign(A=a, B=b)
    r["group"] = r.group.map(lambda i: rel_names[int(i)])
    boots += [o, r]
boot = pd.concat(boots, ignore_index=True)[["A", "B", "group", "queries_per_seed", "diff_MRR", "ci95_low", "ci95_high", "share_A_better", "share_B_better"]]
boot.to_csv(f"{OUT}/bootstrap_diffs.csv", index=False)
boot.round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, b in zip(axes, [best, "gcn"]):
    g = boot[(boot.A == "rgcn") & (boot.B == b)].iloc[::-1]
    y = np.arange(len(g))
    ax.errorbar(g.diff_MRR, y, xerr=[g.diff_MRR - g.ci95_low, g.ci95_high - g.diff_MRR], fmt="o",
                color=COLOR["rgcn"], ecolor="#7f7f7f", capsize=3)
    ax.axvline(0, color="#444", lw=0.8)
    ax.set_yticks(y, g.group); ax.set_xlabel(f"MRR difference: R-GCN − {LABEL[b]}")
    ax.set_title(f"R-GCN vs {LABEL[b]} (test, 95% bootstrap CI)", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
plt.tight_layout(); plt.savefig(f"{FIG}/06_bootstrap_diffs.png", dpi=150); plt.show()

# %% [markdown]
# ## 4. Per-relation test MRR (mean ± std over seeds)

# %%
piv = per_rel.pivot(index="relation", columns="model", values="test_MRR_mean")[MODELS]
err = per_rel.pivot(index="relation", columns="model", values="test_MRR_std")[MODELS]
order = per_rel.drop_duplicates("relation").sort_values("queries_per_seed", ascending=False).relation
piv, err = piv.loc[order], err.loc[order]
fig, ax = plt.subplots(figsize=(12, 4.5))
w = 0.16
x = np.arange(len(piv))
for i, mname in enumerate(MODELS):
    ax.bar(x + (i - 2) * w, piv[mname], w, yerr=err[mname], label=LABEL[mname], color=COLOR[mname], capsize=2, error_kw={"lw": 0.8})
ax.set_xticks(x, [f"{r}\n({int(q)} q)" for r, q in zip(order, per_rel.drop_duplicates('relation').set_index('relation').loc[order].queries_per_seed)])
ax.set_ylabel("test MRR"); ax.legend(frameon=False, ncol=5, loc="upper right"); ax.grid(axis="y", alpha=0.3)
ax.set_title("Test MRR per relation (mean ± std over 5 seeds; q = test questions per seed)", fontsize=11)
plt.tight_layout(); plt.savefig(f"{FIG}/06_per_relation_mrr.png", dpi=150); plt.show()
piv.round(4).to_csv(f"{OUT}/per_relation_mrr_full.csv")
piv.round(4)

# %% [markdown]
# ## 5. Robustness: `strict` alias split (needs notebook 06a)

# %%
rob = cp.robustness(PROJECT, MODELS)
rob.to_csv(f"{OUT}/robustness_full_vs_strict.csv", index=False)
strict_ready = all(len(cp.finals(PROJECT, m, "strict")) == len(ex.FINAL_SEEDS) for m in ("rgcn", best, "gcn"))
if strict_ready:
    st = pd.DataFrame([cp.paired_seeds(PROJECT, "rgcn", best, "strict"), cp.paired_seeds(PROJECT, "rgcn", "gcn", "strict")])
    st.to_csv(f"{OUT}/paired_seed_tests_strict.csv", index=False)
    pr = cp.paired_ranks(PROJECT, "rgcn", best, "strict")
    bs = cp.bootstrap_diff(pr).assign(A="rgcn", B=best, variant="strict")
    bs.to_csv(f"{OUT}/bootstrap_diff_strict.csv", index=False)
    display(st[["A", "B", "metric", "A_mean", "B_mean", "diff_mean", "seeds_A_wins", "p_value"]].round(5), bs.round(4))
else:
    print("Strict runs incomplete — run notebook 06a, then re-run this notebook.")
rob

# %% [markdown]
# ## 6. Tuning sensitivity and grid-boundary check

# %%
for name in ("distmult", "transe", "rgcn"):
    t = cp.tuning_table(PROJECT, name)
    if t.empty:
        print(f"{name}: no tuning runs found"); continue
    t.to_csv(f"{OUT}/tuning_{name}.csv", index=False)
    print(f"\n{name}: validation micro-MRR range {t.valid_micro_MRR.min():.4f}–{t.valid_micro_MRR.max():.4f}")
    display(t.round(4))
gb = cp.grid_boundary(PROJECT)
gb.to_csv(f"{OUT}/grid_boundary.csv", index=False)
gb

# %% [markdown]
# ## 7. Experiment log and failed runs

# %%
log = cp.experiment_log(PROJECT)
log.to_csv(f"{PROJECT}/artifacts/metrics/experiment_log.csv", index=False)
fails = cp.failed_runs(PROJECT)
fails.to_csv(f"{PROJECT}/artifacts/metrics/failed_runs.csv", index=False)
print(f"{len(log)} completed runs:")
display(log.groupby(["phase", "model", "variant"]).agg(runs=("run_id", "count"), gpu_minutes=("train_s", lambda s: round(s.sum() / 60, 1))))
print(f"\n{len(fails)} failed attempts (each was fixed and re-run; see report):")
fails
