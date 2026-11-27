# %% [markdown]
# # LittleSis GNN · 04 — Baselines: popularity, DistMult, TransE (Kaggle, T4 GPU)
#
# Main graph: the pre-registered 3-core (docs/SUBSET_RULE.md). Protocol identical to the LACK study
# (src/experiments.py): same data and filtered ranking for every model, ties count half; tuning grid on
# seed-0 validation only; the selected config runs on seeds 0-4 and only then touches the test set.

# %%
import glob, importlib, json, os, shutil, subprocess, sys

def find(slug, rel):
    hits = [p for p in glob.glob(f"/kaggle/input/**/{rel}", recursive=True) if slug in p]
    assert hits, f"missing input: {slug} / {rel}"
    return hits[0]

SRC = os.path.dirname(find("littlesis-gnn-src", "experiments.py"))
sys.path.insert(0, SRC)
import lp_data, models, train, evaluate, experiments as ex
EXPECTED = {"lp_data": "ls-2026-11-27a", "models": "2026-11-19c", "train": "2026-11-19a",
            "evaluate": "2026-11-19a", "experiments": "2026-11-22a"}
for m in (lp_data, models, train, evaluate, ex):
    assert m.__version__ == EXPECTED[m.__name__], f"stale {m.__name__}.py: {m.__version__}"

PREP = os.path.dirname(os.path.dirname(os.path.dirname(find("littlesis-gnn-03-prepare", "core3/data/processed/nodes.parquet"))))
PROJECT = "/kaggle/working/core3"
if not os.path.exists(f"{PROJECT}/data"):
    shutil.copytree(f"{PREP}/data", f"{PROJECT}/data")

import torch, pandas as pd
assert torch.cuda.is_available(), "GPU not enabled"
DEV = torch.device("cuda")
print(json.dumps(ex.env_info(), indent=1))
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)

# %% [markdown]
# ## 1. Data for seed 0 (checksums and leakage guards are asserted on load)

# %%
d0 = ex.get_data(PROJECT, 0, "full")
print(json.dumps({k: v for k, v in d0.info.items() if k != "allowed_types"}, indent=1))

# %% [markdown]
# ## 2. Sanity check: DistMult must memorise a tiny subset

# %%
sub = lp_data.subset_for_overfit(d0, 300)
cfg = {**ex.BASE["distmult"], "lr": 1e-2, "dropout": 0.0, "max_epochs": 200, "eval_every": 50, "patience": 10, "batch": 64}
m = models.build("distmult", sub, cfg, DEV)
train.fit(m, sub, cfg, DEV, log=lambda *a: None)
ov = evaluate.metrics(evaluate.rank(m, sub, sub.valid, DEV))["micro"]
print("Overfit DistMult on 300 training facts:", {k: round(v, 3) for k, v in ov.items()})
assert ov["MRR"] > 0.8, "training loop failed to memorise a tiny subset"
del m

# %% [markdown]
# ## 3. Popularity (seeds 0-4)

# %%
for s in ex.FINAL_SEEDS:
    ex.run(PROJECT, "popularity", {}, s, "full", "final", DEV, save_artifacts=True)

# %% [markdown]
# ## 4. DistMult: tune on seed-0 validation, then final seeds

# %%
for cfg in ex.grid("distmult"):
    ex.run(PROJECT, "distmult", cfg, 0, "full", "tune", DEV)
best_dm, tune_dm = ex.select(PROJECT, "distmult")
print("Selected DistMult config:", best_dm)
for s in ex.FINAL_SEEDS:
    ex.run(PROJECT, "distmult", best_dm, s, "full", "final", DEV, save_artifacts=True)

# %% [markdown]
# ## 5. TransE: tune on seed-0 validation, then final seeds

# %%
for cfg in ex.grid("transe"):
    ex.run(PROJECT, "transe", cfg, 0, "full", "tune", DEV)
best_te, tune_te = ex.select(PROJECT, "transe")
print("Selected TransE config:", best_te)
for s in ex.FINAL_SEEDS:
    ex.run(PROJECT, "transe", best_te, s, "full", "final", DEV, save_artifacts=True)

# %% [markdown]
# ## 6. Summary (mean ± std over seeds 0-4)

# %%
summ, per_rel = ex.summarise(PROJECT, ["popularity", "distmult", "transe"])
M = f"{PROJECT}/artifacts/metrics"
summ.to_csv(f"{M}/baselines_summary.csv", index=False)
per_rel.to_csv(f"{M}/baselines_per_relation.csv", index=False)
json.dump({"distmult": best_dm, "transe": best_te}, open(f"{M}/selected_configs_baselines.json", "w"), indent=2)
for name, t in (("distmult", tune_dm), ("transe", tune_te)):
    print(name, "tuning:")
    print(pd.DataFrame([{**{k: r["cfg"][k] for k in ex.GRIDS[name]}, "valid_micro_MRR": round(r["valid"]["micro"]["MRR"], 4),
                         "best_epoch": r["stats"]["best_epoch"], "train_s": r["stats"]["train_seconds"]} for r in t]).to_string(index=False))
cols = ["model", "seeds", "n_params", "train_s_mean", "peak_gpu_MB"] + [f"test_{a}_{k}" for a in ("micro", "macro") for k in ("MRR", "H@1", "H@3", "H@10")]
print(summ[cols].to_string(index=False))
print(per_rel.pivot(index="relation", columns="model", values="test_MRR_mean").round(4).to_string())
