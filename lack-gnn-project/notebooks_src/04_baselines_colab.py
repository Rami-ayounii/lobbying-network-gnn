# %% [markdown]
# # 04 — Baselines: popularity, DistMult, TransE (Phase 4, Google Colab)
#
# **Run:** Runtime → Change runtime type → **T4 GPU**, then Runtime → Run all; allow Drive access.
# Expected ≈ 40–70 min. **If Colab disconnects, just Run all again** — every finished run is
# stored in `artifacts/metrics/runs/` and is skipped on re-run.
#
# Pre-registered protocol (see `src/experiments.py`, `src/evaluate.py`):
# * Same data, candidates and filtered ranking for every model; ties count half.
# * Supervision = all training facts (targets + context); scored relations = the 8 targets.
# * Tuning grid on **seed 0 validation only**; selection by validation micro-MRR; the selected
#   config is then run on seeds 0–4 and only then evaluated on test.
# * Popularity baseline has no hyper-parameters.

# %%
from google.colab import drive
drive.mount("/content/drive")

import os, sys, json, subprocess, importlib
PROJECT = "/content/drive/MyDrive/lack-gnn-project"
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch_geometric"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-2000:]
sys.path.insert(0, f"{PROJECT}/src")
import lp_data, models, train, evaluate, experiments as ex
EXPECTED = {"lp_data": "2026-11-19b", "models": "2026-11-19c", "train": "2026-11-19a",
            "evaluate": "2026-11-19a", "experiments": "2026-11-22a"}
for m in (lp_data, models, train, evaluate, ex):
    importlib.reload(m)
    assert m.__version__ == EXPECTED[m.__name__], f"stale {m.__name__}.py on Drive: {m.__version__}"

import torch, pandas as pd
assert torch.cuda.is_available(), "Select a GPU runtime (T4) before running this notebook."
DEV = torch.device("cuda")
print(json.dumps(ex.env_info(), indent=1))
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv"],
                     capture_output=True, text=True).stdout)

# %% [markdown]
# ## 1. Data for seed 0 (leakage guards are asserted inside `lp_data.load`)

# %%
d0 = ex.get_data(PROJECT, 0, "full")
print(json.dumps({k: v for k, v in d0.info.items() if k != "allowed_types"}, indent=1))
pd.Series(d0.info["allowed_types"]).rename("allowed candidate types (from training)")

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
# ## 3. Popularity baseline (seeds 0–4)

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
pd.DataFrame([{**{k: r["cfg"][k] for k in ex.GRIDS["distmult"]}, "valid_micro_MRR": r["valid"]["micro"]["MRR"],
               "valid_macro_MRR": r["valid"]["macro"]["MRR"], "best_epoch": r["stats"]["best_epoch"],
               "train_s": r["stats"]["train_seconds"]} for r in tune_dm]).sort_values("valid_micro_MRR", ascending=False)

# %%
for s in ex.FINAL_SEEDS:
    ex.run(PROJECT, "distmult", best_dm, s, "full", "final", DEV, save_artifacts=True)

# %% [markdown]
# ## 5. TransE: tune on seed-0 validation, then final seeds

# %%
for cfg in ex.grid("transe"):
    ex.run(PROJECT, "transe", cfg, 0, "full", "tune", DEV)
best_te, tune_te = ex.select(PROJECT, "transe")
print("Selected TransE config:", best_te)
pd.DataFrame([{**{k: r["cfg"][k] for k in ex.GRIDS["transe"]}, "valid_micro_MRR": r["valid"]["micro"]["MRR"],
               "valid_macro_MRR": r["valid"]["macro"]["MRR"], "best_epoch": r["stats"]["best_epoch"],
               "train_s": r["stats"]["train_seconds"]} for r in tune_te]).sort_values("valid_micro_MRR", ascending=False)

# %%
for s in ex.FINAL_SEEDS:
    ex.run(PROJECT, "transe", best_te, s, "full", "final", DEV, save_artifacts=True)

# %% [markdown]
# ## 6. Summary (mean ± std over seeds 0–4)

# %%
summ, per_rel = ex.summarise(PROJECT, ["popularity", "distmult", "transe"])
os.makedirs(f"{PROJECT}/artifacts/metrics", exist_ok=True)
summ.to_csv(f"{PROJECT}/artifacts/metrics/baselines_summary.csv", index=False)
per_rel.to_csv(f"{PROJECT}/artifacts/metrics/baselines_per_relation.csv", index=False)
json.dump({"distmult": best_dm, "transe": best_te}, open(f"{PROJECT}/artifacts/metrics/selected_configs_baselines.json", "w"), indent=2)
cols = ["model", "seeds", "n_params", "train_s_mean", "peak_gpu_MB"] + \
       [f"test_{a}_{k}" for a in ("micro", "macro") for k in ("MRR", "H@1", "H@3", "H@10")]
summ[cols]

# %%
per_rel.pivot(index="relation", columns="model", values="test_MRR_mean").round(4)
