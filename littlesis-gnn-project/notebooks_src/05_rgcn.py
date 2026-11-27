# %% [markdown]
# # LittleSis GNN · 05 — R-GCN (+ DistMult decoder) and untyped-GCN ablation (Kaggle, T4 GPU)
#
# Same protocol as notebook 04 and the LACK study. R-GCN: 1-2 RGCNConv layers (8 bases) over the
# training graph only, a separate type for each reverse direction; each training step hides the
# batch's facts and their whole duplicate-pair group from the message graph. The untyped GCN uses
# R-GCN's selected config with all edge types collapsed into one (not tuned separately).

# %%
import glob, importlib, json, os, shutil, subprocess, sys

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch_geometric"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-2000:]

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
BASE_RUNS = os.path.dirname(find("littlesis-gnn-04-baselines", "core3/artifacts/metrics/baselines_summary.csv"))
shutil.copytree(os.path.dirname(BASE_RUNS), f"{PROJECT}/artifacts", dirs_exist_ok=True)   # baseline run records, ranks, checkpoints

import torch, pandas as pd
assert torch.cuda.is_available(), "GPU not enabled"
DEV = torch.device("cuda")
print(json.dumps(ex.env_info(), indent=1))

# %% [markdown]
# ## 1. Message-graph leakage check

# %%
d0 = ex.get_data(PROJECT, 0, "full")
m = models.build("rgcn", d0, {**ex.BASE["rgcn"], "lr": 1e-3, "dropout": 0.2, "layers": 2}, DEV)
ei = m.edge_index.cpu().numpy()
graph_pairs = {(min(a, b), max(a, b)) for a, b in zip(ei[0], ei[1])}
held = {(min(h, t), max(h, t)) for h, _, t in list(d0.valid) + list(d0.test)}
print(f"message edges: {ei.shape[1]:,} | edge types: {int(m.edge_type.max()) + 1} | params: {models.n_params(m):,}")
assert not (graph_pairs & held), "a held-out entity pair is in the message graph"
print("OK: no validation/test entity pair appears in the message graph")
del m

# %% [markdown]
# ## 2. Sanity check: R-GCN must memorise a tiny subset (subset facts absent from the graph in training and evaluation)

# %%
sub = lp_data.subset_for_overfit(d0, 300)
cfg = {**ex.BASE["rgcn"], "lr": 1e-2, "dropout": 0.0, "layers": 1, "max_epochs": 300, "eval_every": 50, "patience": 10, "batch": 64}
m = models.build("rgcn", sub, cfg, DEV)
train.fit(m, sub, cfg, DEV, log=lambda *a: None)
ov = evaluate.metrics(evaluate.rank(m, sub, sub.valid, DEV))["micro"]
print("Overfit R-GCN on 300 training facts:", {k: round(v, 3) for k, v in ov.items()})
assert ov["MRR"] > 0.5, "R-GCN training loop failed to learn a tiny subset"
del m

# %% [markdown]
# ## 3. Tune R-GCN on seed-0 validation

# %%
for cfg in ex.grid("rgcn"):
    ex.run(PROJECT, "rgcn", cfg, 0, "full", "tune", DEV)
best_rg, tune_rg = ex.select(PROJECT, "rgcn")
print("Selected R-GCN config:", best_rg)
print(pd.DataFrame([{**{k: r["cfg"][k] for k in ex.GRIDS["rgcn"]}, "valid_micro_MRR": round(r["valid"]["micro"]["MRR"], 4),
                     "valid_macro_MRR": round(r["valid"]["macro"]["MRR"], 4), "best_epoch": r["stats"]["best_epoch"],
                     "train_s": r["stats"]["train_seconds"], "peak_MB": r["stats"]["peak_gpu_mem_MB"]} for r in tune_rg]).to_string(index=False))

# %% [markdown]
# ## 4. Final runs: R-GCN and untyped GCN (seeds 0-4)

# %%
for s in ex.FINAL_SEEDS:
    ex.run(PROJECT, "rgcn", best_rg, s, "full", "final", DEV, save_artifacts=True)
for s in ex.FINAL_SEEDS:
    ex.run(PROJECT, "gcn", best_rg, s, "full", "final", DEV, save_artifacts=True)

# %% [markdown]
# ## 5. Summary of all five models

# %%
summ, per_rel = ex.summarise(PROJECT, ["popularity", "distmult", "transe", "rgcn", "gcn"])
M = f"{PROJECT}/artifacts/metrics"
summ.to_csv(f"{M}/all_models_summary.csv", index=False)
per_rel.to_csv(f"{M}/all_models_per_relation.csv", index=False)
json.dump({"rgcn": best_rg, "gcn": "same as rgcn (ablation, not tuned)"}, open(f"{M}/selected_configs_gnn.json", "w"), indent=2)
cols = ["model", "seeds", "n_params", "train_s_mean", "peak_gpu_MB"] + [f"test_{a}_{k}" for a in ("micro", "macro") for k in ("MRR", "H@1", "H@3", "H@10")]
print(summ[cols].to_string(index=False))
print(per_rel.pivot(index="relation", columns="model", values="test_MRR_mean").round(4).to_string())
