# %% [markdown]
# # 05 — R-GCN (+ DistMult decoder) and homogeneous-GCN ablation (Phase 4, Google Colab)
#
# **Run:** Runtime → Change runtime type → **T4 GPU**, then Runtime → Run all; allow Drive access.
# Expected ≈ 60–100 min. **If Colab disconnects, Run all again** — finished runs are skipped.
#
# * Encoder: 1–2 `RGCNConv` layers (basis decomposition, 8 bases) over the **training graph
#   only**, with a distinct reverse-relation id per relation; input = learnable entity
#   embedding + entity-type embedding (Person / Collective / Both). Decoder: DistMult.
# * Each training step removes the batch's facts **and every training fact in the same
#   alias-pair group** from the message graph, matching evaluation conditions (held-out groups
#   are never in the graph).
# * Same supervision, candidates, filtered ranking, tuning protocol and seeds as notebook 04.
# * Ablation `gcn`: identical model and the selected R-GCN config, but all edge types collapsed
#   into one — tests whether *typed* message passing matters. It is not tuned separately.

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

# %% [markdown]
# ## 1. Data and message-graph leakage check

# %%
d0 = ex.get_data(PROJECT, 0, "full")
m = models.build("rgcn", d0, {**ex.BASE["rgcn"], "lr": 1e-3, "dropout": 0.2, "layers": 2}, DEV)
ei = m.edge_index.cpu().numpy()
graph_pairs = {(min(a, b), max(a, b)) for a, b in zip(ei[0], ei[1])}
held = {(min(h, t), max(h, t)) for h, _, t in list(d0.valid) + list(d0.test)}
print(f"message edges: {ei.shape[1]:,} | relation types: {int(m.edge_type.max()) + 1} | params: {models.n_params(m):,}")
assert not (graph_pairs & held), "a held-out entity pair is in the message graph"
print("OK: no validation/test entity pair appears in the message graph")
del m

# %% [markdown]
# ## 2. Sanity check: R-GCN must memorise a tiny subset

# %%
sub = lp_data.subset_for_overfit(d0, 300)
print(f"overfit subset: {len(sub.train_all)} facts | message graph: {len(sub.graph_all):,} facts")
cfg = {**ex.BASE["rgcn"], "lr": 1e-2, "dropout": 0.0, "layers": 1, "max_epochs": 300, "eval_every": 50, "patience": 10, "batch": 64}
m = models.build("rgcn", sub, cfg, DEV)
train.fit(m, sub, cfg, DEV, log=lambda *a: None)
ov = evaluate.metrics(evaluate.rank(m, sub, sub.valid, DEV))["micro"]
print("Overfit R-GCN on 300 training facts:", {k: round(v, 3) for k, v in ov.items()})
# The message graph is the rest of the training graph without the subset's alias groups, so the
# subset facts are absent from the graph in training AND evaluation (as in the real experiment).
# Bar: far above chance (random MRR on ~10^4 candidates is < 0.001).
assert ov["MRR"] > 0.5, "R-GCN training loop failed to learn a tiny subset"
del m

# %% [markdown]
# ## 3. Tune on seed-0 validation

# %%
for cfg in ex.grid("rgcn"):
    ex.run(PROJECT, "rgcn", cfg, 0, "full", "tune", DEV)
best_rg, tune_rg = ex.select(PROJECT, "rgcn")
print("Selected R-GCN config:", best_rg)
pd.DataFrame([{**{k: r["cfg"][k] for k in ex.GRIDS["rgcn"]}, "valid_micro_MRR": r["valid"]["micro"]["MRR"],
               "valid_macro_MRR": r["valid"]["macro"]["MRR"], "best_epoch": r["stats"]["best_epoch"],
               "train_s": r["stats"]["train_seconds"], "peak_MB": r["stats"]["peak_gpu_mem_MB"]}
              for r in tune_rg]).sort_values("valid_micro_MRR", ascending=False)

# %% [markdown]
# ## 4. Final runs: R-GCN and the untyped-GCN ablation (seeds 0–4)

# %%
for s in ex.FINAL_SEEDS:
    ex.run(PROJECT, "rgcn", best_rg, s, "full", "final", DEV, save_artifacts=True)
for s in ex.FINAL_SEEDS:
    ex.run(PROJECT, "gcn", best_rg, s, "full", "final", DEV, save_artifacts=True)

# %% [markdown]
# ## 5. Summary (mean ± std over seeds 0–4), alongside the baselines if available

# %%
summ, per_rel = ex.summarise(PROJECT, ["popularity", "distmult", "transe", "rgcn", "gcn"])
summ.to_csv(f"{PROJECT}/artifacts/metrics/all_models_summary.csv", index=False)
per_rel.to_csv(f"{PROJECT}/artifacts/metrics/all_models_per_relation.csv", index=False)
json.dump({"rgcn": best_rg, "gcn": "same as rgcn (ablation, not tuned)"},
          open(f"{PROJECT}/artifacts/metrics/selected_configs_gnn.json", "w"), indent=2)
cols = ["model", "seeds", "n_params", "train_s_mean", "peak_gpu_MB"] + \
       [f"test_{a}_{k}" for a in ("micro", "macro") for k in ("MRR", "H@1", "H@3", "H@10")]
summ[cols]

# %%
per_rel.pivot(index="relation", columns="model", values="test_MRR_mean").round(4)
