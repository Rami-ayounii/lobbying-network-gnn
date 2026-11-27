# %% [markdown]
# # LittleSis GNN · 06a — Robustness: all models on the 2-core (Kaggle, T4 GPU)
#
# Same five models, **same configs selected on the 3-core** (not re-tuned), seeds 0-4, on the
# pre-registered robustness graph (2-core). Most important models run first, so a partial run still
# answers the main question. Resumable within a session; a fresh session restarts from scratch.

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
import lp_data, models, train, evaluate, experiments as ex
EXPECTED = {"lp_data": "ls-2026-11-27a", "models": "2026-11-19c", "train": "2026-11-19a",
            "evaluate": "2026-11-19a", "experiments": "2026-11-22a"}
for m in (lp_data, models, train, evaluate, ex):
    assert m.__version__ == EXPECTED[m.__name__], f"stale {m.__name__}.py: {m.__version__}"

# 3-core run records (to read the selected configs) from notebook 05
RUNS3 = os.path.dirname(find("littlesis-gnn-05-rgcn", "core3/artifacts/metrics/all_models_summary.csv")) + "/runs"
CORE3 = "/kaggle/working/core3"
shutil.copytree(RUNS3, f"{CORE3}/artifacts/metrics/runs", dirs_exist_ok=True)
sel = {name: ex.select(CORE3, name)[0] for name in ("distmult", "transe", "rgcn")}
sel["gcn"], sel["popularity"] = sel["rgcn"], {}
print(json.dumps(sel, indent=1))

PREP2 = os.path.dirname(os.path.dirname(os.path.dirname(find("littlesis-gnn-03-prepare", "core2/data/processed/nodes.parquet"))))
PROJECT = "/kaggle/working/core2"
if not os.path.exists(f"{PROJECT}/data"):
    shutil.copytree(f"{PREP2}/data", f"{PROJECT}/data")

import torch, pandas as pd
assert torch.cuda.is_available(), "GPU not enabled"
DEV = torch.device("cuda")
print(json.dumps(ex.env_info(), indent=1))

# %% [markdown]
# ## 1. 2-core data and message-graph leakage check

# %%
d0 = ex.get_data(PROJECT, 0, "full")
print(json.dumps({k: v for k, v in d0.info.items() if k != "allowed_types"}, indent=1))
m = models.build("rgcn", d0, sel["rgcn"], DEV)
ei = m.edge_index.cpu().numpy()
held = {(min(h, t), max(h, t)) for h, _, t in list(d0.valid) + list(d0.test)}
assert not ({(min(a, b), max(a, b)) for a, b in zip(ei[0], ei[1])} & held), "held-out pair in message graph"
print("OK: no validation/test pair in the 2-core message graph")
del m

# %% [markdown]
# ## 2. Final runs on the 2-core (priority order)

# %%
for name in ["popularity", "rgcn", "distmult", "gcn", "transe"]:
    for s in ex.FINAL_SEEDS:
        ex.run(PROJECT, name, sel[name], s, "full", "final", DEV, save_artifacts=True)

# %%
summ, per_rel = ex.summarise(PROJECT, ["popularity", "distmult", "transe", "rgcn", "gcn"])
M = f"{PROJECT}/artifacts/metrics"
summ.to_csv(f"{M}/all_models_summary_core2.csv", index=False)
per_rel.to_csv(f"{M}/all_models_per_relation_core2.csv", index=False)
print(summ[["model", "seeds", "test_micro_MRR", "test_macro_MRR", "test_micro_H@10"]].to_string(index=False))
