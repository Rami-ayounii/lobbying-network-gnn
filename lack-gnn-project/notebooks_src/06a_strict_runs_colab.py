# %% [markdown]
# # 06a — Robustness runs on the `strict` alias split (Phase 5, Google Colab, GPU)
#
# **Run:** Runtime → Change runtime type → **T4 GPU**, then Runtime → Run all; allow Drive access.
# Expected ≈ 100–120 min of GPU. **Resumable:** if Colab disconnects or the GPU quota runs out,
# Run all again later — finished runs are skipped. Most important models run first.
#
# What changes vs notebooks 04/05: only the split. `strict` groups facts by alias components
# built from **direct LACK↔LACK `owl:sameAs` links only** (not shared external IRIs), so held-out
# groups differ. Hyper-parameters are NOT re-tuned: each model reuses the config selected on
# `full` seed-0 validation. Test metrics are computed for seeds 0–4.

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
# ## 1. Strict split: data, leakage guards, message-graph check

# %%
ds = ex.get_data(PROJECT, 0, "strict")      # lp_data.load asserts sha256 + leakage guards
print(json.dumps({k: v for k, v in ds.info.items() if k != "allowed_types"}, indent=1))
m = models.build("rgcn", ds, {**ex.BASE["rgcn"], "lr": 1e-3, "dropout": 0.2, "layers": 2}, DEV)
ei = m.edge_index.cpu().numpy()
graph_pairs = {(min(a, b), max(a, b)) for a, b in zip(ei[0], ei[1])}
held = {(min(h, t), max(h, t)) for h, _, t in list(ds.valid) + list(ds.test)}
assert not (graph_pairs & held), "a held-out entity pair is in the message graph"
print("OK: no validation/test entity pair appears in the strict message graph")
del m

# %% [markdown]
# ## 2. Selected configs (from `full` seed-0 validation tuning — not re-tuned)

# %%
sel = {name: ex.select(PROJECT, name)[0] for name in ("distmult", "transe", "rgcn")}
sel["gcn"] = sel["rgcn"]
sel["popularity"] = {}
print(json.dumps(sel, indent=1))

# %% [markdown]
# ## 3. Final runs on `strict`, seeds 0–4 (priority order: the primary comparison first)

# %%
for name in ["popularity", "rgcn", "distmult", "gcn", "transe"]:
    for s in ex.FINAL_SEEDS:
        ex.run(PROJECT, name, sel[name], s, "strict", "final", DEV, save_artifacts=True)

# %% [markdown]
# ## 4. Quick look (full analysis is in notebook 06, CPU)

# %%
summ, _ = ex.summarise(PROJECT, ["popularity", "distmult", "transe", "rgcn", "gcn"], "strict")
summ[["model", "seeds", "test_micro_MRR", "test_macro_MRR", "test_micro_H@10"]]
