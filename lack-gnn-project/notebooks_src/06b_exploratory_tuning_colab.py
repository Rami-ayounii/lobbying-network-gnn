# %% [markdown]
# # 06b — EXPLORATORY: extended tuning for R-GCN and DistMult (optional, GPU)
#
# **Run:** T4 GPU, Runtime → Run all. ≈ 2 h of GPU; **resumable** (Run all again after a disconnect).
#
# **Why this exists, and why it is labelled exploratory.** In the pre-registered tuning every
# selected config sat at an edge of its grid (R-GCN: highest dropout, lr and depth; DistMult:
# highest lr and N3). This notebook was added **after** seeing that, so its results are *post hoc*:
# they are reported separately and do **not** replace the pre-registered comparison (notebook 06).
# The question is only: does R-GCN's lead over DistMult survive when both get more tuning?
#
# * Extended grids (`experiments.EXPLORE_GRIDS`): R-GCN dropout {0.5, 0.6} × lr {3e-3, 1e-2}
#   (2 layers); DistMult lr {1e-2, 3e-2} × N3 {1e-3, 1e-2} (dropout 0). Seed-0 validation only.
# * Each model's new config = best validation micro-MRR over original + extended runs. If it is a
#   new config, it gets 5 final seeds (`explore_final`); otherwise the existing finals are reused.
# * Not explored (stated as a limitation): R-GCN with 3+ layers, embedding size, batch size.

# %%
from google.colab import drive
drive.mount("/content/drive")

import os, sys, json, subprocess, importlib
PROJECT = "/content/drive/MyDrive/lack-gnn-project"
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch_geometric"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-2000:]
sys.path.insert(0, f"{PROJECT}/src")
import lp_data, models, train, evaluate, experiments as ex, compare as cp
EXPECTED = {"lp_data": "2026-11-19b", "models": "2026-11-19c", "train": "2026-11-19a",
            "evaluate": "2026-11-19a", "experiments": "2026-11-22a", "compare": "2026-11-22b"}
for m in (lp_data, models, train, evaluate, ex, cp):
    importlib.reload(m)
    assert m.__version__ == EXPECTED[m.__name__], f"stale {m.__name__}.py on Drive: {m.__version__}"

import torch, pandas as pd
assert torch.cuda.is_available(), "Select a GPU runtime (T4) before running this notebook."
DEV = torch.device("cuda")
print(json.dumps(ex.env_info(), indent=1))

# %% [markdown]
# ## 1. Extended tuning (seed 0, validation only) — R-GCN first

# %%
for name in ("rgcn", "distmult"):
    for cfg in ex.explore_grid(name):
        ex.run(PROJECT, name, cfg, 0, "full", "explore_tune", DEV)
sel = {}
for name in ("rgcn", "distmult"):
    cfg, phase, runs = ex.select_union(PROJECT, name)
    sel[name] = (cfg, phase)
    t = pd.DataFrame([{**{k: r["cfg"][k] for k in sorted(set(ex.GRIDS[name]) | set(ex.EXPLORE_GRIDS[name]))},
                       "phase": r["phase"], "valid_micro_MRR": r["valid"]["micro"]["MRR"],
                       "best_epoch": r["stats"]["best_epoch"]} for r in runs]).sort_values("valid_micro_MRR", ascending=False)
    t.to_csv(f"{PROJECT}/artifacts/metrics/comparison/explore_tuning_{name}.csv", index=False)
    print(f"\n{name}: selected from {phase}: {cfg}")
    display(t.round(4))

# %% [markdown]
# ## 2. Final seeds for any newly selected config

# %%
fins = {}
for name, (cfg, phase) in sel.items():
    if phase == "explore_tune":
        for s in ex.FINAL_SEEDS:
            ex.run(PROJECT, name, cfg, s, "full", "explore_final", DEV, save_artifacts=True)
        fins[name] = cp.finals(PROJECT, name, "full", phase="explore_final", cfg_id=ex.cfg_id(cfg))
    else:
        fins[name] = cp.finals(PROJECT, name, "full")
    assert len(fins[name]) == len(ex.FINAL_SEEDS), name

# %% [markdown]
# ## 3. Does the lead survive? (exploratory — not a replacement for notebook 06)

# %%
rows = []
for metric, agg in [("MRR", "micro"), ("MRR", "macro"), ("H@10", "micro"), ("H@1", "micro")]:
    rows.append(cp.paired_seeds(PROJECT, "rgcn", "distmult", agg=agg, metric=metric, fa=fins["rgcn"], fb=fins["distmult"]))
res = pd.DataFrame(rows).assign(analysis="exploratory (post hoc tuning)",
                                rgcn_cfg=json.dumps(sel["rgcn"][0]), distmult_cfg=json.dumps(sel["distmult"][0]))
pr = cp.paired_ranks(PROJECT, "rgcn", "distmult", fa=fins["rgcn"], fb=fins["distmult"])
bs = cp.bootstrap_diff(pr).assign(analysis="exploratory")
res.to_csv(f"{PROJECT}/artifacts/metrics/comparison/explore_paired_tests.csv", index=False)
bs.to_csv(f"{PROJECT}/artifacts/metrics/comparison/explore_bootstrap.csv", index=False)
display(res[["metric", "A_mean", "B_mean", "diff_mean", "seeds_A_wins", "p_value", "per_seed_diff"]].round(5), bs.round(4))
