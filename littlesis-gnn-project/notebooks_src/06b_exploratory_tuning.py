# %% [markdown]
# # LittleSis GNN · 06b — OPTIONAL, EXPLORATORY: extended tuning for R-GCN and DistMult (Kaggle, T4 GPU)
#
# Post hoc and labelled as such: it never replaces the pre-registered comparison (notebook 06).
# It asks only whether R-GCN's lead over DistMult survives more tuning (grids in experiments.EXPLORE_GRIDS:
# R-GCN dropout {0.5, 0.6} x lr {3e-3, 1e-2}; DistMult lr {1e-2, 3e-2} x N3 {1e-3, 1e-2}).
# Each model's new config = best validation micro-MRR over original + extended runs (seed 0);
# a new config gets 5 final seeds ("explore_final"), otherwise the existing finals are reused.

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
import lp_data, models, train, evaluate, experiments as ex, compare as cp
assert (ex.__version__, cp.__version__, models.__version__) == ("2026-11-22a", "2026-11-22b", "2026-11-19c"), "stale src dataset"

PREP = os.path.dirname(os.path.dirname(os.path.dirname(find("littlesis-gnn-03-prepare", "core3/data/processed/nodes.parquet"))))
ART = os.path.dirname(os.path.dirname(find("littlesis-gnn-05-rgcn", "core3/artifacts/metrics/all_models_summary.csv")))
PROJECT = "/kaggle/working/core3"
shutil.copytree(f"{PREP}/data", f"{PROJECT}/data", dirs_exist_ok=True)
for sub in ("metrics/runs", "ranks"):
    shutil.copytree(f"{ART}/{sub}", f"{PROJECT}/artifacts/{sub}", dirs_exist_ok=True)

import torch, pandas as pd
assert torch.cuda.is_available(), "GPU not enabled"
DEV = torch.device("cuda")

# %%
for name in ("rgcn", "distmult"):
    for cfg in ex.explore_grid(name):
        ex.run(PROJECT, name, cfg, 0, "full", "explore_tune", DEV)
sel = {}
for name in ("rgcn", "distmult"):
    cfg, phase, runs = ex.select_union(PROJECT, name)
    sel[name] = (cfg, phase)
    print(f"{name}: selected from {phase}: {cfg}")
    print(pd.DataFrame([{**{k: r["cfg"][k] for k in sorted(set(ex.GRIDS[name]) | set(ex.EXPLORE_GRIDS[name]))}, "phase": r["phase"],
                         "valid_micro_MRR": round(r["valid"]["micro"]["MRR"], 4)} for r in runs]).sort_values("valid_micro_MRR", ascending=False).to_string(index=False))

# %%
fins = {}
for name, (cfg, phase) in sel.items():
    if phase == "explore_tune":
        for s in ex.FINAL_SEEDS:
            ex.run(PROJECT, name, cfg, s, "full", "explore_final", DEV, save_artifacts=True)
        fins[name] = cp.finals(PROJECT, name, "full", phase="explore_final", cfg_id=ex.cfg_id(cfg))
    else:
        fins[name] = cp.finals(PROJECT, name, "full")

# %%
OUT = "/kaggle/working/exploratory"
os.makedirs(OUT, exist_ok=True)
rows = [cp.paired_seeds(PROJECT, "rgcn", "distmult", agg=a, metric=m, fa=fins["rgcn"], fb=fins["distmult"])
        for m, a in [("MRR", "micro"), ("MRR", "macro"), ("H@10", "micro"), ("H@1", "micro")]]
res = pd.DataFrame(rows).assign(analysis="exploratory (post hoc tuning)", rgcn_cfg=json.dumps(sel["rgcn"][0]), distmult_cfg=json.dumps(sel["distmult"][0]))
res.to_csv(f"{OUT}/explore_paired_tests.csv", index=False)
bs = cp.bootstrap_diff(cp.paired_ranks(PROJECT, "rgcn", "distmult", fa=fins["rgcn"], fb=fins["distmult"]))
bs.to_csv(f"{OUT}/explore_bootstrap.csv", index=False)
print(res[["metric", "A_mean", "B_mean", "diff_mean", "seeds_A_wins", "p_value", "per_seed_diff"]].round(5).to_string(index=False))
print(bs.round(4).to_string(index=False))
