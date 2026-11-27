"""Phase 4/5: resumable experiment runner, pre-registered grids, and model selection.

Protocol (pre-registered):
* Tuning: every grid config runs on seed 0, `full` alias grouping; only VALIDATION metrics are
  computed (test is never touched during tuning).
* Selection: highest validation filtered micro-MRR over target relations (tie -> macro-MRR).
* Final: the selected config runs on seeds 0-4 (`full`), reporting valid + test metrics, saving
  test ranks and a checkpoint.
* Every run writes artifacts/metrics/runs/<run_id>.json; existing records are reused, so a
  disconnected Colab session resumes where it stopped. Failures go to runs_failed.jsonl.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import platform
import time
import traceback
from datetime import datetime, timezone

import torch

import evaluate as ev
import lp_data
import models
import train

__version__ = "2026-11-22a"

BASE = {
    "distmult": {"dim": 200, "batch": 1024, "max_epochs": 300, "eval_every": 5, "patience": 4},
    "transe": {"dim": 200, "batch": 1024, "max_epochs": 300, "eval_every": 5, "patience": 4},
    "rgcn": {"dim": 200, "batch": 4096, "max_epochs": 200, "eval_every": 5, "patience": 4, "bases": 8, "clip": 1.0},
}
BASE["gcn"] = dict(BASE["rgcn"])
GRIDS = {
    "distmult": {"lr": [1e-3, 3e-3], "dropout": [0.0, 0.3], "n3": [0.0, 1e-3]},
    "transe": {"lr": [1e-3, 3e-3], "dropout": [0.0, 0.3], "p": [2]},  # p=1 dropped: OOM (see models.TransE)
    "rgcn": {"lr": [1e-3, 3e-3], "dropout": [0.2, 0.4], "layers": [1, 2]},
}
FINAL_SEEDS = [0, 1, 2, 3, 4]
# Exploratory (post hoc) extension, added 2026-11-22 AFTER seeing that the pre-registered selections sat at
# grid edges. Results from these grids are reported separately and never replace the pre-registered ones.
EXPLORE_GRIDS = {
    "rgcn": {"lr": [3e-3, 1e-2], "dropout": [0.5, 0.6], "layers": [2]},
    "distmult": {"lr": [1e-2, 3e-2], "dropout": [0.0], "n3": [1e-3, 1e-2]},
}


def explore_grid(name):
    keys = sorted(EXPLORE_GRIDS[name])
    return [{**BASE[name], **dict(zip(keys, vals))} for vals in itertools.product(*(EXPLORE_GRIDS[name][k] for k in keys))]


def select_union(project, name):
    """Best config by validation micro-MRR over the pre-registered AND exploratory tuning runs (seed 0, full)."""
    runs = [r for r in load_runs(project, name) if r["phase"] in ("tune", "explore_tune")
            and r["seed"] == 0 and r["variant"] == "full"]
    assert len(runs) == len(grid(name)) + len(explore_grid(name)), f"{name}: tuning incomplete ({len(runs)} runs)"
    best = max(runs, key=lambda r: (r["valid"]["micro"]["MRR"], r["valid"]["macro"]["MRR"]))
    return best["cfg"], best["phase"], runs


def grid(name):
    keys = sorted(GRIDS[name])
    return [{**BASE[name], **dict(zip(keys, vals))} for vals in itertools.product(*(GRIDS[name][k] for k in keys))]


def cfg_id(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]


def env_info():
    d = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    try:
        import torch_geometric
        d["torch_geometric"] = torch_geometric.__version__
    except ImportError:
        d["torch_geometric"] = None
    d["src"] = {m.__name__: m.__version__ for m in (lp_data, models, train, ev)} | {"experiments": __version__}
    return d


_DATA = {}


def get_data(project, seed, variant):
    if (seed, variant) not in _DATA:
        _DATA[(seed, variant)] = lp_data.load(project, seed, variant)
    return _DATA[(seed, variant)]


def run(project, name, cfg, seed, variant, phase, device, log=print, save_artifacts=False):
    runs = f"{project}/artifacts/metrics/runs"
    os.makedirs(runs, exist_ok=True)
    rid = f"{name}__{phase}__{cfg_id(cfg)}__seed{seed}_{variant}"
    path = f"{runs}/{rid}.json"
    if os.path.exists(path):
        log(f"[skip] {rid} (record exists)")
        return json.load(open(path))
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log(f"[run ] {rid} {json.dumps(cfg, sort_keys=True)}")
    try:
        data = get_data(project, seed, variant)
        model = models.build(name, data, cfg, device)
        if name == "popularity":
            stats, hist = {"best_epoch": 0, "train_seconds": 0.0, "peak_gpu_mem_MB": None}, []
        else:
            stats, hist = train.fit(model, data, cfg, device, log=log, seed=seed)
        t0 = time.time()
        v_ranks = ev.rank(model, data, data.valid, device, check_filter=True)
        rec = {"run_id": rid, "model": name, "phase": phase, "cfg": cfg, "cfg_id": cfg_id(cfg), "seed": seed,
               "variant": variant, "n_params": models.n_params(model), "stats": stats, "history": hist,
               "valid": ev.metrics(v_ranks, data.rel_names), "test": None, "data_info": data.info,
               "env": env_info(), "started_utc": started}
        if phase.endswith("final"):                      # "final" and "explore_final" report test
            t_ranks = ev.rank(model, data, data.test, device, check_filter=True)
            rec["test"] = ev.metrics(t_ranks, data.rel_names)
            if save_artifacts:
                os.makedirs(f"{project}/artifacts/ranks", exist_ok=True)
                os.makedirs(f"{project}/artifacts/checkpoints", exist_ok=True)
                t_ranks.to_parquet(f"{project}/artifacts/ranks/{rid}__test.parquet", index=False)
                v_ranks.to_parquet(f"{project}/artifacts/ranks/{rid}__valid.parquet", index=False)
                if name != "popularity":
                    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "model": name}, f"{project}/artifacts/checkpoints/{rid}.pt")
        rec["eval_seconds"] = round(time.time() - t0, 1)
        rec["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        tmp = path + ".tmp"
        json.dump(rec, open(tmp, "w"), indent=1, default=str)
        os.replace(tmp, path)
        v = rec["valid"]["micro"]["MRR"]
        log(f"[done] {rid} valid MRR {v:.4f}" + (f" | test MRR {rec['test']['micro']['MRR']:.4f}" if rec["test"] else ""))
        return rec
    except Exception as e:  # log and re-raise so the notebook shows the error
        with open(f"{runs}/runs_failed.jsonl", "a") as f:
            f.write(json.dumps({"run_id": rid, "cfg": cfg, "utc": datetime.now(timezone.utc).isoformat(),
                                "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}) + "\n")
        raise
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_runs(project, name=None, phase=None):
    runs = f"{project}/artifacts/metrics/runs"
    out = []
    for f in sorted(os.listdir(runs)) if os.path.isdir(runs) else []:
        if f.endswith(".json"):
            r = json.load(open(f"{runs}/{f}"))
            if (name is None or r["model"] == name) and (phase is None or r["phase"] == phase):
                out.append(r)
    return out


def summarise(project, names, variant="full"):
    """Mean ± std over final seeds: overall table and per-relation test MRR table."""
    import numpy as np
    import pandas as pd
    rows, rel_rows = [], []
    for name in names:
        fin = [r for r in load_runs(project, name, "final") if r["variant"] == variant]
        if not fin:
            continue
        m = lambda f: np.array([f(r) for r in fin])  # noqa: E731
        row = {"model": name, "seeds": len(fin), "n_params": fin[0]["n_params"],
               "train_s_mean": float(m(lambda r: r["stats"]["train_seconds"]).mean()),
               "peak_gpu_MB": max((r["stats"].get("peak_gpu_mem_MB") or 0) for r in fin)}
        for split in ("valid", "test"):
            for agg in ("micro", "macro"):
                for k in ("MRR", "H@1", "H@3", "H@10"):
                    v = m(lambda r: r[split][agg][k])
                    row[f"{split}_{agg}_{k}"] = f"{v.mean():.4f} ± {v.std(ddof=1) if len(v) > 1 else 0:.4f}"
                    row[f"_{split}_{agg}_{k}_mean"] = float(v.mean())
        rows.append(row)
        for rel in fin[0]["test"]["per_relation"]:
            v = m(lambda r: r["test"]["per_relation"][rel]["MRR"])
            rel_rows.append({"model": name, "relation": rel, "test_MRR_mean": float(v.mean()),
                             "test_MRR_std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                             "queries_per_seed": fin[0]["test"]["per_relation"][rel]["n_queries"]})
    return pd.DataFrame(rows), pd.DataFrame(rel_rows)


def select(project, name):
    tune = [r for r in load_runs(project, name, "tune") if r["seed"] == 0 and r["variant"] == "full"]
    assert len(tune) == len(grid(name)), f"{name}: {len(tune)}/{len(grid(name))} tuning runs complete"
    best = max(tune, key=lambda r: (r["valid"]["micro"]["MRR"], r["valid"]["macro"]["MRR"]))
    return best["cfg"], tune
