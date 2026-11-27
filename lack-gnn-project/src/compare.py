"""Phase 5: model comparison, robustness and experiment log (CPU only; reads run records/ranks).

Pre-registered analysis (fixed before looking at the comparison numbers):
* Primary comparison: R-GCN vs the best baseline, where "best baseline" is chosen by mean
  VALIDATION micro-MRR over final seeds among {popularity, distmult, transe} (never by test).
* Secondary comparison: R-GCN vs untyped GCN (does relation typing matter?).
* Seed-level test: paired t-test over seeds 0-4 on test micro-MRR (same split per seed), plus
  the count of seeds won. Holm correction over the two pre-registered comparisons.
* Query-level uncertainty: for each seed, bootstrap test queries (paired: same query, both
  models), average the per-seed MRR differences; 95% percentile CI. Per relation as well.
* Robustness: same selected configs on the `strict` alias-grouping split.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import experiments as ex

__version__ = "2026-11-22b"

BASELINES = ["popularity", "distmult", "transe"]
KEY = ["head", "rel", "tail", "direction"]


def finals(project, name, variant="full", phase="final", cfg_id=None):
    return {r["seed"]: r for r in ex.load_runs(project, name, phase)
            if r["variant"] == variant and (cfg_id is None or r["cfg_id"] == cfg_id)}


def best_baseline(project, variant="full"):
    """Baseline with the highest mean validation micro-MRR over its final seeds."""
    score = {}
    for b in BASELINES:
        f = finals(project, b, variant)
        if f:
            score[b] = float(np.mean([r["valid"]["micro"]["MRR"] for r in f.values()]))
    return max(score, key=score.get), score


def _ttest_rel(a, b):
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    if n < 2 or np.allclose(d.std(ddof=1), 0):
        return float("nan"), float("nan")
    t = d.mean() / (d.std(ddof=1) / np.sqrt(n))
    try:
        from scipy import stats
        p = float(2 * stats.t.sf(abs(t), n - 1))
    except ImportError:
        p = float("nan")
    return float(t), p


def paired_seeds(project, a, b, variant="full", split="test", agg="micro", metric="MRR", fa=None, fb=None):
    fa = fa if fa is not None else finals(project, a, variant)
    fb = fb if fb is not None else finals(project, b, variant)
    seeds = sorted(set(fa) & set(fb))
    va = [fa[s][split][agg][metric] for s in seeds]
    vb = [fb[s][split][agg][metric] for s in seeds]
    t, p = _ttest_rel(va, vb)
    d = np.subtract(va, vb)
    return {"A": a, "B": b, "variant": variant, "metric": f"{split}_{agg}_{metric}", "seeds": len(seeds),
            "A_mean": float(np.mean(va)), "B_mean": float(np.mean(vb)), "diff_mean": float(d.mean()),
            "diff_std": float(d.std(ddof=1)) if len(d) > 1 else 0.0, "seeds_A_wins": int((d > 0).sum()),
            "t": t, "p_value": p, "per_seed_diff": [round(float(x), 5) for x in d]}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (len(p) - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def load_ranks(project, run_id, split="test"):
    return pd.read_parquet(f"{project}/artifacts/ranks/{run_id}__{split}.parquet")


def paired_ranks(project, a, b, variant="full", split="test", fa=None, fb=None):
    """Per-query reciprocal ranks of A and B, aligned on (head, rel, tail, direction) per seed."""
    fa = fa if fa is not None else finals(project, a, variant)
    fb = fb if fb is not None else finals(project, b, variant)
    out = []
    for s in sorted(set(fa) & set(fb)):
        ra = load_ranks(project, fa[s]["run_id"], split)
        rb = load_ranks(project, fb[s]["run_id"], split)
        m = ra[KEY + ["rank"]].merge(rb[KEY + ["rank"]], on=KEY, suffixes=("_A", "_B"), validate="one_to_one")
        assert len(m) == len(ra) == len(rb), f"seed {s}: ranks of {a} and {b} do not cover the same queries"
        m["rr_A"], m["rr_B"], m["seed"] = 1.0 / m.rank_A, 1.0 / m.rank_B, s
        out.append(m)
    return pd.concat(out, ignore_index=True)


def bootstrap_diff(pr, n_boot=2000, rng_seed=0, by=None):
    """Mean over seeds of per-seed MRR(A) - MRR(B); 95% CI by resampling queries within each seed."""
    rng = np.random.default_rng(rng_seed)
    groups = [("all", pr)] if by is None else [(k, g) for k, g in pr.groupby(by, observed=True) if len(g)]
    rows = []
    for key, g in groups:
        per_seed = [(gs.rr_A.to_numpy() - gs.rr_B.to_numpy()) for _, gs in g.groupby("seed") if len(gs)]
        point = float(np.mean([d.mean() for d in per_seed]))
        boots = np.zeros(n_boot)
        for d in per_seed:
            idx = rng.integers(0, len(d), (n_boot, len(d)))
            boots += d[idx].mean(1)
        boots /= len(per_seed)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"group": key, "queries_per_seed": int(round(len(g) / len(per_seed))), "diff_MRR": point,
                     "ci95_low": float(lo), "ci95_high": float(hi),
                     "share_A_better": float((g.rr_A > g.rr_B).mean()),
                     "share_B_better": float((g.rr_A < g.rr_B).mean())})
    return pd.DataFrame(rows)


def robustness(project, names):
    full, _ = ex.summarise(project, names, "full")
    strict, _ = ex.summarise(project, names, "strict")
    cols = ["model", "seeds", "test_micro_MRR", "test_macro_MRR", "test_micro_H@10"]
    if strict.empty:
        return full[cols].assign(note="strict runs not available yet")
    return full[cols].merge(strict[cols], on="model", how="left", suffixes=("_full", "_strict"))


def tuning_table(project, name):
    rows = []
    keys = sorted(ex.GRIDS[name])
    for r in ex.load_runs(project, name, "tune"):
        rows.append({**{k: r["cfg"][k] for k in keys}, "valid_micro_MRR": r["valid"]["micro"]["MRR"],
                     "valid_macro_MRR": r["valid"]["macro"]["MRR"], "best_epoch": r["stats"]["best_epoch"],
                     "epochs_run": r["stats"].get("epochs_run"), "train_s": r["stats"]["train_seconds"]})
    df = pd.DataFrame(rows)
    return df.sort_values("valid_micro_MRR", ascending=False) if len(df) else df


def grid_boundary(project):
    """For each tuned model: selected value per hyper-parameter and whether it is a grid extreme."""
    rows = []
    for name, g in ex.GRIDS.items():
        try:
            best, _ = ex.select(project, name)
        except AssertionError:
            continue
        for k, vals in g.items():
            if len(vals) < 2:
                continue
            v = best[k]
            rows.append({"model": name, "param": k, "grid": vals, "selected": v,
                         "at_edge": "max" if v == max(vals) else "min" if v == min(vals) else "interior"})
    return pd.DataFrame(rows)


def experiment_log(project):
    rows = []
    for r in ex.load_runs(project):
        st = r.get("stats", {})
        rows.append({"run_id": r["run_id"], "model": r["model"], "phase": r["phase"], "seed": r["seed"],
                     "variant": r["variant"], "cfg_id": r["cfg_id"], "cfg": json.dumps(r["cfg"], sort_keys=True),
                     "n_params": r["n_params"], "valid_micro_MRR": r["valid"]["micro"]["MRR"],
                     "test_micro_MRR": r["test"]["micro"]["MRR"] if r.get("test") else None,
                     "best_epoch": st.get("best_epoch"), "epochs_run": st.get("epochs_run"),
                     "train_s": st.get("train_seconds"), "eval_s": r.get("eval_seconds"),
                     "peak_gpu_MB": st.get("peak_gpu_mem_MB"), "gpu": r.get("env", {}).get("gpu"),
                     "torch": r.get("env", {}).get("torch"), "src": json.dumps(r.get("env", {}).get("src")),
                     "started_utc": r.get("started_utc"), "finished_utc": r.get("finished_utc")})
    return pd.DataFrame(rows).sort_values(["phase", "model", "variant", "seed", "cfg_id"])


def failed_runs(project):
    p = f"{project}/artifacts/metrics/runs/runs_failed.jsonl"
    if not os.path.exists(p):
        return pd.DataFrame(columns=["run_id", "utc", "error"])
    rows = [json.loads(line) for line in open(p) if line.strip()]
    return pd.DataFrame([{"run_id": r["run_id"], "utc": r["utc"], "error": r["error"][:200]} for r in rows])
