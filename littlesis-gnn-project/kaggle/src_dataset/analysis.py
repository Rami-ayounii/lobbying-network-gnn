"""Phase 6: error analysis, degree buckets, spot checks and top-k predictions (CPU is enough).

Definitions (fixed before looking at the Phase 6 numbers):
* Train degree of an entity = number of training facts (targets + context) it appears in.
* Query entity = the known side of a question (head for a tail question, tail for a head question);
  answer entity = the hidden side. Buckets: 1, 2-3, 4-7, 8-15, 16-31, 32+.
* "Hard" question = every model ranks the true answer worse than 100.
* Spot checks: seed 0, `full` split; R-GCN-vs-DistMult disagreements (one ranks the answer in its
  top 3, the other at 50 or worse), shown with their LACK provenance (source URL, corpus, dates).
  Predictions that are not in LACK are NOT counted as errors or successes — they are candidates
  that would need manual verification.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

import compare as cp
import experiments as ex
import models

__version__ = "2026-11-22a"

EDGES = [1, 2, 4, 8, 16, 32, np.inf]
LABELS = ["1", "2-3", "4-7", "8-15", "16-31", "32+"]


def degree(d):
    return np.bincount(np.concatenate([d.train_all[:, 0], d.train_all[:, 2]]), minlength=d.n_ent)


def bucket(x):
    return pd.Categorical(pd.cut(x, EDGES, right=False, labels=LABELS), categories=LABELS, ordered=True)


def add_degree(df, d):
    deg = degree(d)
    tailq = (df.direction == "tail").to_numpy()
    q = np.where(tailq, df["head"], df["tail"])
    a = np.where(tailq, df["tail"], df["head"])
    df = df.copy()
    df["q_degree"], df["a_degree"] = deg[q], deg[a]
    df["q_bucket"], df["a_bucket"] = bucket(df.q_degree), bucket(df.a_degree)
    return df


def per_bucket_mrr(project, names, by="q_bucket", variant="full"):
    """Test MRR per degree bucket: mean ± std over seeds, plus questions per seed."""
    rows = []
    for name in names:
        for s, rec in cp.finals(project, name, variant).items():
            d = ex.get_data(project, s, variant)
            r = add_degree(cp.load_ranks(project, rec["run_id"]), d)
            g = r.groupby(by, observed=False)
            for b, gg in g:
                rows.append({"model": name, "seed": s, "bucket": b, "n": len(gg),
                             "MRR": float((1 / gg["rank"]).mean()) if len(gg) else np.nan,
                             "H@10": float((gg["rank"] <= 10).mean()) if len(gg) else np.nan})
    df = pd.DataFrame(rows)
    out = df.groupby(["model", "bucket"], observed=True).agg(MRR_mean=("MRR", "mean"), MRR_std=("MRR", "std"),
                                                            H10_mean=("H@10", "mean"), questions_per_seed=("n", "mean"))
    return out.reset_index()


def paired_with_degree(project, a, b, variant="full"):
    pr = cp.paired_ranks(project, a, b, variant)
    parts = [add_degree(g, ex.get_data(project, s, variant)) for s, g in pr.groupby("seed")]
    return pd.concat(parts, ignore_index=True)


def hard_questions(project, names, rel_names, variant="full", seed=0, threshold=100):
    """Per relation: share of test questions every model ranks worse than `threshold`."""
    fin = {n: cp.finals(project, n, variant)[seed] for n in names}
    base = None
    for n, rec in fin.items():
        r = cp.load_ranks(project, rec["run_id"])[cp.KEY + ["rank"]].rename(columns={"rank": n})
        base = r if base is None else base.merge(r, on=cp.KEY, validate="one_to_one")
    base = add_degree(base, ex.get_data(project, seed, variant))
    base["best_rank"] = base[names].min(1)
    base["hard"] = base.best_rank > threshold
    base["relation"] = base.rel.map(lambda i: rel_names[int(i)])
    summ = base.groupby("relation").agg(questions=("hard", "size"), share_hard=("hard", "mean"),
                                        median_best_rank=("best_rank", "median"),
                                        median_q_degree=("q_degree", "median"))
    by_deg = base.groupby("q_bucket", observed=True).agg(questions=("hard", "size"), share_hard=("hard", "mean"))
    return base, summ.sort_values("share_hard", ascending=False), by_deg


def provenance(project):
    """fact_id -> head/rel/tail ids and the evidence rows (source URL, corpus, dates)."""
    edges = pd.read_parquet(f"{project}/data/processed/asserted_edges.parquet")
    ev = pd.read_parquet(f"{project}/data/processed/evidence.parquet")
    cols = [c for c in ["fact_id", "corpus", "source_url", "since", "until", "description"] if c in ev.columns]
    return edges[["fact_id", "head_id", "rel_id", "tail_id"]], ev[cols]


def spot_checks(project, a="rgcn", b="distmult", seed=0, n=6, good=3, bad=50, rng_seed=0):
    nodes = pd.read_parquet(f"{project}/data/processed/nodes.parquet").set_index("entity_id")
    d = ex.get_data(project, seed, "full")
    pr = paired_with_degree(project, a, b)
    pr = pr[pr.seed == seed]
    a_wins = pr[(pr.rank_A <= good) & (pr.rank_B >= bad)]
    b_wins = pr[(pr.rank_B <= good) & (pr.rank_A >= bad)]
    pick = pd.concat([a_wins.sample(min(n, len(a_wins)), random_state=rng_seed).assign(case=f"{a} right, {b} wrong"),
                      b_wins.sample(min(n, len(b_wins)), random_state=rng_seed).assign(case=f"{b} right, {a} wrong")])
    edges, ev = provenance(project)
    pick = pick.merge(edges, left_on=["head", "rel", "tail"], right_on=["head_id", "rel_id", "tail_id"], how="left")
    ev1 = ev.groupby("fact_id").agg(lambda s: " | ".join(sorted({str(x) for x in s if pd.notna(x)}))[:300]).reset_index()
    pick = pick.merge(ev1, on="fact_id", how="left")
    pick["relation"] = pick.rel.map(lambda i: d.rel_names[int(i)])
    pick["head_label"] = pick["head"].map(nodes.label)
    pick["tail_label"] = pick["tail"].map(nodes.label)
    pick["head_iri"] = pick["head"].map(nodes.iri)
    pick["tail_iri"] = pick["tail"].map(nodes.iri)
    keep = ["case", "direction", "head_label", "relation", "tail_label", "rank_A", "rank_B", "q_degree", "a_degree",
            "corpus", "source_url", "since", "until", "head_iri", "tail_iri", "fact_id"]
    counts = {"a_wins": len(a_wins), "b_wins": len(b_wins), "questions": len(pr)}
    return pick[[c for c in keep if c in pick.columns]], counts


def load_model(project, rec, d, device):
    m = models.build(rec["model"], d, rec["cfg"], device)
    ck = torch.load(f"{project}/artifacts/checkpoints/{rec['run_id']}.pt", map_location=device, weights_only=True)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    m.prepare_eval(d)
    return m


@torch.no_grad()
def top_k(model, d, project, queries, k=5):
    """queries: list of (direction, query_entity, rel_id, heldout_answer). Lists top-k candidates
    with a status: held-out answer / already in LACK / not in LACK (unverified candidate)."""
    nodes = pd.read_parquet(f"{project}/data/processed/nodes.parquet").set_index("entity_id")
    rows = []
    for direction, q, r, ans in queries:
        dev = next(model.parameters()).device
        s = model.score(direction, torch.tensor([q], device=dev), torch.tensor([r], device=dev))[0].float().cpu()
        cand = torch.as_tensor(d.cand_tail[r] if direction == "tail" else d.cand_head[r])
        s[~cand] = -float("inf")
        s[q] = -float("inf")
        kn = d.tails_of.get((q, r)) if direction == "tail" else d.heads_of.get((r, q))
        known = set() if kn is None else set(kn.tolist())
        for pos, e in enumerate(torch.topk(s, k).indices.tolist(), 1):
            status = "held-out answer" if e == ans else "already in LACK" if e in known else "not in LACK (unverified)"
            rows.append({"question": f"({nodes.label[q]}, {d.rel_names[r]}, ?)" if direction == "tail"
                         else f"(?, {d.rel_names[r]}, {nodes.label[q]})", "position": pos,
                         "candidate": nodes.label[e], "status": status, "candidate_iri": nodes.iri[e]})
    return pd.DataFrame(rows)
