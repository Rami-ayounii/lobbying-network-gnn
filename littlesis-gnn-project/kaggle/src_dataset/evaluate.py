"""Phase 4: filtered, type-constrained ranking evaluation shared by all models.

For each held-out target fact (h, r, t) two queries are ranked: tail (h, r, ?) and head (?, r, t).
Candidates = data.cand_tail[r] / data.cand_head[r]; the true answer is always kept.
Filtered setting: every other known true triple (asserted in any split, or canonical inferred,
both orientations for symmetric relations) is removed from the candidates.
Ties are counted as half (rank = 1 + #greater + #equal / 2), so constant or tied scores cannot
inflate results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

__version__ = "2026-11-19a"

HITS = (1, 3, 10)


@torch.no_grad()
def rank(model, data, facts: np.ndarray, device, batch: int = 512, check_filter: bool = False) -> pd.DataFrame:
    was_training = getattr(model, "training", False)
    model.eval()
    model.prepare_eval(data)
    ct = torch.as_tensor(data.cand_tail, device=device)
    ch = torch.as_tensor(data.cand_head, device=device)
    out = []
    for direction in ("tail", "head"):
        for s in range(0, len(facts), batch):
            f = facts[s:s + batch]
            h, r, t = f[:, 0], f[:, 1], f[:, 2]
            q, ans = (h, t) if direction == "tail" else (t, h)
            qt = torch.as_tensor(q, device=device)
            rt = torch.as_tensor(r, device=device)
            at = torch.as_tensor(ans, device=device)
            scores = model.score(direction, qt, rt).float()
            ar = torch.arange(len(f), device=device)
            true_s = scores[ar, at].clone()
            sc = scores.clone()
            sc[~(ct[rt] if direction == "tail" else ch[rt])] = -float("inf")
            rows, cols = [], []
            for i, (qq, rr) in enumerate(zip(q, r)):
                k = data.tails_of.get((qq, rr)) if direction == "tail" else data.heads_of.get((rr, qq))
                if k is not None:
                    rows.append(np.full(len(k), i))
                    cols.append(k)
            if rows:
                sc[torch.as_tensor(np.concatenate(rows), device=device),
                   torch.as_tensor(np.concatenate(cols), device=device)] = -float("inf")
            sc[ar, at] = true_s
            if check_filter:
                assert torch.isfinite(true_s).all(), "non-finite score for a true answer"
                for i in range(min(len(f), 64)):
                    k = data.tails_of.get((q[i], r[i])) if direction == "tail" else data.heads_of.get((r[i], q[i]))
                    others = [x for x in (k if k is not None else []) if x != ans[i]]
                    assert not torch.isfinite(sc[i, others]).any(), "a known positive survived filtering"
            greater = (sc > true_s[:, None]).sum(1)
            equal = (sc == true_s[:, None]).sum(1) - 1
            rk = 1 + greater.double() + equal.double() / 2
            ncand = torch.isfinite(sc).sum(1)
            out.append(pd.DataFrame({"head": h, "rel": r, "tail": t, "direction": direction,
                                     "rank": rk.cpu().numpy(), "n_candidates": ncand.cpu().numpy()}))
    if was_training:
        model.train()
    return pd.concat(out, ignore_index=True)


def metrics(ranks: pd.DataFrame, rel_names=None) -> dict:
    def summ(df):
        rr = 1.0 / df["rank"].to_numpy()
        d = {"MRR": float(rr.mean()), "n_queries": int(len(df))}
        for k in HITS:
            d[f"H@{k}"] = float((df["rank"].to_numpy() <= k).mean())
        return d
    per_rel = {int(r): summ(g) for r, g in ranks.groupby("rel")}
    res = {"micro": summ(ranks),
           "macro": {m: float(np.mean([v[m] for v in per_rel.values()])) for m in ["MRR"] + [f"H@{k}" for k in HITS]},
           "per_direction": {d: summ(g) for d, g in ranks.groupby("direction")},
           "per_relation": {(rel_names[r] if rel_names else r): v for r, v in per_rel.items()}}
    return res


def flat(res: dict, prefix: str = "") -> dict:
    out = {f"{prefix}micro_{k}": v for k, v in res["micro"].items() if k != "n_queries"}
    out.update({f"{prefix}macro_{k}": v for k, v in res["macro"].items()})
    return out
