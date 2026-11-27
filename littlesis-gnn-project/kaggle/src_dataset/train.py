"""Phase 4: one training loop for all learned models (1-N scoring + cross-entropy).

Supervision = every training fact (targets + context), as a tail query (h, r) -> t and a head
query (r, t) -> h; symmetric relations also contribute the reversed fact. Each batch holds one
query direction. Early stopping on validation filtered micro-MRR (target relations only),
evaluated every `eval_every` epochs; the best state is restored before returning.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

import evaluate as ev

__version__ = "2026-11-19a"


def _queries(data):
    tr = data.train_all
    g = data.train_group
    sym = np.isin(tr[:, 1], list(data.symmetric))
    tr_all = np.concatenate([tr, tr[sym][:, [2, 1, 0]]])
    g_all = np.concatenate([g, g[sym]])
    tail = {"q": tr_all[:, 0], "r": tr_all[:, 1], "a": tr_all[:, 2], "g": g_all}
    head = {"q": tr_all[:, 2], "r": tr_all[:, 1], "a": tr_all[:, 0], "g": g_all}
    return tail, head


def fit(model, data, cfg: dict, device, log=print, seed: int = 0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    tail, head = _queries(data)
    bs, max_ep = cfg["batch"], cfg["max_epochs"]
    best, best_state, best_ep, bad, hist = -1.0, None, 0, 0, []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for ep in range(1, max_ep + 1):
        model.train()
        batches = []
        for name, Q in (("tail", tail), ("head", head)):
            perm = rng.permutation(len(Q["q"]))
            batches += [(name, perm[i:i + bs]) for i in range(0, len(perm), bs)]
        order = rng.permutation(len(batches))
        tot, n = 0.0, 0
        for bi in order:
            direction, idx = batches[bi]
            Q = tail if direction == "tail" else head
            q = torch.as_tensor(Q["q"][idx], device=device)
            r = torch.as_tensor(Q["r"][idx], device=device)
            a = torch.as_tensor(Q["a"][idx], device=device)
            model.prepare_step(torch.as_tensor(np.unique(Q["g"][idx]), device=device))
            scores = model.score(direction, q, r)
            loss = F.cross_entropy(scores, a, label_smoothing=cfg.get("label_smoothing", 0.0)) + model.reg(q, r, a)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.get("clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            opt.step()
            tot += float(loss) * len(idx)
            n += len(idx)
        if ep % cfg["eval_every"] == 0 or ep == max_ep:
            res = ev.metrics(ev.rank(model, data, data.valid, device))
            mrr = res["micro"]["MRR"]
            hist.append({"epoch": ep, "loss": tot / n, "valid_micro_MRR": mrr,
                         "valid_macro_MRR": res["macro"]["MRR"], "elapsed_s": round(time.time() - t0, 1)})
            log(f"  ep {ep:4d} loss {tot / n:.4f} valid MRR {mrr:.4f} (macro {res['macro']['MRR']:.4f}) "
                f"[{time.time() - t0:.0f}s]")
            if mrr > best + 1e-4:
                best, best_ep, bad = mrr, ep, 0
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    log(f"  early stop at epoch {ep} (best {best_ep})")
                    break
    model.load_state_dict(best_state)
    stats = {"best_epoch": best_ep, "best_valid_micro_MRR": best, "epochs_run": ep,
             "train_seconds": round(time.time() - t0, 1),
             "peak_gpu_mem_MB": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device.type == "cuda" else None}
    return stats, hist
