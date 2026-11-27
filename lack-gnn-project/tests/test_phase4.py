"""End-to-end CPU test of Phase 4 code on a synthetic project with Phase-2-shaped artifacts.
Run with a Python that has torch + torch_geometric + pandas + pyarrow.
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import evaluate as ev  # noqa: E402
import experiments as ex  # noqa: E402
import lp_data  # noqa: E402
import split_data as sd  # noqa: E402


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def make_project(root, n_p=300, n_c=80, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(f"{root}/data/processed")
    os.makedirs(f"{root}/data/splits")
    ents = [("P", i) for i in range(n_p)] + [("C", i) for i in range(n_c)]
    nodes = pd.DataFrame({"entity_id": range(len(ents)), "iri": [f"e:{k}{i}" for k, i in ents],
                          "etype": ["Person" if k == "P" else "Collective" for k, _ in ents]})
    nodes.loc[5, "etype"] = "Both"
    comm_p = rng.integers(0, 8, n_p)           # communities make links predictable
    comm_c = np.arange(n_c) % 8
    rels = ["memberOf", "employedBy", "hasPartner", "associatedWith", "founded"]
    facts = set()
    for p in range(n_p):
        orgs = np.flatnonzero(comm_c == comm_p[p])
        for o in rng.choice(orgs, size=3, replace=False):
            facts.add((p, "memberOf", n_p + o))
        facts.add((p, "employedBy", n_p + rng.choice(orgs)))
        if rng.random() < 0.1:
            facts.add((p, "associatedWith", n_p + rng.choice(orgs)))
    for c in range(n_c):
        same = [x for x in np.flatnonzero(comm_c == comm_c[c]) if x != c]
        for o in rng.choice(same, size=2, replace=False):
            a, b = sorted((n_p + c, n_p + o))
            facts.add((a, "hasPartner", b))
    facts.add((0, "founded", n_p))
    facts.add((n_p + 1, "memberOf", n_p + 2))     # collective as memberOf subject (like real data)
    facts = sorted(facts)
    rel2id = {r: i for i, r in enumerate(["memberOf", "employedBy", "hasPartner", "associatedWith", "founded"])}
    e = pd.DataFrame(facts, columns=["head_id", "relation", "tail_id"])
    e.insert(0, "fact_id", range(len(e)))
    e["rel_id"] = e.relation.map(rel2id)
    e["head_iri"] = e.head_id.map(nodes.iri.get)
    e["tail_iri"] = e.tail_id.map(nodes.iri.get)
    e["self_loop"] = False
    e["is_target"] = e.relation.isin(["memberOf", "employedBy", "hasPartner"])
    alias = {i: i for i in range(len(nodes))}
    alias[n_p + 9] = n_p + 8                      # one alias pair
    e["pair_full"] = [sd.pair_key(str(alias[h]), str(alias[t])) for h, t in zip(e.head_id, e.tail_id)]
    e["pair_strict"] = e["pair_full"]
    P = f"{root}/data/processed"
    nodes.to_parquet(f"{P}/nodes.parquet", index=False)
    e.to_parquet(f"{P}/asserted_edges.parquet", index=False)
    inf = pd.DataFrame({"head_iri": [nodes.iri[1]], "relation": ["employedBy"], "tail_iri": [nodes.iri[n_p + 3]]})
    inf.to_parquet(f"{P}/inferred_edges_canonical.parquet", index=False)
    json.dump({"relations": [{"rel_id": i, "relation": r, "role": "target" if r in ("memberOf", "employedBy", "hasPartner") else "context"}
                             for r, i in rel2id.items()]}, open(f"{P}/relation_mapping.json", "w"))
    split, _ = sd.assign_splits(e, e.is_target, "pair_full", 0)
    pd.DataFrame({"fact_id": e.fact_id, "split": split.values}).to_parquet(f"{root}/data/splits/seed_0_full.parquet", index=False)
    outs = {}
    for rel in ["data/processed/nodes.parquet", "data/processed/asserted_edges.parquet",
                "data/processed/inferred_edges_canonical.parquet", "data/splits/seed_0_full.parquet"]:
        outs[rel] = {"sha256": sha(f"{root}/{rel}")}
    json.dump({"outputs": outs}, open(f"{P}/PREPARATION_MANIFEST.json", "w"))
    return e


def main():
    torch.set_num_threads(4)
    dev = torch.device("cpu")
    root = tempfile.mkdtemp()
    try:
        make_project(root)
        d = lp_data.load(root, 0, "full")
        print("data info:", {k: d.info[k] for k in ["train_facts_all", "valid_facts", "test_facts",
                                                   "test_true_answers_outside_type_mask"]})
        assert d.info["allowed_types"]["memberOf/head"] == ["Collective", "Person"] or \
            d.info["allowed_types"]["memberOf/head"] == ["Person"]
        # symmetric reversal is known for filtering
        hp = d.train_all[d.train_all[:, 1] == 2][0]
        assert hp[0] in d.tails_of[(hp[2], 2)]
        # inferred triple is in the filter set
        assert 300 + 3 in d.tails_of[(1, 1)]

        fast = {"max_epochs": 40, "eval_every": 10, "patience": 3}
        res = {}
        res["popularity"] = ex.run(root, "popularity", {}, 0, "full", "final", dev, save_artifacts=True)
        for name in ["distmult", "transe", "rgcn", "gcn"]:
            base = ex.BASE[name]
            cfg = {**base, **fast, "lr": 1e-2, "dropout": 0.1}
            if name == "distmult":
                cfg["n3"] = 1e-3
            if name == "transe":
                cfg["p"] = 2
            if name in ("rgcn", "gcn"):
                cfg.update(layers=2, batch=256)
            res[name] = ex.run(root, name, cfg, 0, "full", "final", dev, save_artifacts=True)
        n_cand = d.info["mean_candidates_tail_targets"]
        for k, r in res.items():
            m = r["test"]["micro"]
            print(f"{k:10s} test MRR {m['MRR']:.3f} H@10 {m['H@10']:.3f} params {r['n_params']}")
            assert 0 < m["MRR"] <= 1 and 0 <= m["H@1"] <= m["H@3"] <= m["H@10"] <= 1
        for k in ["distmult", "rgcn"]:
            assert res[k]["test"]["micro"]["MRR"] > 3 / n_cand, f"{k} not better than random"
        # resume: second call must reuse the record
        again = ex.run(root, "popularity", {}, 0, "full", "final", dev)
        assert again["run_id"] == res["popularity"]["run_id"]
        assert os.path.exists(f"{root}/artifacts/checkpoints/{res['rgcn']['run_id']}.pt")

        # popularity with ties: constant scores must give mean rank ~ (n+1)/2, not 1
        class Const(torch.nn.Module):
            def prepare_eval(self, data): pass
            def score(self, direction, q, r): return torch.zeros(len(q), data_n)
        data_n = d.n_ent
        rk = ev.rank(Const(), d, d.test, dev)
        assert rk["rank"].min() > 1, "ties must not give rank 1"

        # overfit sanity: tiny subset must be memorised
        sub = lp_data.subset_for_overfit(d, 60)
        from train import fit
        import models
        for name in ["distmult", "rgcn"]:
            cfg = {**ex.BASE[name], "lr": 1e-2, "dropout": 0.0, "max_epochs": 300, "eval_every": 50,
                   "patience": 10, "batch": 32, "layers": 1}
            m = models.build(name, sub, cfg, dev)
            stats, _ = fit(m, sub, cfg, dev, log=lambda *a: None)
            mrr = ev.metrics(ev.rank(m, sub, sub.valid, dev))["micro"]["MRR"]
            print(f"overfit {name}: MRR {mrr:.3f}")
            assert mrr > 0.8, f"{name} failed to overfit ({mrr:.3f})"

        summ, per_rel = ex.summarise(root, ["popularity", "distmult", "transe", "rgcn", "gcn"])
        assert len(summ) == 5 and set(per_rel.relation) == {"memberOf", "employedBy", "hasPartner"}
        print(summ[["model", "test_micro_MRR", "test_macro_MRR"]].to_string(index=False))
        # selection requires a complete grid
        try:
            ex.select(root, "distmult")
            raise AssertionError("select should fail on incomplete grid")
        except AssertionError as e:
            assert "tuning runs complete" in str(e)
        # TransE L2 via matmul expansion must equal cdist, and p=1 must be rejected
        import models as M
        te = M.TransE(50, 3, dim=16, p=2).eval()
        q = torch.tensor([0, 4, 7]); r = torch.tensor([0, 2, 1])
        ref = -torch.cdist(te.E.weight[q] + te.R(r), te.E.weight)
        assert torch.allclose(te.score("tail", q, r), ref, atol=1e-4)
        try:
            M.TransE(5, 1, p=1)
            raise AssertionError("p=1 should be rejected")
        except ValueError:
            pass
        print("all phase-4 tests passed")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
