"""CPU test of src/compare.py on a synthetic project (2 seeds x {full, strict})."""
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import compare as cp  # noqa: E402
import experiments as ex  # noqa: E402
import split_data as sd  # noqa: E402
from test_phase4 import make_project, sha  # noqa: E402


def main():
    torch.set_num_threads(4)
    dev = torch.device("cpu")
    root = tempfile.mkdtemp()
    try:
        e = make_project(root)
        man_p = f"{root}/data/processed/PREPARATION_MANIFEST.json"
        man = json.load(open(man_p))
        for s in (0, 1):
            for v in ("full", "strict"):
                rel = f"data/splits/seed_{s}_{v}.parquet"
                split, _ = sd.assign_splits(e, e.is_target, f"pair_{v}", s)
                pd.DataFrame({"fact_id": e.fact_id, "split": split.values}).to_parquet(f"{root}/{rel}", index=False)
                man["outputs"][rel] = {"sha256": sha(f"{root}/{rel}")}
        json.dump(man, open(man_p, "w"))

        fast = {"max_epochs": 20, "eval_every": 10, "patience": 2, "lr": 1e-2, "dropout": 0.1}
        cfgs = {"popularity": {}, "distmult": {**ex.BASE["distmult"], **fast, "n3": 0.0},
                "transe": {**ex.BASE["transe"], **fast, "p": 2},
                "rgcn": {**ex.BASE["rgcn"], **fast, "layers": 1, "batch": 256}}
        cfgs["gcn"] = cfgs["rgcn"]
        for v in ("full", "strict"):
            for s in (0, 1):
                for name, cfg in cfgs.items():
                    ex.run(root, name, cfg, s, v, "final", dev, log=lambda *a: None, save_artifacts=True)

        best, scores = cp.best_baseline(root)
        assert best in cp.BASELINES and best == max(scores, key=scores.get)
        ps = cp.paired_seeds(root, "rgcn", best)
        assert ps["seeds"] == 2 and len(ps["per_seed_diff"]) == 2
        assert abs(ps["diff_mean"] - (ps["A_mean"] - ps["B_mean"])) < 1e-9

        pr = cp.paired_ranks(root, "rgcn", "distmult")
        boot = cp.bootstrap_diff(pr, n_boot=200)
        # point estimate must equal the difference of seed-mean micro MRRs from the run records
        assert abs(boot.diff_MRR[0] - cp.paired_seeds(root, "rgcn", "distmult")["diff_mean"]) < 1e-6
        assert boot.ci95_low[0] <= boot.diff_MRR[0] <= boot.ci95_high[0]
        by_rel = cp.bootstrap_diff(pr, n_boot=100, by="rel")
        assert set(by_rel.group) == set(pr.rel.unique())

        assert np.allclose(cp.holm([0.01, 0.04]), [0.02, 0.04])
        assert np.allclose(cp.holm([0.04, 0.01]), [0.04, 0.02])

        rob = cp.robustness(root, list(cfgs))
        assert "test_micro_MRR_strict" in rob.columns and len(rob) == 5
        log = cp.experiment_log(root)
        assert len(log) == 20 and log.test_micro_MRR.notna().all()
        assert cp.grid_boundary(root).empty          # no complete tuning grids in this project
        assert cp.failed_runs(root).empty
        print(rob.to_string(index=False))
        print(boot.round(4).to_string(index=False))
        print("all compare tests passed")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
