# LittleSis GNN study: how to run every step yourself

All notebooks are **private** on the Kaggle account `ramiayouni`. Each one reads the outputs of
earlier notebooks automatically, so they must run **in this order**, one after another (wait
until each shows "complete" before starting the next).

| # | Notebook (Kaggle) | Hardware | Time (estimate) | Needs |
|---|---|---|---|---|
| 01 | `littlesis-gnn-01-download-audit` | CPU + internet | 2 min | done |
| 02 | `littlesis-gnn-02-subset-options` | CPU | 2 min | done |
| 03 | `littlesis-gnn-03-prepare` | CPU | 3 min | done |
| 04 | `littlesis-gnn-04-baselines` | T4 GPU | about 1 h | 03 |
| 05 | `littlesis-gnn-05-rgcn` | T4 GPU | 1.5 to 2 h | 03, 04 |
| 06a | `littlesis-gnn-06a-core2-robustness` | T4 GPU | 1.5 to 3 h | 03, 05 |
| 06b | `littlesis-gnn-06b-exploratory-tuning` | T4 GPU | about 2 h | 03, 05 (OPTIONAL) |
| 06 | `littlesis-gnn-06-model-comparison` | CPU | 5 min | 03, 05, 06a |
| 07 | `littlesis-gnn-07-results-analysis` | CPU | 5 to 10 min | 03, 05 |

06b is optional and exploratory. 06 and 07 can run in either order once their inputs exist.

## Way 1: from this PC with the Kaggle command line (recommended)

Open a terminal in `D:\Projects\GNN\littlesis-gnn-project` and, for each step in order:

```
kaggle kernels push -p kaggle/05_rgcn
kaggle kernels status ramiayouni/littlesis-gnn-05-rgcn
```

Repeat the status command until it says `COMPLETE` (or `ERROR`). Then download the results:

```
kaggle kernels output ramiayouni/littlesis-gnn-05-rgcn -p results/05
```

Folder names for each step: `kaggle/04_baselines`, `kaggle/05_rgcn`, `kaggle/06a_core2_robustness`,
`kaggle/06b_exploratory_tuning`, `kaggle/06_model_comparison`, `kaggle/07_results_analysis`.

Check the logged-in account first with `kaggle config view` (it must say `ramiayouni`).

## Way 2: on the Kaggle website

1. Go to https://www.kaggle.com/code and open the notebook (for example `LittleSis GNN 05 RGCN`).
2. Click **Edit**. On the right, check: **Accelerator = GPU T4** (for 04, 05, 06a, 06b) and
   **Internet = on** (for 04, 05, 06a, 06b, 07). The inputs are already attached.
3. Click **Save Version**, then **Save & Run All (Commit)**. You can close the browser; it runs on Kaggle.
4. When it finishes, the outputs appear in the notebook's **Output** tab.

## What success looks like

* The last cell prints a results table and there is no red error.
* 04 prints "Overfit DistMult ... MRR" above 0.8; 05 prints "OK: no validation/test entity pair
  appears in the message graph" and an R-GCN overfit MRR above 0.5.
* Results files: 04/05 `core3/artifacts/metrics/*.csv`; 06a `core2/artifacts/metrics/*_core2.csv`;
  06 `comparison/*.csv`; 07 `analysis/*.csv` and figures.

## If something fails

* **"stale ... .py"**: the code dataset `ramiayouni/littlesis-gnn-src` is out of date. From the project
  folder: `kaggle datasets version -p kaggle/src_dataset -m "update"` (after copying `src/*.py` into
  `kaggle/src_dataset/`), wait a minute, run again.
* **"missing input: ..."**: an earlier notebook has not finished successfully. Run that one first.
* **"GPU not enabled"**: set Accelerator to GPU T4 (way 2) or check `enable_gpu` in kernel-metadata.json.
* **GPU quota used up**: Kaggle gives about 30 GPU hours per week; wait for the weekly reset
  (shown on https://www.kaggle.com/settings under Quotas).
* A notebook that stops part-way restarts from the beginning when re-run (each run starts with an
  empty working folder). Nothing earlier in the chain is affected.

## Rules that must not change

* The subset rule in `docs/SUBSET_RULE.md` (3-core main, 2-core robustness) is fixed.
* Do not edit tuning grids, metrics or splits after seeing results. 06b is the only extra tuning,
  and it is reported separately as exploratory.
* Data licence: LittleSis, CC BY-SA 4.0. Credit LittleSis.org in the report and presentation.
