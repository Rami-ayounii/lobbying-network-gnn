# Lobbying network GNN

Do relational graph neural networks help predict missing relationships in networks of political and
corporate influence? This repository holds the code for two studies that test the same question with
the same protocol:

| Study | Data | Status | Where it runs |
|---|---|---|---|
| [`littlesis-gnn-project/`](littlesis-gnn-project/) (main) | LittleSis, a fossil-fuel influence subgraph | in progress | Kaggle (T4 GPU) |
| [`lack-gnn-project/`](lack-gnn-project/) (first study) | LACK Knowledge Graph v1.1 (climate-policy lobbying) | complete | Google Colab |

## The question

Link prediction: hide some documented relationships, train models on the rest, and test whether
they recover the hidden ones. Five models are compared under identical conditions:

* **Popularity**: no learning; guesses whoever fills that slot most often.
* **DistMult** and **TransE**: standard knowledge-graph embedding models.
* **R-GCN**: a relational graph convolutional network (one weight set per relation type) with a DistMult decoder.
* **Untyped GCN**: R-GCN with relation types switched off, to test whether relation types matter.

## Protocol (identical in both studies)

* Leakage-safe splits: all facts between the same pair of actors (including possible duplicates)
  stay on one side; hidden facts never appear in the training graph; checks are asserted on every load.
* Filtered ranking with type-constrained candidates; ties count half. Metrics: MRR and Hits@1/3/10,
  micro and macro averaged.
* Tuning on seed-0 validation only; the selected setting runs on 5 seeds; test is used only then.
* Paired seed-level tests (Holm-corrected), query-level bootstrap confidence intervals, and a
  pre-registered robustness variant.
* Every run is saved as a JSON record, so interrupted sessions resume without losing work.

## Layout

```
littlesis-gnn-project/
  docs/SUBSET_RULE.md     the pre-registered subset rule (fixed before any model ran)
  RUNBOOK.md              how to run every step on Kaggle
  src/                    data loading, models, training, evaluation, statistics, analysis
  notebooks_src/          notebooks as plain .py (percent format), one per step
  kaggle/<step>/          the generated notebook + Kaggle settings for each step
  tools/py2nb.py          converts notebooks_src/*.py into .ipynb
lack-gnn-project/
  src/, notebooks_src/, notebooks/, tests/, tools/
```

Tests (`lack-gnn-project/tests/`) run the whole pipeline end to end on synthetic graphs.

## Data and attribution

No dataset is stored in this repository; the notebooks download the data.

* **LittleSis** (littlesis.org), bulk data, licensed **CC BY-SA 4.0**. The subset is anchored on entities
  tagged by the Corporate Mapping Project (University of Victoria, CCPA, Parkland Institute) and on
  `fracking` / `fossil-fuel-industry` tags.
* **LACK Knowledge Graph v1.1**, ClimateSense project (climatesense-project.eu/lack), treated as
  **CC BY-NC 4.0** (the stricter of the licences shown on the project site).

A link in either dataset is a documented relationship, not evidence of wrongdoing or influence;
missing links are not necessarily false.

## Copyright

Code © the author. No open-source licence is granted at this time: you may read the code, but not
reuse or redistribute it without permission.
