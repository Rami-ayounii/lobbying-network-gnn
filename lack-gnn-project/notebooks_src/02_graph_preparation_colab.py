# %% [markdown]
# # 02 — Graph extraction, ID mappings and leakage-safe splits (Phase 2, Google Colab)
#
# **Run:** CPU runtime, Runtime → Run all, allow Drive access. ~5 min.
#
# Inputs: the unchanged raw `KG.zip` + `lack-ontology.ttl` (checksums verified against
# `data/raw/MANIFEST.json`). Outputs go to `data/processed/` and `data/splits/`.
#
# **Pre-registered design (fixed before any model is trained or evaluated):**
# * Asserted facts = relation triples with ≥1 `rdf:Statement` record (validated in Phase 1).
# * Canonical orientation: each predicate maps to whichever of {p, inverse(p)} has more asserted
#   facts (so `hasMember(c,p)` → `memberOf(p,c)`); symmetric predicates get a sorted orientation.
# * Evidence records are grouped under their canonical fact and are **provenance only — never
#   model features** (`dcterms:description` literally states the fact).
# * Target relations: specific (non-`associatedWith`) relations with ≥ 500 unique canonical facts,
#   excluding self-loops. Everything else is *context*: usable as training message-passing edges,
#   never scored.
# * Splits: group = unordered pair of alias components of the two endpoints; groups stratified by
#   their rarest target relation; 80/10/10 by target-fact count; context-only groups → train;
#   held-out groups touching an entity unseen in train → train. Seeds 0–4.
#   Primary grouping uses `full` alias components (direct LACK↔LACK sameAs + shared external
#   IRI); a `strict` variant (direct links only) is saved as a robustness check.
# * Leakage checks below are **assertions** — the notebook stops if any is non-zero.

# %%
from google.colab import drive
drive.mount("/content/drive")

import os, sys, json, time, subprocess, importlib, hashlib
from datetime import datetime, timezone

PROJECT = "/content/drive/MyDrive/lack-gnn-project"
RAW, PROC, SPLITS = f"{PROJECT}/data/raw", f"{PROJECT}/data/processed", f"{PROJECT}/data/splits"
for d in [PROC, SPLITS, f"{PROJECT}/logs"]:
    os.makedirs(d, exist_ok=True)

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdflib"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-2000:]
sys.path.insert(0, f"{PROJECT}/src")
import rdf_audit as ra, extract_graph as eg, split_data as sd
for m in (ra, eg, sd):
    importlib.reload(m)
EXPECTED = {"rdf_audit": "2026-11-12a", "extract_graph": "2026-11-12b", "split_data": "2026-11-12a"}
for m in (ra, eg, sd):
    assert m.__version__ == EXPECTED[m.__name__], f"stale {m.__name__}.py on Drive: {m.__version__}"

import numpy as np, pandas as pd, rdflib
RUN = {"notebook": "02_graph_preparation_colab",
       "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
       "python": sys.version.split()[0], "rdflib": rdflib.__version__, "pandas": pd.__version__,
       "numpy": np.__version__, "src_versions": {m.__name__: m.__version__ for m in (ra, eg, sd)}}
print(RUN)

# %% [markdown]
# ## 1. Verify raw inputs and parse

# %%
manifest = json.load(open(f"{RAW}/MANIFEST.json"))
for name in ["KG.zip", "lack-ontology.ttl"]:
    sha = ra.sha256_file(f"{RAW}/{name}")
    assert sha == manifest["files"][name]["sha256"], f"{name} checksum mismatch"
    print(f"{name}: sha256 OK ({sha[:16]}…)")
RUN["raw_sha256"] = {k: manifest["files"][k]["sha256"] for k in ["KG.zip", "lack-ontology.ttl"]}

t0 = time.time()
g, _, _, _ = ra.load_zip_graph(f"{RAW}/KG.zip")
schema = ra.ontology_schema(rdflib.Graph().parse(f"{RAW}/lack-ontology.ttl", format="turtle"))
RUN["parse_seconds"] = round(time.time() - t0, 1)
assert len(g) == 966880, len(g)
print(f"{len(g):,} triples parsed in {RUN['parse_seconds']} s")

# %% [markdown]
# ## 2. Entities

# %%
nodes, types = eg.build_nodes(g)
ENT = set(nodes.iri)
assert len(nodes) == 27945
print(nodes.etype.value_counts().to_string())
nodes.head()

# %% [markdown]
# ## 3. Evidence records → canonical asserted facts

# %%
from collections import Counter
REL_PREDS = {p for p in schema["object_properties"] if str(p).startswith(str(ra.LACK))}
evidence_raw = eg.extract_evidence(g, REL_PREDS)
assert len(evidence_raw) == 50044, len(evidence_raw)          # Phase 1: relation statement records
cmap = eg.canonical_map(schema, Counter(evidence_raw.p))
cmap_df = pd.DataFrame([{"predicate": p, "canonical": c, "mode": m} for p, (c, m) in sorted(cmap.items())])
facts, evidence = eg.build_facts(evidence_raw, cmap)
orig_unique = evidence_raw[["s", "p", "o"]].drop_duplicates()
assert len(orig_unique) == 46489, len(orig_unique)             # Phase 1: unique asserted facts
missing = set(facts.head_iri) | set(facts.tail_iri)
assert missing <= ENT, f"{len(missing - ENT)} fact endpoints are not typed LACK entities"
FACTS = {"evidence_records": len(evidence), "unique_facts_original_orientation": len(orig_unique),
         "unique_canonical_facts": len(facts),
         "collapsed_by_canonicalisation": len(orig_unique) - len(facts),
         "self_loop_facts": int((facts.head_iri == facts.tail_iri).sum())}
print(json.dumps(FACTS, indent=1))
print("\nCollapses by original predicate mix:")
print(facts[facts.orig_predicates.str.contains(r"\|")].orig_predicates.value_counts().to_string())
cmap_df[cmap_df["mode"] != "same"]

# %%
canon_asserted = set(zip(facts.head_iri, facts.relation, facts.tail_iri))
asserted_direct = {(rdflib.URIRef(s), getattr(ra.LACK, p), rdflib.URIRef(o))
                   for s, p, o in orig_unique.itertuples(index=False)}
inferred = eg.canonical_inferred(g, REL_PREDS, asserted_direct, cmap, ENT, canon_asserted)
inferred_df = pd.DataFrame(sorted(inferred), columns=["head_iri", "relation", "tail_iri"])
print(f"Canonical inferred triples (filter-only, never training input): {len(inferred_df):,}")
print(inferred_df.relation.value_counts().to_string())

# %% [markdown]
# ## 4. Alias components (corrected Phase 1 follow-up: LACK entities only)

# %%
comp_strict, comp_full, alias_links, ALIAS = eg.alias_components(g, ENT)
print(json.dumps(ALIAS, indent=1))
nodes["alias_strict"] = nodes.iri.map(comp_strict)
nodes["alias_full"] = nodes.iri.map(comp_full)
lab = dict(zip(nodes.iri, nodes.label))
big = pd.Series(comp_full).value_counts()
for rep in big.index[:5]:
    members = [lab[e] for e, c in comp_full.items() if c == rep]
    print(len(members), members[:8])

# %% [markdown]
# ## 5. Edge table with IDs and split groups

# %%
idmap = dict(zip(nodes.iri, nodes.entity_id))
etype = dict(zip(nodes.iri, nodes.etype))
edges = facts.copy()
edges["head_id"] = edges.head_iri.map(idmap)
edges["tail_id"] = edges.tail_iri.map(idmap)
edges["head_type"] = edges.head_iri.map(etype)
edges["tail_type"] = edges.tail_iri.map(etype)
edges["self_loop"] = edges.head_id == edges.tail_id
edges["pair_full"] = [sd.pair_key(comp_full[h], comp_full[t]) for h, t in zip(edges.head_iri, edges.tail_iri)]
edges["pair_strict"] = [sd.pair_key(comp_strict[h], comp_strict[t]) for h, t in zip(edges.head_iri, edges.tail_iri)]
alias_dup = edges.assign(ch=edges.head_iri.map(comp_full), ct=edges.tail_iri.map(comp_full)) \
    .duplicated(["ch", "relation", "ct"], keep=False)
ALIAS["facts_duplicated_under_full_alias_resolution"] = int(alias_dup.sum())
print("Facts that duplicate another fact under full alias resolution:", int(alias_dup.sum()))

# %% [markdown]
# ## 6. Relation set (pre-registered inclusion rule)

# %%
MIN_TARGET_FACTS = 500
EXCLUDED_BY_DESIGN = {"associatedWith": "broad symmetric superproperty; entailed by all specific relations (brief §6.10)"}
rel_counts = edges.relation.value_counts()
rows = []
for rel, n in rel_counts.items():
    if rel in EXCLUDED_BY_DESIGN:
        role, why = "context", EXCLUDED_BY_DESIGN[rel]
    elif n < MIN_TARGET_FACTS:
        role, why = "context", f"rare: {n} < {MIN_TARGET_FACTS} facts (≈{n // 10} test facts → unstable metrics)"
    else:
        role, why = "target", f"specific relation with {n} ≥ {MIN_TARGET_FACTS} facts"
    rows.append({"relation": rel, "canonical_facts": int(n), "role": role, "reason": why,
                 "self_loops": int(edges[(edges.relation == rel) & edges.self_loop].shape[0]),
                 "original_predicates": "|".join(sorted({p for v in edges[edges.relation == rel].orig_predicates for p in v.split("|")}))})
relset = pd.DataFrame(rows)
TARGETS = relset[relset.role == "target"].sort_values("canonical_facts", ascending=False).relation.tolist()
CONTEXT = relset[relset.role == "context"].sort_values("canonical_facts", ascending=False).relation.tolist()
rel2id = {r: i for i, r in enumerate(TARGETS + CONTEXT)}
edges["rel_id"] = edges.relation.map(rel2id)
edges["is_target"] = edges.relation.isin(TARGETS) & ~edges.self_loop
relset.to_csv(f"{PROC}/relation_set.csv", index=False)
print("TARGETS:", TARGETS)
print("CONTEXT:", CONTEXT)
relset

# %%
# Observed head/tail type signatures per relation (Phase 1 showed declared domains/ranges are
# violated, e.g. organisations as memberOf subjects). Negative candidates will use the signatures
# observed in each seed's *training* split; this full-data table is descriptive only.
sig = edges.groupby(["relation", "head_type", "tail_type"]).size().unstack(["head_type", "tail_type"], fill_value=0)
sig.to_csv(f"{PROC}/type_signatures_all_facts.csv")
sig

# %% [markdown]
# ## 7. Splits (5 seeds × {full, strict} alias grouping) with leakage assertions

# %%
SL = eg.schema_local(schema)
SEEDS = [0, 1, 2, 3, 4]
split_log, summaries = [], {}
for variant, col in [("full", "pair_full"), ("strict", "pair_strict")]:
    for seed in SEEDS:
        split, info = sd.assign_splits(edges, edges.is_target, col, seed)
        chk = sd.leakage_checks(edges, split, SL, group_cols=[col, "pair_strict"])
        assert all(v == 0 for v in chk.values()), (variant, seed, chk)
        tr = split == "train"
        seen = set(edges.head_id[tr]) | set(edges.tail_id[tr])
        ho_t = edges[(~tr) & edges.is_target]
        assert ho_t.head_id.isin(seen).all() and ho_t.tail_id.isin(seen).all()
        # every evidence record follows its fact (evidence is keyed by fact_id, one split per fact)
        assert evidence.fact_id.map(dict(zip(edges.fact_id, split))).notna().all()
        summ = sd.split_summary(edges, split, edges.is_target)
        summaries[(variant, seed)] = summ
        pd.DataFrame({"fact_id": edges.fact_id, "split": split.values}) \
            .to_parquet(f"{SPLITS}/seed_{seed}_{variant}.parquet", index=False)
        split_log.append({"variant": variant, **info, **{f"check:{k}": v for k, v in chk.items()},
                          **{f"targets_{s}": int(summ.loc['ALL TARGETS', s]) for s in sd.SPLITS},
                          **{f"targets_{s}_%": float(summ.loc['ALL TARGETS', f'{s}_%']) for s in sd.SPLITS}})
        print(f"{variant} seed {seed}: OK  train/valid/test targets =",
              [int(summ.loc['ALL TARGETS', s]) for s in sd.SPLITS],
              f"| groups moved to train (unseen entity): {info['groups_moved_to_train_unseen_entity']}")
split_log = pd.DataFrame(split_log)
split_log.to_csv(f"{SPLITS}/split_log.csv", index=False)
summaries[("full", 0)]

# %%
# Identical-candidate guarantee: which facts are held out differs by seed, but the entity and
# relation vocabularies are fixed across seeds and models.
pd.concat({f"{v}/seed{s}": t[["train_%", "valid_%", "test_%"]] for (v, s), t in summaries.items() if s in (0, 1)}, axis=1)

# %% [markdown]
# ## 8. Save processed artifacts

# %%
nodes.to_parquet(f"{PROC}/nodes.parquet", index=False)
edges.to_parquet(f"{PROC}/asserted_edges.parquet", index=False)
evidence.to_parquet(f"{PROC}/evidence.parquet", index=False)
inferred_df.to_parquet(f"{PROC}/inferred_edges_canonical.parquet", index=False)
alias_links.to_parquet(f"{PROC}/alias_links.parquet", index=False)
cmap_df.to_csv(f"{PROC}/canonical_predicate_map.csv", index=False)
json.dump({"relations": [{"rel_id": rel2id[r], "relation": r, "iri": str(ra.LACK) + r,
                          "role": "target" if r in TARGETS else "context",
                          "canonical_facts": int(rel_counts[r])} for r in TARGETS + CONTEXT],
           "inclusion_rule": {"min_target_facts": MIN_TARGET_FACTS, "excluded_by_design": EXCLUDED_BY_DESIGN,
                              "self_loops_never_targets": True}},
          open(f"{PROC}/relation_mapping.json", "w"), indent=2)
json.dump(dict(zip(nodes.iri, nodes.entity_id.astype(int).tolist())),
          open(f"{PROC}/entity_mapping.json", "w"))

RUN["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
outputs = sorted([f"{PROC}/{f}" for f in os.listdir(PROC)] + [f"{SPLITS}/{f}" for f in os.listdir(SPLITS)])
PREP = {"run": RUN, "facts": FACTS, "alias": ALIAS, "targets": TARGETS, "context": CONTEXT,
        "n_entities": len(nodes), "n_inferred_canonical": len(inferred_df),
        "outputs": {os.path.relpath(p, PROJECT): {"bytes": os.path.getsize(p), "sha256": ra.sha256_file(p)}
                    for p in outputs}}
json.dump(PREP, open(f"{PROC}/PREPARATION_MANIFEST.json", "w"), indent=2, default=str)
json.dump(RUN, open(f"{PROJECT}/logs/02_prep_run_{RUN['started_utc'].replace(':', '')}.json", "w"), indent=2)
pd.DataFrame([{"file": k, **v} for k, v in PREP["outputs"].items()])

# %% [markdown]
# ## 9. Evidence preview (provenance only — never a model feature)

# %%
# (evidence already carries the canonical `relation` from build_facts — no merge needed)
evidence[["fact_id", "relation", "corpus", "source_url", "since", "until", "description"]].head(5)
