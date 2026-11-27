# %% [markdown]
# # 01 — LACK v1.1 dataset acquisition and audit (Phase 1, Google Colab)
#
# **Run:** Runtime → Run all (CPU runtime is enough; a GPU runtime is not needed here).
# Allow Google Drive access when asked.
#
# What this notebook does:
# 1. Downloads the official `KG.zip`, `lack-ontology.ttl` and `lack-dataset.ttl` **once** into
#    `MyDrive/lack-gnn-project/data/raw/` and records URL, UTC date, bytes, SHA-256 and HTTP
#    headers. Later runs verify the checksum instead of re-downloading (raw data stays immutable).
# 2. Snapshots the licence statements on the official pages at run time.
# 3. Parses all RDF **in memory** (the archive is never extracted to disk) and audits it:
#    triple counts, classes/entities, reified statements, asserted vs inferred relations,
#    evidence grouping, ontology axioms, domain/range checks, entity links, and a full
#    accounting of every triple.
# 4. Reconciles observed counts against the published documentation and saves all tables to
#    `artifacts/metrics/audit/`.
#
# Asserted relation facts are identified as relation triples that have at least one
# `rdf:Statement` record (the docs state every extracted relation is reified, and inferred
# triples are materialised in the same graph without a marker). This rule is **tested** below
# against the ontology's inverse/symmetric/sub-property axioms rather than assumed.

# %%
from google.colab import drive
drive.mount("/content/drive")

import os, sys, json, time, subprocess, importlib
from datetime import datetime, timezone

PROJECT = "/content/drive/MyDrive/lack-gnn-project"
RAW = f"{PROJECT}/data/raw"
AUDIT = f"{PROJECT}/artifacts/metrics/audit"
for d in [RAW, f"{RAW}/pages", AUDIT, f"{PROJECT}/logs", f"{PROJECT}/src"]:
    os.makedirs(d, exist_ok=True)

r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdflib"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-2000:]

sys.path.insert(0, f"{PROJECT}/src")
import rdf_audit as ra
importlib.reload(ra)
EXPECTED_SRC_VERSION = "2026-11-12a"
assert ra.__version__ == EXPECTED_SRC_VERSION, f"stale src/rdf_audit.py on Drive: {ra.__version__}"

import rdflib, pandas as pd
RUN = {"notebook": "01_dataset_audit_colab", "src_version": ra.__version__,
       "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
       "python": sys.version.split()[0], "rdflib": rdflib.__version__, "pandas": pd.__version__}
print(RUN)

# %% [markdown]
# ## 1. Acquire raw files (download once, then verify)

# %%
import urllib.request, shutil

SOURCES = {
    "KG.zip": "https://climatesense-project.eu/lack/KG.zip",
    "lack-ontology.ttl": "https://climatesense-project.eu/lack/lack-ontology.ttl",
    "lack-dataset.ttl": "https://climatesense-project.eu/lack/lack-dataset.ttl",
}
UA = {"User-Agent": "lack-gnn-research-notebook"}
MANIFEST_PATH = f"{RAW}/MANIFEST.json"
manifest = json.load(open(MANIFEST_PATH)) if os.path.exists(MANIFEST_PATH) else {"files": {}}

def remote_headers(url):
    try:
        req = urllib.request.Request(url, headers=UA, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as resp:
            return {k: resp.headers.get(k) for k in ["Content-Length", "Last-Modified", "ETag", "Content-Type"]}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}

for name, url in SOURCES.items():
    dest = f"{RAW}/{name}"
    entry = manifest["files"].get(name)
    if entry and os.path.exists(dest):
        sha = ra.sha256_file(dest)
        assert sha == entry["sha256"], f"{name}: checksum changed on Drive! {sha} != {entry['sha256']}"
        now = remote_headers(url)
        entry.setdefault("verifications", []).append(
            {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sha256_ok": True,
             "remote_headers_now": now})
        changed = any(now.get(k) and entry["http_headers"].get(k) and now[k] != entry["http_headers"][k]
                      for k in ["Content-Length", "ETag", "Last-Modified"])
        print(f"{name}: present, checksum verified" + ("  ⚠ REMOTE FILE APPEARS TO HAVE CHANGED" if changed else ""))
        continue
    tmp = f"/content/{name}.part"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as f:
        headers = {k: resp.headers.get(k) for k in ["Content-Length", "Last-Modified", "ETag", "Content-Type"]}
        final_url = resp.geturl()
        shutil.copyfileobj(resp, f)
    shutil.copyfile(tmp, dest)
    manifest["files"][name] = {
        "url": url, "final_url": final_url,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bytes": os.path.getsize(dest), "sha256": ra.sha256_file(dest), "http_headers": headers,
    }
    print(f"{name}: downloaded {manifest['files'][name]['bytes']:,} bytes")

manifest["dataset"] = "LACK Knowledge Graph v1.1 (released 2026-10-05 per download page)"
json.dump(manifest, open(MANIFEST_PATH, "w"), indent=2)
pd.DataFrame([{"file": k, **{x: v[x] for x in ["url", "downloaded_utc", "bytes", "sha256"]}}
              for k, v in manifest["files"].items()])

# %% [markdown]
# ## 2. Licence statements as published at run time
# The download page has stated CC BY-NC 4.0 while site footers show CC BY 4.0. We snapshot the
# pages and record which licence strings appear where. Working assumption: **CC BY-NC 4.0**.

# %%
import re, hashlib
PAGES = {
    "index": "https://climatesense-project.eu/lack/index.html",
    "download": "https://climatesense-project.eu/lack/download.html",
    "knowledge-graph": "https://climatesense-project.eu/lack/knowledge-graph.html",
    "ontology": "https://climatesense-project.eu/lack/ontology.html",
}
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
lic_rows = []
for name, url in PAGES.items():
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as resp:
        html = resp.read()
    path = f"{RAW}/pages/{name}_{stamp}.html"
    open(path, "wb").write(html)
    text = html.decode("utf-8", "replace")
    found = sorted(set(m.group(0) for m in re.finditer(r"CC[ -]BY(?:[ -]NC)?(?:[ -]SA)?(?:[ -]ND)?[ -]4\.0", text)))
    links = sorted(set(re.findall(r"creativecommons\.org/licenses/[a-z\-]+/4\.0", text)))
    lic_rows.append({"page": name, "url": url, "snapshot": os.path.basename(path),
                     "sha256": hashlib.sha256(html).hexdigest(), "licence_strings": found, "cc_links": links})
lic = pd.DataFrame(lic_rows)
lic.to_csv(f"{AUDIT}/licence_snapshot_{stamp}.csv", index=False)
lic[["page", "licence_strings", "cc_links"]]

# %% [markdown]
# ## 3. Dataset self-description (`lack-dataset.ttl`: DCAT/VoID)

# %%
dg = rdflib.Graph().parse(f"{RAW}/lack-dataset.ttl", format="turtle")
VOID = rdflib.Namespace("http://rdfs.org/ns/void#")
desc_rows = [{"subject": ra.short(s), "property": ra.short(p), "value": str(o)[:150]}
             for s, p, o in dg if not isinstance(o, rdflib.BNode)]
desc = pd.DataFrame(desc_rows).sort_values(["subject", "property"])
desc.to_csv(f"{AUDIT}/dataset_description.csv", index=False)
print(len(dg), "triples in lack-dataset.ttl")
desc[desc.property.str.contains("void:|dcat:byteSize|version|issued|modified|license|rights", case=False)]

# %% [markdown]
# ## 4. Archive contents and RDF parsing

# %%
members = pd.DataFrame(ra.list_zip(f"{RAW}/KG.zip"))
members.to_csv(f"{AUDIT}/zip_members.csv", index=False)
print(members.to_string())

t0 = time.time()
g, per_file, per_ng, per_file_pred = ra.load_zip_graph(f"{RAW}/KG.zip")
RUN["parse_seconds"] = round(time.time() - t0, 1)
RUN["union_triples"] = len(g)
pf = pd.DataFrame(per_file)
pf.to_csv(f"{AUDIT}/per_file_parse.csv", index=False)
if per_ng:
    pd.DataFrame(per_ng).to_csv(f"{AUDIT}/per_named_graph.csv", index=False)
    print(pd.DataFrame(per_ng).to_string())
print(f"Parsed in {RUN['parse_seconds']} s. Unique triples in union graph: {len(g):,}")
print("Sum of per-file parsed triples:", int(pf.get("parsed_triples", pd.Series(dtype=int)).sum()))
pf

# %%
# Per-file predicate distribution (reveals whether files split asserted/inferred/metadata)
pfp = pd.DataFrame(per_file_pred).fillna(0).astype(int)
pfp["total"] = pfp.sum(axis=1)
pfp = pfp.sort_values("total", ascending=False)
pfp.to_csv(f"{AUDIT}/per_file_predicate_counts.csv")
pfp.head(60)

# %% [markdown]
# ## 5. Predicate histogram over all parsed triples

# %%
ph = ra.predicate_histogram(g)
pred_df = pd.DataFrame([{"predicate": ra.short(p), "triples": n} for p, n in ph.items()]) \
    .sort_values("triples", ascending=False).reset_index(drop=True)
pred_df.to_csv(f"{AUDIT}/predicate_histogram.csv", index=False)
print(len(pred_df), "distinct predicates")
pred_df

# %% [markdown]
# ## 6. Ontology axioms (`lack-ontology.ttl`) and ontology triples inside KG.zip

# %%
og = rdflib.Graph().parse(f"{RAW}/lack-ontology.ttl", format="turtle")
schema = ra.ontology_schema(og)
onto_df = pd.DataFrame(schema["rows"])
onto_df.to_csv(f"{AUDIT}/ontology_properties.csv", index=False)
in_kg = sum(1 for t in og if t in g)
print(f"lack-ontology.ttl: {len(og):,} triples; {in_kg:,} of them also present in KG.zip")
print("Classes:", sorted(ra.short(c) for c in schema["classes"]))
pd.set_option("display.max_colwidth", 80)
onto_df[["property", "kinds", "domain", "range", "inverseOf", "symmetric", "subPropertyOf", "all_superproperties"]]

# %% [markdown]
# ## 7. Entities and classes

# %%
types = ra.entity_types(g)
persons = {e for e, t in types.items() if ra.PERSON in t}
collectives = {e for e, t in types.items() if ra.COLLECTIVE in t}
both = persons & collectives
entity_nodes = set(types)
type_hist = pd.DataFrame([{"class": ra.short(c), "instances": n}
                          for c, n in pd.Series([o for o in g.objects(None, rdflib.RDF.type)]).value_counts().items()])
type_hist.to_csv(f"{AUDIT}/rdf_type_histogram.csv", index=False)
ent_ns = pd.Series([ra.namespace_of(e) for e in entity_nodes]).value_counts()
ENT = {"persons": len(persons), "collectives": len(collectives), "typed_both": len(both),
       "unique_typed_entities": len(entity_nodes), "person_plus_collective": len(persons) + len(collectives),
       "bnode_entities": sum(isinstance(e, rdflib.BNode) for e in entity_nodes)}
print(json.dumps(ENT, indent=1))
print("Entity namespaces:\n", ent_ns.head(10).to_string())
print("Examples typed both:", [str(e) for e in list(both)[:5]])
type_hist

# %% [markdown]
# ## 8. Reified statement records

# %%
R = ra.reified_statements(g)
RE = {"statement_nodes": len(R["nodes"]), "typed_rdf_Statement": R["typed_as_statement"],
      "well_formed": len(R["rows"]), "malformed": dict(R["malformed"])}
print(json.dumps(RE, indent=1))
sp = pd.DataFrame([{"property_on_statement": ra.short(p), "triples": R["prop_triples"][p],
                    "statements_with_property": R["prop_stmts"][p],
                    "examples": " | ".join(R["examples"].get(p, []))} for p in R["prop_triples"]]) \
    .sort_values("statements_with_property", ascending=False)
sp.to_csv(f"{AUDIT}/statement_property_usage.csv", index=False)
stmt_pred = pd.Series([ra.short(p) for _, _, p, _ in R["rows"]]).value_counts()
stmt_pred.rename("statements").to_csv(f"{AUDIT}/statements_by_rdf_predicate.csv")
print(stmt_pred.to_string())
sp

# %% [markdown]
# ## 9. Asserted facts vs inferred relation triples
# Relation predicates = object properties in the ontology's `lack:` namespace, plus any other
# `lack:` predicate seen in the data with IRI objects (flagged as unexpected if undeclared).

# %%
from collections import Counter
declared_rel = {p for p in schema["object_properties"] if str(p).startswith(str(ra.LACK))}
seen_lack_iri = {p for p, n in ph.items() if str(p).startswith(str(ra.LACK))
                 and any(isinstance(o, rdflib.URIRef) for o in g.objects(None, p))}
unexpected_preds = seen_lack_iri - declared_rel
relation_preds = declared_rel | seen_lack_iri
print("Unexpected lack: IRI-valued predicates not declared as object properties:",
      sorted(ra.short(p) for p in unexpected_preds))

# Evidence grouping: statement records -> unique (s, p, o) facts
evidence = Counter((s, p, o) for _, s, p, o in R["rows"] if p in relation_preds)
asserted = set(evidence)
direct = {(s, p, o) for p in relation_preds for s, o in g.subject_objects(p) if isinstance(o, rdflib.URIRef)}
inferred = direct - asserted
reified_not_direct = asserted - direct
literal_rel = sum(1 for p in relation_preds for o in g.objects(None, p) if isinstance(o, rdflib.Literal))
FACTS = {"relation_statement_records": sum(evidence.values()), "unique_asserted_facts": len(asserted),
         "duplicate_evidence_records": sum(evidence.values()) - len(asserted),
         "facts_with_>1_record": sum(1 for v in evidence.values() if v > 1),
         "max_records_per_fact": max(evidence.values()) if evidence else 0,
         "direct_relation_triples": len(direct), "inferred_relation_triples": len(inferred),
         "reified_facts_missing_direct_triple": len(reified_not_direct),
         "relation_triples_with_literal_object": literal_rel}
print(json.dumps(FACTS, indent=1))
ev_hist = pd.Series(list(evidence.values())).value_counts().sort_index().rename("facts")
ev_hist.index.name = "statement_records_per_fact"
ev_hist.to_csv(f"{AUDIT}/evidence_records_per_fact.csv")
print(ev_hist.to_string())

# %%
# Does the ontology explain every inferred triple? Is anything entailed but missing?
labels, full_closure = ra.explain_inferred(inferred, asserted, schema)
expl = pd.DataFrame([{"predicate": p, "explanation": lab, "triples": n} for (p, lab), n in labels.items()]) \
    .sort_values(["predicate", "triples"], ascending=[True, False])
expl.to_csv(f"{AUDIT}/inferred_explanation.csv", index=False)
closure_missing = full_closure - direct
cm = pd.Series([ra.short(p) for _, p, _ in closure_missing]).value_counts().rename("entailed_but_absent")
cm.to_csv(f"{AUDIT}/closure_missing_by_predicate.csv")
print("Entailed by asserted facts + ontology but NOT present in KG.zip:", len(closure_missing))
print(cm.to_string())
expl

# %% [markdown]
# ## 10. Per-predicate reconciliation against published statistics
# Published figures (knowledge-graph.html, read 2026-11-12) are audit targets only.

# %%
PUB_ASSERTED = {"memberOf": 13427, "contributedTo": 6722, "leadsAt": 5639, "employedBy": 5463,
                "fundedBy": 5210, "associatedWith": 3216, "sponsored": 3171, "hasPartner": 2515,
                "derivedFrom": 1922, "founded": 73, "hasMember": 42, "acquired": 37, "organised": 13}
PUB_INFERRED = {"associatedWith": 71265, "hasMember": 13427, "hasEmployee": 10638, "hasContributor": 6722,
                "employedBy": 5639, "hasLeader": 5639, "hasFunder": 5210, "wasSponsoredBy": 3171,
                "hasPartner": 2515, "hasDerivation": 961, "wasFoundedBy": 73, "memberOf": 42,
                "wasAcquiredBy": 37, "wasOrganisedBy": 13}
PUB_STATEMENTS = {"memberOf": 14099, "contributedTo": 7012, "leadsAt": 5971, "employedBy": 5664,
                  "fundedBy": 5624, "associatedWith": 3527, "sponsored": 3387, "hasPartner": 2990,
                  "derivedFrom": 1602, "activeSince": 1238, "owl:sameAs": 363, "activeUntil": 203,
                  "founded": 76, "hasMember": 42, "acquired": 37, "organised": 13}

def loc(p):
    s = ra.short(p)
    return s.split(":", 1)[1] if s.startswith("lack:") else s

stmt_counts = Counter(loc(p) for _, _, p, _ in R["rows"])
fact_counts = Counter(loc(p) for _, p, _ in asserted)
direct_counts = Counter(loc(p) for _, p, _ in direct)
inf_counts = Counter(loc(p) for _, p, _ in inferred)
names = sorted(set(PUB_ASSERTED) | set(PUB_INFERRED) | set(PUB_STATEMENTS) | set(stmt_counts)
               | set(fact_counts) | set(direct_counts))
rec = pd.DataFrame([{
    "predicate": n,
    "pub_statements": PUB_STATEMENTS.get(n), "obs_statement_records": stmt_counts.get(n, 0),
    "pub_asserted": PUB_ASSERTED.get(n), "obs_unique_asserted_facts": fact_counts.get(n, 0),
    "pub_inferred": PUB_INFERRED.get(n), "obs_inferred_triples": inf_counts.get(n, 0),
    "obs_direct_triples_total": direct_counts.get(n, 0),
} for n in names])
rec["diff_asserted"] = rec.obs_unique_asserted_facts - rec.pub_asserted
rec["diff_inferred"] = rec.obs_inferred_triples - rec.pub_inferred
rec["diff_statements"] = rec.obs_statement_records - rec.pub_statements
rec = rec.sort_values("obs_unique_asserted_facts", ascending=False)
rec.to_csv(f"{AUDIT}/predicate_reconciliation.csv", index=False)
rec

# %% [markdown]
# ## 11. Domain/range and missing-entity checks on asserted facts

# %%
dr = ra.domain_range_violations(asserted, types, schema)
dr_df = pd.DataFrame([{"predicate": p, "issue": i, "facts": n} for (p, i), n in dr.items()]) \
    .sort_values(["predicate", "issue"]) if dr else pd.DataFrame(columns=["predicate", "issue", "facts"])
dr_df.to_csv(f"{AUDIT}/domain_range_issues.csv", index=False)
self_loops = Counter(loc(p) for s, p, o in asserted if s == o)
print("Self-loop asserted facts by predicate:", dict(self_loops))
dr_df

# %% [markdown]
# ## 12. Entity linking (`owl:sameAs`, `rdfs:seeAlso`)
# Internal `owl:sameAs` links (LACK entity ↔ LACK entity) matter for leakage: aliases of the same
# real-world actor could carry a held-out fact under another IRI.

# %%
same = ra.external_domains(g, rdflib.OWL.sameAs, entity_nodes)
see = ra.external_domains(g, rdflib.RDFS.seeAlso, entity_nodes)
links = pd.concat([pd.DataFrame({"property": "owl:sameAs", "target": list(same), "triples": list(same.values())}),
                   pd.DataFrame({"property": "rdfs:seeAlso", "target": list(see), "triples": list(see.values())})])
links = links.sort_values(["property", "triples"], ascending=[True, False])
links.to_csv(f"{AUDIT}/entity_links.csv", index=False)
internal_same = [(s, o) for s, o in g.subject_objects(rdflib.OWL.sameAs) if o in entity_nodes]
print("Internal sameAs pairs:", len(internal_same), "| examples:", [(str(s), str(o)) for s, o in internal_same[:3]])
links.groupby("property").head(8)

# %% [markdown]
# ## 13. Accounting for every triple

# %%
acc = ra.triple_accounting(g, R["nodes"], asserted, relation_preds, entity_nodes)
acc_df = pd.DataFrame([{"bucket": b, "triples": n} for b, n in acc.items()]) \
    .sort_values("triples", ascending=False).reset_index(drop=True)
assert acc_df.triples.sum() == len(g)
acc_df.to_csv(f"{AUDIT}/triple_accounting.csv", index=False)
print(f"Buckets sum to {acc_df.triples.sum():,} = union graph size {len(g):,}")
acc_df

# %% [markdown]
# ## 14. Save summary

# %%
pub_totals = {"entities": 27945, "persons": 10370, "collectives": 17604, "asserted": 47450,
              "inferred": 125352, "statements": 51848, "total_after_inferencing": 171479,
              "kg_zip_triples": 966880, "sameAs": 17449, "seeAlso": 104757}
obs_totals = {"entities": ENT["unique_typed_entities"], "persons": ENT["persons"],
              "collectives": ENT["collectives"], "asserted": len(asserted), "inferred": len(inferred),
              "statements": RE["well_formed"], "total_after_inferencing": len(direct),
              "kg_zip_triples": len(g), "sameAs": ph.get(rdflib.OWL.sameAs, 0),
              "seeAlso": ph.get(rdflib.RDFS.seeAlso, 0)}
totals = pd.DataFrame({"published": pub_totals, "observed": obs_totals})
totals["diff"] = totals.observed - totals.published
totals.to_csv(f"{AUDIT}/totals_reconciliation.csv")

RUN["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
summary = {"run": RUN, "raw_manifest": manifest["files"], "entities": ENT, "statements": RE,
           "facts": FACTS, "unexpected_predicates": sorted(ra.short(p) for p in unexpected_preds),
           "internal_sameAs_pairs": len(internal_same), "closure_missing": len(closure_missing),
           "totals": totals.reset_index().rename(columns={"index": "quantity"}).to_dict("records")}
json.dump(summary, open(f"{AUDIT}/audit_summary.json", "w"), indent=2, default=str)
json.dump(RUN, open(f"{PROJECT}/logs/01_audit_run_{RUN['started_utc'].replace(':', '')}.json", "w"), indent=2)
print("Saved audit outputs to", AUDIT)
totals

# %% [markdown]
# ## 15. Follow-up: internal `owl:sameAs` (alias) structure
# Internal sameAs links can merge real-world actors across IRIs; if aliases exist, a held-out
# fact could leak through an alias.
#
# **Correction (2026-11-12):** the first version of this cell counted `external sameAs LACK`
# reverse triples (materialised by symmetry) as internal links and chained clusters through
# Wikidata/DBpedia IRIs, inflating the numbers (it reported 98% of entities "aliased"). The
# corrected analysis below uses `src/extract_graph.alias_components`, which only unions LACK
# entities: `strict` = direct LACK↔LACK links; `full` = strict + LACK entities sharing an
# external IRI.

# %%
import extract_graph as eg
importlib.reload(eg)
OWL_SAME = rdflib.OWL.sameAs
ent_iris = {str(e) for e in entity_nodes}
sa = list(g.subject_objects(OWL_SAME))
kinds = Counter(("LACK" if str(s) in ent_iris else "ext") + "->" + ("LACK" if str(o) in ent_iris else "ext")
                + (" (reflexive)" if s == o else "") for s, o in sa)
print("owl:sameAs triples by endpoint kind:", dict(kinds))
comp_strict, comp_full, alias_links, SAME = eg.alias_components(g, ent_iris)
reified_same = {(s, o) for _, s, p, o in R["rows"] if p == OWL_SAME}
SAME["sameAs_triples_by_kind"] = dict(kinds)
SAME["reified_sameAs_unique_pairs"] = len(reified_same)
SAME["reified_sameAs_LACK_to_LACK"] = sum(1 for s, o in reified_same if str(s) in ent_iris and str(o) in ent_iris)
for name, comp in [("strict", comp_strict), ("full", comp_full)]:
    merged = {(comp[str(s)], p, comp[str(o)]) for s, p, o in asserted}
    SAME[f"asserted_facts_collapsed_by_{name}_merge"] = len(asserted) - len(merged)
print(json.dumps(SAME, indent=1, default=str))
lab = lambda e: next((str(l) for l in g.objects(rdflib.URIRef(e), rdflib.RDFS.label)), "")
for variant, comp in [("strict", comp_strict), ("full", comp_full)]:
    groups = {}
    for e, c in comp.items():
        groups.setdefault(c, []).append(e)
    print(f"\nLargest {variant} components:")
    for members in sorted(groups.values(), key=len, reverse=True)[:5]:
        print(len(members), [lab(e) for e in members[:8]])
sizes = pd.Series(SAME["full_component_sizes"])

# %% [markdown]
# ## 16. Follow-up: external links, entity text, and remaining predicates

# %%
def host(u):
    t = str(u)
    return t.split("/")[2] if "://" in t else "(non-IRI)"
ext_same = pd.Series([host(o) for s, o in g.subject_objects(OWL_SAME) if o not in entity_nodes]).value_counts()
ent_see = pd.Series([host(o) for s, o in g.subject_objects(rdflib.RDFS.seeAlso)
                     if s not in R["nodes"]]).value_counts()
print("owl:sameAs -> external hosts:\n", ext_same.head(8).to_string())
print("\nrdfs:seeAlso on entities (not statements), hosts:\n", ent_see.head(8).to_string())
labels_per_ent = pd.Series([sum(1 for _ in g.objects(e, rdflib.RDFS.label)) for e in entity_nodes]).value_counts()
comments_per_ent = pd.Series([sum(1 for _ in g.objects(e, rdflib.RDFS.comment)) for e in entity_nodes]).value_counts()
print("\nrdfs:label per entity:", labels_per_ent.sort_index().to_dict())
print("rdfs:comment per entity:", comments_per_ent.sort_index().to_dict())
ex = next(iter(e for e in entity_nodes if any(True for _ in g.objects(e, rdflib.RDFS.comment))))
print("Example comment (first 300 chars):", str(next(g.objects(ex, rdflib.RDFS.comment)))[:300])
PROV = rdflib.Namespace("http://www.w3.org/ns/prov#")
used = list(g.subject_objects(PROV.used))
print("\nprov:used:", len(used), "| example:", [(str(s)[:80], str(o)[:80]) for s, o in used[:2]])
sub = list(g.subject_objects(rdflib.RDFS.subClassOf))
print("rdfs:subClassOf:", len(sub), "| example:", [(str(s)[:80], str(o)[:80]) for s, o in sub[:3]])
desc_on_ent = sum(1 for s in g.subjects(rdflib.URIRef("http://purl.org/dc/terms/description"), None) if s in entity_nodes)
print("dcterms:description on entities:", desc_on_ent)

FOLLOW = {"sameAs_internal": SAME, "cluster_sizes": sizes.to_dict(),
          "sameAs_external_hosts": ext_same.to_dict(), "entity_seeAlso_hosts": ent_see.head(20).to_dict(),
          "labels_per_entity": labels_per_ent.to_dict(), "comments_per_entity": comments_per_ent.to_dict(),
          "prov_used": len(used), "subClassOf": len(sub)}
json.dump(FOLLOW, open(f"{AUDIT}/audit_followup.json", "w"), indent=2, default=str)
print("Saved audit_followup.json")
