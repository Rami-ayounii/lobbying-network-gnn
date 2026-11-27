"""Phase 2: extract asserted facts, evidence and alias structure from the LACK RDF graph.

Design (fixed before modelling, see notebooks/02_graph_preparation):
* Asserted facts = relation triples that have >= 1 rdf:Statement record (validated in Phase 1:
  every non-reified relation triple is derivable from reified ones via the ontology).
* Canonical orientation: a predicate is mapped to whichever of {p, inverse(p)} has the most
  asserted facts (e.g. hasMember(c, p) -> memberOf(p, c)); symmetric predicates get a sorted
  (head, tail) orientation. Inferred triples are canonicalised with the same map so they can be
  used as *known positives for filtered ranking only*, never as training input.
* Evidence (statement records) is grouped under its canonical fact; it is provenance only and
  must never be used as a model feature (dcterms:description literally states the fact).
* Alias components are computed over LACK entities only:
    strict = direct LACK<->LACK owl:sameAs links;
    full   = strict + LACK entities linked to the same external IRI (Wikidata/DBpedia).
  Over-grouping is safe for splitting (it only makes splits more conservative).
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict

import pandas as pd
from rdflib import Namespace
from rdflib.namespace import OWL, RDF, RDFS

import rdf_audit as ra

__version__ = "2026-11-12b"

LACK = ra.LACK
DCT = Namespace("http://purl.org/dc/terms/")
PROV = Namespace("http://www.w3.org/ns/prov#")


def local(p) -> str:
    s = str(p)
    return s[len(str(LACK)):] if s.startswith(str(LACK)) else ra.short(p)


# --------------------------------------------------------------------------------------
# Entities
# --------------------------------------------------------------------------------------

def build_nodes(g):
    """One row per LACK entity (typed Person and/or Collective), ids assigned by sorted IRI."""
    types = ra.entity_types(g)
    rows = []
    for i, e in enumerate(sorted(types, key=str)):
        t = types[e]
        labels = sorted(str(l) for l in g.objects(e, RDFS.label))
        ext = [str(o) for o in g.objects(e, OWL.sameAs) if o not in types]
        rows.append({
            "entity_id": i, "iri": str(e), "label": labels[0] if labels else "",
            "n_labels": len(labels),
            "etype": "Both" if len(t) == 2 else ("Person" if ra.PERSON in t else "Collective"),
            "is_person": ra.PERSON in t, "is_collective": ra.COLLECTIVE in t,
            "has_wikidata": any("wikidata.org" in x for x in ext),
            "has_dbpedia": any("dbpedia.org" in x for x in ext),
        })
    return pd.DataFrame(rows), types


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra_, rb = self.find(a), self.find(b)
        if ra_ != rb:
            if rb < ra_:
                ra_, rb = rb, ra_
            self.p[rb] = ra_          # smallest IRI string becomes representative


def alias_components(g, entity_iris: set):
    """Return (comp_strict, comp_full, links_df, stats). Components map entity IRI -> rep IRI."""
    direct, ext_to_ents = set(), defaultdict(set)
    for s, o in g.subject_objects(OWL.sameAs):
        s_in, o_in = str(s) in entity_iris, str(o) in entity_iris
        if s_in and o_in and s != o:
            direct.add(tuple(sorted((str(s), str(o)))))
        elif s_in and not o_in:
            ext_to_ents[str(o)].add(str(s))
        elif o_in and not s_in:
            ext_to_ents[str(s)].add(str(o))
    strict, full = _UF(), _UF()
    for a, b in direct:
        strict.union(a, b)
        full.union(a, b)
    shared_ext = {x: ents for x, ents in ext_to_ents.items() if len(ents) > 1}
    for ents in shared_ext.values():
        ents = sorted(ents)
        for b in ents[1:]:
            full.union(ents[0], b)
    comp_strict = {e: strict.find(e) for e in entity_iris}
    comp_full = {e: full.find(e) for e in entity_iris}

    def sizes(comp):
        c = Counter(comp.values())
        return Counter(v for v in c.values() if v > 1)

    links = [{"kind": "direct", "a": a, "b": b, "via": ""} for a, b in sorted(direct)]
    for x, ents in sorted(shared_ext.items()):
        for e in sorted(ents):
            links.append({"kind": "shared_external", "a": e, "b": "", "via": x})
    stats = {
        "direct_lack_lack_pairs": len(direct),
        "external_iris_linked": len(ext_to_ents),
        "external_iris_shared_by_>1_entity": len(shared_ext),
        "entities_in_nontrivial_strict_components": sum(k * v for k, v in sizes(comp_strict).items()),
        "entities_in_nontrivial_full_components": sum(k * v for k, v in sizes(comp_full).items()),
        "strict_component_sizes": dict(sorted(sizes(comp_strict).items())),
        "full_component_sizes": dict(sorted(sizes(comp_full).items())),
    }
    return comp_strict, comp_full, pd.DataFrame(links), stats


# --------------------------------------------------------------------------------------
# Facts and evidence
# --------------------------------------------------------------------------------------

def canonical_map(schema: dict, asserted_counts: Counter) -> dict:
    """local predicate -> (canonical local predicate, mode) with mode in {'same','swap','sym'}."""
    inv = {local(p): {local(q) for q in qs} for p, qs in schema["inverse"].items()}
    sym = {local(p) for p in schema["symmetric"]}
    preds = set(inv) | set(asserted_counts) | {local(p) for p in schema["object_properties"]}
    out = {}
    for p in preds:
        if p in sym:
            out[p] = (p, "sym")
            continue
        cands = sorted({p} | {q for q in inv.get(p, ()) if q != p})
        best = max(cands, key=lambda x: (asserted_counts.get(x, 0), x == p))
        out[p] = (best, "same" if best == p else "swap")
    return out


def _orient(s: str, p: str, o: str, cmap: dict):
    cp, mode = cmap[p]
    if mode == "sym":
        h, t = sorted((s, o))
    elif mode == "swap":
        h, t = o, s
    else:
        h, t = s, o
    return h, cp, t


def _years(vals):
    out = []
    for v in vals:
        try:
            out.append(int(str(v)[:4]))
        except ValueError:
            pass
    return out


def extract_evidence(g, relation_preds: set) -> pd.DataFrame:
    """One row per relation rdf:Statement record (original orientation)."""
    rows = []
    for st in set(g.subjects(RDF.type, RDF.Statement)):
        p = g.value(st, RDF.predicate)
        if p not in relation_preds:
            continue
        s, o = g.value(st, RDF.subject), g.value(st, RDF.object)
        vals = lambda pred: sorted(str(v) for v in g.objects(st, pred))  # noqa: E731
        since, until = _years(vals(LACK.since)), _years(vals(LACK.until))
        rec = {
            "s": str(s), "p": local(p), "o": str(o),
            "corpus": "|".join(vals(DCT.source)),
            "source_url": "|".join(vals(PROV.wasDerivedFrom)),
            "since": min(since) if since else None,
            "until": max(until) if until else None,
            "description": "\n".join(vals(DCT.description)),
        }
        key = "\x1f".join(str(rec[k]) for k in ["s", "p", "o", "corpus", "source_url", "since",
                                                 "until", "description"])
        rec["record_hash"] = hashlib.sha1(key.encode("utf-8")).hexdigest()
        rows.append(rec)
    df = pd.DataFrame(rows)
    df["since"] = df["since"].astype("Int64")
    df["until"] = df["until"].astype("Int64")
    return df


def build_facts(evidence: pd.DataFrame, cmap: dict):
    """Canonicalise evidence rows and collapse them to unique facts."""
    ev = evidence.copy()
    oriented = [_orient(s, p, o, cmap) for s, p, o in zip(ev.s, ev.p, ev.o)]
    ev["head_iri"], ev["relation"], ev["tail_iri"] = zip(*oriented)
    facts = (ev.groupby(["head_iri", "relation", "tail_iri"], sort=True)
               .agg(n_evidence=("record_hash", "size"),
                    orig_predicates=("p", lambda x: "|".join(sorted(set(x)))),
                    corpora=("corpus", lambda x: "|".join(sorted({c for v in x for c in v.split("|") if c}))),
                    since_min=("since", "min"), until_max=("until", "max"))
               .reset_index())
    facts.insert(0, "fact_id", range(len(facts)))
    key = facts.set_index(["head_iri", "relation", "tail_iri"]).fact_id
    ev["fact_id"] = [key[(h, r, t)] for h, r, t in zip(ev.head_iri, ev.relation, ev.tail_iri)]
    ev = ev.sort_values(["fact_id", "record_hash"]).reset_index(drop=True)
    ev.insert(0, "evidence_id", range(len(ev)))
    return facts, ev


def canonical_inferred(g, relation_preds: set, asserted_direct: set, cmap: dict, entity_iris: set,
                       canonical_asserted: set):
    """Non-reified relation triples, canonicalised, minus canonical asserted facts.

    `canonical_asserted` is the set of (head_iri, relation, tail_iri) asserted facts; an inferred
    inverse (e.g. o hasEmployee p) whose canonical form is already asserted is not 'inferred'.
    """
    out = set()
    for p in relation_preds:
        lp = local(p)
        for s, o in g.subject_objects(p):
            if (s, p, o) in asserted_direct or str(o) not in entity_iris:
                continue
            out.add(_orient(str(s), lp, str(o), cmap))
    return out - canonical_asserted


def schema_local(schema: dict) -> dict:
    """Schema dicts keyed by local predicate names, for closure checks on canonical facts."""
    return {
        "inverse": {local(p): {local(q) for q in qs} for p, qs in schema["inverse"].items()},
        "all_supers": {local(p): {local(q) for q in qs} for p, qs in schema["all_supers"].items()},
    }
