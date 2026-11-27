"""RDF audit helpers for the LACK knowledge graph (Phase 1).

All functions operate on rdflib graphs built from the *unchanged* raw archive. Nothing here
modifies raw data. Counts are computed, never copied from documentation.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import os
import zipfile
from collections import Counter, defaultdict

from rdflib import BNode, Dataset, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS

__version__ = "2026-11-12a"

LACK = Namespace("https://purl.net/climatesense/lack/ns#")
PERSON, COLLECTIVE = LACK.Person, LACK.Collective

PREFIXES = {
    "lack": str(LACK),
    "rdf": str(RDF),
    "rdfs": str(RDFS),
    "owl": str(OWL),
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "schema": "http://schema.org/",
    "schemas": "https://schema.org/",
    "dc": "http://purl.org/dc/elements/1.1/",
    "dcterms": "http://purl.org/dc/terms/",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "foaf": "http://xmlns.com/foaf/0.1/",
    "prov": "http://www.w3.org/ns/prov#",
    "void": "http://rdfs.org/ns/void#",
    "dcat": "http://www.w3.org/ns/dcat#",
}

FORMAT_BY_EXT = {".ttl": "turtle", ".nt": "nt", ".n3": "n3", ".trig": "trig",
                 ".nq": "nquads", ".rdf": "xml", ".owl": "xml", ".jsonld": "json-ld"}


def short(term) -> str:
    """Compact, human-readable form of an RDF term (for tables only)."""
    if isinstance(term, URIRef):
        t = str(term)
        for pfx, ns in PREFIXES.items():
            if t.startswith(ns):
                return f"{pfx}:{t[len(ns):]}"
        return t
    if isinstance(term, BNode):
        return "_:bnode"
    return repr(term)


def namespace_of(uri) -> str:
    t = str(uri)
    cut = max(t.rfind("#"), t.rfind("/"))
    return t[: cut + 1] if cut >= 0 else t


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------

def list_zip(path: str) -> list[dict]:
    with zipfile.ZipFile(path) as zf:
        return [{"member": zi.filename, "bytes": zi.file_size, "compressed_bytes": zi.compress_size,
                 "is_dir": zi.is_dir()} for zi in zf.infolist()]


def _fmt_for(name: str):
    n = name.lower()
    if n.endswith(".gz"):
        n = n[:-3]
    return FORMAT_BY_EXT.get(os.path.splitext(n)[1])


def load_zip_graph(path: str, log=print):
    """Parse every RDF member of the zip (read in memory, never extracted to disk).

    Returns (union_graph, per_file_rows, per_named_graph_rows, per_file_predicate_counts).
    Per-file predicate counts let us see whether asserted/inferred data are split by file.
    """
    g = Graph()
    per_file, per_ng, per_file_pred = [], [], {}
    with zipfile.ZipFile(path) as zf:
        for zi in zf.infolist():
            if zi.is_dir():
                continue
            fmt = _fmt_for(zi.filename)
            if fmt is None:
                per_file.append({"member": zi.filename, "format": None, "status": "skipped (not RDF)"})
                continue
            data = zf.read(zi)
            if zi.filename.lower().endswith(".gz"):
                data = gzip.decompress(data)
            before = len(g)
            if fmt in ("trig", "nquads"):
                ds = Dataset()
                ds.parse(data=data, format=fmt)
                n_quads, preds = 0, Counter()
                for ctx in ds.graphs():
                    n = len(ctx)
                    if n == 0:
                        continue
                    per_ng.append({"member": zi.filename, "named_graph": str(ctx.identifier), "triples": n})
                    for s, p, o in ctx:
                        preds[short(p)] += 1
                        g.add((s, p, o))
                    n_quads += n
                parsed = n_quads
                del ds
            else:
                fg = Graph()
                fg.parse(data=data, format=fmt)
                parsed = len(fg)
                preds = Counter(short(p) for p in fg.predicates(None, None, unique=False))
                g += fg
                del fg
            del data
            per_file.append({"member": zi.filename, "format": fmt, "status": "parsed",
                             "parsed_triples": parsed, "new_unique_in_union": len(g) - before})
            per_file_pred[zi.filename] = preds
            log(f"parsed {zi.filename} [{fmt}]: {parsed:,} triples (union now {len(g):,})")
    return g, per_file, per_ng, per_file_pred


# --------------------------------------------------------------------------------------
# Ontology
# --------------------------------------------------------------------------------------

def _class_list(og: Graph, node) -> list:
    """Expand owl:unionOf lists; otherwise return [node]."""
    if isinstance(node, BNode):
        for lst in og.objects(node, OWL.unionOf):
            return list(Collection(og, lst))
    return [node]


def ontology_schema(og: Graph) -> dict:
    """Extract property axioms from the ontology graph."""
    obj_props = set(og.subjects(RDF.type, OWL.ObjectProperty))
    sym = set(og.subjects(RDF.type, OWL.SymmetricProperty))
    trans = set(og.subjects(RDF.type, OWL.TransitiveProperty))
    func = set(og.subjects(RDF.type, OWL.FunctionalProperty))
    dt_props = set(og.subjects(RDF.type, OWL.DatatypeProperty))
    ann_props = set(og.subjects(RDF.type, OWL.AnnotationProperty))
    classes = set(og.subjects(RDF.type, OWL.Class)) | set(og.subjects(RDF.type, RDFS.Class))

    inverse = defaultdict(set)
    for a, b in og.subject_objects(OWL.inverseOf):
        inverse[a].add(b)
        inverse[b].add(a)
    for p in sym:
        inverse[p].add(p)

    supers = defaultdict(set)
    for a, b in og.subject_objects(RDFS.subPropertyOf):
        supers[a].add(b)

    def all_supers(p):
        seen, stack = set(), list(supers.get(p, ()))
        while stack:
            q = stack.pop()
            if q not in seen:
                seen.add(q)
                stack.extend(supers.get(q, ()))
        return seen

    domain, rng = defaultdict(set), defaultdict(set)
    for p, d in og.subject_objects(RDFS.domain):
        domain[p].update(_class_list(og, d))
    for p, r in og.subject_objects(RDFS.range):
        rng[p].update(_class_list(og, r))

    every = obj_props | dt_props | set(inverse) | set(supers) | set(domain) | set(rng)
    rows = []
    for p in sorted(every, key=str):
        kinds = [k for k, s in [("ObjectProperty", obj_props), ("DatatypeProperty", dt_props),
                                ("AnnotationProperty", ann_props), ("Symmetric", sym),
                                ("Transitive", trans), ("Functional", func)] if p in s]
        rows.append({
            "property": short(p),
            "kinds": "|".join(kinds),
            "domain": "|".join(sorted(short(c) for c in domain.get(p, ()))),
            "range": "|".join(sorted(short(c) for c in rng.get(p, ()))),
            "inverseOf": "|".join(sorted(short(q) for q in inverse.get(p, ()) if q != p)),
            "symmetric": p in sym,
            "subPropertyOf": "|".join(sorted(short(q) for q in supers.get(p, ()))),
            "all_superproperties": "|".join(sorted(short(q) for q in all_supers(p))),
            "label": "; ".join(str(l) for l in og.objects(p, RDFS.label)),
        })
    return {
        "object_properties": obj_props, "datatype_properties": dt_props, "symmetric": sym,
        "transitive": trans, "inverse": dict(inverse), "supers": dict(supers),
        "all_supers": {p: all_supers(p) for p in every}, "domain": dict(domain), "range": dict(rng),
        "classes": classes, "rows": rows,
    }


# --------------------------------------------------------------------------------------
# Data-graph analyses
# --------------------------------------------------------------------------------------

def predicate_histogram(g: Graph) -> Counter:
    return Counter(g.predicates(None, None, unique=False))


def entity_types(g: Graph) -> dict:
    """node -> set of LACK classes (Person/Collective)."""
    types = defaultdict(set)
    for cls in (PERSON, COLLECTIVE):
        for s in g.subjects(RDF.type, cls):
            types[s].add(cls)
    return types


def reified_statements(g: Graph, max_examples: int = 3):
    """Collect rdf:Statement records.

    Returns dict with rows [(stmt, s, p, o)], malformed counts, property usage, examples.
    """
    nodes = set(g.subjects(RDF.type, RDF.Statement)) | set(g.subjects(RDF.subject, None))
    rows, malformed = [], Counter()
    prop_triples, prop_stmts = Counter(), Counter()
    examples = defaultdict(list)
    core = {RDF.type, RDF.subject, RDF.predicate, RDF.object}
    for st in nodes:
        s = list(g.objects(st, RDF.subject))
        p = list(g.objects(st, RDF.predicate))
        o = list(g.objects(st, RDF.object))
        if not (len(s) == len(p) == len(o) == 1):
            malformed[f"subject={len(s)},predicate={len(p)},object={len(o)}"] += 1
        else:
            rows.append((st, s[0], p[0], o[0]))
        seen = set()
        for pp, val in g.predicate_objects(st):
            prop_triples[pp] += 1
            seen.add(pp)
            if pp not in core and len(examples[pp]) < max_examples:
                examples[pp].append(str(val)[:120])
        for pp in seen:
            prop_stmts[pp] += 1
    return {"nodes": nodes, "rows": rows, "malformed": malformed, "prop_triples": prop_triples,
            "prop_stmts": prop_stmts, "examples": dict(examples),
            "typed_as_statement": sum(1 for _ in g.subjects(RDF.type, RDF.Statement))}


def closure(facts: set, schema: dict) -> set:
    """Forward-chain inverse, symmetric and subPropertyOf rules to a fixpoint."""
    inv, sup = schema["inverse"], schema["all_supers"]
    out, frontier = set(facts), set(facts)
    while frontier:
        new = set()
        for s, p, o in frontier:
            for q in inv.get(p, ()):
                t = (o, q, s)
                if t not in out:
                    new.add(t)
            for q in sup.get(p, ()):
                t = (s, q, o)
                if t not in out:
                    new.add(t)
        out |= new
        frontier = new
    return out


def explain_inferred(inferred: set, asserted: set, schema: dict) -> Counter:
    """Label each non-reified relation triple by the simplest rule that derives it."""
    inv, sup = schema["inverse"], schema["all_supers"]
    one_inv = {(o, q, s) for s, p, o in asserted for q in inv.get(p, ())}
    one_sup = {(s, q, o) for s, p, o in asserted for q in sup.get(p, ())}
    full = closure(asserted, schema)
    labels = Counter()
    for t in inferred:
        p = t[1]
        if t in one_inv:
            lab = "inverse/symmetric of an asserted fact"
        elif t in one_sup:
            lab = "superproperty of an asserted fact"
        elif t in full:
            lab = "multi-step entailment"
        else:
            lab = "NOT derivable from asserted facts + ontology"
        labels[(short(p), lab)] += 1
    return labels, full


def domain_range_violations(facts, types: dict, schema: dict) -> Counter:
    """Count asserted facts whose endpoints are untyped or violate declared domain/range."""
    out = Counter()
    for s, p, o in facts:
        P = short(p)
        if isinstance(o, Literal):
            out[(P, "object is a literal")] += 1
            continue
        st, ot = types.get(s, set()), types.get(o, set())
        if not st:
            out[(P, "subject has no Person/Collective type")] += 1
        if not ot:
            out[(P, "object has no Person/Collective type")] += 1
        dom, rng = schema["domain"].get(p), schema["range"].get(p)
        if dom and st and not (st & dom):
            out[(P, "subject type outside declared domain")] += 1
        if rng and ot and not (ot & rng):
            out[(P, "object type outside declared range")] += 1
    return out


def triple_accounting(g: Graph, stmt_nodes: set, asserted: set, relation_preds: set,
                      entity_nodes: set) -> Counter:
    """Assign every triple in the union graph to exactly one bucket."""
    buckets = Counter()
    for s, p, o in g:
        if s in stmt_nodes:
            b = "reification record (subject is an rdf:Statement)"
        elif p == RDF.type:
            b = "rdf:type"
        elif p in relation_preds and isinstance(o, URIRef):
            b = "relation: asserted (has statement record)" if (s, p, o) in asserted \
                else "relation: inferred (no statement record)"
        elif p == OWL.sameAs:
            b = "owl:sameAs " + ("(LACK entity -> LACK entity)" if o in entity_nodes
                                 else "(-> external)")
        elif p == RDFS.seeAlso:
            b = "rdfs:seeAlso"
        elif isinstance(o, Literal):
            b = f"literal-valued: {short(p)}"
        elif str(s).startswith(str(LACK)):
            b = "ontology/schema (subject in lack: namespace)"
        else:
            b = f"other: {short(p)}"
        buckets[b] += 1
    return buckets


def external_domains(g: Graph, pred, entity_nodes: set) -> Counter:
    out = Counter()
    for s, o in g.subject_objects(pred):
        if o in entity_nodes:
            out["(LACK entity)"] += 1
        elif isinstance(o, URIRef):
            t = str(o)
            host = t.split("/")[2] if "://" in t else t[:30]
            out[host] += 1
        else:
            out["(literal/bnode)"] += 1
    return out
