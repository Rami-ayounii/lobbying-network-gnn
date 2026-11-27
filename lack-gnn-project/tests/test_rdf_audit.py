"""Synthetic test for src/rdf_audit.py. Run: uv run --no-project --with rdflib python tests/test_rdf_audit.py"""
import io
import os
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import rdf_audit as ra  # noqa: E402
from rdflib import Graph, URIRef  # noqa: E402

ONTO = """
@prefix lack: <https://purl.net/climatesense/lack/ns#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
lack:Person a owl:Class . lack:Collective a owl:Class .
lack:associatedWith a owl:ObjectProperty, owl:SymmetricProperty .
lack:memberOf a owl:ObjectProperty ; rdfs:domain lack:Person ; rdfs:range lack:Collective ;
  owl:inverseOf lack:hasMember ; rdfs:subPropertyOf lack:associatedWith .
lack:hasMember a owl:ObjectProperty ; rdfs:subPropertyOf lack:associatedWith .
lack:employedBy a owl:ObjectProperty ; rdfs:subPropertyOf lack:associatedWith ;
  rdfs:domain lack:Person ; rdfs:range [ owl:unionOf ( lack:Collective ) ] .
lack:leadsAt a owl:ObjectProperty ; rdfs:subPropertyOf lack:employedBy .
"""

KG = """
@prefix lack: <https://purl.net/climatesense/lack/ns#> .
@prefix e: <https://example.org/entity/> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
e:alice a lack:Person . e:org a lack:Collective . e:bob a lack:Person, lack:Collective .
e:alice lack:memberOf e:org .
[] a rdf:Statement ; rdf:subject e:alice ; rdf:predicate lack:memberOf ; rdf:object e:org ; lack:source "u1" .
[] a rdf:Statement ; rdf:subject e:alice ; rdf:predicate lack:memberOf ; rdf:object e:org ; lack:source "u2" .
e:bob lack:leadsAt e:org .
[] a rdf:Statement ; rdf:subject e:bob ; rdf:predicate lack:leadsAt ; rdf:object e:org .
e:org lack:hasMember e:alice .
e:bob lack:employedBy e:org .
e:alice lack:associatedWith e:org . e:org lack:associatedWith e:alice .
e:org lack:hasMember e:bob .
e:alice owl:sameAs <http://www.wikidata.org/entity/Q1> .
"""


def main():
    tmp = tempfile.mkdtemp()
    zpath = os.path.join(tmp, "KG.zip")
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("kg/lack.ttl", KG)
        zf.writestr("README.txt", "not rdf")
    g, per_file, _, _ = ra.load_zip_graph(zpath, log=lambda *a: None)
    assert [r["status"] for r in per_file] == ["parsed", "skipped (not RDF)"], per_file

    schema = ra.ontology_schema(Graph().parse(data=ONTO, format="turtle"))
    L = ra.LACK
    assert L.hasMember in schema["inverse"][L.memberOf] and L.memberOf in schema["inverse"][L.hasMember]
    assert L.associatedWith in schema["inverse"][L.associatedWith]          # symmetric
    assert schema["all_supers"][L.leadsAt] == {L.employedBy, L.associatedWith}
    assert schema["range"][L.employedBy] == {L.Collective}                  # unionOf expanded

    R = ra.reified_statements(g)
    assert len(R["rows"]) == 3 and not R["malformed"]
    assert R["prop_stmts"][L.source] == 2

    rel = schema["object_properties"]
    from collections import Counter
    ev = Counter((s, p, o) for _, s, p, o in R["rows"] if p in rel)
    asserted = set(ev)
    assert len(asserted) == 2 and sum(ev.values()) == 3
    direct = {(s, p, o) for p in rel for s, o in g.subject_objects(p)}
    inferred = direct - asserted
    labels, full = ra.explain_inferred(inferred, asserted, schema)
    E = URIRef("https://example.org/entity/")
    lab = {k: v for k, v in labels.items()}
    assert lab[("lack:hasMember", "inverse/symmetric of an asserted fact")] == 1
    assert lab[("lack:employedBy", "superproperty of an asserted fact")] == 1
    assert lab[("lack:hasMember", "NOT derivable from asserted facts + ontology")] == 1   # org hasMember bob
    assert ("lack:associatedWith", "superproperty of an asserted fact") in lab
    missing = full - direct          # e.g. bob associatedWith org, org associatedWith bob
    assert any(p == L.associatedWith for _, p, _ in missing)

    types = ra.entity_types(g)
    dr = ra.domain_range_violations(asserted, types, schema)
    assert sum(dr.values()) == 0, dr   # bob is Person+Collective so leadsAt (no domain) ok

    ent = set(types)
    acc = ra.triple_accounting(g, R["nodes"], asserted, rel, ent)
    assert sum(acc.values()) == len(g)
    assert acc["relation: asserted (has statement record)"] == 2
    assert acc["owl:sameAs (-> external)"] == 1
    print("all rdf_audit tests passed;", dict(acc))


if __name__ == "__main__":
    main()
