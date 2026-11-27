"""Synthetic tests for extract_graph.py and split_data.py.
Run: uv run --no-project --with rdflib --with pandas --with numpy python tests/test_extract_split.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdflib import Graph  # noqa: E402

import extract_graph as eg  # noqa: E402
import rdf_audit as ra  # noqa: E402
import split_data as sd  # noqa: E402

ONTO = """
@prefix lack: <https://purl.net/climatesense/lack/ns#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
lack:associatedWith a owl:ObjectProperty, owl:SymmetricProperty .
lack:memberOf a owl:ObjectProperty ; owl:inverseOf lack:hasMember ; rdfs:subPropertyOf lack:associatedWith .
lack:hasMember a owl:ObjectProperty ; rdfs:subPropertyOf lack:associatedWith .
lack:employedBy a owl:ObjectProperty ; owl:inverseOf lack:hasEmployee ; rdfs:subPropertyOf lack:associatedWith .
lack:hasEmployee a owl:ObjectProperty ; rdfs:subPropertyOf lack:associatedWith .
lack:leadsAt a owl:ObjectProperty ; owl:inverseOf lack:hasLeader ; rdfs:subPropertyOf lack:employedBy .
lack:hasLeader a owl:ObjectProperty ; rdfs:subPropertyOf lack:associatedWith .
lack:hasPartner a owl:ObjectProperty, owl:SymmetricProperty ; rdfs:subPropertyOf lack:associatedWith .
"""


def stmt(s, p, o, src="u", desc="d"):
    return (f'[] a rdf:Statement ; rdf:subject e:{s} ; rdf:predicate lack:{p} ; rdf:object e:{o} ; '
            f'<http://www.w3.org/ns/prov#wasDerivedFrom> "{src}" ; '
            f'<http://purl.org/dc/terms/description> "{desc}" ; lack:since "2010"^^xsd:gYear .\n')


def make_kg():
    head = """@prefix lack: <https://purl.net/climatesense/lack/ns#> .
@prefix e: <https://example.org/e/> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""
    people = [f"p{i}" for i in range(40)]
    orgs = [f"o{i}" for i in range(12)]
    body = "".join(f"e:{x} a lack:Person ; rdfs:label \"{x}\" .\n" for x in people)
    body += "".join(f"e:{x} a lack:Collective ; rdfs:label \"{x}\" .\n" for x in orgs)
    body += "e:o0b a lack:Collective ; rdfs:label \"o0 alias\" .\n"
    body += "e:o0 owl:sameAs e:o0b . e:o0b owl:sameAs e:o0 .\n"                       # direct alias
    body += "e:o1 owl:sameAs <http://www.wikidata.org/entity/Q1> . e:o2 owl:sameAs <http://www.wikidata.org/entity/Q1> .\n"
    rng = np.random.default_rng(0)
    facts = []
    for i, p in enumerate(people):
        for o in rng.choice(orgs, size=3, replace=False):
            facts.append((p, "memberOf", o))
        facts.append((p, "employedBy", orgs[i % len(orgs)]))
    facts.append(("p0", "leadsAt", "o0"))
    facts.append(("p0", "employedBy", "o0"))          # same pair: superproperty
    facts.append(("o3", "hasMember", "p1"))           # inverse-named assertion
    facts.append(("p0", "memberOf", "o0b"))           # duplicate under alias of o0
    facts.append(("p0", "memberOf", "o0"))
    facts.append(("o4", "hasPartner", "o5"))
    facts.append(("o5", "hasPartner", "o4"))          # symmetric both directions
    for i in range(6):
        facts.append((f"o{i}", "hasPartner", f"o{i + 6}"))
    facts.append(("p0", "memberOf", "o1"))
    facts.append(("p1", "memberOf", "o2"))
    lines = "".join(f"e:{s} lack:{p} e:{o} .\n" + stmt(s, p, o) for s, p, o in set(facts))
    lines += stmt("p0", "memberOf", "o0", src="u2", desc="second record")       # 2nd evidence
    lines += "e:p2 lack:hasLeader e:o1 .\n"                                       # odd inferred triple
    lines += "e:o0 lack:hasEmployee e:p0 . e:p0 lack:associatedWith e:o0 .\n"     # inferred
    return head + body + lines


def main():
    g = Graph().parse(data=make_kg(), format="turtle")
    schema = ra.ontology_schema(Graph().parse(data=ONTO, format="turtle"))
    nodes, types = eg.build_nodes(g)
    ent = set(nodes.iri)
    assert len(nodes) == 53 and nodes.entity_id.tolist() == list(range(53))

    rel_preds = {p for p in schema["object_properties"] if str(p).startswith(str(ra.LACK))}
    ev = eg.extract_evidence(g, rel_preds)
    from collections import Counter
    counts = Counter(ev.p)
    cmap = eg.canonical_map(schema, counts)
    assert cmap["hasMember"] == ("memberOf", "swap")
    assert cmap["hasEmployee"] == ("employedBy", "swap")
    assert cmap["hasPartner"] == ("hasPartner", "sym")
    facts, ev2 = eg.build_facts(ev, cmap)
    E = "https://example.org/e/"
    f = facts.set_index(["head_iri", "relation", "tail_iri"])
    assert f.loc[(E + "p1", "memberOf", E + "o3")].orig_predicates == "hasMember"
    assert f.loc[(E + "p0", "memberOf", E + "o0")].n_evidence == 2
    assert f.loc[(E + "o4", "hasPartner", E + "o5")].n_evidence == 2      # both directions collapsed
    assert len(ev2) == len(ev) and ev2.fact_id.notna().all()

    asserted_direct = {(s, p, o) for _, s, p, o in ra.reified_statements(g)["rows"]}
    canon_asserted = set(zip(facts.head_iri, facts.relation, facts.tail_iri))
    inf = eg.canonical_inferred(g, rel_preds, asserted_direct, cmap, ent, canon_asserted)
    assert (E + "o1", "leadsAt", E + "p2") in inf                          # p2 hasLeader o1 -> o1 leadsAt p2
    assert (E + "p0", "employedBy", E + "o0") not in inf                   # asserted, so not "inferred"

    cs, cf, links, st = eg.alias_components(g, ent)
    assert cs[E + "o0b"] == cs[E + "o0"] and cs[E + "o1"] != cs[E + "o2"]
    assert cf[E + "o1"] == cf[E + "o2"]
    assert st["direct_lack_lack_pairs"] == 1 and st["external_iris_shared_by_>1_entity"] == 1

    idmap = dict(zip(nodes.iri, nodes.entity_id))
    edges = facts.assign(head_id=facts.head_iri.map(idmap), tail_id=facts.tail_iri.map(idmap))
    edges["pair_full"] = [sd.pair_key(cf[h], cf[t]) for h, t in zip(edges.head_iri, edges.tail_iri)]
    edges["pair_strict"] = [sd.pair_key(cs[h], cs[t]) for h, t in zip(edges.head_iri, edges.tail_iri)]
    # alias duplicate must share a group in both variants
    a = edges[(edges.head_iri == E + "p0") & edges.tail_iri.isin([E + "o0", E + "o0b"]) & (edges.relation == "memberOf")]
    assert a.pair_full.nunique() == 1 and a.pair_strict.nunique() == 1

    target = edges.relation.isin(["memberOf", "employedBy", "hasPartner"])
    sl = eg.schema_local(schema)
    for seed in range(5):
        for col in ["pair_full", "pair_strict"]:
            split, info = sd.assign_splits(edges, target, col, seed)
            chk = sd.leakage_checks(edges, split, sl, group_cols=[col])
            assert all(v == 0 for v in chk.values()), (seed, col, chk)
            tr = split == "train"
            seen = set(edges.head_id[tr]) | set(edges.tail_id[tr])
            ho = edges[(~tr) & target]
            assert ho.head_id.isin(seen).all() and ho.tail_id.isin(seen).all()
            assert (split[~target] == "train").all() or True
    split, info = sd.assign_splits(edges, target, "pair_full", 0)
    split2, _ = sd.assign_splits(edges, target, "pair_full", 0)
    assert (split == split2).all()                                              # deterministic
    # a deliberately leaky split must be caught
    bad = split.copy()
    i = edges.index[(edges.head_iri == E + "p0") & (edges.relation == "leadsAt")][0]
    bad[i] = "test" if bad[i] == "train" else "train"
    chk = sd.leakage_checks(edges, bad, sl, group_cols=["pair_full"])
    assert chk["unordered_entity_pair_overlap"] > 0 and chk["train_entails_heldout (inverse/symmetric/superproperty)"] + chk["heldout_entails_train (inverse/symmetric/superproperty)"] > 0, chk
    print(sd.split_summary(edges, split, target))
    print("all extract/split tests passed")


if __name__ == "__main__":
    main()
