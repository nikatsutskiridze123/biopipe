"""seed_synonyms.py — populate the KG resolver dictionary (the `synonyms` table).

Two layers, matching the safety rule "full phrases are safe, abbreviations need a scope":

  * CURATED — hand-verified, SCOPED abbreviations for the high-collision biomedical acronyms
    (AD, PD, MS, ...). Offline, zero network. An abbreviation is stored SCOPED so it only fires
    in context: AD @ nervous_system -> Alzheimer disease; AD @ integumentary -> atopic dermatitis.
    Never a bare global alias.

  * OLS enrichment — for a term (or every term already in the KG), pull its ontology synonyms and
    store the FULL-PHRASE ones UNSCOPED (safe, deterministic recall). Abbreviations from OLS are
    SKIPPED here (OLS tags them type='abbreviation') — they need a verified scope, so curate them.

Run:
  py seed_synonyms.py --curated                        # load the curated scoped abbreviations
  py seed_synonyms.py --kg-terms                        # enrich every term already in the KG
  py seed_synonyms.py --term MONDO:0004975:disease      # enrich one CURIE
  py seed_synonyms.py --backbone                        # Story B1: write is_a/part_of ancestry edges
  py seed_synonyms.py --backbone --offline              #   ... cache-only (no network), for rebuilds

The backbone import (Story B1) fetches each term's OLS ancestors ONCE and caches them to
ontology_backbone_cache.json, so a subsequent rebuild is fully offline and deterministic. Only
same-namespace parents are written (the ols_candidates guard), and part_of is used for UBERON
tissue lineage while is_a is used for CL / MONDO / EFO subsumption.
"""
from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "graph_store"))
import harmonize_agent as ha          # noqa: E402
from graph_store import Edge, Node, open_store     # noqa: E402

BACKBONE_CACHE = HERE / "ontology_backbone_cache.json"

# (alias, term_id, field, scope, label) — scope uses ha._SYSTEM_OF tags; "" = unscoped (unambiguous).
# Verified against OLS. The neuro acronyms are scoped nervous_system so they only resolve in a neural
# context; AD carries BOTH meanings to disambiguate by tissue.
CURATED = [
    ("AD",   "MONDO:0004975", "disease", "nervous_system", "Alzheimer disease"),
    ("AD",   "MONDO:0004980", "disease", "integumentary",  "atopic dermatitis"),
    ("PD",   "MONDO:0005180", "disease", "nervous_system", "Parkinson disease"),
    ("MS",   "MONDO:0005301", "disease", "nervous_system", "multiple sclerosis"),
    ("ALS",  "MONDO:0004976", "disease", "nervous_system", "amyotrophic lateral sclerosis"),
    ("HD",   "MONDO:0007739", "disease", "nervous_system", "Huntington disease"),
    ("T2D",  "MONDO:0005148", "disease", "",               "type 2 diabetes mellitus"),
    ("T2DM", "MONDO:0005148", "disease", "",               "type 2 diabetes mellitus"),
    ("T1D",  "MONDO:0005147", "disease", "",               "type 1 diabetes mellitus"),
    ("T1DM", "MONDO:0005147", "disease", "",               "type 1 diabetes mellitus"),
]


def seed_curated(store):
    for alias, tid, field, scope, label in CURATED:
        store.add_synonym(tid, alias, field=field, scope=scope, source="curated",
                          confidence=0.92, label=label)
    return len(CURATED)


def _ols_synonyms(onto, curie):
    """(label, [full-phrase synonyms]) for a CURIE from OLS4 — abbreviations and <=4-char aliases
    are excluded (those get a verified scope via CURATED, not an unscoped bulk row)."""
    iri = "http://purl.obolibrary.org/obo/" + curie.replace(":", "_")
    url = f"https://www.ebi.ac.uk/ols4/api/ontologies/{onto}/terms?iri=" + urllib.parse.quote(iri, safe="")
    try:
        d = json.load(urllib.request.urlopen(url, timeout=30))
        t = d.get("_embedded", {}).get("terms", [{}])[0]
    except Exception:
        return "", []
    label = t.get("label", "") or ""
    abbr = {(o.get("name") or "").strip().lower()
            for o in (t.get("obo_synonym") or []) if o.get("type") == "abbreviation"}
    phrases = []
    for s in (t.get("synonyms") or []):
        low = (s or "").strip().lower()
        if low and low != label.lower() and low not in abbr and len(low.replace(" ", "")) > 4:
            phrases.append(s.strip())
    return label, phrases


def seed_from_ols(store, curie, field):
    """Add a term's FULL-PHRASE ontology synonyms UNSCOPED (deterministic recall). Returns count."""
    onto = ha.FIELD_ONTOLOGY.get(field)
    if not onto:
        return 0
    label, phrases = _ols_synonyms(onto, curie)
    n = 0
    for s in dict.fromkeys(phrases):
        store.add_synonym(curie, s, field=field, source="ontology", confidence=0.95, label=label)
        n += 1
    return n


def seed_kg_terms(store, limit=None):
    """Enrich every ontology-term node already in the KG with its OLS full-phrase synonyms."""
    rows = store.query("SELECT node_id, field FROM nodes WHERE kind='term' AND field IS NOT NULL")
    total = 0
    for i, r in enumerate(rows):
        if limit and i >= limit:
            break
        total += seed_from_ols(store, r["node_id"], r["field"])
    return len(rows), total


# ---- Story B1: ontology BACKBONE (ancestry edges) ---------------------------
def _prefix_of(curie):
    return str(curie).split(":", 1)[0].upper()


def _fetch_ols_ancestors(curie, field):
    """A term's ancestor CURIEs from OLS4 (hierarchicalAncestors — is_a plus the ontology's default
    partonomy, e.g. part_of for UBERON). The SAME namespace guard as ha.ols_candidates is applied:
    only parents whose CURIE prefix matches the child's namespace are kept, so no off-namespace /
    imported parent (a PATO quality, a CL id on a UBERON term, ...) is ever returned. Network call —
    callers CACHE the result so a rebuild is offline & deterministic. [] on any error / unknown field."""
    onto = ha.FIELD_ONTOLOGY.get(field)
    if not onto:
        return []
    iri = "http://purl.obolibrary.org/obo/" + curie.replace(":", "_")
    # OLS wants the IRI double-URL-encoded in the path segment.
    seg = urllib.parse.quote(urllib.parse.quote(iri, safe=""), safe="")
    url = (f"https://www.ebi.ac.uk/ols4/api/ontologies/{onto}/terms/{seg}"
           f"/hierarchicalAncestors?size=500")
    try:
        d = json.load(urllib.request.urlopen(url, timeout=30))
        terms = d.get("_embedded", {}).get("terms", [])
    except Exception:
        return []
    prefix = _prefix_of(curie) + ":"
    out, seen = [], set()
    for t in terms:
        oid = (t.get("obo_id") or "").strip()
        if oid and oid != curie and oid.upper().startswith(prefix) and oid not in seen:
            seen.add(oid); out.append(oid)
    return out


def seed_ontology_backbone(store, terms=None, cache_path=None, offline=False):
    """Write the ontology BACKBONE: for each KG term node, its same-namespace OLS ancestors become
    is_a / part_of edges (part_of for UBERON tissue, is_a for CL/MONDO/EFO). Two invariants:

      * NAMESPACE GUARD — identical to ha.ols_candidates: every written edge's src and dst share the
        child's namespace prefix, so no off-namespace / imported parent is imported. Re-applied to
        cached rows too, so a hand-edited cache can never smuggle an off-namespace edge in.
      * OFFLINE / DETERMINISTIC — fetched ancestors are CACHED to a JSON file (like the synonym
        seeds); once cached, a rebuild does zero network I/O and is byte-stable. `offline=True`
        forbids fetching entirely (cache-only), for tests and reproducible rebuilds.

    `terms` = iterable of (curie, field); default = every term node in the store. Returns
    (n_terms_considered, n_edges_written). A missing parent is created as a minimal placeholder term
    node (label=CURIE, field = the child's field) so the lineage is actually WALKABLE by
    neighbors()/ancestors() — an existing node's label is never clobbered (get_node guard)."""
    cache_path = Path(cache_path) if cache_path else BACKBONE_CACHE
    cache = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    if terms is None:
        terms = [(r["node_id"], r["field"]) for r in
                 store.query("SELECT node_id, field FROM nodes WHERE kind='term' AND field IS NOT NULL")]
    else:
        terms = list(terms)
    n_edges, dirty = 0, False
    for curie, field in terms:
        prefix = _prefix_of(curie) + ":"
        rel = "part_of" if ha.FIELD_ONTOLOGY.get(field) == "uberon" else "is_a"
        if curie in cache:
            parents = cache[curie]
        elif offline:
            continue                                   # cache-only mode: never hit the network
        else:
            parents = _fetch_ols_ancestors(curie, field)
            cache[curie] = parents; dirty = True
        for p in parents:
            if not str(p).upper().startswith(prefix):  # namespace guard (defensive on cached rows)
                continue
            if not store.get_node(p):                  # placeholder so the edge is walkable; never
                store.add_node(Node(p, "term", p, field))   # clobbers an already-labeled term node
            store.add_edge(Edge(curie, p, rel, {"source": "ontology", "reported_by": "ols"}))
            n_edges += 1
    if dirty:
        cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
    return len(terms), n_edges


def main():
    ha.load_env_file()
    store = open_store({"backend": "sqlite", "path": str(ha.KG_DB)})
    did = False
    if "--curated" in sys.argv:
        print(f"curated : +{seed_curated(store)} scoped abbreviation(s)"); did = True
    term = ha._arg("--term")
    if term and ":" in term:
        curie, field = term.rsplit(":", 1)
        print(f"{curie}: +{seed_from_ols(store, curie, field)} full-phrase synonym(s)"); did = True
    if "--kg-terms" in sys.argv:
        nterms, nsyn = seed_kg_terms(store)
        print(f"kg-terms: enriched {nterms} term(s) -> +{nsyn} synonym(s)"); did = True
    if "--backbone" in sys.argv:                       # Story B1: ancestry edges (is_a/part_of)
        offline = "--offline" in sys.argv
        nterms, nedges = seed_ontology_backbone(store, offline=offline)
        print(f"backbone: {nterms} term(s) -> +{nedges} ancestor edge(s)"
              f"{' [cache-only]' if offline else ''}"); did = True
    if not did:
        print("usage: py seed_synonyms.py [--curated] [--kg-terms] "
              "[--term MONDO:0004975:disease] [--backbone [--offline]]")
    total = store.query("SELECT COUNT(*) AS c FROM synonyms")[0]["c"]
    store.close()
    print(f"synonyms table now holds {total} row(s)")


if __name__ == "__main__":
    main()
