"""Unit tests for Story A2 — per-mapping evidence trail (edges.evidence).

Deterministic, offline (llm_fn=None, OLS patched to []): no network, no LLM. Proves:
  * evidence is non-null JSON with the expected keys on a committed mapping;
  * the chosen term_id is IN the recorded candidate list AND matches the field namespace;
  * term_id selection is byte-identical pre/post this change (evidence is additive metadata);
  * an acronym-guard abstention lists the competing candidates, surfaces NO answer, and adds
    zero LLM calls (USAGE['calls'] unchanged);
  * write_back persists evidence into edges.evidence (SqliteBackend round-trip);
  * SqliteBackend and Neo4jBackend expose an identical evidence payload (backend parity);
  * build_graph.map_evidence emits the same shape so a rebuild is no longer 0/evidence.

Run:  py -m unittest test_evidence_trail -v      (from harmonization_agent/)
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "graph_store"))
sys.path.insert(0, str(HERE.parent / "knowledge_graph"))
import harmonize_agent as ha              # noqa: E402
from graph_store import Edge, Node, Neo4jBackend, open_store  # noqa: E402

# Frozen pre-change output of harmonize_one over the fixture set below (captured from the
# ORIGINAL code before Story A2). The post-change run MUST reproduce these exactly — evidence
# is additive metadata and MUST NOT change which term_id is selected.
BASELINE_TERM_IDS = {
    ("cell_type", "T cell", None): "CL:0000084",
    ("cell_type", "T-cell", None): "CL:0000084",
    ("cell_type", "hepatocyte", None): "CL:0000182",
    ("tissue", "liver tissue", None): "UBERON:0002107",
    ("disease", "AD", (("tissue", "brain"),)): "MONDO:0004975",
    ("disease", "AD", (("tissue", "skin"),)): "MONDO:0004980",
    ("disease", "AD", None): "",
}
MIN_KEYS = {"tier", "ordered_candidate_curies", "chosen_term_id", "scope", "reasoning"}


def _seed_store(path):
    """A tiny deterministic KG: a few term nodes + a scoped-acronym collision (AD)."""
    s = open_store({"backend": "sqlite", "path": str(path)})
    for nid, lbl, fld in [
        ("CL:0000084", "T cell", "cell_type"),
        ("CL:0000182", "hepatocyte", "cell_type"),
        ("UBERON:0002107", "liver", "tissue"),
        ("MONDO:0004975", "Alzheimer disease", "disease"),
        ("MONDO:0004980", "atopic dermatitis", "disease"),
    ]:
        s.add_node(Node(nid, "term", lbl, fld))
    s.add_synonym("MONDO:0004975", "AD", field="disease", scope="nervous_system",
                  source="curated", confidence=0.95, label="Alzheimer disease")
    s.add_synonym("MONDO:0004980", "AD", field="disease", scope="integumentary",
                  source="curated", confidence=0.95, label="atopic dermatitis")
    return s


def _terms(store):
    out = {}
    for r in store.query("SELECT node_id, field, label FROM nodes WHERE kind='term'"):
        out.setdefault(r["field"] or "other", []).append((r["node_id"], r["label"]))
    return out


class _OfflineStoreTest(unittest.TestCase):
    """Base: seeded temp store + OLS forced offline (returns []) so tier-2 needs no network."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.src = self.tmp / "kg.sqlite"
        self.store = _seed_store(self.src)
        self.terms = _terms(self.store)
        self._real_ols = ha.ols_candidates
        ha.ols_candidates = lambda *a, **k: []

    def tearDown(self):
        ha.ols_candidates = self._real_ols
        self.store.close()
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestTermIdUnchangedPrePost(_OfflineStoreTest):
    """AC: every term_id byte-identical pre/post — evidence must not change the selection."""

    def test_selection_matches_frozen_baseline(self):
        for (field, raw, ctx_t), expected in BASELINE_TERM_IDS.items():
            ctx = dict(ctx_t) if ctx_t else None
            res = ha.harmonize_one(field, raw, self.terms, None, store=self.store, context=ctx)
            self.assertEqual(res["term_id"], expected, f"{field}/{raw}/{ctx}")


class TestEvidencePresentAndGrounded(_OfflineStoreTest):
    """AC: evidence is non-null JSON with the min keys; chosen term_id in candidates + namespace."""

    def _assert_grounded(self, res, field):
        ev = res["evidence"]
        self.assertIsInstance(ev, dict)
        self.assertTrue(MIN_KEYS <= set(ev), f"missing keys: {MIN_KEYS - set(ev)}")
        # serializable (this is exactly what write_back persists to edges.evidence)
        json.loads(json.dumps(ev))
        chosen = ev["chosen_term_id"]
        self.assertEqual(chosen, res["term_id"])
        if chosen:                                  # committed / non-blank pick
            self.assertIn(chosen, ev["ordered_candidate_curies"])   # grounding guarantee
            self.assertEqual(chosen.split(":")[0].upper(), ev["field_namespace"])  # namespace guard
            self.assertEqual(ev["field_namespace"], ha.FIELD_ONTOLOGY[field].upper())

    def test_resolver_exact_evidence(self):
        res = ha.harmonize_one("cell_type", "T cell", self.terms, None, store=self.store)
        self.assertFalse(res["review"])
        self.assertEqual(res["evidence"]["tier"], "resolver:exact")
        self._assert_grounded(res, "cell_type")

    def test_kg_dict_scoped_evidence(self):
        res = ha.harmonize_one("disease", "AD", self.terms, None, store=self.store,
                               context={"tissue": "brain"})
        self.assertEqual(res["method"], "kg-dict")
        self.assertFalse(res["review"])
        ev = res["evidence"]
        self.assertEqual(ev["tier"], "kg-dict")
        self.assertEqual(ev["scope"], "nervous_system")
        self.assertTrue(ev["kg_dict_candidates"])          # dictionary rows recorded
        self._assert_grounded(res, "disease")


class TestAcronymAbstentionEvidence(_OfflineStoreTest):
    """AC: an ambiguous short alias abstains (blank + review), lists the competing candidates,
    surfaces NO answer, and makes zero extra LLM calls (USAGE['calls'] unchanged)."""

    def test_abstention_records_candidates_no_answer(self):
        before = ha.USAGE["calls"]
        res = ha.harmonize_one("disease", "AD", self.terms, None, store=self.store, context=None)
        self.assertEqual(ha.USAGE["calls"], before)        # no LLM call added
        self.assertEqual(res["term_id"], "")               # abstained
        self.assertTrue(res["review"])
        ev = res["evidence"]
        self.assertEqual(ev["chosen_term_id"], "")         # no candidate surfaced as the answer
        # both competing scoped terms are present in the recorded candidate list
        self.assertIn("MONDO:0004975", ev["ordered_candidate_curies"])
        self.assertIn("MONDO:0004980", ev["ordered_candidate_curies"])
        self.assertGreater(len(ev["ordered_candidate_curies"]), 1)


class TestWriteBackPersistsEvidence(_OfflineStoreTest):
    """AC: write_back commits maps_to with a non-null edges.evidence that parses to the min keys."""

    def test_committed_maps_to_has_evidence(self):
        results = [ha.harmonize_one("cell_type", "T cell", self.terms, None, store=self.store)]
        out_db = self.tmp / "harmonized.sqlite"
        committed = ha.write_back(results, kg_db=self.src, out_db=out_db)
        self.assertEqual(committed, 1)

        s = open_store({"backend": "sqlite", "path": str(out_db)})
        try:
            rows = s.query("SELECT src, dst, evidence FROM edges WHERE rel='maps_to'")
            self.assertEqual(len(rows), 1)
            self.assertIsNotNone(rows[0]["evidence"])       # column populated (was 0/N before)
            ev = json.loads(rows[0]["evidence"])
            self.assertTrue(MIN_KEYS <= set(ev))
            self.assertEqual(ev["chosen_term_id"], rows[0]["dst"])
            self.assertIn(ev["chosen_term_id"], ev["ordered_candidate_curies"])
            # read back through the store API too (neighbors -> _row_to_edge)
            edge = s.neighbors(rows[0]["src"], "maps_to", "out")[0][0]
            self.assertEqual(json.loads(edge.props["evidence"])["chosen_term_id"], rows[0]["dst"])
        finally:
            s.close()

    def test_review_row_not_committed(self):
        # an abstention (blank + review) is never committed -> no maps_to edge, live KG unaffected
        res = ha.harmonize_one("disease", "AD", self.terms, None, store=self.store, context=None)
        out_db = self.tmp / "harmonized2.sqlite"
        committed = ha.write_back([res], kg_db=self.src, out_db=out_db)
        self.assertEqual(committed, 0)


# ----------------------------------------------------------------- backend parity
class _FakeRec:
    def __init__(self, d): self._d = d
    def data(self): return self._d


class _FakeSession:
    def __init__(self, drv): self.drv = drv
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def run(self, cypher, **params):
        self.drv._run(cypher, params)
        return []


class _FakeNeo4jDriver:
    """Minimal in-memory stand-in for the Bolt driver: exercises the REAL Neo4jBackend
    add_node/add_edge/neighbors code paths (SET r += $props) without a server."""

    def __init__(self):
        self.nodes = {}
        self.edges = []

    def session(self, database=None): return _FakeSession(self)
    def verify_connectivity(self): pass
    def close(self): pass

    def _run(self, cypher, params):
        if "MERGE (n:Entity" in cypher:
            self.nodes[params["node_id"]] = {
                "kind": params["kind"], "label": params["label"],
                "field": params["field"], "props": dict(params.get("props") or {})}
        elif "MERGE (a)-[r:" in cypher:                      # add_edge (SET r += $props)
            m = re.search(r"MERGE \(a\)-\[r:(\w+)", cypher)
            self.edges.append({"src": params["src"], "dst": params["dst"],
                               "rel": m.group(1) if m else "REL", "source": params["source"],
                               "props": dict(params.get("props") or {})})

    def execute_query(self, statement, database_=None, **params):
        recs = []
        if "AS eprops" in statement:                         # neighbors
            for e in self.edges:
                if e["src"] == params["id"]:
                    b = self.nodes.get(e["dst"], {})
                    recs.append(_FakeRec({
                        "rel": e["rel"], "eprops": e["props"], "node_id": e["dst"],
                        "kind": b.get("kind"), "label": b.get("label"),
                        "field": b.get("field"), "nprops": b.get("props", {})}))
        elif "properties(n) AS props" in statement:          # get_node
            n = self.nodes.get(params["id"])
            if n:
                recs.append(_FakeRec({"node_id": params["id"], "kind": n["kind"],
                                      "label": n["label"], "field": n["field"], "props": n["props"]}))
        return recs, None, None


class TestBackendParity(unittest.TestCase):
    """AC: the same mapping written through SqliteBackend and Neo4jBackend exposes an identical
    evidence payload when read back via neighbors()/_row_to_edge."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.ev_json = json.dumps({
            "tier": "kg-dict", "ordered_candidate_curies": ["CL:0000084"],
            "chosen_term_id": "CL:0000084", "field_namespace": "CL",
            "scope": "nervous_system", "context_scopes": ["brain", "nervous_system"],
            "reasoning": "dictionary hit"}, ensure_ascii=False)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_and_read(self, store):
        store.add_node(Node("map:x", "mapping", "m"))
        store.add_node(Node("CL:0000084", "term", "T cell", "cell_type"))
        store.add_edge(Edge("map:x", "CL:0000084", "maps_to",
                            {"source": "agent", "confidence": 1.0, "evidence": self.ev_json}))
        edge, _ = store.neighbors("map:x", "maps_to", "out")[0]
        return edge.props["evidence"]

    def test_sqlite_and_neo4j_expose_identical_evidence(self):
        sqlite_store = open_store({"backend": "sqlite", "path": str(self.tmp / "kg.sqlite")})
        try:
            sqlite_ev = self._write_and_read(sqlite_store)
        finally:
            sqlite_store.close()

        neo = Neo4jBackend.__new__(Neo4jBackend)      # bypass __init__ (no real server needed)
        neo.driver = _FakeNeo4jDriver()
        neo.database = "neo4j"
        neo_ev = self._write_and_read(neo)

        self.assertEqual(sqlite_ev, self.ev_json)
        self.assertEqual(neo_ev, self.ev_json)
        self.assertEqual(sqlite_ev, neo_ev)           # backend parity
        # and both parse to the same object
        self.assertEqual(json.loads(sqlite_ev), json.loads(neo_ev))


class TestBuildGraphEvidence(unittest.TestCase):
    """AC: build_graph emits an evidence value on mapping edges so a rebuild is not 0/evidence."""

    def test_map_evidence_shape(self):
        import build_graph as bg
        ev = json.loads(bg.map_evidence("Hepatocytes", "CL:0000182", "exact", 0.98))
        self.assertTrue(MIN_KEYS <= set(ev))
        self.assertEqual(ev["chosen_term_id"], "CL:0000182")
        self.assertIn("CL:0000182", ev["ordered_candidate_curies"])
        self.assertEqual(ev["field_namespace"], "CL")


if __name__ == "__main__":
    unittest.main(verbosity=2)
