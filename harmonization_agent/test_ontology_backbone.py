"""Unit tests for Story B1 — ontology backbone + ancestry-derived scope.

Deterministic and fully offline (pure graph reads / cache-only writes: 0 network, 0 LLM). Proves:
  * ancestors() walks OUTGOING is_a/part_of edges — the mirror of descendants() — via both the
    GraphStore method and the build_graph standalone, with max_depth and multi-rel honored;
  * anatomical_scope() resolves a grounded UBERON CURIE to its coarse system by ANCESTRY, with
    zero substring matching (hippocampus -> nervous_system);
  * _scope_of PREFERS ancestry when the tissue is grounded to a UBERON CURIE (and the _SYSTEM_OF
    substring branch is provably NOT taken — a misleading title does not sway it);
  * _scope_of is BYTE-IDENTICAL to the pre-B1 behavior for every ungrounded free-text tissue;
  * harmonize-time scope derivation is a pure graph read — USAGE['calls'] never moves;
  * seed_ontology_backbone applies the ols_candidates namespace guard (off-namespace parents are
    dropped) and is offline/deterministic (cache-only mode writes edges with no network).

Run:  py -m unittest test_ontology_backbone -v      (from harmonization_agent/)
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "graph_store"))
sys.path.insert(0, str(HERE.parent / "knowledge_graph"))
import build_graph as bg                                  # noqa: E402
import harmonize_agent as ha                              # noqa: E402
import kg_terms as kt                                     # noqa: E402
import seed_synonyms as ss                                # noqa: E402
from graph_store import Edge, Node, open_store            # noqa: E402


def _seed_store(path):
    """Tiny deterministic KG with an is_a cell tree and a part_of UBERON nervous-system chain.

        CL:0000625 (CD8+ ab T)  -is_a->  CL:0000789 (ab T)  -is_a->  CL:0000084 (T cell)
        CL:0000624 (CD4+ ab T)  -is_a->  CL:0000789
        UBERON:0002310 (hippocampal formation) -part_of-> UBERON:0000955 (brain)
            -part_of-> UBERON:0001017 (CNS) -part_of-> UBERON:0001016 (nervous system anchor)
    """
    s = open_store({"backend": "sqlite", "path": str(path)})
    for nid, lbl, fld in [
        ("CL:0000625", "CD8-positive, alpha-beta T cell", "cell_type"),
        ("CL:0000624", "CD4-positive, alpha-beta T cell", "cell_type"),
        ("CL:0000789", "alpha-beta T cell", "cell_type"),
        ("CL:0000084", "T cell", "cell_type"),
        ("UBERON:0002310", "hippocampal formation", "tissue"),
        ("UBERON:0000955", "brain", "tissue"),
        ("UBERON:0001017", "central nervous system", "tissue"),
        ("UBERON:0001016", "nervous system", "tissue"),
    ]:
        s.add_node(Node(nid, "term", lbl, fld))
    for a, b in [("CL:0000625", "CL:0000789"), ("CL:0000624", "CL:0000789"),
                 ("CL:0000789", "CL:0000084")]:
        s.add_edge(Edge(a, b, "is_a", {"source": "ontology"}))
    for a, b in [("UBERON:0002310", "UBERON:0000955"), ("UBERON:0000955", "UBERON:0001017"),
                 ("UBERON:0001017", "UBERON:0001016")]:
        s.add_edge(Edge(a, b, "part_of", {"source": "ontology"}))
    return s


class Ancestors(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = _seed_store(Path(self.tmp.name) / "kg.sqlite")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_is_a_walk_full(self):
        self.assertEqual(self.store.ancestors("CL:0000625", rels=("is_a",)),
                         {"CL:0000789", "CL:0000084"})

    def test_start_node_excluded(self):
        self.assertNotIn("CL:0000625", self.store.ancestors("CL:0000625", rels=("is_a",)))

    def test_max_depth_bounds_walk(self):
        self.assertEqual(self.store.ancestors("CL:0000625", rels=("is_a",), max_depth=1),
                         {"CL:0000789"})

    def test_part_of_chain(self):
        self.assertEqual(self.store.ancestors("UBERON:0002310", rels=("part_of",)),
                         {"UBERON:0000955", "UBERON:0001017", "UBERON:0001016"})

    def test_multi_rel_default(self):
        # default rels=(is_a, part_of): CL node has only is_a parents, still resolved.
        self.assertEqual(self.store.ancestors("CL:0000624"),
                         {"CL:0000789", "CL:0000084"})

    def test_leaf_root_has_no_ancestors(self):
        self.assertEqual(self.store.ancestors("CL:0000084"), set())

    def test_standalone_matches_method(self):
        # build_graph.ancestors delegates to GraphStore.ancestors -> identical lineage.
        self.assertEqual(bg.ancestors(self.store, "CL:0000625"),
                         self.store.ancestors("CL:0000625"))

    def test_walk_is_read_only(self):
        n0 = self.store.query("SELECT count(*) c FROM nodes")[0]["c"]
        e0 = self.store.query("SELECT count(*) c FROM edges")[0]["c"]
        self.store.ancestors("CL:0000625")
        self.store.ancestors("UBERON:0002310")
        self.assertEqual(self.store.query("SELECT count(*) c FROM nodes")[0]["c"], n0)
        self.assertEqual(self.store.query("SELECT count(*) c FROM edges")[0]["c"], e0)


class AnatomicalScope(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = _seed_store(Path(self.tmp.name) / "kg.sqlite")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_uberon_tissue_to_system(self):
        self.assertEqual(kt.anatomical_scope(self.store, "UBERON:0002310"), "nervous_system")

    def test_anchor_scopes_to_itself(self):
        self.assertEqual(kt.anatomical_scope(self.store, "UBERON:0001016"), "nervous_system")

    def test_unreachable_returns_blank(self):
        # a CURIE with no anchor in its lineage -> '' (caller falls back to substring/raw).
        self.assertEqual(kt.anatomical_scope(self.store, "CL:0000084"), "")

    def test_empty_input(self):
        self.assertEqual(kt.anatomical_scope(self.store, ""), "")


class ScopeOfRewire(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = _seed_store(Path(self.tmp.name) / "kg.sqlite")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_grounded_tissue_uses_ancestry(self):
        ctx = {"tissue": "UBERON:0002310"}
        self.assertEqual(ha._scope_of(ctx, self.store), "nervous_system")

    def test_grounded_via_id_key(self):
        ctx = {"tissue": "some brain region", "tissue_id": "UBERON:0002310"}
        self.assertEqual(ha._scope_of(ctx, self.store), "nervous_system")

    def test_grounded_ignores_misleading_substring(self):
        # UBERON:0000955 is brain -> nervous_system by ANCESTRY. A 'liver' in the title would map to
        # 'hepatic' IF the _SYSTEM_OF substring branch ran — asserting nervous_system proves it did not.
        ctx = {"tissue": "UBERON:0000955", "title": "liver biopsy cohort"}
        self.assertEqual(ha._scope_of(ctx, self.store), "nervous_system")

    def test_free_text_byte_identical(self):
        # Regression fixture: every ungrounded free-text tissue must yield the EXACT pre-B1 scope,
        # whether or not a store is supplied (the new grounded branch never fires without a CURIE).
        labels = ["brain", "cerebral cortex", "hippocampus", "spinal cord", "skin", "epidermis",
                  "liver", "hepatic tissue", "lung", "kidney", "renal cortex", "blood", "PBMC",
                  "heart", "colon", "small intestine", "pancreas", "some unmapped tissue", "",
                  "substantia nigra", "ileum"]
        for lab in labels:
            ctx = {"tissue": lab}
            self.assertEqual(ha._scope_of(ctx, self.store), ha._scope_of(ctx),
                             msg=f"scope drifted for free-text tissue {lab!r}")

    def test_free_text_expected_values(self):
        self.assertEqual(ha._scope_of({"tissue": "brain"}), "nervous_system")
        self.assertEqual(ha._scope_of({"tissue": "liver"}), "hepatic")
        self.assertEqual(ha._scope_of({"tissue": "some unmapped tissue"}), "some unmapped tissue")

    def test_context_scopes_grounded(self):
        ctx = {"tissue": "UBERON:0002310"}
        self.assertIn("nervous_system", ha._context_scopes(ctx, self.store))

    def test_harmonize_time_zero_tokens(self):
        before = dict(ha.USAGE)
        kt.anatomical_scope(self.store, "UBERON:0002310")
        ha._scope_of({"tissue": "UBERON:0002310"}, self.store)
        ha._context_scopes({"tissue": "UBERON:0002310"}, self.store)
        self.assertEqual(ha.USAGE["calls"], before["calls"])   # pure graph read: no LLM/network


class BackboneNamespaceGuard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.store = open_store({"backend": "sqlite", "path": str(self.path / "kg.sqlite")})
        for nid, fld in [("UBERON:0002310", "tissue"), ("MONDO:0004975", "disease")]:
            self.store.add_node(Node(nid, "term", nid, fld))
        # cache carries OFF-namespace parents alongside valid ones; the guard must drop the strays.
        self.cache = self.path / "backbone_cache.json"
        self.cache.write_text(json.dumps({
            "UBERON:0002310": ["UBERON:0000955", "CL:0000084", "PATO:0000461"],
            "MONDO:0004975":  ["MONDO:0000001", "UBERON:0000955"],
        }), encoding="utf-8")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def _edges(self, src):
        return {(e.dst, e.rel) for e, _ in self.store.neighbors(src, direction="out")}

    def test_guard_and_rel_and_offline(self):
        nterms, nedges = ss.seed_ontology_backbone(
            self.store,
            terms=[("UBERON:0002310", "tissue"), ("MONDO:0004975", "disease")],
            cache_path=self.cache, offline=True)
        self.assertEqual(nterms, 2)
        self.assertEqual(nedges, 2)                        # 1 valid parent kept per term
        # UBERON: only same-namespace parent, written as part_of; CL / PATO strays dropped.
        self.assertEqual(self._edges("UBERON:0002310"), {("UBERON:0000955", "part_of")})
        # MONDO: only same-namespace parent, written as is_a; the UBERON stray dropped.
        self.assertEqual(self._edges("MONDO:0004975"), {("MONDO:0000001", "is_a")})

    def test_offline_is_cache_only(self):
        # A term absent from the cache is skipped in offline mode (no network fetch, no edge).
        nterms, nedges = ss.seed_ontology_backbone(
            self.store, terms=[("UBERON:9999999", "tissue")],
            cache_path=self.cache, offline=True)
        self.assertEqual((nterms, nedges), (1, 0))
        self.assertEqual(self._edges("UBERON:9999999"), set())

    def test_cache_written_is_deterministic(self):
        # Running twice from the same cache yields identical edges (idempotent, offline-stable).
        for _ in range(2):
            ss.seed_ontology_backbone(
                self.store, terms=[("UBERON:0002310", "tissue")],
                cache_path=self.cache, offline=True)
        self.assertEqual(self._edges("UBERON:0002310"), {("UBERON:0000955", "part_of")})


if __name__ == "__main__":
    unittest.main()
