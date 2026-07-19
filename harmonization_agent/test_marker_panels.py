"""Unit tests for Story A4a — surface marker panels in term cards.

Deterministic and fully offline (pure graph reads: 0 network, 0 LLM). Proves:
  * _markers_for_term walks the TRANSITIVE path CL <-maps_to- mapping <-has_mapping- act
    -expresses_marker-> gene, and support-counts by distinct author (act) node;
  * a marker-bearing candidate renders a NON-EMPTY marker panel in render_card;
  * a bare candidate (no mapping / no markers) yields an empty panel with NO error
    (sparse-graph graceful degrade);
  * marker_overlap arithmetic (overlap_count + jaccard), incl. empty-set edge case;
  * the walk never mutates the store (read-only) — node/edge counts are unchanged.

Run:  py -m unittest test_marker_panels -v      (from harmonization_agent/)
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "graph_store"))
import kg_terms as kt                                    # noqa: E402
from graph_store import Edge, Node, open_store           # noqa: E402


def _seed_store(path):
    """Tiny deterministic KG exercising the marker path.

        act:hep_a -has_mapping-> map:hep_a -maps_to-> CL:0000182 (hepatocyte)
        act:hep_b -has_mapping-> map:hep_b -maps_to-> CL:0000182
        act:hep_a -expresses_marker-> NCBIGene:213  (ALB)
        act:hep_a -expresses_marker-> NCBIGene:5265 (SERPINA1)
        act:hep_b -expresses_marker-> NCBIGene:213  (ALB)   <- 2-author support for ALB

    CL:0000236 (B cell) is a BARE candidate: no mapping, no markers.
    """
    s = open_store({"backend": "sqlite", "path": str(path)})
    for nid, lbl, fld in [("CL:0000182", "hepatocyte", "cell_type"),
                          ("CL:0000236", "B cell", "cell_type")]:
        s.add_node(Node(nid, "term", lbl, fld))
    for gid, sym in [("NCBIGene:213", "ALB"), ("NCBIGene:5265", "SERPINA1")]:
        s.add_node(Node(gid, "gene", sym))
    for aid, mid in [("act:hep_a", "map:hep_a"), ("act:hep_b", "map:hep_b")]:
        s.add_node(Node(aid, "author_celltype", "hepatocytes",
                        props={"original_label": "hepatocytes"}))
        s.add_node(Node(mid, "mapping", f"resolver -> CL:0000182"))
        s.add_edge(Edge(aid, mid, "has_mapping", {"source": "resolver"}))
        s.add_edge(Edge(mid, "CL:0000182", "maps_to", {"source": "resolver"}))
    s.add_edge(Edge("act:hep_a", "NCBIGene:213", "expresses_marker", {"source": "author"}))
    s.add_edge(Edge("act:hep_a", "NCBIGene:5265", "expresses_marker", {"source": "author"}))
    s.add_edge(Edge("act:hep_b", "NCBIGene:213", "expresses_marker", {"source": "author"}))
    return s


class MarkerWalk(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = _seed_store(Path(self.tmp.name) / "kg.sqlite")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def _counts(self):
        n = self.store.query("SELECT count(*) c FROM nodes")[0]["c"]
        e = self.store.query("SELECT count(*) c FROM edges")[0]["c"]
        return n, e

    def test_markers_for_term_transitive_walk_and_support(self):
        markers = kt._markers_for_term(self.store, "CL:0000182")
        self.assertEqual(set(markers), {"NCBIGene:213", "NCBIGene:5265"})
        self.assertEqual(markers["NCBIGene:213"], 2)      # two distinct act nodes support ALB
        self.assertEqual(markers["NCBIGene:5265"], 1)

    def test_bare_candidate_has_no_markers(self):
        self.assertEqual(kt._markers_for_term(self.store, "CL:0000236"), {})

    def test_term_card_populated_panel(self):
        card = kt.term_card(self.store, "CL:0000182")
        self.assertEqual(card["n_markers"], 2)
        self.assertEqual(card["marker_ids"], {"NCBIGene:213", "NCBIGene:5265"})
        # panel is (gene-symbol, support), most-common first (ALB ×2 leads)
        self.assertEqual(card["markers"][0], ("ALB", 2))
        text = kt.render_card(card)
        self.assertIn("author markers:", text)
        self.assertIn("ALB ×2", text)

    def test_bare_candidate_empty_panel_no_error(self):
        card = kt.term_card(self.store, "CL:0000236")     # must not raise
        self.assertEqual(card["markers"], [])
        self.assertEqual(card["n_markers"], 0)
        self.assertEqual(card["marker_ids"], set())
        text = kt.render_card(card)                        # graceful: no marker line, no error
        self.assertNotIn("author markers:", text)

    def test_walk_is_read_only(self):
        before = self._counts()
        kt._markers_for_term(self.store, "CL:0000182")
        kt.term_card(self.store, "CL:0000182")
        kt.term_card(self.store, "CL:0000236")
        self.assertEqual(self._counts(), before)          # store untouched by the reads


class MarkerOverlap(unittest.TestCase):
    def test_partial_overlap(self):
        q = {"NCBIGene:213", "NCBIGene:5265", "NCBIGene:999"}
        t = {"NCBIGene:213", "NCBIGene:5265"}
        count, jac = kt.marker_overlap(q, t)
        self.assertEqual(count, 2)
        self.assertAlmostEqual(jac, 2 / 3)                # |∩|=2, |∪|=3

    def test_disjoint(self):
        self.assertEqual(kt.marker_overlap({"A"}, {"B"}), (0, 0.0))

    def test_identical(self):
        self.assertEqual(kt.marker_overlap({"A", "B"}, {"A", "B"}), (2, 1.0))

    def test_empty_inputs(self):
        self.assertEqual(kt.marker_overlap(set(), set()), (0, 0.0))
        self.assertEqual(kt.marker_overlap({"A"}, set()), (0, 0.0))


if __name__ == "__main__":
    unittest.main()
