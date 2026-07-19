"""Unit tests for Story A4b — marker-overlap pre-rank + abstention (coverage-gated).

Deterministic, offline (llm_fn=None, OLS patched to []): no network, no LLM. Proves:
  * overlap pre-rank stable-sorts candidates by author-marker overlap desc, deterministically;
  * abstention on ~zero overlap yields term_id='', review=True, method='low-marker-overlap',
    with the competing candidates listed — but ONLY when abstain_low_overlap=True (coverage gate);
  * the no-query_markers path leaves harmonize_one's term_id selection BYTE-IDENTICAL, and adds
    zero LLM calls (USAGE['calls'] unchanged);
  * the overlap score is recorded into the mapping evidence (ties to A2).

Run:  py -m unittest test_marker_overlap -v      (from harmonization_agent/)
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "graph_store"))
import harmonize_agent as ha              # noqa: E402
import kg_terms as kt                     # noqa: E402
from graph_store import Edge, Node, open_store  # noqa: E402


def _seed_store(path):
    """A tiny KG with TWO cell-type candidates that share the raw label 'X cell' as a synonym,
    each backed by a distinct author-marker set via the CL<-mapping<-act-expresses_marker->gene walk:
        CL:AAA  markers {GENE:1, GENE:2, GENE:3}   (via act A)
        CL:BBB  markers {GENE:9}                    (via act B)
    So a query with markers {GENE:1,GENE:2} overlaps AAA(2) >> BBB(0)."""
    s = open_store({"backend": "sqlite", "path": str(path)})
    for nid, lbl in [("CL:AAA", "alpha cell"), ("CL:BBB", "beta cell")]:
        s.add_node(Node(nid, "term", lbl, "cell_type"))
    for g in ("GENE:1", "GENE:2", "GENE:3", "GENE:9"):
        s.add_node(Node(g, "gene", g))
    # act A -> mapping mA -> CL:AAA ; act B -> mapping mB -> CL:BBB
    for act, mp, cl, genes in [("act:A", "map:A", "CL:AAA", ("GENE:1", "GENE:2", "GENE:3")),
                               ("act:B", "map:B", "CL:BBB", ("GENE:9",))]:
        s.add_node(Node(act, "author_celltype", act))
        s.add_node(Node(mp, "mapping", "m"))
        s.add_edge(Edge(act, mp, "has_mapping"))
        s.add_edge(Edge(mp, cl, "maps_to"))
        for g in genes:
            s.add_edge(Edge(act, g, "expresses_marker"))
    # both CL terms are candidates for the same raw alias 'X cell'
    s.add_synonym("CL:AAA", "X cell", field="cell_type", source="curated")
    s.add_synonym("CL:BBB", "X cell", field="cell_type", source="curated")
    return s


def _terms(store):
    out = {}
    for r in store.query("SELECT node_id, field, label FROM nodes WHERE kind='term'"):
        out.setdefault(r["field"] or "other", []).append((r["node_id"], r["label"]))
    return out


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.store = _seed_store(self.tmp / "kg.sqlite")
        self.terms = _terms(self.store)
        self._real_ols = ha.ols_candidates
        ha.ols_candidates = lambda *a, **k: []       # force tier-2 offline
        self._calls0 = ha.USAGE["calls"]

    def tearDown(self):
        ha.ols_candidates = self._real_ols
        self.store.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _no_new_llm_calls(self):
        self.assertEqual(ha.USAGE["calls"], self._calls0, "USAGE['calls'] must be unchanged")


class TestMarkerPrimitive(_Base):
    """The A4a primitive the pre-rank is built on, over the seeded graph."""

    def test_markers_for_term_walk(self):
        self.assertEqual(set(kt._markers_for_term(self.store, "CL:AAA")),
                         {"GENE:1", "GENE:2", "GENE:3"})
        self.assertEqual(set(kt._markers_for_term(self.store, "CL:BBB")), {"GENE:9"})

    def test_overlap_counts(self):
        self.assertEqual(kt.marker_overlap({"GENE:1", "GENE:2"},
                         kt._markers_for_term(self.store, "CL:AAA"))[0], 2)
        self.assertEqual(kt.marker_overlap({"GENE:1", "GENE:2"},
                         kt._markers_for_term(self.store, "CL:BBB"))[0], 0)


class TestPreRankOrdering(_Base):
    """AC: the higher-overlap candidate is stable-sorted ahead, deterministically."""

    def test_overlap_prerank_orders_and_is_recorded(self):
        # markers favor CL:AAA (overlap 2) over CL:BBB (overlap 0)
        res = ha.harmonize_one("cell_type", "X cell", self.terms, None, store=self.store,
                               context={"tissue": "pancreas"},
                               query_markers={"GENE:1", "GENE:2"})
        ev = res["evidence"]
        self.assertEqual(ev["ordered_candidate_curies"][0], "CL:AAA")   # pre-ranked ahead
        self.assertEqual(ev["marker_overlap"], {"CL:AAA": 2, "CL:BBB": 0})   # recorded (ties to A2)
        self._no_new_llm_calls()

    def test_ordering_deterministic(self):
        kw = dict(store=self.store, context={"tissue": "pancreas"},
                  query_markers={"GENE:1", "GENE:2"})
        a = ha.harmonize_one("cell_type", "X cell", self.terms, None, **kw)["evidence"]
        b = ha.harmonize_one("cell_type", "X cell", self.terms, None, **kw)["evidence"]
        self.assertEqual(a["ordered_candidate_curies"], b["ordered_candidate_curies"])


class TestAbstention(_Base):
    """AC: non-empty query_markers whose top-candidate overlap is ~zero -> abstain (gated)."""

    def test_abstains_on_zero_overlap_when_enabled(self):
        # markers share NOTHING with either candidate -> best overlap 0
        res = ha.harmonize_one("cell_type", "X cell", self.terms, None, store=self.store,
                               context={"tissue": "pancreas"},
                               query_markers={"GENE:404"}, abstain_low_overlap=True)
        self.assertEqual(res["term_id"], "")
        self.assertTrue(res["review"])
        self.assertEqual(res["method"], "low-marker-overlap")
        # competing candidates are still listed for the reviewer; none surfaced as the answer
        self.assertTrue(set(res["evidence"]["ordered_candidate_curies"]) >= {"CL:AAA", "CL:BBB"})
        self.assertEqual(res["evidence"]["chosen_term_id"], "")
        self._no_new_llm_calls()

    def test_no_abstention_when_flag_off_default(self):
        # same zero-overlap input, but abstain_low_overlap defaults False -> NO abstention path.
        res = ha.harmonize_one("cell_type", "X cell", self.terms, None, store=self.store,
                               context={"tissue": "pancreas"}, query_markers={"GENE:404"})
        self.assertNotEqual(res["method"], "low-marker-overlap")
        self._no_new_llm_calls()

    def test_positive_overlap_does_not_abstain(self):
        res = ha.harmonize_one("cell_type", "X cell", self.terms, None, store=self.store,
                               context={"tissue": "pancreas"},
                               query_markers={"GENE:1"}, abstain_low_overlap=True)
        self.assertNotEqual(res["method"], "low-marker-overlap")
        self._no_new_llm_calls()


class TestByteIdenticalWithoutMarkers(_Base):
    """AC (critical): the no-query_markers path is byte-identical with vs without the A4b params.
    Same store/context, llm_fn=None — every result field must match the plain call."""

    FIXTURE = [
        ("cell_type", "X cell", {"tissue": "pancreas"}),   # ambiguous synonym pair (tier 2/3)
        ("cell_type", "alpha cell", None),                  # resolver:exact
        ("cell_type", "totally novel label", {"tissue": "gut"}),   # no candidate -> fallback
    ]

    def test_selection_and_full_result_unchanged(self):
        for field, raw, ctx in self.FIXTURE:
            base = ha.harmonize_one(field, raw, self.terms, None, store=self.store, context=ctx)
            # A4b params present but query_markers empty -> must not change anything
            withp = ha.harmonize_one(field, raw, self.terms, None, store=self.store, context=ctx,
                                     query_markers=None, abstain_low_overlap=True)
            self.assertEqual(base, withp, f"{field}/{raw}: result differs with A4b params idle")
            self.assertNotIn("marker_overlap", base["evidence"])   # trail unchanged when no markers
        self._no_new_llm_calls()


if __name__ == "__main__":
    unittest.main()
