"""Unit tests for Story B2 — graph cross-check / entailment gate.

Deterministic, fully offline (no network, no LLM: OLS patched, the "LLM" is a local stub). Proves
the two-arm gate downgrades ONLY on a positive contradiction and is otherwise strictly additive:

  * MARKER arm (headline): true CL:0000625 (CD8+ T) with CD8A/CD8B markers, LLM picks sibling
    CL:0000624 (CD4+ T) at 0.9 -> review=True, method '+entail-fail', reasoning names the conflict;
  * LINEAGE arm: a brain/CNS pick for a skin-grounded sample -> conflict; a consistent one -> ok;
  * ABSTAIN on absence: a pick with no ancestors and no markers -> status 'abstain', accepted
    unchanged (review follows confidence only) — never a downgrade on absence of evidence;
  * ADDITIVE where there is no conflict: term_id / confidence / method / review are byte-identical
    to the pick on 'ok'/'abstain' (only evidence['entailment'] is added), and the llm_fn=None
    scorer path is completely inert (no 'entailment' key, term_ids unchanged);
  * a contradicted pick is NOT taught back to the synonym dictionary (add_synonym suppressed);
  * the grounding assertion rejects an LLM term_id that is not in the candidate pool `cands`;
  * every gate evaluation is a pure graph read — USAGE['calls'] never moves.

Run:  py -m unittest test_entailment_gate -v      (from harmonization_agent/)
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
    """A tiny deterministic KG carrying BOTH gate arms' evidence:

      lineage (is_a):  CL:0000625 (CD8+ ab T) -> CL:0000789 (ab T) -> CL:0000084 (T cell)
                       CL:0000624 (CD4+ ab T) -> CL:0000789
      lineage (part_of, UBERON):
                       UBERON:0000955 (brain) -part_of-> UBERON:0001017 (CNS)
                            -part_of-> UBERON:0001016 (nervous system anchor)
                       UBERON:0002097 (skin of body, integumentary anchor)
      markers (CL <-maps_to- mapping <-has_mapping- act -expresses_marker-> gene):
                       CL:0000625 markers {CD8A, CD8B}   (via act:cd8)
                       CL:0000624 markers {CD4, IL7R}    (via act:cd4)

    Synonym 'tcyt' (a short alias) maps to BOTH CD8 and CD4 T cells, so the candidate pool handed
    to the gate contains the sibling — the setup the marker arm reasons over.
    """
    s = open_store({"backend": "sqlite", "path": str(path)})
    for nid, lbl, fld in [
        ("CL:0000625", "CD8-positive, alpha-beta T cell", "cell_type"),
        ("CL:0000624", "CD4-positive, alpha-beta T cell", "cell_type"),
        ("CL:0000789", "alpha-beta T cell", "cell_type"),
        ("CL:0000084", "T cell", "cell_type"),
        ("UBERON:0000955", "brain", "tissue"),
        ("UBERON:0001017", "central nervous system", "tissue"),
        ("UBERON:0001016", "nervous system", "tissue"),
        ("UBERON:0002097", "skin of body", "tissue"),
    ]:
        s.add_node(Node(nid, "term", lbl, fld))
    for g in ("GENE:CD8A", "GENE:CD8B", "GENE:CD4", "GENE:IL7R"):
        s.add_node(Node(g, "gene", g))
    for a, b in [("CL:0000625", "CL:0000789"), ("CL:0000624", "CL:0000789"),
                 ("CL:0000789", "CL:0000084")]:
        s.add_edge(Edge(a, b, "is_a", {"source": "ontology"}))
    for a, b in [("UBERON:0000955", "UBERON:0001017"), ("UBERON:0001017", "UBERON:0001016")]:
        s.add_edge(Edge(a, b, "part_of", {"source": "ontology"}))
    for act, mp, cl, genes in [("act:cd8", "map:cd8", "CL:0000625", ("GENE:CD8A", "GENE:CD8B")),
                               ("act:cd4", "map:cd4", "CL:0000624", ("GENE:CD4", "GENE:IL7R"))]:
        s.add_node(Node(act, "author_celltype", act))
        s.add_node(Node(mp, "mapping", "m"))
        s.add_edge(Edge(act, mp, "has_mapping"))
        s.add_edge(Edge(mp, cl, "maps_to"))
        for g in genes:
            s.add_edge(Edge(act, g, "expresses_marker"))
    s.add_synonym("CL:0000625", "tcyt", field="cell_type", source="curated")
    s.add_synonym("CL:0000624", "tcyt", field="cell_type", source="curated")
    return s


def _terms(store):
    out = {}
    for r in store.query("SELECT node_id, field, label FROM nodes WHERE kind='term'"):
        out.setdefault(r["field"] or "other", []).append((r["node_id"], r["label"]))
    return out


def _picker(term_id, confidence=0.9, label="", reasoning="picked"):
    """A local stub LLM (never calls the network) returning a fixed pick — the disambiguator the
    gate then cross-checks."""
    def _fn(field, raw, cands):
        return {"term_id": term_id, "label": label, "confidence": confidence,
                "is_novel": False, "reasoning": reasoning}
    return _fn


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.store = _seed_store(self.tmp / "kg.sqlite")
        self.terms = _terms(self.store)
        self._real_ols = ha.ols_candidates
        ha.ols_candidates = lambda *a, **k: []           # tier-2 offline
        self._calls0 = ha.USAGE["calls"]

    def tearDown(self):
        ha.ols_candidates = self._real_ols
        self.store.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _no_new_llm_calls(self):
        self.assertEqual(ha.USAGE["calls"], self._calls0, "USAGE['calls'] must be unchanged")


# ------------------------------------------------------------ entailment_check (unit)
class TestEntailmentCheckUnit(_Base):
    def test_marker_conflict(self):
        r = kt.entailment_check(self.store, "cell_type", "CL:0000624", {"tissue": "blood"},
                                cands=[("CL:0000624", ""), ("CL:0000625", "")],
                                query_markers={"GENE:CD8A", "GENE:CD8B"})
        self.assertEqual(r.status, "conflict")
        self.assertEqual(r.arm, "marker")
        self.assertIn("CL:0000625", r.reason)
        self._no_new_llm_calls()

    def test_marker_consistent_is_ok(self):
        # the pick IS the CD8 term the markers support -> consistent, not a conflict
        r = kt.entailment_check(self.store, "cell_type", "CL:0000625", {"tissue": "blood"},
                                cands=[("CL:0000624", ""), ("CL:0000625", "")],
                                query_markers={"GENE:CD8A", "GENE:CD8B"})
        self.assertEqual(r.status, "ok")

    def test_no_markers_no_lineage_abstains(self):
        r = kt.entailment_check(self.store, "cell_type", "CL:0000624", None,
                                cands=[("CL:0000624", "")], query_markers=None)
        self.assertEqual(r.status, "abstain")

    def test_lineage_conflict_brain_pick_skin_sample(self):
        # pick a brain (nervous_system) term for a skin-grounded (integumentary) sample
        r = kt.entailment_check(self.store, "tissue", "UBERON:0000955",
                                {"tissue_id": "UBERON:0002097"}, cands=[("UBERON:0000955", "")])
        self.assertEqual(r.status, "conflict")
        self.assertEqual(r.arm, "lineage")

    def test_lineage_consistent(self):
        r = kt.entailment_check(self.store, "tissue", "UBERON:0000955",
                                {"tissue_id": "UBERON:0001016"}, cands=[("UBERON:0000955", "")])
        self.assertEqual(r.status, "ok")

    def test_read_only(self):
        n0 = self.store.query("SELECT count(*) c FROM nodes")[0]["c"]
        e0 = self.store.query("SELECT count(*) c FROM edges")[0]["c"]
        kt.entailment_check(self.store, "cell_type", "CL:0000624", {"tissue": "blood"},
                            cands=[("CL:0000624", ""), ("CL:0000625", "")],
                            query_markers={"GENE:CD8A", "GENE:CD8B"})
        self.assertEqual(self.store.query("SELECT count(*) c FROM nodes")[0]["c"], n0)
        self.assertEqual(self.store.query("SELECT count(*) c FROM edges")[0]["c"], e0)


# ------------------------------------------------------------ harmonize_one integration
class TestHeadlineMarkerConflict(_Base):
    """AC: true CL:0000625 + CD8 markers, LLM picks sibling CL:0000624 @0.9 -> review=True +
    reasoning naming the conflict, instead of confidence>=0.85 / review=False."""

    def test_pick_downgraded_to_review(self):
        res = ha.harmonize_one("cell_type", "tcyt", self.terms, _picker("CL:0000624", 0.9),
                               store=self.store, query_markers={"GENE:CD8A", "GENE:CD8B"})
        self.assertTrue(res["review"])                       # write_back's review-skip will exclude it
        self.assertIn("entail-fail", res["method"])
        self.assertIn("entailment conflict", res["reasoning"])
        self.assertLess(res["confidence"], ha.REVIEW)
        self.assertEqual(res["evidence"]["entailment"]["status"], "conflict")
        self.assertEqual(res["evidence"]["entailment"]["arm"], "marker")
        self._no_new_llm_calls()


class TestAbstainOnSparse(_Base):
    """AC: a well-formed high-confidence pick with no ancestors and no markers is ABSTAINED on
    (accepted unchanged, review=False) — downgrade only on positive contradiction, never absence."""

    def test_sparse_pick_accepted_unchanged(self):
        ha.ols_candidates = lambda *a, **k: [("CL:0000000", "lonely cell")]   # single OLS candidate
        res = ha.harmonize_one("cell_type", "some novel label", self.terms,
                               _picker("CL:0000000", 0.95, label="lonely cell"), store=self.store)
        self.assertEqual(res["term_id"], "CL:0000000")       # unchanged
        self.assertFalse(res["review"])                      # 0.95 >= REVIEW, not downgraded
        self.assertEqual(res["confidence"], 0.95)
        self.assertNotIn("entail-fail", res["method"])
        self.assertEqual(res["evidence"]["entailment"]["status"], "abstain")
        self._no_new_llm_calls()


class TestAdditiveOnConsistent(_Base):
    """AC (critical): on a consistent pick the SELECTION is byte-identical to pre-B2 — the gate adds
    only evidence['entailment'] and never moves term_id/confidence/method/review."""

    def test_selection_unchanged_when_ok(self):
        # correct CD8 pick with CD8 markers -> gate 'ok', nothing downgraded
        res = ha.harmonize_one("cell_type", "tcyt", self.terms,
                               _picker("CL:0000625", 0.95, label="CD8 T"),
                               store=self.store, query_markers={"GENE:CD8A", "GENE:CD8B"})
        self.assertEqual(res["term_id"], "CL:0000625")
        self.assertEqual(res["confidence"], 0.95)
        self.assertEqual(res["method"], "llm")               # no '+entail-fail'
        self.assertFalse(res["review"])
        self.assertEqual(res["evidence"]["entailment"]["status"], "ok")
        self._no_new_llm_calls()

    def test_evidence_minus_entailment_matches_gate_stub(self):
        # Neutralize the gate (force abstain) and confirm the ONLY difference vs the live gate is the
        # additive evidence['entailment'] value — the rest of the result is byte-identical.
        kw = dict(store=self.store, query_markers={"GENE:CD8A", "GENE:CD8B"})
        live = ha.harmonize_one("cell_type", "tcyt", self.terms,
                                _picker("CL:0000625", 0.95), **kw)
        real = kt.entailment_check
        kt.entailment_check = lambda *a, **k: kt.EntailResult("abstain", "stub", "none")
        try:
            stub = ha.harmonize_one("cell_type", "tcyt", self.terms,
                                    _picker("CL:0000625", 0.95), **kw)
        finally:
            kt.entailment_check = real
        for k in ("term_id", "label", "confidence", "method", "review", "reasoning"):
            self.assertEqual(live[k], stub[k], f"{k} drifted")
        live_ev = dict(live["evidence"]); stub_ev = dict(stub["evidence"])
        live_ev.pop("entailment"); stub_ev.pop("entailment")
        self.assertEqual(live_ev, stub_ev)                   # evidence identical modulo the added key


class TestNoLlmPathInert(_Base):
    """AC: the llm_fn=None scorer path never reaches the gate — no 'entailment' key, term_ids stable."""

    def test_resolver_and_kgdict_untouched(self):
        r1 = ha.harmonize_one("cell_type", "T cell", self.terms, None, store=self.store)
        self.assertEqual(r1["term_id"], "CL:0000084")
        self.assertNotIn("entailment", r1["evidence"])
        # ambiguous short alias with no LLM -> acronym guard, blank + review, no gate
        r2 = ha.harmonize_one("cell_type", "tcyt", self.terms, None, store=self.store)
        self.assertEqual(r2["term_id"], "")
        self.assertTrue(r2["review"])
        self.assertNotIn("entailment", r2["evidence"])
        self._no_new_llm_calls()


class TestContradictedPickNotTaught(_Base):
    """AC: a contradicted pick is NOT taught back to the dictionary (add_synonym suppressed on a
    gate conflict), even on the context path where learning would normally fire."""

    def test_conflict_suppresses_add_synonym(self):
        # context path -> _disambiguate_ctx -> _deepseek_map; stub it to force the CD4 pick.
        real = ha._deepseek_map
        ha._deepseek_map = lambda *a, **k: {"term_id": "CL:0000624", "label": "CD4 T",
                                            "confidence": 0.9, "is_novel": False, "reasoning": "x"}
        try:
            res = ha.harmonize_one("cell_type", "tcyt", self.terms, _picker("CL:0000624", 0.9),
                                   store=self.store, context={"tissue": "blood"},
                                   query_markers={"GENE:CD8A", "GENE:CD8B"})
        finally:
            ha._deepseek_map = real
        self.assertTrue(res["review"])
        self.assertIn("entail-fail", res["method"])
        # the contradicted alias must NOT have been written back as an agent-verified synonym
        learned = [r for r in self.store.lookup_synonyms("tcyt", "cell_type")
                   if r.get("source") == "agent-verified"]
        self.assertEqual(learned, [], "contradicted pick was taught back to the dictionary")

    def test_consistent_pick_is_taught(self):
        # control: a CONSISTENT short-alias pick above threshold IS learned (learning still works).
        real = ha._deepseek_map
        ha._deepseek_map = lambda *a, **k: {"term_id": "CL:0000625", "label": "CD8 T",
                                            "confidence": 0.95, "is_novel": False, "reasoning": "x"}
        try:
            ha.harmonize_one("cell_type", "tcyt", self.terms, _picker("CL:0000625", 0.95),
                             store=self.store, context={"tissue": "blood"},
                             query_markers={"GENE:CD8A", "GENE:CD8B"})
        finally:
            ha._deepseek_map = real
        learned = [r for r in self.store.lookup_synonyms("tcyt", "cell_type")
                   if r.get("source") == "agent-verified"]
        self.assertTrue(learned, "a consistent pick should still be learned")


class TestGroundingAssertion(_Base):
    """AC: an LLM term_id NOT in the candidate pool `cands` is rejected (blank + review) rather than
    accepted — code-enforcing the previously prompt-only 'do not invent ids' guarantee."""

    def test_invented_id_rejected(self):
        res = ha.harmonize_one("cell_type", "tcyt", self.terms, _picker("CL:9999999", 0.99),
                               store=self.store)
        self.assertEqual(res["term_id"], "")                 # not surfaced
        self.assertTrue(res["review"])
        self.assertIn("ungrounded", res["method"])
        self.assertEqual(res["evidence"]["entailment"]["status"], "ungrounded")
        self._no_new_llm_calls()

    def test_in_pool_id_not_rejected(self):
        res = ha.harmonize_one("cell_type", "tcyt", self.terms, _picker("CL:0000625", 0.95),
                               store=self.store)
        self.assertEqual(res["term_id"], "CL:0000625")       # legitimate pool member accepted
        self.assertNotIn("ungrounded", res["method"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
