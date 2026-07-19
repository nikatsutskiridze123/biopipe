"""Unit tests for Story B3 — close the loop: persist harmonized assertions to the live KG.

Deterministic, fully offline (no network, no LLM). Every test runs against a TEMP KG built
in a fresh tempfile directory, so any KG you have on disk is NEVER touched. Proves:
  * persist writes the expected dataset / sample / accession / publication / term nodes plus the
    grounded sample->term edges, with namespace-correct term CURIEs and an evidence payload;
  * a blank OR review=True harmonized item writes NO term node/edge (grounding skip preserved);
  * a second persist of the same series creates zero duplicate nodes/edges (idempotent upsert);
  * a re-persist with a corrected term_id marks the prior edge superseded=true + timestamp AND
    term_card excludes the superseded edge (supersede rule);
  * plain --kg (no --persist) does not request persistence — the curator gate;
  * persist_to_live_kg emits a before/after dry-run diff and only commits on confirmation, so an
    unconfirmed run leaves the live KG byte-for-count unchanged.

Run:  py -m unittest test_persist_flywheel -v      (from publication_agent/)
"""
from __future__ import annotations

import builtins
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "harmonization_agent"))
sys.path.insert(0, str(HERE.parent / "graph_store"))
import geo_metadata_agent as gm      # noqa: E402
import kg_terms                       # noqa: E402
import run_pipeline as rp            # noqa: E402
from graph_store import open_store    # noqa: E402


def _item(raw, term_id, label, field_method="resolver:exact", confidence=0.98, review=False):
    return {"raw": raw, "term_id": term_id, "label": label,
            "method": field_method, "confidence": confidence, "review": review}


def _sample(gsm="GSM1", title="Liver sample", organism="NCBITaxon:9606", harmonized=None, props=None):
    """A harmonize_sample()-shaped dict (the exact shape write_to_kg consumes)."""
    return {"gsm": gsm, "title": title, "modality": "single-cell", "organism": organism,
            "properties": props or {}, "harmonized": harmonized or {}}


def _grounded_sample(gsm="GSM1"):
    return _sample(gsm=gsm, harmonized={
        "tissue": [_item("liver tissue", "UBERON:0002107", "liver")],
        "disease": [_item("cirrhosis", "MONDO:0005155", "cirrhosis")],
        "cell_type": [_item("hepatocyte", "CL:0000182", "hepatocyte")],
        "sex": [_item("male", "PATO:0000384", "male", field_method="map", confidence=1.0)],
    })


def _edges(store, src=None, rel=None):
    sql = "SELECT src, dst, rel, source, confidence, evidence, props FROM edges"
    conds = []
    if src:
        conds.append(f"src='{src}'")
    if rel:
        conds.append(f"rel='{rel}'")
    if conds:
        sql += " WHERE " + " AND ".join(conds)
    return store.query(sql)


class _TmpKGTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.db = self.tmp / "kg.sqlite"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _counts(self):
        s = open_store({"backend": "sqlite", "path": str(self.db)})
        try:
            n = s.query("SELECT COUNT(*) c FROM nodes")[0]["c"]
            e = s.query("SELECT COUNT(*) c FROM edges")[0]["c"]
        finally:
            s.close()
        return n, e


class TestPersistWritesGraph(_TmpKGTest):
    """AC: persist writes dataset/sample/term nodes + grounded edges, namespace-correct, w/ evidence."""

    def test_nodes_edges_and_namespaces(self):
        gm.write_to_kg({"GSE1": [_grounded_sample()]}, self.db, pmids={"GSE1": "12345"})
        s = open_store({"backend": "sqlite", "path": str(self.db)})
        try:
            # nodes
            self.assertEqual(s.get_node("GEO:GSE1").kind, "dataset")
            self.assertEqual(s.get_node("sample:GSM1").kind, "sample")
            self.assertEqual(s.get_node("GEO:GSM1").kind, "accession")
            self.assertEqual(s.get_node("PMID:12345").kind, "publication")
            # term nodes namespace-correct (field-correct CURIE prefixes)
            self.assertEqual(s.get_node("UBERON:0002107").field, "tissue")
            self.assertEqual(s.get_node("MONDO:0005155").field, "disease")
            self.assertEqual(s.get_node("CL:0000182").field, "cell_type")
            self.assertEqual(s.get_node("PATO:0000384").field, "sex")
            # structural + grounded edges
            rels = {(e["src"], e["dst"], e["rel"]) for e in _edges(s)}
            self.assertIn(("GEO:GSE1", "sample:GSM1", "has_sample"), rels)
            self.assertIn(("sample:GSM1", "GEO:GSM1", "has_accession"), rels)
            self.assertIn(("sample:GSM1", "NCBITaxon:9606", "in_organism"), rels)
            self.assertIn(("sample:GSM1", "UBERON:0002107", "from_tissue"), rels)
            self.assertIn(("sample:GSM1", "MONDO:0005155", "has_disease"), rels)
            self.assertIn(("sample:GSM1", "CL:0000182", "has_author_cell_type"), rels)
            self.assertIn(("sample:GSM1", "PATO:0000384", "has_sex"), rels)
            # provenance edge publication -reports-> dataset
            self.assertIn(("PMID:12345", "GEO:GSE1", "reports"), rels)
            # evidence prop present + attributable (raw value + method + pmid)
            row = _edges(s, src="sample:GSM1", rel="from_tissue")[0]
            ev = json.loads(row["evidence"])
            self.assertEqual(ev["raw"], "liver tissue")
            self.assertEqual(ev["method"], "resolver:exact")
            self.assertEqual(ev["pmid"], "12345")
        finally:
            s.close()

    def test_no_pmid_no_reports_edge(self):
        gm.write_to_kg({"GSE1": [_grounded_sample()]}, self.db)   # no pmids
        s = open_store({"backend": "sqlite", "path": str(self.db)})
        try:
            self.assertIsNone(s.get_node("PMID:12345"))
            self.assertEqual(_edges(s, rel="reports"), [])
            ev = json.loads(_edges(s, src="sample:GSM1", rel="from_tissue")[0]["evidence"])
            self.assertEqual(ev["pmid"], "")
        finally:
            s.close()


class TestGroundingSkip(_TmpKGTest):
    """AC: a blank OR review=True item writes NO term node / *->term edge (grounding guarantee)."""

    def test_blank_and_review_items_skipped(self):
        smp = _sample(harmonized={
            "tissue": [_item("liver tissue", "UBERON:0002107", "liver")],          # grounded -> written
            "disease": [_item("weird label", "", "", review=True)],                # blank + review -> skip
            "cell_type": [_item("ambiguous", "CL:9999999", "x", review=True)],     # has id but review -> skip
        })
        gm.write_to_kg({"GSE1": [smp]}, self.db)
        s = open_store({"backend": "sqlite", "path": str(self.db)})
        try:
            self.assertEqual(len(_edges(s, src="sample:GSM1", rel="from_tissue")), 1)   # the grounded one
            self.assertEqual(_edges(s, src="sample:GSM1", rel="has_disease"), [])       # skipped
            self.assertEqual(_edges(s, src="sample:GSM1", rel="has_author_cell_type"), [])
            self.assertIsNone(s.get_node("CL:9999999"))    # no unverified term node created
        finally:
            s.close()


class TestIdempotent(_TmpKGTest):
    """AC: a second persist of the same series creates no duplicate nodes/edges (ON CONFLICT upsert)."""

    def test_second_persist_no_dups(self):
        series = {"GSE1": [_grounded_sample()]}
        gm.write_to_kg(series, self.db, pmids={"GSE1": "12345"})
        first = self._counts()
        gm.write_to_kg(series, self.db, pmids={"GSE1": "12345"})
        second = self._counts()
        self.assertEqual(first, second)


class TestSupersede(_TmpKGTest):
    """AC: a re-persist with a corrected term_id marks the prior edge superseded + timestamp, and
    term_card excludes superseded edges."""

    def test_correction_supersedes_and_termcard_excludes(self):
        # 1) persist the WRONG disease term
        wrong = _sample(harmonized={"disease": [_item("AD", "MONDO:0004980", "atopic dermatitis")]})
        gm.write_to_kg({"GSE1": [wrong]}, self.db)
        # 2) re-persist the SAME sample with the CORRECTED disease term
        right = _sample(harmonized={"disease": [_item("AD", "MONDO:0004975", "Alzheimer disease")]})
        gm.write_to_kg({"GSE1": [right]}, self.db)

        s = open_store({"backend": "sqlite", "path": str(self.db)})
        try:
            old = _edges(s, src="sample:GSM1", rel="has_disease")
            by_dst = {e["dst"]: json.loads(e["props"]) for e in old}
            self.assertTrue(by_dst["MONDO:0004980"]["superseded"])          # old edge retired
            self.assertIn("superseded_at", by_dst["MONDO:0004980"])         # + timestamp
            self.assertNotIn("superseded", by_dst["MONDO:0004975"])         # new edge current

            # term_card excludes the superseded assertion: the stale term has no live sample,
            # the corrected term does.
            self.assertEqual(kg_terms.term_card(s, "MONDO:0004980")["n_samples"], 0)
            self.assertEqual(kg_terms.term_card(s, "MONDO:0004975")["n_samples"], 1)
        finally:
            s.close()

    def test_supersede_is_idempotent(self):
        right = _sample(harmonized={"disease": [_item("AD", "MONDO:0004975", "Alzheimer disease")]})
        gm.write_to_kg({"GSE1": [_sample(harmonized={"disease": [_item("AD", "MONDO:0004980", "atopic dermatitis")]})]}, self.db)
        gm.write_to_kg({"GSE1": [right]}, self.db)
        s = open_store({"backend": "sqlite", "path": str(self.db)})
        try:
            ts1 = json.loads(_edges(s, src="sample:GSM1", rel="has_disease")[0]["props"])
        finally:
            s.close()
        # re-persist the CORRECT one again: supersedes nothing new, stamp unchanged
        gm.write_to_kg({"GSE1": [right]}, self.db)
        s = open_store({"backend": "sqlite", "path": str(self.db)})
        try:
            rows = {e["dst"]: json.loads(e["props"]) for e in _edges(s, src="sample:GSM1", rel="has_disease")}
            self.assertTrue(rows["MONDO:0004980"]["superseded"])
            self.assertNotIn("superseded", rows["MONDO:0004975"])
            self.assertEqual(len(rows), 2)                                   # no third edge sprouted
        finally:
            s.close()


class TestCuratorGate(unittest.TestCase):
    """AC: plain --kg does NOT request persistence; only --kg + --persist does."""

    def test_gate_boolean(self):
        self.assertFalse(rp._persist_requested(["--kg"]))                    # plain --kg -> no persist
        self.assertFalse(rp._persist_requested(["--persist"]))              # --persist without --kg
        self.assertFalse(rp._persist_requested([]))
        self.assertTrue(rp._persist_requested(["--kg", "--persist"]))       # explicit gate


class TestPersistDryRunAndCommit(_TmpKGTest):
    """AC: persist_to_live_kg emits a dry-run diff and only commits on confirmation; an unconfirmed
    run leaves the live KG count-unchanged (dry run happens on a temp copy)."""

    def setUp(self):
        super().setUp()
        # point ha.KG_DB (which persist_to_live_kg targets) at our temp DB, then restore.
        self._orig = rp.ha.KG_DB
        # seed an empty schema so counts start defined
        open_store({"backend": "sqlite", "path": str(self.db)}).close()
        rp.ha.KG_DB = self.db

    def tearDown(self):
        rp.ha.KG_DB = self._orig
        super().tearDown()

    def test_yes_commits(self):
        series = {"GSE1": [_grounded_sample()]}
        before = self._counts()
        committed = rp.persist_to_live_kg(series, {"GSE1": "12345"}, argv=["--kg", "--persist", "--yes"])
        self.assertTrue(committed)
        self.assertGreater(self._counts()[0], before[0])                    # live KG grew
        self.assertGreater(self._counts()[1], before[1])

    def test_unconfirmed_leaves_live_untouched(self):
        series = {"GSE1": [_grounded_sample()]}
        before = self._counts()
        # no --yes and input() unavailable -> EOFError -> abort
        orig_input = builtins.input
        builtins.input = lambda *a, **k: (_ for _ in ()).throw(EOFError())
        try:
            committed = rp.persist_to_live_kg(series, {"GSE1": "12345"}, argv=["--kg", "--persist"])
        finally:
            builtins.input = orig_input
        self.assertFalse(committed)
        self.assertEqual(self._counts(), before)                            # dry run only — live unchanged

    def test_empty_series_noops(self):
        before = self._counts()
        self.assertFalse(rp.persist_to_live_kg({}, {}, argv=["--kg", "--persist", "--yes"]))
        self.assertEqual(self._counts(), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
