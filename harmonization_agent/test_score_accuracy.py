"""Unit tests for score_accuracy.py — deterministic, offline (llm_fn=None, no network/LLM).

Run:  py -m unittest test_score_accuracy -v      (from harmonization_agent/)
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
import score_accuracy as sa          # noqa: E402
from graph_store import Node, open_store  # noqa: E402


class TestGranularityStub(unittest.TestCase):
    """AC4: granularity tolerance is a STUB until Story B1 — must return False today."""

    def test_always_false(self):
        self.assertFalse(sa.granularity_ok("CL:0000084", "CL:0000084"))
        self.assertFalse(sa.granularity_ok("CL:0000236", "CL:0000084", store=None))
        self.assertFalse(sa.granularity_ok("", ""))


class TestContextFor(unittest.TestCase):
    def test_real_scope_becomes_context(self):
        self.assertEqual(sa.context_for("nervous_system"), {"tissue": "nervous_system"})
        self.assertEqual(sa.context_for("integumentary"), {"tissue": "integumentary"})

    def test_sentinels_carry_no_context(self):
        for s in ("", None, "ambiguous", "unverified", "none", "  "):
            self.assertIsNone(sa.context_for(s))


class TestClassify(unittest.TestCase):
    def g(self, expected, scope="", split="train"):
        return {"field": "disease", "value": "x", "expected_term_id": expected,
                "expected_scope": scope, "split": split}

    def test_correct_exact(self):
        self.assertEqual(sa.classify(self.g("CL:1"), {"term_id": "CL:1"}), "correct")

    def test_wrong_disagreeing_pick(self):
        self.assertEqual(sa.classify(self.g("CL:1"), {"term_id": "CL:2"}), "wrong")

    def test_abstained_when_blank_but_term_expected(self):
        # blank pick where a term was expected -> abstention/miss, NOT wrong (AC3)
        self.assertEqual(sa.classify(self.g("CL:1"), {"term_id": ""}), "abstained")

    def test_abstention_expected_correct_when_it_abstains(self):
        # no-context colliding acronym: blank expected + abstains -> correct
        self.assertEqual(sa.classify(self.g("", "ambiguous"), {"term_id": ""}), "correct")

    def test_abstention_expected_wrong_when_it_commits(self):
        # should have abstained but confidently returned a CURIE -> wrong
        self.assertEqual(sa.classify(self.g("", "ambiguous"), {"term_id": "MONDO:1"}), "wrong")

    def test_unverified_row_skipped(self):
        self.assertEqual(sa.classify(self.g("", "unverified"), {"term_id": "CL:9"}), "skipped")


class TestMetricsArithmetic(unittest.TestCase):
    def test_headline_numbers(self):
        scored = [
            {"bucket": "correct", "result": {"review": False}},
            {"bucket": "correct", "result": {"review": False}},
            {"bucket": "wrong", "result": {"review": True}},
            {"bucket": "abstained", "result": {"review": True}},
            {"bucket": "skipped", "result": {"review": True}},   # excluded from metrics
        ]
        m = sa.compute_metrics(scored)
        self.assertEqual(m["scored"], 4)                          # skipped excluded
        self.assertEqual(m["wrong_term_id"], 1)
        self.assertEqual(m["wrong_term_id_rate"], round(1 / 4, 4))
        self.assertEqual(m["coverage_n"], 2)                      # 2 rows review=False
        self.assertEqual(m["coverage"], round(2 / 4, 4))
        self.assertEqual(m["review_queue_volume"], 2)
        self.assertEqual(m["skipped_unverified"], 1)
        self.assertEqual(m["total_rows"], 5)

    def test_abstention_counts_as_review_not_wrong(self):
        # AC3: an abstention (blank + review) is review-queue volume, never wrong
        scored = [{"bucket": "abstained", "result": {"review": True}}]
        m = sa.compute_metrics(scored)
        self.assertEqual(m["wrong_term_id"], 0)
        self.assertEqual(m["review_queue_volume"], 1)
        self.assertEqual(m["coverage"], 0.0)

    def test_empty_is_safe(self):
        m = sa.compute_metrics([])
        self.assertEqual(m["scored"], 0)
        self.assertEqual(m["wrong_term_id_rate"], 0.0)
        self.assertEqual(m["coverage"], 0.0)


class TestLoadGoldSplit(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.gold = self.tmp / "gold.csv"
        self.gold.write_text(
            "field,value,expected_term_id,expected_scope,split\n"
            "cell_type,T cells,CL:0000084,,train\n"
            "cell_type,Kupffer cells,CL:0000091,,holdout\n"
            "disease,AD,,ambiguous,holdout\n",
            encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_split_filtering(self):
        self.assertEqual(len(sa.load_gold(self.gold, "all")), 3)
        self.assertEqual(len(sa.load_gold(self.gold, "train")), 1)
        self.assertEqual(len(sa.load_gold(self.gold, "holdout")), 2)


class TestScoreOfflineExactMatch(unittest.TestCase):
    """Full harmonize_one path with llm_fn=None. Rows resolve via resolver:exact (score 1.0),
    which returns BEFORE any OLS/LLM tier — so the test needs no network."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.store = open_store({"backend": "sqlite", "path": str(self.tmp / "kg.sqlite")})
        self.store.add_node(Node("CL:0000084", "term", "T cell", "cell_type"))
        self.store.add_node(Node("CL:0000182", "term", "hepatocyte", "cell_type"))
        self.terms = sa._terms_from_store(self.store)

    def tearDown(self):
        self.store.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_exact_rows_are_correct_and_covered(self):
        gold = [
            {"field": "cell_type", "value": "T cell", "expected_term_id": "CL:0000084",
             "expected_scope": "", "split": "train"},
            {"field": "cell_type", "value": "hepatocyte", "expected_term_id": "CL:0000182",
             "expected_scope": "", "split": "train"},
        ]
        scored = sa.score(gold, None, self.store, self.terms)   # llm_fn=None -> deterministic
        self.assertEqual([s["bucket"] for s in scored], ["correct", "correct"])
        m = sa.compute_metrics(scored)
        self.assertEqual(m["wrong_term_id_rate"], 0.0)
        self.assertEqual(m["coverage"], 1.0)                    # resolver:exact -> review=False
        self.assertEqual(m["review_queue_volume"], 0)

    def test_bad_gold_curie_makes_row_wrong(self):
        gold = [{"field": "cell_type", "value": "T cell", "expected_term_id": "CL:9999999",
                 "expected_scope": "", "split": "train"}]
        scored = sa.score(gold, None, self.store, self.terms)
        self.assertEqual(scored[0]["bucket"], "wrong")          # chosen CL:0000084 != expected


class TestReadonlyCopyMakesNoWrites(unittest.TestCase):
    """The scorer must be read-only w.r.t. the live KG: writes land on the temp copy."""

    def test_source_fingerprint_unchanged_after_copy_write(self):
        tmp = Path(tempfile.mkdtemp())
        src = tmp / "src.sqlite"
        s = open_store({"backend": "sqlite", "path": str(src)})
        s.add_node(Node("CL:1", "term", "x", "cell_type"))
        s.close()
        before = sa._kg_fingerprint(src)
        store, td = sa.open_readonly_store(kg_db=src)
        store.add_synonym("CL:1", "some alias", field="cell_type")   # mutate the COPY
        store.close()
        after = sa._kg_fingerprint(src)
        self.assertEqual(before, after)                              # live source untouched
        shutil.rmtree(td, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
