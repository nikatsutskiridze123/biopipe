"""Unit tests for Story A5 — healthy-words collision fix (non-lesional != normal).

Deterministic, offline (no network, no LLM). Proves the confirmed audit bug (GSE228421):
  * "Baseline Non Lesional Psoriasis Skin" — a healthy word ("non lesional") co-occurring
    with a disease token ("psoriasis") — does NOT fire the healthy rule; it routes to the
    disease harmonizer (-> psoriasis MONDO:0005083), NOT PATO:0000461 normal;
  * a genuinely healthy sample ("healthy donor control", no disease token) STILL encodes
    PATO:0000461 normal — the encode-healthy-explicitly behavior is preserved (no regression);
  * plain "normal" stays normal; "lesional psoriasis" is disease; the tumor-adjacent-normal
    convention ("adjacent normal", "non tumor") is preserved.

Run:  py -m unittest test_healthy_words -v      (from publication_agent/)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "harmonization_agent"))
sys.path.insert(0, str(HERE.parent / "graph_store"))
import geo_metadata_agent as gma  # noqa: E402


class TestIsHealthyValue(unittest.TestCase):
    """The classifier guard: a healthy word only wins when no disease NAME co-occurs."""

    def test_non_lesional_psoriasis_is_not_healthy(self):
        # THE audit bug (GSE228421): disease token present -> not normal.
        self.assertFalse(gma.is_healthy_value("Baseline Non Lesional Psoriasis Skin"))

    def test_non_lesional_alone_stays_healthy(self):
        # "non lesional" with NO disease name is still a healthy qualifier.
        self.assertTrue(gma.is_healthy_value("non lesional"))

    def test_healthy_donor_control_is_healthy(self):
        # Genuine healthy control (no disease token) -> normal. No regression.
        self.assertTrue(gma.is_healthy_value("healthy donor control"))

    def test_plain_normal_is_healthy(self):
        self.assertTrue(gma.is_healthy_value("normal"))

    def test_lesional_psoriasis_is_not_healthy(self):
        # No healthy word at all -> not healthy (routes to disease anyway).
        self.assertFalse(gma.is_healthy_value("lesional psoriasis skin"))

    def test_plain_disease_is_not_healthy(self):
        self.assertFalse(gma.is_healthy_value("psoriasis"))

    def test_tumor_adjacent_normal_preserved(self):
        # Oncology adjacent-normal convention must stay normal (generic modifiers excluded).
        self.assertTrue(gma.is_healthy_value("adjacent normal"))
        self.assertTrue(gma.is_healthy_value("tumor adjacent normal"))
        self.assertTrue(gma.is_healthy_value("non tumor liver"))

    def test_other_healthy_word_plus_disease_routes_to_disease(self):
        # Generalizes beyond psoriasis: healthy word + any disease name -> not normal.
        self.assertFalse(gma.is_healthy_value("unaffected atopic dermatitis skin"))
        self.assertFalse(gma.is_healthy_value("control ulcerative colitis biopsy"))


class TestHarmonizeSampleRouting(unittest.TestCase):
    """End-to-end routing through harmonize_sample, offline: harmonize_one stubbed so the
    test isolates the healthy-vs-disease branch decision (no network / OLS / LLM)."""

    def setUp(self):
        self._orig = gma.ha.harmonize_one
        gma._hcache.clear()

        def _stub(field, raw, terms, llm_fn, store=None, context=None):
            # Stand-in for the disease harmonizer grounding psoriasis -> MONDO:0005083.
            return {"field": field, "raw": raw, "term_id": "MONDO:0005083",
                    "label": "psoriasis", "confidence": 0.9, "method": "stub-harmonizer",
                    "review": False, "reasoning": "", "evidence": {}}

        gma.ha.harmonize_one = _stub

    def tearDown(self):
        gma.ha.harmonize_one = self._orig
        gma._hcache.clear()

    def _sample(self, disease_value):
        return {"gsm": "GSM_TEST", "title": "t", "source_name": "", "organism": "Homo sapiens",
                "characteristics": {"disease": disease_value}, "modality": "single-cell"}

    def test_non_lesional_psoriasis_routes_to_disease_harmonizer(self):
        out = gma.harmonize_sample(self._sample("Baseline Non Lesional Psoriasis Skin"),
                                   terms={}, llm=None, assume_healthy=True)
        item = out["harmonized"]["disease"][0]
        self.assertEqual(item["term_id"], "MONDO:0005083")
        self.assertEqual(item["method"], "stub-harmonizer")   # went to harmonizer, not rule:normal
        self.assertNotEqual(item["term_id"], gma.NORMAL_ID)

    def test_genuine_healthy_still_normal(self):
        out = gma.harmonize_sample(self._sample("healthy donor control"),
                                   terms={}, llm=None, assume_healthy=True)
        item = out["harmonized"]["disease"][0]
        self.assertEqual(item["term_id"], gma.NORMAL_ID)      # PATO:0000461
        self.assertEqual(item["label"], gma.NORMAL_LABEL)     # normal
        self.assertTrue(item["method"].endswith("normal"))    # rule:normal (explicit healthy)


if __name__ == "__main__":
    unittest.main()
