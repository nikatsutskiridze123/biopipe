"""score_accuracy.py — the mapping-accuracy scorer for the KG-reasoning increment.

Runs the harmonizer (`harmonize_one`) over a labeled GOLD set and reports three numbers
so every later change is measurable and the A->B gate has something to read:

  * wrong-term_id rate = (chosen term_id != expected AND term_id non-blank) / scored rows
  * coverage           = share auto-resolved (review == False)
  * review-queue volume = count(review == True)

ABSTENTIONS (blank term_id + review) count as review / abstained, NOT wrong — surfacing a
blank is safe; surfacing a *wrong* CURIE is the failure mode we penalize.

GOLD FILE columns: field,value,expected_term_id,expected_scope,split
  * expected_term_id present            -> exact-match row (correct iff chosen == expected).
  * expected_scope in {nervous_system, integumentary, ...} -> a real anatomical scope; the
    scorer feeds harmonize_one a matching sample context so scoped disambiguation can fire.
  * expected_term_id blank + scope 'ambiguous' -> ABSTENTION-EXPECTED (a colliding acronym with
    NO context): correct iff the harmonizer abstains (blank term_id). A confident CURIE here is
    wrong (it should have abstained) — the uniform "non-blank AND != expected('')" rule catches it.
  * expected_scope 'unverified' -> no OLS-verified gold CURIE exists (e.g. no exact CL term for
    'monocyte-derived macrophage'); the row is kept for coverage but SKIPPED from the metrics.

GRANULARITY (AC4): a pick that is an is_a ancestor/descendant of the expected term within a hop
budget should count as correct, not wrong. That needs Story B1's ontology backbone, so this ships
EXACT-MATCH only with a documented `granularity_ok()` stub (returns False) as the wiring point.

READ-ONLY w.r.t. the live KG: the scorer copies knowledge_graph.sqlite to a temp file and runs the
harmonizer against the COPY, so it can use the KG resolver dictionary / term-cards while making ZERO
mutations to the live graph (harmonize_one may write learned aliases back — those land on the copy).

Usage:
  py score_accuracy.py --split holdout --out report.json      # score the holdout split
  py score_accuracy.py --split all --out baseline_accuracy.json
  py score_accuracy.py --no-llm --split all                   # resolver+OLS only (deterministic tier-3 off)
  py score_accuracy.py --mock                                 # simulate the LLM (top-OLS), no API call
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "graph_store"))
import harmonize_agent as ha          # noqa: E402
from graph_store import open_store     # noqa: E402

GOLD_DEFAULT = HERE / "gold_labels.csv"

# expected_scope values that are NOT anatomical scopes (they carry row semantics instead)
SENTINEL_SCOPES = {"", "ambiguous", "unverified", "none"}


def granularity_ok(pick, expected, store=None):
    """STUB (AC4) — would return True when `pick` is an is_a ancestor/descendant of `expected`
    within a hop budget, so a granularity-mismatch counts as correct rather than wrong. Needs
    Story B1's ontology backbone (is_a edges) which does not exist yet, so it always returns
    False today. Kept wired so exact-match scoring can be relaxed to granularity-tolerant later
    without touching the metric plumbing. Soft A1<->B1 coupling, not a blocker."""
    return False


def context_for(scope):
    """Build the sample context handed to harmonize_one for a gold row. A real anatomical scope
    (e.g. 'nervous_system') becomes a minimal context so the harmonizer's scoped disambiguation
    can fire (an ambiguous 'AD' in a nervous_system sample -> Alzheimer, not atopic dermatitis).
    Sentinel scopes carry no context — an abstention-expected acronym gets NOTHING to disambiguate
    with, which is the whole point."""
    s = (scope or "").strip().lower()
    if s in SENTINEL_SCOPES:
        return None
    return {"tissue": s}


def load_gold(path, split="all"):
    """Read gold rows; filter by split ('train'|'holdout'|'all'). Returns list of dict rows."""
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            row = {k: (v or "").strip() for k, v in r.items()}
            if split != "all" and row.get("split", "") != split:
                continue
            rows.append(row)
    return rows


def classify(gold, result):
    """Bucket one gold row against a harmonizer result:
        'skipped'   — unverified row (no gold CURIE); excluded from metrics.
        'correct'   — chosen == expected (incl. correct abstention: both blank), or granularity_ok.
        'wrong'     — chosen non-blank AND chosen != expected (and not granularity_ok).
        'abstained' — chosen blank while a term was expected (a miss, but NOT wrong)."""
    if (gold.get("expected_scope") or "").strip().lower() == "unverified":
        return "skipped"
    expected = (gold.get("expected_term_id") or "").strip()
    chosen = (result.get("term_id") or "").strip()
    if chosen == expected:
        return "correct"
    if chosen and expected and granularity_ok(chosen, expected):
        return "granularity_ok"
    if chosen:                       # non-blank pick that disagrees with the gold -> wrong
        return "wrong"
    return "abstained"               # blank pick where a term was expected -> abstention/miss


def score(gold_rows, llm_fn, store, terms):
    """Run harmonize_one over the gold rows and attach (result, bucket) to each. Read-only run."""
    scored = []
    for g in gold_rows:
        field, raw = g["field"], g["value"]
        ctx = context_for(g.get("expected_scope"))
        res = ha.harmonize_one(field, raw, terms, llm_fn, store=store, context=ctx)
        scored.append({"gold": g, "result": res, "bucket": classify(g, res)})
    return scored


def compute_metrics(scored):
    """The three headline numbers + supporting counts, over SCOREABLE rows (skipped excluded)."""
    active = [s for s in scored if s["bucket"] != "skipped"]
    n = len(active)
    wrong = sum(1 for s in active if s["bucket"] == "wrong")
    correct = sum(1 for s in active if s["bucket"] == "correct")
    abstained = sum(1 for s in active if s["bucket"] == "abstained")
    gran = sum(1 for s in active if s["bucket"] == "granularity_ok")
    review_true = sum(1 for s in active if s["result"].get("review"))
    review_false = n - review_true
    skipped = sum(1 for s in scored if s["bucket"] == "skipped")
    rate = (lambda a, b: round(a / b, 4) if b else 0.0)
    return {
        "scored": n,
        "wrong_term_id": wrong,
        "wrong_term_id_rate": rate(wrong, n),
        "correct": correct,
        "correct_rate": rate(correct, n),
        "abstained": abstained,
        "granularity_ok": gran,
        "coverage": rate(review_false, n),          # share auto-resolved (review == False)
        "coverage_n": review_false,
        "review_queue_volume": review_true,
        "skipped_unverified": skipped,
        "total_rows": len(scored),
    }


def _kg_fingerprint(path):
    """(size, mtime_ns, sha1) of the live KG file — to prove the run made zero writes."""
    p = Path(path)
    if not p.exists():
        return None
    st = p.stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns,
            "sha1": hashlib.sha1(p.read_bytes()).hexdigest()}


def open_readonly_store(kg_db=None):
    """Copy the live KG to a temp file and open the store on the COPY, so the harmonizer's
    dictionary / term-card reads (and any alias write-back) never touch the live graph.
    Returns (store, tempdir_path); caller removes tempdir when done."""
    kg_db = Path(kg_db or ha.KG_DB)
    tmpdir = Path(tempfile.mkdtemp(prefix="score_kg_"))
    copy = tmpdir / "kg_copy.sqlite"
    shutil.copy(kg_db, copy)
    store = open_store({"backend": "sqlite", "path": str(copy)})
    return store, tmpdir


def pick_llm(argv):
    """Resolve the tier-3 disambiguator from flags/env: --no-llm -> None (resolver+OLS only);
    --mock -> mock_pick (no API); else DeepSeek if keyed, Gemini if keyed, else None."""
    import os
    if "--no-llm" in argv:
        return None, "resolver+OLS only (tier-3 disabled)"
    if "--mock" in argv:
        return ha.mock_pick, "MOCK (top-OLS candidate; no API call)"
    if os.environ.get("DEEPSEEK_API_KEY"):
        return ha.deepseek_pick, f"DeepSeek ({os.environ.get('DEEPSEEK_MODEL', 'deepseek-chat')})"
    if os.environ.get("GEMINI_API_KEY"):
        return ha.gemini_pick, f"Gemini ({os.environ.get('GEMINI_MODEL', 'gemini-2.0-flash')})"
    return None, "resolver+OLS only (no LLM key set)"


def build_report(scored, metrics, split, gold_path, llm_mode, kg_fp_before, kg_fp_after):
    return {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gold_file": str(Path(gold_path).name),
        "split": split,
        "llm_mode": llm_mode,
        "scoring": "exact-match (granularity_ok stub -> False; needs Story B1)",
        "kg_readonly_verified": kg_fp_before == kg_fp_after,
        "metrics": metrics,
        "rows": [{
            "field": s["gold"]["field"],
            "value": s["gold"]["value"],
            "expected_term_id": s["gold"].get("expected_term_id", ""),
            "expected_scope": s["gold"].get("expected_scope", ""),
            "split": s["gold"].get("split", ""),
            "chosen_term_id": s["result"].get("term_id", ""),
            "chosen_label": s["result"].get("label", ""),
            "method": s["result"].get("method", ""),
            "confidence": s["result"].get("confidence", 0.0),
            "review": bool(s["result"].get("review")),
            "bucket": s["bucket"],
        } for s in scored],
    }


def print_summary(report):
    m = report["metrics"]
    print(f'\nGold accuracy | split={report["split"]} | LLM: {report["llm_mode"]}')
    print(f'  gold rows: {m["total_rows"]}  (scored {m["scored"]}, skipped/unverified {m["skipped_unverified"]})')
    print(f'  wrong-term_id rate : {m["wrong_term_id_rate"]:.1%}  ({m["wrong_term_id"]}/{m["scored"]})')
    print(f'  coverage (auto)    : {m["coverage"]:.1%}  ({m["coverage_n"]}/{m["scored"]} review=False)')
    print(f'  review-queue volume: {m["review_queue_volume"]}')
    print(f'  correct {m["correct"]} | abstained {m["abstained"]} | granularity_ok {m["granularity_ok"]}')
    print(f'  KG read-only verified (zero live writes): {report["kg_readonly_verified"]}')


def run(split="all", gold_path=GOLD_DEFAULT, out_path=None, argv=None):
    argv = argv if argv is not None else sys.argv
    llm_fn, llm_mode = pick_llm(argv)
    gold_rows = load_gold(gold_path, split)
    kg_fp_before = _kg_fingerprint(ha.KG_DB)
    store, tmpdir = open_readonly_store()
    try:
        terms = _terms_from_store(store)
        scored = score(gold_rows, llm_fn, store, terms)
    finally:
        store.close()
        shutil.rmtree(tmpdir, ignore_errors=True)
    kg_fp_after = _kg_fingerprint(ha.KG_DB)
    metrics = compute_metrics(scored)
    report = build_report(scored, metrics, split, gold_path, llm_mode, kg_fp_before, kg_fp_after)
    if out_path:
        Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _terms_from_store(store):
    """Same shape as ha.load_terms, but reads from an already-open store (the temp copy)."""
    out = {}
    for r in store.query("SELECT node_id, field, label FROM nodes WHERE kind='term'"):
        out.setdefault(r["field"] or "other", []).append((r["node_id"], r["label"]))
    return out


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    loaded = ha.load_env_file()
    if loaded:
        print(f"(loaded env from {loaded})")
    split = ha._arg("--split", "all")
    if split not in ("train", "holdout", "all"):
        print(f"--split must be train|holdout|all (got {split!r})")
        sys.exit(2)
    gold_path = ha._arg("--gold", str(GOLD_DEFAULT))
    out_path = ha._arg("--out")
    report = run(split=split, gold_path=gold_path, out_path=out_path)
    print_summary(report)
    if out_path:
        print(f"\nWrote report -> {out_path}")


if __name__ == "__main__":
    main()
