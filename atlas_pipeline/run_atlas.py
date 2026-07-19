"""
Whole-pipeline driver: from a search SPECIFICATION to N annotated per-study datasets.

Searches GEO for a free-text specification, selects the N most relevant ASSEMBLABLE
studies (DeepSeek, role="reasoning"), then runs all three stages on each:

    [1] geo_download  ->  [2] build_h5ad  ->  [3] attach_metadata

One study failing (odd layout, no assemblable matrix) is caught and skipped; the rest
still run, and a summary lists every study's outcome.

Run:
    python3 run_atlas.py --query "human liver fibrosis single-cell RNA-seq" --n 3 --dry-run
    python3 run_atlas.py --query "human liver fibrosis single-cell RNA-seq" --n 3 --organism "Homo sapiens"
    python3 run_atlas.py --query "..." --n 3 --max-samples 3     # fast partial builds
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import llm                       # noqa: E402
import geo_download as gd        # noqa: E402  stage 1
import build_h5ad as b2          # noqa: E402  stage 2
import attach_metadata as s3     # noqa: E402  stage 3


def select_studies(spec, candidates, n, use_llm=True):
    """Pick the n most relevant ASSEMBLABLE studies for the spec. DeepSeek ranks when
    available; otherwise take the first n assemblable by GEO search relevance."""
    assemblable = [c for c in candidates if c["format"] in gd.ASSEMBLABLE]
    if not assemblable:
        return []
    if not use_llm or not llm.available("reasoning"):
        return [c["gse"] for c in assemblable[:n]]
    lines = [f'{i}. {c["gse"]} | {c["taxon"]} | n={c["n_samples"]} | fmt={c["format"]} | {c["title"]}'
             for i, c in enumerate(assemblable)]
    prompt = (f"Specification: {spec}\n\nAssemblable candidates:\n" + "\n".join(lines) +
              f'\n\nChoose the {n} MOST RELEVANT to the specification. Return JSON: '
              '{"studies": ["GSE...", ...]} — exact accessions, most relevant first.')
    out = llm.chat_json(
        [{"role": "system", "content": "You select the most relevant single-cell RNA-seq "
          "GEO series for building an atlas. Reply with ONE JSON object only."},
         {"role": "user", "content": prompt}], role="reasoning")
    valid = {c["gse"] for c in assemblable}
    if isinstance(out, dict) and isinstance(out.get("studies"), list):
        chosen = [g for g in out["studies"] if g in valid][:n]
        if chosen:
            return chosen
    return [c["gse"] for c in assemblable[:n]]   # fall back to relevance order


def run(spec, n=3, organism=None, out=None, use_llm=True, dry_run=False,
        max_samples=None, modality="sc"):
    out = Path(out) if out else gd.DEFAULT_OUT
    llm.load_env_file()
    llm.use_system_trust()

    uids = gd.geo_search(spec, retmax=max(25, n * 8), organism=organism)
    candidates = gd.geo_summaries(uids)
    if not candidates:
        print("No GEO series found for that specification."); return []
    n_ass = sum(c["format"] in gd.ASSEMBLABLE for c in candidates)
    print(f"{len(candidates)} candidates ({n_ass} assemblable) for: {spec!r}")

    chosen = select_studies(spec, candidates, n, use_llm)
    if not chosen:
        print("No assemblable study matched the specification."); return []
    by_gse = {c["gse"]: c for c in candidates}
    print(f"selected {len(chosen)} study(ies):")
    for g in chosen:
        c = by_gse.get(g, {})
        print(f"  {g:12} {c.get('format',''):14} n={c.get('n_samples',''):>4}  {c.get('title','')[:58]}")

    if dry_run:
        print("\n(dry-run: no download/build)")
        return chosen

    results = []
    for i, gse in enumerate(chosen, 1):
        print(f"\n===== [{i}/{len(chosen)}] {gse} =====")
        try:
            gd.run(gse=gse, out=out, use_llm=use_llm)                       # stage 1
            b2.run(gse, out=out, max_samples=max_samples, modality=modality)  # stage 2
            s3.run(gse, out=out, mock=not use_llm, modality=modality,       # stage 3
                   max_samples=max_samples or 200)
            m = json.loads((Path(out) / gse / "manifest.json").read_text(encoding="utf-8"))
            results.append({"gse": gse, "annotated_h5ad": m.get("annotated_h5ad"),
                            "n_cells": m.get("n_cells"), "n_genes": m.get("n_genes"),
                            "obs_fields": m.get("obs_fields")})
        except SystemExit as e:
            print(f"  [skipped {gse}: {e}]"); results.append({"gse": gse, "error": str(e)})
        except Exception as e:  # keep going through the rest of the batch
            print(f"  [error {gse}: {e}]"); results.append({"gse": gse, "error": str(e)})

    print("\n===== SUMMARY =====")
    for r in results:
        if r.get("error"):
            print(f"  {r['gse']:12} FAILED: {r['error']}")
        else:
            print(f"  {r['gse']:12} {r.get('n_cells'):>7} cells x {r.get('n_genes')} genes"
                  f"  -> {r.get('annotated_h5ad')}")
    ok = [r for r in results if not r.get("error")]
    print(f"\n{len(ok)}/{len(results)} studies completed end-to-end.")
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description="Search a spec -> build N annotated per-study datasets end-to-end.")
    ap.add_argument("--query", required=True, help="the specification, e.g. 'human liver fibrosis single-cell RNA-seq'")
    ap.add_argument("--n", type=int, default=3, help="number of studies to build (default 3)")
    ap.add_argument("--organism", help='restrict search, e.g. "Homo sapiens"')
    ap.add_argument("--out", help="download root (default: ./data)")
    ap.add_argument("--mock", action="store_true", help="no LLM: pick first-N assemblable, mock harmonizer")
    ap.add_argument("--dry-run", action="store_true", help="search + select only; no download/build")
    ap.add_argument("--max-samples", type=int, default=None, help="cap samples per study (fast partial builds)")
    ap.add_argument("--modality", default="sc", help="keep modalities (default sc; 'all' for everything)")
    a = ap.parse_args(argv)
    run(a.query, n=a.n, organism=a.organism, out=a.out, use_llm=not a.mock,
        dry_run=a.dry_run, max_samples=a.max_samples, modality=a.modality)


if __name__ == "__main__":
    main()
