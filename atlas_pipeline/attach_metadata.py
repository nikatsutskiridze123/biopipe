"""
Stage 3 - attach_metadata: harmonize the dataset's GEO metadata to ontology terms and
write it onto the assembled .h5ad's obs, CELLxGENE-style. Completes the pipeline.

Pipeline position:   [1] geo_download  ->  [2] build_h5ad  ->  [3] attach_metadata

Reuses (does not reimplement):
    publication_agent/geo_metadata_agent  - GEO sample fetch + classify + harmonize
    harmonization_agent/harmonize_agent    - resolver -> OLS -> DeepSeek, KG terms

Model routing: the hard mapping (raw GEO characteristic -> ontology CURIE) is the
"reasoning" step and runs on DeepSeek (role via ha.deepseek_pick), grounded on the KG.
Attaching the resulting curated values onto obs is deterministic pandas - no local
model call, because it is a join, not a judgement.

For each cell it writes paired columns per field:
    <field>                        human-readable ontology label   (e.g. tissue = "liver")
    <field>_ontology_term_id       the CURIE                       (e.g. UBERON:0002107)
    author_<field>                 the original GEO free-text       (provenance, never lost)

Sample-level fields (tissue/disease/sex/assay/organism) are broadcast to all cells of a
GSM. Per-cell author cell types are harmonized individually when an obs column holds them
(--author-celltype-col); raw MTX assemblies usually have none, so cell_type may be sample-level.

Run:
    py attach_metadata.py --selftest
    py attach_metadata.py --gse GSE136103 --mock
    py attach_metadata.py --gse GSE136103                      # DeepSeek harmonization
    py attach_metadata.py --gse GSE136103 --author-celltype-col author_cell_type --write-kg
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for rel in ("publication_agent", "harmonization_agent", "graph_store"):
    p = HERE.parent / rel
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import geo_metadata_agent as gm   # noqa: E402  (brings ha + graph_store transitively)
ha = gm.ha                        # harmonize_agent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import llm as _llm                # noqa: E402  (aliased: run() uses `llm` as the harmonizer var)

DEFAULT_OUT = HERE / "data"
_ORG_LABEL = {"NCBITaxon:9606": "Homo sapiens", "NCBITaxon:10090": "Mus musculus"}
GSM_RE = re.compile(r"(GSM\d+)", re.I)
SAMPLE_FIELDS = ("tissue", "disease", "cell_type", "sex", "assay")


# ------------------------------------------------------------------ pure logic
def gsm_of(sample_label):
    """Extract the GSM accession from a stage-2 sample label (e.g. 'GSM4041150_healthy1')."""
    m = GSM_RE.search(str(sample_label))
    return m.group(1).upper() if m else None


def pick_term(items):
    """From a harmonized field's candidates, pick the best: a confident, non-review
    mapping with a term_id wins; else the highest-confidence candidate; else None."""
    if not items:
        return None
    good = [i for i in items if i.get("term_id") and not i.get("review")]
    pool = good or items
    return max(pool, key=lambda i: i.get("confidence") or 0.0)


def to_record(hsample):
    """Flatten one geo_metadata_agent.harmonize_sample() output into obs-ready columns."""
    rec = {"title": hsample.get("title", ""), "modality": hsample.get("modality", "")}
    org = hsample.get("organism", "")
    rec["organism"] = _ORG_LABEL.get(org, "" if str(org).startswith("NCBITaxon:") else org)
    rec["organism_ontology_term_id"] = org if str(org).startswith("NCBITaxon:") else ""
    for field in SAMPLE_FIELDS:
        t = pick_term(hsample.get("harmonized", {}).get(field, []))
        if not t:
            continue
        rec[field] = t.get("label") or ""
        rec[f"{field}_ontology_term_id"] = t.get("term_id") or ""
        rec[f"author_{field}"] = t.get("raw") or ""
        rec[f"{field}_confidence"] = t.get("confidence")
        rec[f"{field}_needs_review"] = bool(t.get("review"))
    return rec


# ---------------------------------------------------------- harmonize + attach
def harmonize_series(gse, terms, llm, modality="sc", max_samples=200):
    """Fetch + harmonize every kept sample of a GSE. Returns the raw harmonize_sample
    dicts (so the KG writer can be reused) - flatten with to_record() for obs."""
    samples = gm.fetch_samples(gse)
    allowed = gm.allowed_modalities(modality)
    kept = [s for s in samples if s["modality"] in allowed][:max_samples]
    return kept, [gm.harmonize_sample(s, terms, llm) for s in kept]


def attach(adata, per_gsm, terms=None, llm=None, author_celltype_col=None):
    """Write harmonized columns onto adata.obs. Sample fields broadcast by GSM;
    per-cell author cell types harmonized individually when present."""
    import pandas as pd
    label_col = "sample" if "sample" in adata.obs else ("sample_key" if "sample_key" in adata.obs else None)
    if label_col is None:
        raise SystemExit("h5ad obs has no 'sample'/'sample_key' column - was it built by stage 2?")
    gsms = [gsm_of(s) for s in adata.obs[label_col]]

    columns = sorted({c for rec in per_gsm.values() for c in rec})
    matched = sum(1 for g in gsms if g in per_gsm)
    for col in columns:
        raw_vals = [(per_gsm.get(g) or {}).get(col) for g in gsms]
        if col.endswith("_confidence"):
            # keep numeric; samples lacking the field get NaN, not "" (h5ad-serializable)
            adata.obs[col] = [float(v) if v is not None else float("nan") for v in raw_vals]
        else:
            adata.obs[col] = pd.Categorical([("" if v is None else str(v)) for v in raw_vals])

    n_celltype = 0
    if author_celltype_col and author_celltype_col in adata.obs:
        raw = adata.obs[author_celltype_col].astype(str)
        mapping = {}
        for lab in sorted(set(raw)):
            r = ha.harmonize_one("cell_type", lab, terms, llm)
            mapping[lab] = (r.get("label") or lab, r.get("term_id") or "", bool(r.get("review")))
        adata.obs["author_cell_type"] = pd.Categorical(raw.values)
        adata.obs["cell_type"] = pd.Categorical([mapping[l][0] for l in raw])
        adata.obs["cell_type_ontology_term_id"] = pd.Categorical([mapping[l][1] for l in raw])
        n_celltype = len(mapping)

    review_fields = [c for c in columns if c.endswith("_needs_review")]
    n_review = sum(int(bool((per_gsm.get(g) or {}).get(rf))) for g in set(gsms) if g for rf in review_fields)
    adata.uns["atlas_pipeline_stage3"] = {
        "stage": "attach_metadata", "source": "geo",
        "harmonizer": ("mock" if llm is ha.mock_pick else "deepseek" if llm else "resolver+OLS"),
        "cells_matched_to_sample": int(matched), "cells_total": int(adata.n_obs),
        "sample_fields": [c for c in columns if "_ontology_term_id" in c],
        "author_celltypes_harmonized": n_celltype, "sample_field_reviews": int(n_review),
    }
    return adata, matched


def run(gse, out=DEFAULT_OUT, mock=False, modality="sc", max_samples=200,
        author_celltype_col=None, write_kg=False):
    ha.load_env_file()
    _llm.use_system_trust()   # trust the OS keychain (corporate TLS-proxy CAs) for HTTPS
    import anndata
    ddir = Path(out) / gse
    h5 = ddir / f"{gse}.h5ad"
    if not h5.exists():
        raise SystemExit(f"no {h5} - run stage 2 first (build_h5ad.py --gse {gse})")

    if mock:
        llm, mode = ha.mock_pick, "mock"
    elif os.environ.get("DEEPSEEK_API_KEY"):
        llm, mode = ha.deepseek_pick, f"DeepSeek ({os.environ.get('DEEPSEEK_MODEL', 'deepseek-chat')})"
    else:
        llm, mode = None, "resolver+OLS only"
    print(f"attaching metadata to {h5.name} | harmonizer: {mode}")

    adata = anndata.read_h5ad(h5)
    terms = ha.load_terms(ha.KG_DB)
    kept, harmonized = harmonize_series(gse, terms, llm, modality, max_samples)
    per_gsm = {h["gsm"]: to_record(h) for h in harmonized}
    print(f"  harmonized {len(harmonized)} sample(s); "
          f"{len(adata.obs['sample'].unique()) if 'sample' in adata.obs else '?'} in the h5ad")

    adata, matched = attach(adata, per_gsm, terms=terms, llm=llm,
                            author_celltype_col=author_celltype_col)
    prov = adata.uns["atlas_pipeline_stage3"]
    print(f"  matched {matched:,}/{adata.n_obs:,} cells to a sample; "
          f"fields: {', '.join(f.replace('_ontology_term_id','') for f in prov['sample_fields']) or '(none)'}")
    if prov["sample_field_reviews"]:
        print(f"  {prov['sample_field_reviews']} sample-field mapping(s) flagged needs-review")

    outp = ddir / f"{gse}.annotated.h5ad"
    adata.write_h5ad(outp)
    print(f"  wrote {outp}  ({adata.n_obs:,} cells x {adata.n_vars:,} genes, "
          f"{adata.obs.shape[1]} obs columns)")

    mpath = ddir / "manifest.json"
    if mpath.exists():
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        manifest.update({"annotated_h5ad": str(outp), "stage3_done": True,
                         "obs_fields": prov["sample_fields"], "next_stage": "export"})
        mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if write_kg:
        gm.write_to_kg({gse: harmonized}, ha.KG_DB)
        print(f"  KG <- {gse} sample/term graph ({ha.KG_DB.name})")
    return outp


# ------------------------------------------------------------------ self-test
def selftest():
    checks = []
    checks.append(("gsm_of prefix", gsm_of("GSM4041150_healthy1") == "GSM4041150"))
    checks.append(("gsm_of concat suffix", gsm_of("GSM12_liver-AAACGG-1") == "GSM12"))
    checks.append(("gsm_of none", gsm_of("random_barcode") is None))

    items = [
        {"raw": "liver", "term_id": "UBERON:0002107", "label": "liver", "confidence": 0.9, "review": False},
        {"raw": "liver tissue", "term_id": "", "label": "", "confidence": 0.4, "review": True},
    ]
    best = pick_term(items)
    checks.append(("pick prefers confident non-review", best["term_id"] == "UBERON:0002107"))
    checks.append(("pick empty -> None", pick_term([]) is None))
    checks.append(("pick all-review falls back", pick_term([items[1]])["raw"] == "liver tissue"))

    hsample = {"gsm": "GSM1", "title": "healthy liver", "modality": "single-cell",
               "organism": "NCBITaxon:9606",
               "harmonized": {"tissue": [items[0]],
                              "disease": [{"raw": "cirrhosis", "term_id": "MONDO:0005155",
                                           "label": "cirrhosis of liver", "confidence": 0.88, "review": False}]}}
    rec = to_record(hsample)
    checks.append(("record organism label", rec["organism"] == "Homo sapiens"))
    checks.append(("record organism id", rec["organism_ontology_term_id"] == "NCBITaxon:9606"))
    checks.append(("record tissue id", rec["tissue_ontology_term_id"] == "UBERON:0002107"))
    checks.append(("record disease label", rec["disease"] == "cirrhosis of liver"))
    checks.append(("record keeps author raw", rec["author_tissue"] == "liver"))

    ok = all(p for _, p in checks)
    for label, passed in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {label}")
    print("selftest:", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="Stage 3 - harmonize + attach metadata onto the h5ad.")
    ap.add_argument("--gse", help="GSE whose data/<GSE>/<GSE>.h5ad to annotate")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="download root (default: ./data)")
    ap.add_argument("--mock", action="store_true", help="mock harmonizer (no DeepSeek call)")
    ap.add_argument("--modality", default="sc", help="keep modalities (default sc; 'all' for everything)")
    ap.add_argument("--max-samples", type=int, default=200)
    ap.add_argument("--author-celltype-col", help="obs column of raw per-cell author cell types to harmonize")
    ap.add_argument("--write-kg", action="store_true", help="also write the sample/term graph to the KG")
    ap.add_argument("--selftest", action="store_true", help="run pure-logic checks and exit")
    a = ap.parse_args(argv)
    if a.selftest:
        raise SystemExit(selftest())
    if not a.gse:
        ap.error("--gse is required (or use --selftest)")
    run(a.gse, out=a.out, mock=a.mock, modality=a.modality, max_samples=a.max_samples,
        author_celltype_col=a.author_celltype_col, write_kg=a.write_kg)


if __name__ == "__main__":
    main()
