"""
Stage 2.5 - qc: apply a curator-approved QC / processing plan to a built .h5ad.

Pipeline position:   [1] geo_download -> [2] build_h5ad -> [2.5] qc -> [3] attach_metadata

The QC plan is the <pmid>_qc.json produced / edited / DeepSeek-proposed in the publication_agent
UI (identical schema to paper_plan's plan.json):

    {"cell_filters": {"min_genes", "max_genes", "max_pct_mito", "min_cells"},
     "normalization", "doublet_removal", "clustering": {"resolution"}, "batch_correction"}

Filtering is DETERMINISTIC (numpy / scanpy) — the thresholds come straight from the qc file, so
"process the same way as the qc file" is literal. The local model (gpt-oss-20b, llm.role="local")
is available for mechanical judgment but is NOT needed to apply fixed thresholds. A null threshold
is a no-op, so a partially-filled qc file only applies the filters the curator actually set.

Run (on the build machine — the Mac with the sci stack + Ollama/gpt-oss):
    py qc.py --selftest                                          # pure-logic checks, no sci stack needed
    py qc.py --h5ad data/GSE136103/GSE136103.h5ad --qc /path/31597160_qc.json
    py qc.py --h5ad ... --qc ... --plots                         # also write QC violin/scatter PNGs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import llm  # noqa: E402  (role="local" -> gpt-oss-20b via Ollama; available for mechanical steps)

MITO_PREFIX = "MT-"   # mitochondrial gene-symbol prefix (human MT-, mouse mt- upper-cased)


def load_qc(qc_path):
    """Flatten a <pmid>_qc.json into the thresholds this stage applies. Missing -> None (no-op)."""
    d = json.loads(Path(qc_path).read_text(encoding="utf-8"))
    cf = d.get("cell_filters") or {}
    return {"min_genes": cf.get("min_genes"), "max_genes": cf.get("max_genes"),
            "max_pct_mito": cf.get("max_pct_mito"), "min_cells": cf.get("min_cells"),
            "normalization": d.get("normalization"), "doublet_removal": d.get("doublet_removal"),
            "resolution": (d.get("clustering") or {}).get("resolution"),
            "batch_correction": d.get("batch_correction")}


# ---- pure logic: deterministic, unit-testable WITHOUT anndata/scanpy -----------------------
def cell_keep_mask(n_genes, pct_mito=None, min_genes=None, max_genes=None, max_pct_mito=None):
    """Per-cell keep mask from n_genes (and optional pct_mito) arrays. None thresholds are no-ops.
    This is exactly what the qc file dictates — the whole point of "process per the qc file"."""
    keep = []
    for i, g in enumerate(n_genes):
        ok = True
        if min_genes is not None and g < min_genes:
            ok = False
        if max_genes is not None and g > max_genes:
            ok = False
        if max_pct_mito is not None and pct_mito is not None and pct_mito[i] > max_pct_mito:
            ok = False
        keep.append(ok)
    return keep


def gene_keep_mask(n_cells_per_gene, min_cells=None):
    """Per-gene keep mask: drop genes detected in fewer than `min_cells` cells."""
    if min_cells is None:
        return [True] * len(n_cells_per_gene)
    return [c >= min_cells for c in n_cells_per_gene]


# ---- application to a real AnnData (needs the sci stack; runs on the build machine) ---------
def apply_to_adata(adata, qc, plots_dir=None):
    """Apply the qc plan to an AnnData; returns (filtered_adata, summary). Uses scanpy for QC
    metrics + gene filtering; cell filtering reuses the pure-logic mask so behavior is identical
    to --selftest. Optional normalization only when the qc file asks for a log1p/CPM scheme."""
    import numpy as np           # noqa: F401  (imported lazily; only on the build machine)
    import scanpy as sc

    n0, g0 = adata.n_obs, adata.n_vars
    adata.var["mt"] = [str(n).upper().startswith(MITO_PREFIX) for n in adata.var_names]
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True, percent_top=None, log1p=False)

    if plots_dir:
        _write_plots(adata, Path(plots_dir))

    n_genes = list(adata.obs["n_genes_by_counts"])
    pct_mt = list(adata.obs["pct_counts_mt"])
    keep = cell_keep_mask(n_genes, pct_mt, qc["min_genes"], qc["max_genes"], qc["max_pct_mito"])
    adata = adata[keep].copy()
    if qc["min_cells"] is not None:
        sc.pp.filter_genes(adata, min_cells=int(qc["min_cells"]))

    norm = (qc.get("normalization") or "").lower()
    if norm and ("cp" in norm or "cpm" in norm or "log1p" in norm or "normali" in norm):
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

    summary = {"cells_before": n0, "cells_after": int(adata.n_obs),
               "genes_before": g0, "genes_after": int(adata.n_vars),
               "applied": {k: qc[k] for k in ("min_genes", "max_genes", "max_pct_mito", "min_cells")},
               "normalized": bool(norm), "doublet_removal": qc.get("doublet_removal"),
               "batch_correction": qc.get("batch_correction")}
    return adata, summary


def _write_plots(adata, out):
    """QC violin (n_genes, total_counts, pct_mito) + a counts-vs-mito scatter. Best-effort."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import scanpy as sc
        out.mkdir(parents=True, exist_ok=True)
        sc.pl.violin(adata, ["n_genes_by_counts", "total_counts", "pct_counts_mt"],
                     jitter=0.4, multi_panel=True, show=False, save=None)
        import matplotlib.pyplot as plt
        plt.savefig(out / "qc_violin.png", dpi=120, bbox_inches="tight"); plt.close("all")
        sc.pl.scatter(adata, x="total_counts", y="pct_counts_mt", show=False)
        plt.savefig(out / "qc_scatter.png", dpi=120, bbox_inches="tight"); plt.close("all")
    except Exception as e:
        print(f"  [plots skipped: {e}]")


def run(h5ad, qc_path, out=None, plots=False):
    """Load an .h5ad, apply the qc file, write <name>.qc.h5ad + <name>.qc_summary.json (+ plots)."""
    import anndata as ad
    h5ad = Path(h5ad)
    qc = load_qc(qc_path)
    llm.load_env_file()
    print(f"qc: {h5ad.name}  <-  {Path(qc_path).name}")
    adata = ad.read_h5ad(h5ad)
    plots_dir = (Path(out) if out else h5ad.parent) if plots else None
    adata, summary = apply_to_adata(adata, qc, plots_dir=plots_dir)
    out_h5 = (Path(out) if out else h5ad.parent) / (h5ad.stem + ".qc.h5ad")
    out_sum = (Path(out) if out else h5ad.parent) / (h5ad.stem + ".qc_summary.json")
    adata.write_h5ad(out_h5)
    out_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  cells {summary['cells_before']} -> {summary['cells_after']}, "
          f"genes {summary['genes_before']} -> {summary['genes_after']}  ->  {out_h5.name}")
    return summary


def _selftest():
    # cell filters: min/max genes + mito
    ng = [50, 200, 500, 8000]
    mt = [1.0, 5.0, 30.0, 2.0]
    keep = cell_keep_mask(ng, mt, min_genes=200, max_genes=6000, max_pct_mito=10.0)
    assert keep == [False, True, False, False], keep          # 50<200 drop; 500 ok-genes but 30%mito drop; 8000>6000 drop
    assert cell_keep_mask(ng, mt) == [True, True, True, True]  # all-None -> no-op
    assert cell_keep_mask([1, 2, 3], None, min_genes=2) == [False, True, True]
    # gene filter
    assert gene_keep_mask([0, 2, 3, 5], min_cells=3) == [False, False, True, True]
    assert gene_keep_mask([0, 1], None) == [True, True]
    # load_qc flattening + null-as-no-op
    import tempfile
    p = Path(tempfile.mkdtemp()) / "x_qc.json"
    p.write_text(json.dumps({"cell_filters": {"min_genes": 200, "max_genes": None, "max_pct_mito": 10, "min_cells": 3},
                             "normalization": "log1p CP10k", "clustering": {"resolution": 1.0}}), encoding="utf-8")
    q = load_qc(p)
    assert q["min_genes"] == 200 and q["max_genes"] is None and q["min_cells"] == 3 and q["resolution"] == 1.0, q
    print("qc selftest OK")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Apply a <pmid>_qc.json QC/processing plan to a built .h5ad.")
    ap.add_argument("--h5ad", help="path to the built .h5ad (from build_h5ad)")
    ap.add_argument("--qc", help="path to the qc file (<pmid>_qc.json from the UI)")
    ap.add_argument("--out", help="output dir (default: alongside the input .h5ad)")
    ap.add_argument("--plots", action="store_true", help="also write QC violin/scatter PNGs")
    ap.add_argument("--selftest", action="store_true", help="pure-logic checks, no sci stack needed")
    a = ap.parse_args(argv)
    if a.selftest:
        _selftest(); return
    if not (a.h5ad and a.qc):
        ap.error("need --h5ad and --qc (or --selftest)")
    run(a.h5ad, a.qc, out=a.out, plots=a.plots)


if __name__ == "__main__":
    main()
