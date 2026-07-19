"""
Stage 3.5 - process: QC -> standard scRNA-seq processing -> UMAP + the requested plots.

Pipeline position:  [1] geo_download -> [2] build_h5ad -> [2.5] qc -> [3.5] process (this) -> plots

Given a GSE (built by build_h5ad) and a <pmid>_qc.json, this:
  1. ensures data/<GSE>/<GSE>.h5ad exists (downloads + builds via stages 1-2 if missing; gpt-oss
     handles ambiguous file grouping there),
  2. applies the qc file's cell/gene filters + normalization (reuses qc.apply_to_adata),
  3. runs the standard scanpy recipe: HVG -> scale -> PCA -> neighbors -> Leiden(resolution from
     the qc file) -> UMAP,
  4. writes the plots the caller asked for as PNGs and prints one `::PLOT::<kind>::<path>` line each
     (the UI server watches stdout for these and streams the images to the browser).

Everything except step-4 rendering is deterministic scanpy/numpy; gpt-oss (role="local") is only the
mechanical grouper inside stage 2. The heavy sci stack (scanpy/anndata/umap/leidenalg/matplotlib)
is imported lazily so `--selftest` runs anywhere.

Run (on the build machine — Mac with the sci stack + Ollama/gpt-oss):
    py process.py --selftest
    py process.py --gse GSE136103 --qc ../publication_agent/pipeline_out/31597160_qc.json \
                  --plots umap_cluster,umap_sample,qc_violin --max-cells 20000
    py process.py --gse GSE136103 --qc ... --plots umap_gene --gene PTPRC
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import llm            # noqa: E402  role="local" -> gpt-oss (stage-2 grouping); trust for HTTPS
import qc as qc_mod   # noqa: E402  reuse the qc-file loader + deterministic filters

# UMAP colored by a harmonized-metadata obs column (written by attach_metadata / overlaid from the
# curator's metadata CSV). So the user can color by disease/tissue/cell type, not only clusters.
META_COLORS = {"umap_disease": "disease", "umap_tissue": "tissue",
               "umap_celltype": "cell_type", "umap_sex": "sex"}
PLOT_KINDS = ("umap_cluster", "umap_sample", "umap_disease", "umap_tissue", "umap_celltype",
              "umap_sex", "umap_gene", "qc_violin", "hvg", "pca_variance")
# obs columns that plausibly identify the biological sample / batch for coloring a UMAP / joining metadata
_BATCH_HINTS = ("sample", "batch", "donor", "patient", "gsm", "orig.ident", "library", "author_sample")


# ---- pure logic (unit-testable without scanpy) --------------------------------------------
def parse_plots(spec):
    """'umap_cluster, qc_violin , bogus' -> ['umap_cluster','qc_violin'] (unknowns dropped, order kept)."""
    out = []
    for tok in (spec or "").split(","):
        k = tok.strip().lower()
        if k in PLOT_KINDS and k not in out:
            out.append(k)
    return out


def pick_batch_key(obs_cardinality):
    """Choose a sample/batch obs column for `umap_sample` from {col_name: n_unique}.
    Prefer a name that looks batch-ish with a sane cardinality (2..200); else any such column."""
    def ok(n):
        return isinstance(n, int) and 2 <= n <= 200
    for col, n in obs_cardinality.items():
        if ok(n) and any(h in col.lower() for h in _BATCH_HINTS):
            return col
    for col, n in obs_cardinality.items():
        if ok(n):
            return col
    return None


# ---- the real run (needs the sci stack; runs on the build machine) ------------------------
def _ensure_annotated(gse, out, use_llm=True):
    """Ensure data/<gse> is downloaded, assembled, AND metadata-attached (obs gains disease/tissue/
    cell_type/sex). Returns the annotated .h5ad when attach_metadata produced one, else the built one
    (in which case only cluster coloring is available)."""
    import geo_download as gd
    import build_h5ad as b2
    gdir = Path(out) / gse
    manifest = gdir / "manifest.json"
    if manifest.exists():
        m = json.loads(manifest.read_text(encoding="utf-8"))
        ann = m.get("annotated_h5ad")
        if ann and Path(ann).exists():
            return Path(ann)
    built = gdir / f"{gse}.h5ad"
    if not built.exists():
        print(f"[build] {gse}: download + assemble", flush=True)
        gd.run(gse=gse, out=out, use_llm=use_llm)
        b2.run(gse, out=out)
    try:                                                 # attach harmonized metadata to obs (stage 3)
        import attach_metadata as s3
        print(f"[attach] {gse}: harmonize + attach metadata to obs", flush=True)
        s3.run(gse, out=out, mock=not use_llm)
        if manifest.exists():
            ann = json.loads(manifest.read_text(encoding="utf-8")).get("annotated_h5ad")
            if ann:
                p = Path(ann) if Path(ann).exists() else gdir / Path(ann).name
                if p.exists():
                    return p
    except (Exception, SystemExit) as e:                 # attach_metadata raises SystemExit on obs edge cases
        print(f"[attach] skipped ({type(e).__name__}: {e}) — coloring by clusters only", flush=True)
    return built


# curated-CSV column -> h5ad obs column. attach_metadata names it cell_type; the sample CSV renames
# it enriched_population -> bridging the two is what lets a cell-type correction color the UMAP.
_CSV2OBS = {"disease": "disease", "tissue": "tissue", "sex": "sex", "enriched_population": "cell_type"}


def _sample_key(adata):
    """A per-cell obs column that identifies the sample/GSM, for JOINING the curator's metadata CSV.
    Allows a single-sample study (nunique>=1) — the join is valid with one GSM (unlike coloring)."""
    for c in adata.obs.columns:
        if any(h in c.lower() for h in _BATCH_HINTS) and 1 <= int(adata.obs[c].nunique()) <= 5000:
            return c
    return None


def _overlay_corrections(adata, meta_csv, log):
    """Overlay the curator's <pmid>_<gse>_metadata.csv (one row per GSM) onto obs so the UMAP colors
    reflect the LATEST corrections. Best-effort + logged. Handles the two things that otherwise break
    it: (a) attach_metadata writes obs metadata as pandas Categoricals -> assigning a NEW corrected
    label via .loc raises -> de-categorize first; (b) the per-cell sample id may be a filename STEM,
    not a bare GSM -> extract GSM\\d+ before matching (mirrors attach_metadata.gsm_of)."""
    import csv as _csv
    meta_csv = Path(meta_csv)
    if not meta_csv.exists():
        return
    key = _sample_key(adata)
    if not key:
        log("[overlay] no per-cell sample column in obs — colors use attach_metadata values, not the corrected CSV")
        return
    pairs = [(csv_col, obs_col) for csv_col, obs_col in _CSV2OBS.items() if obs_col in adata.obs.columns]
    if not pairs:
        log("[overlay] none of the curated fields are present in obs — nothing to overlay")
        return
    for _csv_col, obs_col in pairs:                      # de-categorical so a new label can be assigned
        if str(adata.obs[obs_col].dtype) == "category":
            adata.obs[obs_col] = adata.obs[obs_col].astype("object")
    gsm = adata.obs[key].astype(str).str.extract(r"(GSM\d+)", expand=False).str.upper()   # tolerate stem keys
    n = 0
    with open(meta_csv, newline="", encoding="utf-8") as f:
        for row in _csv.DictReader(f):
            g = str(row.get("gsm") or "").upper()
            if not g:
                continue
            mask = (gsm == g)
            if not mask.any():
                continue
            for csv_col, obs_col in pairs:
                if row.get(csv_col):
                    adata.obs.loc[mask, obs_col] = row[csv_col]
                    n += 1
    log(f"[overlay] applied curated metadata to obs via '{key}' ({n} updates from {meta_csv.name})")


def run(gse, qc_path, plots, out=None, max_cells=None, gene=None, use_llm=True):
    import numpy as np           # noqa: F401
    import scanpy as sc
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out) if out else qc_mod.HERE / "data"
    llm.load_env_file()
    if hasattr(llm, "use_system_trust"):
        llm.use_system_trust()
    kinds = parse_plots(plots) or ["umap_cluster"]
    plots_dir = out / gse / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    sc.settings.figdir = str(plots_dir)

    h5 = _ensure_annotated(gse, out, use_llm=use_llm)
    adata = sc.read_h5ad(h5)
    print(f"[load] {gse}: {adata.n_obs} cells x {adata.n_vars} genes", flush=True)

    # reflect the curator's LATEST corrections: overlay <pmid>_<gse>_metadata.csv onto obs
    _pmid = Path(qc_path).stem[:-3] if Path(qc_path).stem.endswith("_qc") else Path(qc_path).stem
    try:
        _overlay_corrections(adata, Path(qc_path).parent / f"{_pmid}_{gse}_metadata.csv",
                             lambda s: print(s, flush=True))
    except Exception as e:                               # overlay must never kill the run -> fall back to attach values
        print(f"[overlay] skipped ({type(e).__name__}: {e}) — using attach_metadata values", flush=True)

    qc = qc_mod.load_qc(qc_path)
    adata, qc_summary = qc_mod.apply_to_adata(adata, qc, plots_dir=None)
    print(f"[qc] cells {qc_summary['cells_before']}->{qc_summary['cells_after']}, "
          f"genes {qc_summary['genes_before']}->{qc_summary['genes_after']}", flush=True)
    if adata.n_obs < 3 or adata.n_vars < 2:              # QC too aggressive -> clean message, not a scanpy crash
        raise SystemExit(f"too few cells/genes after QC ({adata.n_obs} x {adata.n_vars}) — loosen the filters")

    if max_cells and adata.n_obs > int(max_cells):
        sc.pp.subsample(adata, n_obs=int(max_cells))         # keep memory/time bounded for the UI
        print(f"[subsample] -> {adata.n_obs} cells", flush=True)

    if not qc_summary.get("normalized"):                     # qc file didn't ask for it -> standard log1p CP10k
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    adata.raw = adata

    sc.pp.highly_variable_genes(adata, n_top_genes=2000)
    if any(k == "hvg" for k in kinds):
        sc.pl.highly_variable_genes(adata, show=False)
        _save(plt, plots_dir / "hvg.png", "hvg")
    adata = adata[:, adata.var.highly_variable].copy()
    sc.pp.scale(adata, max_value=10)
    n_comps = max(1, min(50, adata.n_vars - 1, adata.n_obs - 1))     # guard tiny inputs (n_comps>=1)
    sc.tl.pca(adata, n_comps=n_comps)
    if any(k == "pca_variance" for k in kinds):
        sc.pl.pca_variance_ratio(adata, n_pcs=min(50, adata.varm["PCs"].shape[1]), show=False)
        _save(plt, plots_dir / "pca_variance.png", "pca_variance")

    sc.pp.neighbors(adata, n_pcs=min(30, adata.obsm["X_pca"].shape[1]))
    res = qc.get("resolution") or 1.0
    print(f"[cluster] Leiden resolution={res}", flush=True)
    sc.tl.leiden(adata, resolution=float(res), key_added="leiden")
    sc.tl.umap(adata)
    n_clusters = int(adata.obs["leiden"].nunique())
    print(f"[umap] done — {n_clusters} clusters", flush=True)

    # candidate columns for coloring umap_sample: exclude the clustering result + QC-metric columns,
    # so the fallback can't pick `leiden` and silently duplicate umap_cluster.
    _qc_cols = ("n_genes", "n_counts", "total_counts", "pct_counts", "log1p_")
    obs_card = {c: int(adata.obs[c].nunique()) for c in adata.obs.columns
                if c != "leiden" and not c.startswith(_qc_cols)}
    batch_key = pick_batch_key(obs_card)
    for k in kinds:
        if k == "umap_cluster":
            sc.pl.umap(adata, color="leiden", legend_loc="on data", show=False, title=f"{gse} — Leiden")
            _save(plt, plots_dir / "umap_cluster.png", k)
        elif k == "umap_sample":
            if batch_key:
                sc.pl.umap(adata, color=batch_key, show=False, title=f"{gse} — {batch_key}")
                _save(plt, plots_dir / "umap_sample.png", k)
            else:
                print("[skip] umap_sample: no sample/batch obs column found", flush=True)
        elif k in META_COLORS:                              # UMAP colored by a harmonized metadata field
            col = META_COLORS[k]
            if col in adata.obs.columns and (adata.obs[col].astype(str).str.strip() != "").any():
                sc.pl.umap(adata, color=col, show=False, title=f"{gse} — {col}")
                _save(plt, plots_dir / f"{k}.png", k)
            else:
                print(f"[skip] {k}: no '{col}' metadata in obs (needs attach_metadata + a curated CSV)", flush=True)
        elif k == "umap_gene":
            g = gene if (gene and gene in adata.raw.var_names) else None
            if g:
                sc.pl.umap(adata, color=g, use_raw=True, show=False, title=f"{gse} — {g}")
                _save(plt, plots_dir / "umap_gene.png", k)
            else:
                print(f"[skip] umap_gene: gene {gene!r} not found", flush=True)
        elif k == "qc_violin":
            for m in ("n_genes_by_counts", "total_counts", "pct_counts_mt"):
                if m not in adata.obs:
                    sc.pp.calculate_qc_metrics(adata, qc_vars=[], inplace=True, percent_top=None, log1p=False)
                    break
            sc.pl.violin(adata, ["n_genes_by_counts", "total_counts"], jitter=0.3, multi_panel=True, show=False)
            _save(plt, plots_dir / "qc_violin.png", k)

    result = {"gse": gse, "n_cells": int(adata.n_obs), "n_clusters": n_clusters,
              "batch_key": batch_key, "qc": qc_summary, "plots_dir": str(plots_dir)}
    (out / gse / "process_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[done] {gse}: {adata.n_obs} cells, {n_clusters} clusters", flush=True)
    return result


def _save(plt, path, kind):
    plt.savefig(path, dpi=110, bbox_inches="tight")
    plt.close("all")
    print(f"::PLOT::{kind}::{path}", flush=True)      # the UI server parses this to stream the image


def _selftest():
    assert parse_plots("umap_cluster, qc_violin , bogus,umap_cluster") == ["umap_cluster", "qc_violin"]
    assert parse_plots("") == [] and parse_plots(None) == []
    assert pick_batch_key({"leiden": 12, "sample": 6, "gene": 20000}) == "sample"       # name hint wins
    assert pick_batch_key({"pct_mt": 5000, "donor_id": 4}) == "donor_id"                # hint over huge col
    assert pick_batch_key({"x": 1, "y": 999}) is None                                   # nothing in 2..200
    assert pick_batch_key({"cluster": 8}) == "cluster"                                  # fallback: any sane card
    print("process selftest OK")


def main(argv=None):
    ap = argparse.ArgumentParser(description="QC + standard processing + UMAP/plots for one GSE.")
    ap.add_argument("--gse")
    ap.add_argument("--qc", help="path to <pmid>_qc.json")
    ap.add_argument("--plots", default="umap_cluster", help="comma list: " + ",".join(PLOT_KINDS))
    ap.add_argument("--out", help="pipeline data root (default: atlas_pipeline/data)")
    ap.add_argument("--max-cells", type=int, default=None, help="subsample to this many cells (UI speed/memory)")
    ap.add_argument("--gene", help="gene symbol for umap_gene")
    ap.add_argument("--mock", action="store_true", help="no LLM (stage-2 grouping falls back to deterministic)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        _selftest(); return
    if not (a.gse and a.qc):
        ap.error("need --gse and --qc (or --selftest)")
    run(a.gse, a.qc, a.plots, out=a.out, max_cells=a.max_cells, gene=a.gene, use_llm=not a.mock)


if __name__ == "__main__":
    main()
