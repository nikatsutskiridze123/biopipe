"""
Stage 2 - build_h5ad: assemble the raw files downloaded by stage 1 into a single
AnnData (.h5ad), one dataset per GSE.

Pipeline position:   [1] geo_download  ->  [2] build_h5ad  ->  [3] harmonize + attach

Input contract: data/<GSE>/manifest.json (written by stage 1) + the downloaded
supplementary files in data/<GSE>/. Output: data/<GSE>/<GSE>.h5ad + an updated
manifest (n_cells, n_genes, h5ad path).

Supported layouts (detected from the real files, not trusted from the manifest):
    10x MTX triplet(s)  barcodes.tsv[.gz] + (features|genes).tsv[.gz] + matrix.mtx[.gz]
    CellRanger .h5      one per sample (filtered_feature_bc_matrix.h5)
    tabular counts      a genes x cells (or cells x genes) CSV/TSV
    author .h5ad        already assembled -> load (and concat if several)
    RAW tar             untarred, then re-detected as one of the above

Model routing: assembly is deterministic (scipy/anndata). The local model
(gpt-oss-20b, role="local") is used for ONE thing and only when the deterministic
grouper is ambiguous: grouping loose files into per-sample matrix sets. Reading,
orientation, gene-id normalization, and concatenation are all plain code.

Run:
    py build_h5ad.py --selftest                 # pure-logic checks, no sci stack needed
    py build_h5ad.py --gse GSE136103            # assemble data/GSE136103/ -> GSE136103.h5ad
    py build_h5ad.py --gse GSE136103 --max-samples 2   # quick partial build
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import llm  # noqa: E402  (role="local" -> gpt-oss-20b via Ollama)

DEFAULT_OUT = HERE / "data"

# ------------------------------------------------------------------ pure logic
# (no numpy/scipy needed -> unit-testable with the stdlib `py` interpreter)

_ENS_RE = re.compile(r"^ENS[A-Z]*G\d{6,}", re.I)   # ENSG..., ENSMUSG...
GSM_RE = re.compile(r"(GSM\d+)", re.I)             # sample accession inside a filename
# A 10x file's role is its token (matrix/barcodes/features/genes) appearing ANYWHERE in the
# name, plus the right extension. GEO does not always use canonical names: e.g.
# GSM5243248_matrix_Patient1.mtx.gz / GSM5243248_barcodes_Patient1.tsv.gz. Anchoring the role
# to the extension (old behavior) missed those entirely.
_ROLE_TOKEN = {
    "matrix":   (re.compile(r"(^|[_.\-])matrix([_.\-]|$)", re.I), (".mtx", ".mtx.gz")),
    "barcodes": (re.compile(r"(^|[_.\-])barcodes?([_.\-]|$)", re.I), (".tsv", ".tsv.gz", ".txt", ".txt.gz")),
    "features": (re.compile(r"(^|[_.\-])(features|genes)([_.\-]|$)", re.I), (".tsv", ".tsv.gz", ".txt", ".txt.gz")),
}


def is_ensembl(gene_id: str) -> bool:
    return bool(_ENS_RE.match((gene_id or "").strip().strip('"')))


def role_of(name: str):
    """The 10x role a filename plays (matrix|barcodes|features), or None. Matches the role
    token anywhere in the name so both 'barcodes.tsv.gz' and 'GSM..._barcodes_Pt1.tsv.gz' work."""
    low = name.lower()
    for role, (rx, exts) in _ROLE_TOKEN.items():
        if low.endswith(exts) and rx.search(low):
            return role
    return None


def sample_key(name: str):
    """Group key for a 10x file: its GSM accession if present (canonical sample id), else the
    parent dir (CellRanger per-sample dirs), else the name minus role token + extension."""
    base = Path(name).name
    m = GSM_RE.search(base)
    if m:
        return m.group(1).upper()
    parent = Path(name).parent.name
    if parent and parent not in (".", ""):
        return parent
    stem = re.sub(r"\.(mtx|tsv|txt|csv)(\.gz)?$", "", base, flags=re.I)
    stem = re.sub(r"(^|[_.\-])(matrix|barcodes?|features|genes)([_.\-]|$)", r"\1", stem, flags=re.I)
    return stem.strip("_.- ") or base


def group_10x_triplets(names):
    """Group 10x files into per-sample {matrix,barcodes,features} keyed by sample_key (GSM).
    Robust to GEO naming variants. Returns (complete, incomplete, leftovers)."""
    groups, leftovers = {}, []
    for n in names:
        base = Path(n).name
        role, key = role_of(base), sample_key(base)
        if role is None or key is None:
            leftovers.append(n)
            continue
        groups.setdefault(key, {})[role] = n
    complete, incomplete = {}, {}
    for key, files in groups.items():
        (complete if {"matrix", "barcodes", "features"} <= files.keys() else incomplete)[key] = files
    return complete, incomplete, leftovers


def detect_subformat(names):
    """Classify a set of real filenames into an assembly sub-format."""
    low = [Path(n).name.lower() for n in names]
    if any(n.endswith(".h5ad") for n in low):
        return "h5ad"
    if any(n.endswith((".mtx", ".mtx.gz")) for n in low):   # .mtx anywhere, not only 'matrix.mtx'
        return "mtx"
    if any(n.endswith(".h5") for n in low):
        return "h5"
    if any(n.endswith((".csv", ".tsv", ".csv.gz", ".tsv.gz", ".txt.gz")) for n in low):
        return "table"
    return "unknown"


def file_gsm(name):
    """The GSM accession embedded in a filename, or None."""
    m = GSM_RE.search(Path(name).name)
    return m.group(1).upper() if m else None


def single_cell_gsms(gse, modality="sc"):
    """Best-effort set of single-cell GSMs for a series, via geo_metadata_agent's modality
    classifier. Returns None if it can't be determined (assembly then stays unfiltered)."""
    try:
        pub = HERE.parent / "publication_agent"
        if str(pub) not in sys.path:
            sys.path.insert(0, str(pub))
        import geo_metadata_agent as gm
        allowed = gm.allowed_modalities(modality)
        gsms = {s["gsm"].upper() for s in gm.fetch_samples(gse) if s["modality"] in allowed}
        return gsms or None
    except Exception as e:
        print(f"  [modality lookup failed ({e}); assembling all matrices]")
        return None


# ---------------------------------------------------- LLM grouping fallback
_GROUP_SYS = ("You group files extracted from a single-cell GEO archive into samples. "
              "Each 10x sample has a matrix (.mtx), a barcodes file (.tsv), and a "
              "features/genes file (.tsv). Reply with ONE JSON object only.")


def llm_group(names):
    """Ask gpt-oss-20b to group ambiguous files. Returns list of sample dicts or None."""
    if not llm.available("local"):
        return None
    prompt = ("Group these files into single-cell samples:\n" + "\n".join(names) +
              '\n\nReturn JSON: {"samples": [{"id": "...", "matrix": "...", '
              '"barcodes": "...", "features": "..."}]}. Use exact filenames.')
    out = llm.chat_json([{"role": "system", "content": _GROUP_SYS},
                         {"role": "user", "content": prompt}], role="local")
    return out.get("samples") if isinstance(out, dict) else None


# ------------------------------------------------------- sci-stack helpers (lazy)
def _require(*mods):
    missing = [m for m in mods if importlib.util.find_spec(m) is None]
    if missing:
        raise SystemExit(
            f"stage 2 needs: {', '.join(missing)}.\n"
            f"  Install into the project venv:  pip install -r {HERE / 'requirements.txt'}"
        )


def _open_maybe_gz(path):
    import gzip
    p = str(path)
    return gzip.open(p, "rb") if p.endswith(".gz") else open(p, "rb")


def _read_tsv_rows(path):
    import csv, io
    with _open_maybe_gz(path) as fh:
        text = io.TextIOWrapper(fh, encoding="utf-8")
        return [row for row in csv.reader(text, delimiter="\t") if row]


def _build_var(feature_rows):
    """features.tsv rows -> var DataFrame. Ensembl IDs become the index (CELLxGENE
    convention) with symbols in `feature_name`; symbol-only files index on symbol."""
    import pandas as pd
    ids = [r[0] for r in feature_rows]
    syms = [r[1] if len(r) > 1 else r[0] for r in feature_rows]
    if ids and sum(is_ensembl(x) for x in ids) >= 0.5 * len(ids):
        var = pd.DataFrame({"gene_ids": ids, "feature_name": syms}, index=ids)
    else:
        var = pd.DataFrame({"gene_ids": ids, "feature_name": syms}, index=syms)
    var.index = pd.Index(var.index, name=None).astype(str)
    var = var[~var.index.duplicated(keep="first")]
    return var


def read_triplet(matrix, barcodes, features, sample_id):
    """Read one 10x MTX sample -> AnnData (cells x genes). 10x MTX is genes x cells,
    so the matrix is transposed to AnnData's obs=cells convention."""
    _require("numpy", "scipy", "anndata", "pandas")
    import scipy.io, scipy.sparse as sp, pandas as pd
    from anndata import AnnData
    with _open_maybe_gz(matrix) as fh:
        X = scipy.io.mmread(fh)                    # genes x cells
    X = sp.csr_matrix(X).T.tocsr()                 # -> cells x genes
    barcodes_col = [r[0] for r in _read_tsv_rows(barcodes)]
    var = _build_var(_read_tsv_rows(features))
    obs = pd.DataFrame(index=pd.Index([str(b) for b in barcodes_col], name=None))
    ad = AnnData(X=X, obs=obs, var=var)
    ad.obs["sample"] = sample_id
    return ad


def read_h5(path, sample_id):
    _require("scanpy")
    import scanpy as sc
    ad = sc.read_10x_h5(str(path))
    ad.var_names_make_unique()
    ad.obs["sample"] = sample_id
    return ad


def read_table(path, transpose=None):
    """Read a single counts table. Heuristic orientation: 10x tables are usually
    genes x cells (genes as rows); override with transpose=True/False."""
    _require("numpy", "anndata", "pandas")
    import pandas as pd
    from anndata import AnnData
    df = pd.read_csv(path, sep=None, engine="python", index_col=0, compression="infer")
    genes_as_rows = transpose if transpose is not None else (df.shape[0] >= df.shape[1])
    if genes_as_rows:
        df = df.T                                   # -> cells x genes
    ad = AnnData(df)
    ad.obs["sample"] = Path(path).stem
    return ad


# ------------------------------------------------------------------ assembly
def assemble_from_files(paths, gse, max_samples=None, out=None):
    """Detect sub-format from real files and assemble into one AnnData."""
    _require("anndata")
    import anndata
    names = [str(p) for p in paths]
    sub = detect_subformat(names)
    print(f"  sub-format: {sub}  ({len(names)} files)")
    by_name = {Path(p).name: p for p in paths}

    adatas, ids = [], []
    if sub == "h5ad":
        for p in [p for p in paths if str(p).lower().endswith(".h5ad")][:max_samples]:
            ad = anndata.read_h5ad(str(p)); ad.obs["sample"] = Path(p).stem
            adatas.append(ad); ids.append(Path(p).stem)
    elif sub == "mtx":
        complete, incomplete, leftovers = group_10x_triplets(names)
        if not complete and (incomplete or leftovers):
            grouped = llm_group([Path(n).name for n in names])   # gpt-oss-20b fallback
            if grouped:
                complete = {g["id"]: {"matrix": by_name.get(g["matrix"]),
                                      "barcodes": by_name.get(g["barcodes"]),
                                      "features": by_name.get(g["features"])} for g in grouped}
        print(f"  grouped {len(complete)} sample(s)" +
              (f"; {len(incomplete)} incomplete, {len(leftovers)} loose" if incomplete or leftovers else ""))
        for sid, f in list(complete.items())[:max_samples]:
            print(f"    reading {sid}")
            adatas.append(read_triplet(by_name.get(Path(f['matrix']).name, f['matrix']),
                                       by_name.get(Path(f['barcodes']).name, f['barcodes']),
                                       by_name.get(Path(f['features']).name, f['features']), sid))
            ids.append(sid)
    elif sub == "h5":
        for p in [p for p in paths if str(p).lower().endswith(".h5")][:max_samples]:
            adatas.append(read_h5(p, Path(p).stem)); ids.append(Path(p).stem)
    elif sub == "table":
        tbl = next(p for p in paths if str(p).lower().endswith((".csv", ".tsv", ".csv.gz", ".tsv.gz", ".txt.gz")))
        adatas.append(read_table(tbl)); ids.append(Path(tbl).stem)
    else:
        raise SystemExit(f"  unrecognized layout for {gse}: {names[:6]}")

    if not adatas:
        raise SystemExit(f"  no readable matrices found for {gse}")
    if len(adatas) == 1:
        adata = adatas[0]
    else:
        adata = anndata.concat(adatas, join="outer", label="sample_key",
                               keys=ids, index_unique="-", merge="same")
    adata.obs["dataset"] = gse
    adata.uns["atlas_pipeline"] = {"stage": "build_h5ad", "gse": gse, "n_samples": len(adatas)}
    return adata


def run(gse, out=DEFAULT_OUT, max_samples=None, transpose=None, modality="sc"):
    llm.load_env_file()
    llm.use_system_trust()   # trust the OS keychain (corporate TLS-proxy CAs) for HTTPS
    ddir = Path(out) / gse
    manifest_path = ddir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if not ddir.exists():
        raise SystemExit(f"no download dir {ddir} - run stage 1 first (geo_download.py --gse {gse})")

    # gather the raw files: expand any RAW tar, else use what stage 1 downloaded.
    tars = sorted(ddir.glob("*.tar"))   # *_RAW.tar is a subset of *.tar; one glob, no dupes
    if tars:
        import tarfile
        exdir = ddir / "extracted"; exdir.mkdir(exist_ok=True)
        for t in tars:
            print(f"  untar {t.name} -> {exdir}")
            with tarfile.open(t) as tf:
                try:
                    tf.extractall(exdir, filter="data")     # py3.12+ path-traversal guard
                except TypeError:
                    tf.extractall(exdir)
        paths = [p for p in exdir.rglob("*") if p.is_file()]
    else:
        paths = [p for p in ddir.iterdir()
                 if p.is_file() and p.name not in ("manifest.json",) and not p.name.endswith(".h5ad")]

    # Modality gate: many GEO series mix modalities (e.g. bulk + single-cell). Drop files whose
    # GSM is NOT single-cell so the atlas contains only single-cell data. Files with no GSM in
    # the name (can't be classified) are kept. `--modality all` disables the gate.
    if modality != "all":
        sc = single_cell_gsms(gse, modality)
        if sc is not None:
            kept = [p for p in paths if file_gsm(p.name) is None or file_gsm(p.name) in sc]
            dropped = len(paths) - len(kept)
            if dropped:
                print(f"  modality gate ({modality}): dropped {dropped} non-single-cell file(s), "
                      f"{len(kept)} kept ({len(sc)} single-cell GSMs)")
            paths = kept

    print(f"assembling {gse} from {len(paths)} raw file(s)")
    adata = assemble_from_files(paths, gse, max_samples=max_samples, out=out)

    out_h5ad = ddir / f"{gse}.h5ad"
    adata.write_h5ad(out_h5ad)
    print(f"  wrote {out_h5ad}  ({adata.n_obs:,} cells x {adata.n_vars:,} genes)")

    manifest.update({"h5ad": str(out_h5ad), "n_cells": int(adata.n_obs),
                     "n_genes": int(adata.n_vars), "stage2_done": True, "next_stage": "harmonize_attach"})
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_h5ad


# ------------------------------------------------------------------ self-test
def selftest():
    names = [
        "GSM4041150_healthy1_barcodes.tsv.gz", "GSM4041150_healthy1_genes.tsv.gz",
        "GSM4041150_healthy1_matrix.mtx.gz",
        "GSM4041151_cirrhotic1_barcodes.tsv.gz", "GSM4041151_cirrhotic1_features.tsv.gz",
        "GSM4041151_cirrhotic1_matrix.mtx.gz",
        "GSE136103_RAW.tar", "filelist.txt",
    ]
    complete, incomplete, leftovers = group_10x_triplets(names)
    # GSE171741-style: role token mid-name (_matrix_Patient1.mtx.gz) + a bulk file mixed in.
    mixed = [
        "GSM5243248_matrix_Patient1.mtx.gz", "GSM5243248_barcodes_Patient1.tsv.gz",
        "GSM5243248_features_Patient1.tsv.gz",
        "GSM5243249_matrix_Patient2.mtx.gz", "GSM5243249_barcodes_Patient2.tsv.gz",
        "GSM5243249_features_Patient2.tsv.gz",
        "GSM5233186_AD1_1.tsv.gz",   # bulk per-sample table -> must be a leftover
    ]
    mc, mi, ml = group_10x_triplets(mixed)
    checks = [
        ("two complete samples", len(complete) == 2),
        ("keyed by GSM", set(complete) == {"GSM4041150", "GSM4041151"}),
        ("v2 genes + v3 features both grouped", all("features" in v for v in complete.values())),
        ("tar/filelist are leftovers", set(leftovers) == {"GSE136103_RAW.tar", "filelist.txt"}),
        ("sub-format mtx", detect_subformat(names) == "mtx"),
        ("ensembl detect", is_ensembl("ENSG00000141510") and not is_ensembl("TP53")),
        ("mouse ensembl", is_ensembl("ENSMUSG00000051951")),
        ("h5ad wins detection", detect_subformat(["x.h5ad", "y_matrix.mtx.gz"]) == "h5ad"),
        # the GSE171741 regression: mid-name role words + mixed modality
        ("mid-name roles grouped", set(mc) == {"GSM5243248", "GSM5243249"}),
        ("bulk file is a leftover", "GSM5233186_AD1_1.tsv.gz" in ml),
        ("mixed .mtx detected despite suffix", detect_subformat(mixed) == "mtx"),
        ("file_gsm extracts accession", file_gsm("GSM5243248_matrix_Patient1.mtx.gz") == "GSM5243248"),
    ]
    ok = all(p for _, p in checks)
    for label, passed in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {label}")
    print("selftest:", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="Stage 2 - assemble raw GEO files into an .h5ad.")
    ap.add_argument("--gse", help="GSE whose data/<GSE>/ dir to assemble")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="download root (default: ./data)")
    ap.add_argument("--max-samples", type=int, default=None, help="cap samples (quick partial build)")
    ap.add_argument("--transpose", dest="transpose", action="store_true", default=None,
                    help="force counts table to be transposed (genes x cells)")
    ap.add_argument("--modality", default="sc",
                    help="keep only this modality's GSMs (default sc = single-cell/nucleus; 'all' disables)")
    ap.add_argument("--selftest", action="store_true", help="run pure-logic checks and exit")
    a = ap.parse_args(argv)
    if a.selftest:
        raise SystemExit(selftest())
    if not a.gse:
        ap.error("--gse is required (or use --selftest)")
    run(a.gse, out=a.out, max_samples=a.max_samples, transpose=a.transpose, modality=a.modality)


if __name__ == "__main__":
    main()
