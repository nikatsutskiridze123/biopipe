"""
Stage 1 - GEO source: find a relevant, ASSEMBLABLE single-cell RNA-seq GEO series
and download its raw supplementary files.

Pipeline position:   [1] geo_download  ->  [2] build_h5ad  ->  [3] harmonize + attach

Why "assemblable" is the whole job: more than half of GEO's single-cell submissions
ship raw data only as SRA runs (FASTQ) - those need alignment (Cell Ranger), not
assembly. This stage only accepts a series whose SUPPLEMENTARY files already contain
a count matrix (10x MTX triplet, CellRanger .h5, a tabular counts file, a RAW tar of
per-sample matrices, or an author .h5ad). Everything else is flagged and skipped, so
stage 2 is never handed something it cannot build.

Model routing (per project convention):
    * dataset relevance + metadata extraction  -> DeepSeek  (role="reasoning")
    * mechanical fetch / format classification  -> plain code (gpt-oss is reserved
      for the assembly decisions in stage 2, not needed here)

Run:
    py geo_download.py --query "human liver cirrhosis single-cell" --dry-run
    py geo_download.py --query "human liver cirrhosis single-cell" --mock
    py geo_download.py --gse GSE136103
    py geo_download.py --query "..." --top 12 --out data --write-kg
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import llm  # noqa: E402  (shared OpenAI-compatible client: DeepSeek / Ollama)

DEFAULT_OUT = HERE / "data"
KG_DB = HERE.parent / "knowledge_graph" / "knowledge_graph.sqlite"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
FTP_HTTPS = "https://ftp.ncbi.nlm.nih.gov"      # HTTPS mirror of ftp.ncbi.nlm.nih.gov
UA = {"User-Agent": "single-cell-atlas-builder/0.1 (stage1 geo_download)"}

# ---- assemblability: which supplementary layouts stage 2 can actually build ----
ASSEMBLABLE = {"prebuilt_h5ad", "10x_mtx", "cellranger_h5", "matrix_table", "raw_tar"}
# extensions to pull per detected format (matrix-bearing files only; skip PDFs etc.)
WANT_EXT = {
    "prebuilt_h5ad": (".h5ad",),
    "10x_mtx":       (".mtx", ".mtx.gz", "barcodes.tsv.gz", "features.tsv.gz",
                      "genes.tsv.gz", "barcodes.tsv", "features.tsv", "genes.tsv"),
    "cellranger_h5": (".h5",),
    "matrix_table":  (".csv.gz", ".tsv.gz", ".txt.gz", ".csv", ".tsv", ".txt"),
    "raw_tar":       ("_raw.tar", ".tar"),
}


# --------------------------------------------------------------------- http helpers
def _get_text(url, timeout=45):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def eutils_json(fcgi, **params):
    """GET an E-utilities endpoint as JSON. Honors NCBI_API_KEY / NCBI_EMAIL if set."""
    import os
    params.setdefault("retmode", "json")
    if os.environ.get("NCBI_API_KEY"):
        params["api_key"] = os.environ["NCBI_API_KEY"]
    if os.environ.get("NCBI_EMAIL"):
        params["email"] = os.environ["NCBI_EMAIL"]
    url = f"{EUTILS}/{fcgi}?{urllib.parse.urlencode(params)}"
    return json.loads(_get_text(url))


# --------------------------------------------------------------------- GEO search
def geo_search(query, retmax=20, organism=None):
    """esearch the GDS database for GSE series matching a free-text criterion."""
    term = f"({query}) AND \"gse\"[Entry Type]"
    if organism:
        term += f' AND "{organism}"[Organism]'
    data = eutils_json("esearch.fcgi", db="gds", term=term, retmax=retmax, sort="relevance")
    return data.get("esearchresult", {}).get("idlist", [])


def geo_summaries(uids):
    """esummary -> normalized GSE candidate dicts (accession, title, ftp, suppfile...)."""
    if not uids:
        return []
    data = eutils_json("esummary.fcgi", db="gds", id=",".join(uids))
    res = data.get("result", {})
    out = []
    for uid in res.get("uids", []):
        r = res.get(uid, {})
        if r.get("entrytype") != "GSE":
            continue
        cand = {
            "uid": uid,
            "gse": r.get("accession", ""),
            "title": r.get("title", ""),
            "summary": (r.get("summary", "") or "")[:400],
            "taxon": r.get("taxon", ""),
            "gdstype": r.get("gdstype", ""),
            "ftplink": r.get("ftplink", ""),
            "n_samples": r.get("n_samples", ""),
            "suppfile": r.get("suppfile", ""),
        }
        cand["format"], cand["format_reason"] = classify_format(cand["suppfile"])
        out.append(cand)
    return out


def classify_format(supp):
    """Map GEO's supplementary-file hint to an assembly format. Order matters:
    a prebuilt .h5ad wins, then a 10x MTX, then .h5, then a tabular matrix, then a
    RAW tar (needs stage-2 inspection). Empty/other => not assemblable."""
    s = (supp or "").lower()
    if "h5ad" in s:
        return "prebuilt_h5ad", "author-provided .h5ad (skip assembly in stage 2)"
    if "mtx" in s:
        return "10x_mtx", "10x MTX matrix present"
    if re.search(r"(^|[,\s])h5([,\s]|$)", s):
        return "cellranger_h5", "HDF5 (.h5) matrix present"
    if any(x in s for x in ("csv", "tsv", "txt")):
        return "matrix_table", "tabular counts file present"
    if "tar" in s:
        return "raw_tar", "RAW tar - inspect for per-sample matrices in stage 2"
    if not s.strip():
        return "none", "no supplementary files listed (likely SRA-only)"
    return "unknown", f"unrecognized supplementary types: {supp}"


# ------------------------------------------------------------ supplementary probe
def _https_dir(ftplink):
    """ftp://ftp.ncbi.nlm.nih.gov/geo/series/.../GSExxxxx/ -> its HTTPS /suppl/ URL."""
    path = re.sub(r"^ftp://ftp\.ncbi\.nlm\.nih\.gov", "", ftplink.rstrip("/"))
    return f"{FTP_HTTPS}{path}/suppl/"


def probe_supplement(ftplink):
    """List the real supplementary filenames from the series' /suppl/ autoindex."""
    if not ftplink:
        return "", []
    url = _https_dir(ftplink)
    try:
        html = _get_text(url)
    except Exception as e:
        print(f"  [suppl listing failed: {e}]")
        return url, []
    names = re.findall(r'href="([^"?]+)"', html)
    names = [n for n in names if not n.startswith("/") and not n.startswith("..")
             and not n.endswith("/")]
    return url, sorted(set(names))


def reclassify_from_names(names, fallback):
    """Tighten the format guess using the actual filenames when available."""
    joined = " ".join(names).lower()
    if any(n.lower().endswith(".h5ad") for n in names):
        return "prebuilt_h5ad", "found .h5ad in supplement"
    if "matrix.mtx" in joined or joined.count(".mtx") > 0:
        return "10x_mtx", "found MTX matrix in supplement"
    if any(n.lower().endswith(".h5") for n in names):
        return "cellranger_h5", "found .h5 matrix in supplement"
    if any(n.lower().endswith("_raw.tar") for n in names):
        return "raw_tar", "found RAW tar in supplement"
    if any(n.lower().endswith((".csv.gz", ".tsv.gz", ".txt.gz", ".csv", ".tsv")) for n in names):
        return "matrix_table", "found tabular counts file in supplement"
    return fallback


# ------------------------------------------------------------- dataset selection
_SYS = ("You are a careful curator choosing ONE single-cell RNA-seq GEO series to "
        "build a cell atlas from. Only pick a series whose supplementary files contain "
        "a count matrix (MTX, H5, CSV/TSV, or .h5ad). Reply with ONE JSON object only.")


def pick_dataset(query, candidates, use_llm=True):
    """Choose the best relevant + assemblable candidate. DeepSeek when available,
    otherwise deterministically take the first assemblable one."""
    assemblable = [c for c in candidates if c["format"] in ASSEMBLABLE]
    pool = assemblable or candidates
    if not pool:
        return None

    def _deterministic(reason):
        c = pool[0]
        return {"index": candidates.index(c), "gse": c["gse"], "relevance": None,
                "organism": c["taxon"], "tissue": "", "disease": "", "assay": "",
                "why": reason, "_candidate": c}

    if not use_llm or not llm.available("reasoning"):
        return _deterministic("first assemblable candidate"
                              if use_llm else "mock: first assemblable candidate")

    lines = [
        f'{i}. {c["gse"]} | {c["taxon"]} | n_samples={c["n_samples"]} | '
        f'format={c["format"]} | supp=[{c["suppfile"]}] | {c["title"]}'
        for i, c in enumerate(pool)
    ]
    prompt = (
        f"Criterion: {query}\n\nCandidates:\n" + "\n".join(lines) +
        '\n\nReturn JSON: {"index": <int into the list above>, "gse": "GSE...", '
        '"relevance": <0-1>, "organism": "...", "tissue": "...", "disease": "...", '
        '"assay": "...", "why": "..."}. Choose the most relevant candidate that has '
        "a count matrix."
    )
    out = llm.chat_json(
        [{"role": "system", "content": _SYS}, {"role": "user", "content": prompt}],
        role="reasoning",
    )
    if not out:
        return _deterministic("reasoning model unavailable; first assemblable")
    try:
        chosen = pool[int(out["index"])]
    except (KeyError, ValueError, IndexError, TypeError):
        chosen = next((c for c in pool if c["gse"] == out.get("gse")), pool[0])
    out["_candidate"] = chosen
    out.setdefault("gse", chosen["gse"])
    return out


# --------------------------------------------------------------------- download
def download_files(names, base_url, outdir, fmt, dry_run=False):
    """Download only the matrix-bearing supplementary files for the detected format."""
    wanted = [n for n in names
              if any(n.lower().endswith(e) or e in n.lower() for e in WANT_EXT.get(fmt, ()))]
    if not wanted:  # fall back to grabbing everything non-trivial if nothing matched
        wanted = [n for n in names if not n.lower().endswith((".pdf", ".txt", ".xlsx"))]
    if dry_run:
        return wanted, []
    outdir.mkdir(parents=True, exist_ok=True)
    got = []
    for n in wanted:
        dest = outdir / n
        for attempt in range(1, 4):                      # retry: large transfers get truncated on flaky/proxied links
            try:
                req = urllib.request.Request(base_url + n, headers=UA)
                with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as f:
                    cl = r.headers.get("Content-Length")
                    expected = int(cl) if cl and cl.isdigit() else None
                    written = 0
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        written += len(chunk)
                if expected is not None and written != expected:   # SILENT truncation -> the tar/untar "unexpected end of data"
                    raise IOError(f"truncated download: got {written} of {expected} bytes")
                got.append(n)
                print(f"    downloaded {n} ({dest.stat().st_size/1e6:.1f} MB)")
                break
            except Exception as e:
                print(f"    [download attempt {attempt}/3 failed {n}: {e}]")
                dest.unlink(missing_ok=True)             # drop the partial file before retrying
        else:
            print(f"    [download failed {n} after 3 attempts — the file was incomplete each time "
                  "(network/proxy cutting a large transfer?); try again or fetch it manually]")
    return wanted, got


# ----------------------------------------------------------------------- KG write
def write_kg(chosen, fmt, files, supp_url):
    sys.path.insert(0, str(HERE.parent / "graph_store"))
    from graph_store import Node, open_store  # noqa: E402
    c = chosen["_candidate"]
    s = open_store({"backend": "sqlite", "path": str(KG_DB)})
    s.add_node(Node(f"GEO:{c['gse']}", "dataset", c["title"] or c["gse"], props={
        "repository": "GEO", "source": "geo", "format": fmt,
        "assemblable": fmt in ASSEMBLABLE, "n_samples": c["n_samples"],
        "organism": c["taxon"], "supplement_url": supp_url,
        "files": files, "stage": "geo_download",
    }))
    s.close()
    print(f"  KG <- GEO:{c['gse']} dataset node ({KG_DB.name})")


# ----------------------------------------------------------------------- orchestrate
def run(query=None, gse=None, retmax=20, organism=None, out=DEFAULT_OUT,
        use_llm=True, dry_run=False, do_write_kg=False):
    llm.load_env_file()
    llm.use_system_trust()   # trust the OS keychain (corporate TLS-proxy CAs) for HTTPS

    if gse:
        uids = geo_search(f"{gse}[ACCN]", retmax=5)
        candidates = [c for c in geo_summaries(uids) if c["gse"] == gse] or geo_summaries(uids)
    else:
        uids = geo_search(query, retmax=retmax, organism=organism)
        candidates = geo_summaries(uids)

    if not candidates:
        print("No GEO series found for that query."); return None

    print(f"\n{len(candidates)} candidate series "
          f"({sum(c['format'] in ASSEMBLABLE for c in candidates)} assemblable):")
    for c in candidates:
        mark = "OK " if c["format"] in ASSEMBLABLE else "-- "
        print(f"  {mark}{c['gse']:12} {c['format']:14} n={c['n_samples']:>4}  {c['title'][:64]}")

    pick = pick_dataset(query or gse, candidates, use_llm=use_llm)
    if not pick:
        print("\nNo assemblable candidate to download."); return None
    chosen = pick["_candidate"]
    print(f"\nChosen: {chosen['gse']}  ({pick.get('why', '')})")

    supp_url, names = probe_supplement(chosen["ftplink"])
    fmt, reason = reclassify_from_names(names, (chosen["format"], chosen["format_reason"]))
    print(f"  supplement: {supp_url}\n  format: {fmt}  ({reason})")
    print(f"  files listed: {len(names)}")

    outdir = Path(out) / chosen["gse"]
    wanted, got = download_files(names, supp_url, outdir, fmt, dry_run=dry_run)
    action = "would download" if dry_run else "downloaded"
    print(f"  {action} {len(wanted) if dry_run else len(got)} matrix file(s) -> {outdir}")

    manifest = {
        "gse": chosen["gse"], "query": query, "format": fmt, "format_reason": reason,
        "assemblable": fmt in ASSEMBLABLE, "supplement_url": supp_url,
        "files_wanted": wanted, "files_downloaded": got,
        "metadata": {k: pick.get(k) for k in ("organism", "tissue", "disease", "assay", "relevance", "why")},
        "candidate": {k: chosen[k] for k in ("title", "taxon", "gdstype", "n_samples", "suppfile", "ftplink")},
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "next_stage": "build_h5ad",
    }
    if not dry_run:
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"  manifest -> {outdir / 'manifest.json'}")
        if do_write_kg:
            write_kg(pick, fmt, got, supp_url)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description="Stage 1 - GEO source (search + download).")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--query", help="free-text criterion, e.g. 'human liver cirrhosis single-cell'")
    g.add_argument("--gse", help="a specific GSE accession to fetch directly")
    ap.add_argument("--organism", help='restrict search, e.g. "Homo sapiens"')
    ap.add_argument("--top", type=int, default=20, help="max candidates to consider")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="download root (default: ./data)")
    ap.add_argument("--mock", action="store_true", help="skip the reasoning LLM; pick first assemblable")
    ap.add_argument("--dry-run", action="store_true", help="search + classify + list, but do not download")
    ap.add_argument("--write-kg", action="store_true", help="add a Dataset node to the KG")
    a = ap.parse_args(argv)
    run(query=a.query, gse=a.gse, retmax=a.top, organism=a.organism, out=a.out,
        use_llm=not a.mock, dry_run=a.dry_run, do_write_kg=a.write_kg)


if __name__ == "__main__":
    main()
