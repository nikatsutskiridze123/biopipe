"""
paper_plan.py — read an OPEN-ACCESS paper and reproduce its single-cell QC/processing plan.

  PMID ── open access? ──no──▶ print "can't parse anything here" and STOP
                        ──yes─▶ full-text methods ─▶ DeepSeek ─▶ structured PROCESSING PLAN
                                (applied to each linked GEO dataset separately)
                                + for each dataset: find an author cell-type ↔ cell-barcode table
                                  in the GEO supplements and harmonize the cell types to CL.

Paywalled papers expose no full text, so the agent says so and stops — as requested.

Run:  py paper_plan.py 42292398
      py paper_plan.py 42292398 --out plan.json
      py paper_plan.py --barcodes-only GSE115469 [--out cells.csv]   # cell-type<->barcode, no paper
      py paper_plan.py --pick GSE115469 GSE136103 [--select 1,3]     # list datasets, choose, harmonize
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import os
import re
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "harmonization_agent"))
import harmonize_agent as ha          # noqa: E402  (.env, harmonize_one, load_terms, KG_DB)
import publication_agent as pa        # noqa: E402  (_deepseek_chat_json, geo_datasets, paper_link)
import geo_metadata_agent as gm       # noqa: E402  (fetch_samples -> n_samples + modality)

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
GEO = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"
META_HINTS = ["metadata", "meta_data", "annotation", "annot", "celltype", "cell_type", "cell.type",
              "cell-type", "obs", "clusters", "cluster", "labels", "idents", "ident", "seurat"]
BC_COL_HINTS = ["barcode", "cell_id", "cellid", "cell.id", "index", "unnamed: 0", "cell"]
CT_COL_HINTS = ["celltype", "cell_type", "cell.type", "cell-type", "annotation", "annot", "cluster",
                "ident", "label", "subtype", "majortype", "cell_ontology", "assignment"]
MAX_DATASETS_FOR_BARCODES = 3         # bound the supplement crawling in one run


# --------------------------------------------------------------------- fetch
def _get(url, timeout=60, cap=None):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read(cap) if cap else r.read()


def _get_text(url, timeout=60):
    return _get(url, timeout).decode("utf-8", "replace")


def _get_json(url, timeout=60):
    return json.loads(_get_text(url, timeout))


def resolve_paper(pmid):
    data = _get_json(EPMC + "search?" + urllib.parse.urlencode(
        {"query": f"EXT_ID:{pmid} AND SRC:MED", "resultType": "core", "format": "json"}))
    res = data.get("resultList", {}).get("result", [])
    if not res:
        return None
    r = res[0]
    return {"pmid": pmid, "title": r.get("title", ""),
            "journal": (r.get("journalInfo") or {}).get("journal", {}).get("title", ""),
            "year": r.get("pubYear", ""), "doi": r.get("doi", ""),
            "open_access": r.get("isOpenAccess") == "Y", "pmcid": r.get("pmcid"),
            "has_suppl": r.get("hasSuppl") == "Y"}


def fetch_fulltext(pmcid):
    if not pmcid:
        return None
    try:
        return _get_text(EPMC + f"{pmcid}/fullTextXML", timeout=60)
    except Exception as e:
        if os.environ.get("PUB_DEBUG"):          # otherwise silent: many OA-recovery probes 404 by design
            print(f"  [full-text fetch failed for {pmcid}: {e}]")
        return None


def extract_methods(xml, cap=18000):
    """Strip the JATS XML to text and slice out the Methods region (heading -> References)."""
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", xml)).strip()
    low = text.lower()
    starts = [low.find(m) for m in ("materials and methods", "material and methods",
              "experimental procedures", "star methods", "methods") if low.find(m) >= 0]
    start = min(starts) if starts else 0
    end = low.find("references", start + 200)
    end = end if end > 0 else start + cap
    return text[start:min(end, start + cap)]


# ------------------------------------------------------------ processing plan
PLAN_SYS = (
    "You are a single-cell RNA-seq methods engineer. From the paper's METHODS text, extract the "
    "authors' QC + processing pipeline as JSON — ONLY what is actually stated; use null when a "
    "field is not reported (never invent values). Schema: "
    '{"tool":"Seurat|Scanpy|other|null","cell_filters":{"min_genes":null,"max_genes":null,'
    '"max_pct_mito":null,"min_cells":null},"doublet_removal":null,"normalization":null,'
    '"n_highly_variable_genes":null,"scaling":null,"dim_reduction":{"method":null,"n_dims":null},'
    '"clustering":{"method":null,"resolution":null},"batch_correction":null,'
    '"cell_type_annotation":null,"software_versions":null,'
    '"ordered_steps":["short imperative step","..."]}')


def plan_from_methods(methods_text, pmid):
    key = f"plan_methods\t{pmid}"
    cached = pa._cache_get(key)
    if cached:
        cached.pop("method", None)
        return cached
    out = pa._deepseek_chat_json(PLAN_SYS, "METHODS:\n" + methods_text,
                                 label="plan", model=pa._reasoner_model())
    if out:
        out.pop("method", None)          # _llm_request tags the dict with the model; not part of the plan
        pa._cache_put(key, out)
    return out


# ----------------------------------------------- author cell type <-> barcode
def geo_supp_files(gse):
    try:
        txt = _get_text(f"{GEO}?acc={gse}&targ=self&form=text&view=brief")
    except Exception:
        return []
    out = []
    for line in txt.splitlines():
        if "supplementary_file" in line.lower() and "=" in line:
            u = line.split("=", 1)[1].strip()
            if u and u.lower() != "none":
                out.append(u)
    return out


def _looks_like_meta(url):
    name = url.lower().split("?")[0]
    return (any(h in name for h in META_HINTS)
            and name.endswith((".csv", ".tsv", ".txt", ".csv.gz", ".tsv.gz", ".txt.gz")))


def _download_text(url, cap_mb=80):
    if url.startswith("ftp://ftp.ncbi"):
        url = url.replace("ftp://", "https://")          # NCBI serves the same tree over https
    data = _get(url, timeout=180, cap=cap_mb * 1024 * 1024)
    if url.endswith(".gz"):
        try:
            data = gzip.GzipFile(fileobj=io.BytesIO(data)).read()
        except Exception:
            data = gzip.decompress(data)
    return data.decode("utf-8", "replace")


def _col_index(ref):
    """'B3' -> 1 (0-based column). Empty/odd -> 0."""
    m = re.match(r"[A-Za-z]+", ref or "")
    if not m:
        return 0
    n = 0
    for ch in m.group(0).upper():
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def _xlsx_rows(zbytes, max_rows=600000):
    """Minimal stdlib XLSX -> rows (list[list[str]]): reads the first worksheet and resolves shared
    strings. No openpyxl dependency — an .xlsx is just a zip of XML, which we read directly."""
    import xml.etree.ElementTree as ET
    zf = zipfile.ZipFile(io.BytesIO(zbytes))
    names = zf.namelist()

    def local(tag):
        return tag.rsplit("}", 1)[-1]

    shared = []
    if "xl/sharedStrings.xml" in names:
        for si in ET.fromstring(zf.read("xl/sharedStrings.xml")):
            shared.append("".join(t.text or "" for t in si.iter() if local(t.tag) == "t"))
    sheets = sorted(n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
    if not sheets:
        return []
    rows = []
    for row in ET.fromstring(zf.read(sheets[0])).iter():
        if local(row.tag) != "row":
            continue
        cells, maxc = {}, -1
        for c in row:
            if local(c.tag) != "c":
                continue
            col, v = _col_index(c.get("r", "")), None
            for ch in c:
                lt = local(ch.tag)
                if lt == "v":
                    v = ch.text
                elif lt == "is":
                    v = "".join(t.text or "" for t in ch.iter() if local(t.tag) == "t")
            if c.get("t") == "s" and v is not None:
                v = shared[int(v)] if v.isdigit() and int(v) < len(shared) else ""
            cells[col], maxc = (v if v is not None else ""), max(maxc, col)
        rows.append([cells.get(i, "") for i in range(maxc + 1)])
        if len(rows) > max_rows:
            break
    return rows


def _rows_from_text(text):
    first = next((ln for ln in text.splitlines() if ln.strip()), "")
    delim = "\t" if first.count("\t") >= first.count(",") else ","
    return list(csv.reader(io.StringIO(text), delimiter=delim))


def _detect_barcode_celltype(rows, max_rows=500000):
    """From parsed rows (row[0] = header), pick a barcode column + a cell-type column and return
    {barcode: author_cell_type}. A cell-type-NAMED, TEXT-valued column beats a numeric 'Cluster#'."""
    if not rows or len(rows) < 2:
        return None
    header = [str(h) for h in rows[0]]
    data = rows[1:]
    hl = [h.strip().lower() for h in header]
    sample = data[:500]

    def frac_text(ci):
        vals = [str(r[ci]).strip() for r in sample if len(r) > ci and str(r[ci]).strip()]
        return sum(0 if re.fullmatch(r"-?\d+(\.\d+)?", v) else 1 for v in vals) / len(vals) if vals else 0.0

    strong = ("celltype", "cell_type", "cell.type", "cell-type", "cell type", "annotation",
              "annot", "subtype", "major", "ontology")
    weak = ("cluster", "ident", "label", "assignment")
    ct_cands = [(3 if any(s in h for s in strong) else 1, frac_text(i), i)
                for i, h in enumerate(hl) if any(s in h for s in strong) or any(w in h for w in weak)]
    if not ct_cands:
        return None
    ct = max(ct_cands, key=lambda t: (t[0] + t[1]))[2]
    bc_hints = ("barcode", "cellname", "cell_name", "cell name", "cell_id", "cellid", "cell.id", "index")
    bc = next((i for i, h in enumerate(hl) if i != ct and any(x in h for x in bc_hints)), -1)
    if bc < 0:
        bc = 0 if ct != 0 else min(1, len(header) - 1)
    mapping = {}
    for n, row in enumerate(data):
        if n > max_rows or len(row) <= max(bc, ct):
            break
        mapping[str(row[bc])] = str(row[ct])
    return {"barcode_col": header[bc], "celltype_col": header[ct], "mapping": mapping} if mapping else None


def barcode_celltype(text, max_rows=500000):
    return _detect_barcode_celltype(_rows_from_text(text), max_rows)


def _result_from_mapping(bc, file_label, terms, llm, gse=None):
    """Harmonize a {barcode: author_cell_type} mapping to CL and shape the per-cell result."""
    distinct = list(dict.fromkeys(v for v in bc["mapping"].values() if v.strip()))
    if len(distinct) > 500:
        return {"gse": gse, "found": False, "file": file_label,
                "reason": f"detected cell-type column has {len(distinct)} distinct values — likely not cell types"}
    harm = {c: ha.harmonize_one("cell_type", c, terms, llm) for c in distinct}
    per_cell = [{"barcode": b, "author_cell_type": ct,
                 "cell_type_ontology_term_id": (harm.get(ct) or {}).get("term_id") or "",
                 "cell_type": (harm.get(ct) or {}).get("label") or "",
                 "needs_review": bool((harm.get(ct) or {}).get("review"))}
                for b, ct in bc["mapping"].items()]
    return {"gse": gse, "found": True, "file": file_label,
            "barcode_col": bc["barcode_col"], "celltype_col": bc["celltype_col"],
            "n_cells": len(bc["mapping"]), "n_types": len(distinct),
            "distinct_types": [{"raw": c, "term_id": (harm.get(c) or {}).get("term_id") or "",
                                "label": (harm.get(c) or {}).get("label") or "",
                                "review": bool((harm.get(c) or {}).get("review"))} for c in distinct],
            "per_cell": per_cell}


def map_barcodes(gse, terms, llm):
    """Map author cell type <-> cell barcode for one GEO series and harmonize each author label to
    a CL ontology term. Returns {found: False, reason} when the authors deposited no usable per-cell
    table, else per-cell rows (barcode + author label + ontology term) and the distinct types."""
    files = geo_supp_files(gse)
    metas = [u for u in files if _looks_like_meta(u)]
    if not metas:
        return {"gse": gse, "found": False,
                "reason": f"no per-cell metadata table among {len(files)} supplementary file(s)"}
    pick = metas[0]
    try:
        text = _download_text(pick)
    except Exception as e:
        return {"gse": gse, "found": False, "file": pick, "reason": f"download failed: {e}"}
    bc = barcode_celltype(text)
    if not bc:
        return {"gse": gse, "found": False, "file": pick,
                "reason": "found a table but couldn't detect a barcode + cell-type column pair"}
    return _result_from_mapping(bc, pick, terms, llm, gse=gse)


def map_barcodes_from_article(pmcid, terms, llm):
    """Fallback for when the per-cell table is attached to the ARTICLE, not GEO. Fetches the Europe
    PMC supplementary-files zip (OA only) and scans CSV/TSV/TXT and XLSX entries for a barcode <->
    cell-type table. Notes PDF/DOC/XLS files it cannot read."""
    if not pmcid:
        return {"found": False, "reason": "no PMCID (article full text/supplements not in EPMC)"}
    try:
        data = _get(EPMC + f"{pmcid}/supplementaryFiles", timeout=120)
        zf = zipfile.ZipFile(io.BytesIO(data))
    except Exception as e:
        return {"found": False, "reason": f"no article supplementary files ({e})"}
    names = [n for n in zf.namelist() if not n.endswith("/")]
    parseable = [n for n in names if n.lower().endswith((".csv", ".tsv", ".txt", ".xlsx"))]
    order = sorted(parseable, key=lambda n: 0 if any(h in n.lower() for h in META_HINTS) else 1)
    for n in order:
        try:
            raw = zf.read(n)
            rows = _xlsx_rows(raw) if n.lower().endswith(".xlsx") \
                else _rows_from_text(raw.decode("utf-8", "replace"))
            bc = _detect_barcode_celltype(rows)
        except Exception:
            continue
        if bc:
            res = _result_from_mapping(bc, f"article:{n.split('/')[-1]}", terms, llm)
            if res.get("found"):
                return res
    opaque = sorted({n.split("/")[-1] for n in names if n.lower().endswith((".pdf", ".doc", ".docx", ".xls"))})
    reason = f"no parseable per-cell table in the article supplement ({len(parseable)} data file(s))"
    if opaque:
        reason += f"; can't read: {', '.join(opaque[:5])}"
    return {"found": False, "reason": reason}


BARCODE_CSV_COLS = ["barcode", "author_cell_type", "cell_type_ontology_term_id", "cell_type", "needs_review"]


def write_barcode_csv(res, path):
    """Per-cell CELLxGENE-style table: barcode, the author label, AND its ontology mapping."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=BARCODE_CSV_COLS)
        w.writeheader()
        for r in res["per_cell"]:
            w.writerow({**{k: r[k] for k in BARCODE_CSV_COLS if k != "needs_review"},
                        "needs_review": int(r["needs_review"])})
    return path


def _print_barcodes(res, csv_path=None):
    """Print a barcode-mapping result; write the per-cell CSV unless csv_path is False."""
    if not res.get("found"):
        print(f'  {res["reason"]}.')
        return
    print(f'  file {res["file"].split("/")[-1]} | columns {res["barcode_col"]!r} -> {res["celltype_col"]!r}')
    print(f'  {res["n_cells"]:,} cells, {res["n_types"]} distinct author cell types -> ontology (CL):')
    for t in res["distinct_types"]:
        term = f'{t["term_id"]} {t["label"]}' if t["term_id"] else "(needs review)"
        print(f'    {t["raw"]:30} -> {term}{"  <-- review" if t["review"] else ""}')
    if csv_path is not False:
        path = write_barcode_csv(res, csv_path or f'{res.get("gse") or "cells"}_cell_types.csv')
        print(f'  wrote per-cell table -> {path}  ({res["n_cells"]:,} rows; cols: {", ".join(BARCODE_CSV_COLS)})')


def _plan_is_empty(plan):
    """True when the authors reported no usable processing details (every field null/empty)."""
    if not plan:
        return True

    def leaves(o):
        if isinstance(o, dict):
            for v in o.values():
                yield from leaves(v)
        elif isinstance(o, list):
            for v in o:
                yield from leaves(v)
        else:
            yield o
    return not any(str(v).strip() and str(v).strip().lower() not in ("null", "none", "na")
                   for v in leaves(plan))


def run_barcodes(gse, out_path=None):
    """--barcodes-only: map author cell type <-> barcode for a GEO series directly, no paper."""
    ha.load_env_file()
    terms = ha.load_terms(ha.KG_DB)
    llm = ha.deepseek_pick if os.environ.get("DEEPSEEK_API_KEY") else None
    print(f"{gse}: author cell type <-> cell barcode  (direct — no paper needed)")
    _print_barcodes(map_barcodes(gse, terms, llm), out_path)


# -------------------------------------------------------------------- driver
def run(pmid, out_path=None):
    ha.load_env_file()
    pa.enable_cache(str(HERE / "query_cache.json"))
    p = resolve_paper(pmid)
    if not p:
        print(f"PMID {pmid}: not found in Europe PMC."); return
    print(f'{p["title"][:78]}')
    print(f'  {p["journal"]} {p["year"]} | PMID {pmid} | {pa.paper_link(p)}')
    print(f'  open access: {"YES" if p["open_access"] else "NO"}')

    if not p["open_access"]:
        print("\n  This paper is NOT open access — no full text or methods are retrievable here.")
        print("  Can't parse anything from it. Stopping.")
        return

    xml = fetch_fulltext(p["pmcid"])
    if not xml:
        print("\n  Full text not available despite the OA flag. Stopping."); return
    methods = extract_methods(xml)
    datasets = pa.geo_datasets(pmid) or [a for a in pa.epmc_annotations(pmid)["accession"]
                                         if a.startswith("GSE")]
    print(f'  full text: {len(xml):,} chars | methods slice: {len(methods):,} chars '
          f'| datasets: {", ".join(datasets) or "(none linked)"}')

    plan = plan_from_methods(methods, pmid)
    print("\n===== REPRODUCTION PLAN (authors' QC + processing) =====")
    print(json.dumps(plan, indent=2) if plan else "  [plan extraction failed]")
    if _plan_is_empty(plan):
        print("  (the authors report no usable QC/processing details — this plan is essentially empty)")
    print(f"\n  Apply this plan to each dataset SEPARATELY: {', '.join(datasets) or '(none)'}")

    result = {"pmid": pmid, "open_access": True, "link": pa.paper_link(p),
              "datasets": datasets, "processing_plan": plan, "barcode_maps": {}}

    # author cell type -> barcode (+ ontology), per dataset
    terms = ha.load_terms(ha.KG_DB)
    llm = ha.deepseek_pick if os.environ.get("DEEPSEEK_API_KEY") else None
    for gse in datasets[:MAX_DATASETS_FOR_BARCODES]:
        print(f"\n----- {gse}: author cell type <-> cell barcode -----")
        res = map_barcodes(gse, terms, llm)
        _print_barcodes(res, csv_path=f"{gse}_cell_types.csv" if (res.get("found") and out_path) else False)
        if res.get("found"):
            result["barcode_maps"][gse] = {"file": res["file"], "n_cells": res["n_cells"],
                                           "cell_types_csv": f"{gse}_cell_types.csv" if out_path else None,
                                           "author_cell_types": res["distinct_types"]}

    # fallback: GEO had no per-cell table anywhere -> look in the ARTICLE's own supplements
    if not result["barcode_maps"] and p.get("pmcid"):
        print("\n----- article supplement: author cell type <-> cell barcode -----")
        art = map_barcodes_from_article(p["pmcid"], terms, llm)
        _print_barcodes(art, csv_path=f"{pmid}_article_cell_types.csv" if (art.get("found") and out_path) else False)
        if art.get("found"):
            result["barcode_maps"]["article"] = {"file": art["file"], "n_cells": art["n_cells"],
                                                 "cell_types_csv": f"{pmid}_article_cell_types.csv" if out_path else None,
                                                 "author_cell_types": art["distinct_types"]}

    if out_path:
        Path(out_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nWrote {out_path}")


def dataset_summary(gse):
    """Quick decision metadata for a GSE (no big downloads): sample count, modalities, and whether
    a per-cell cell-type table looks deposited — the signals a user picks on."""
    try:
        samples = gm.fetch_samples(gse)
    except Exception:
        samples = []
    mods = sorted({s.get("modality", "?") for s in samples}) if samples else []
    has_ct = any(_looks_like_meta(u) for u in geo_supp_files(gse))
    return {"gse": gse, "n_samples": len(samples), "modalities": mods, "has_celltype_table": has_ct}


def _print_dataset_menu(summaries):
    print("\nCandidate datasets:")
    for i, s in enumerate(summaries, 1):
        ct = "cell-types:yes" if s["has_celltype_table"] else "cell-types:no "
        print(f'  [{i}] {s["gse"]:12} n={s["n_samples"]:>4}  {",".join(s["modalities"]) or "?":18} {ct}')


def parse_selection(spec, n, gses):
    """Parse a selection string -> ordered chosen 1-based indices. Accepts 'all', 'none', a
    comma/space list, ranges 'a-b', and GSE accessions."""
    spec = (spec or "").strip().lower()
    if spec in ("", "none", "q", "quit"):
        return []
    if spec == "all":
        return list(range(1, n + 1))
    gmap = {g.lower(): i + 1 for i, g in enumerate(gses)}
    chosen = []
    for tok in re.split(r"[,\s]+", spec):
        if not tok:
            continue
        if tok in gmap:
            chosen.append(gmap[tok])
        elif "-" in tok and all(p.isdigit() for p in tok.split("-", 1)):
            a, b = (int(x) for x in tok.split("-", 1))
            chosen += list(range(a, b + 1))
        elif tok.isdigit():
            chosen.append(int(tok))
    return [i for i in dict.fromkeys(chosen) if 1 <= i <= n]


def choose_and_harmonize(gses, preset=None, out_path=None):
    """List the datasets on the terminal, let the user pick which to harmonize, then harmonize the
    chosen ones (author cell type -> ontology). `preset` (from --select) skips the prompt."""
    ha.load_env_file()
    terms = ha.load_terms(ha.KG_DB)
    llm = ha.deepseek_pick if os.environ.get("DEEPSEEK_API_KEY") else None
    summaries = [dataset_summary(g) for g in gses]
    _print_dataset_menu(summaries)

    if preset is not None:
        sel = parse_selection(preset, len(gses), gses)
        print(f'  --select {preset!r} -> {", ".join(gses[i - 1] for i in sel) or "(none)"}')
    else:
        try:
            raw = input("\nWhich datasets to harmonize? (e.g. 1,3  |  range 1-2  |  'all'): ")
        except EOFError:                                  # non-interactive / piped stdin
            print("\n(non-interactive terminal — pass --select to choose, e.g. --select 1,3  or  --select all)")
            return
        sel = parse_selection(raw, len(gses), gses)
    if not sel:
        print("No datasets selected."); return

    for i in sel:
        gse = gses[i - 1]
        print(f"\n----- {gse}: harmonizing author cell types -----")
        res = map_barcodes(gse, terms, llm)
        csv = out_path if (out_path and len(sel) == 1) else None
        _print_barcodes(res, csv_path=(csv if res.get("found") else False))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if "--pick" in sys.argv:
        pos = [a for a in sys.argv[1:] if not a.startswith("--")]
        gses = [a for a in pos if a.upper().startswith("GSE")]
        if not gses:                                      # or derive from a PMID's linked datasets
            pmid = next((a for a in pos if a.isdigit()), None)
            if pmid:
                gses = pa.geo_datasets(pmid) or [a for a in pa.epmc_annotations(pmid)["accession"]
                                                 if a.startswith("GSE")]
        if not gses:
            print("usage: py paper_plan.py --pick <GSE> [<GSE> ...]  (or --pick <PMID>)  [--select 1,3] [--out cells.csv]")
            return
        choose_and_harmonize(gses, preset=ha._arg("--select"), out_path=ha._arg("--out"))
        return
    if "--barcodes-only" in sys.argv:
        gse = ha._arg("--barcodes-only")
        if not (gse and gse.upper().startswith("GSE")):     # allow `--barcodes-only GSE...` or `GSE... --barcodes-only`
            gse = next((a for a in sys.argv[1:] if a.upper().startswith("GSE")), None)
        if not gse:
            print("usage: py paper_plan.py --barcodes-only <GSE> [--out cells.csv]")
            return
        run_barcodes(gse, ha._arg("--out"))
        return
    pmids = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not pmids:
        print("usage: py paper_plan.py <PMID> [--out plan.json]\n"
              "       py paper_plan.py --barcodes-only <GSE> [--out cells.csv]   # cell-type<->barcode, no paper")
        return
    run(pmids[0], ha._arg("--out"))


if __name__ == "__main__":
    main()
