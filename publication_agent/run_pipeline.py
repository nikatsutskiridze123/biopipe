"""
run_pipeline.py — the whole flow in one command:

  1) SEARCH publications (query planner + reasoner ranking, optional --geo-only)
  2) ADD the found papers to the vector DB (semantic index)
  3) LIST them on the terminal
  4) CHOOSE which paper(s) to continue with (prompt, or --select for scripting)
  5) For each chosen paper:
       - harmonize its GEO sample metadata to ontology  -> <PMID>_<GSE>_metadata.csv
       - map author cell type <-> barcode (GEO/article) -> <PMID>_<GSE>_cell_types.csv
       - extract the authors' processing plan (OA only)  -> <PMID>_plan.json

Modality gate: which assay the deposits must be. An explicit --modality wins; otherwise the query
planner infers it from the request; otherwise it defaults to sc-rna. Values: sc-rna | sc-atac |
spatial | bulk | all (comma-separate to combine, e.g. --modality sc-rna,sc-atac).

Run:
  py -X utf8 run_pipeline.py "human liver cirrhosis single cell" --n 6 --geo-only
  py -X utf8 run_pipeline.py "alzheimer's disease atac seq" --n 6 --modality sc-atac
  py -X utf8 run_pipeline.py "..." --n 6 --geo-only --select 1,3 --out-dir results
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

GEO = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "harmonization_agent"))
import harmonize_agent as ha          # noqa: E402
import publication_agent as pa        # noqa: E402
import geo_metadata_agent as gm       # noqa: E402
import paper_plan as pp               # noqa: E402
from semantic_index import SemanticIndex  # noqa: E402

# Sample-level output uses `enriched_population` where the harmonizer internally keys `cell_type`:
# a FACS/sort gate (e.g. CD45+) is a property of the SUSPENSION, not a per-cell type. True per-cell
# cell_type lives only in the per-cell layer (paper_plan.map_barcodes). SAMPLE_FIELD_OUT renames just
# the presentation; the internal harmonized field key and the KG edge (has_author_cell_type) are unchanged.
SAMPLE_FIELD_OUT = {"cell_type": "enriched_population"}

SAMPLE_COLS = ["gse", "gsm", "sample_title", "modality", "organism",
               "tissue", "tissue_term_id", "disease", "disease_term_id",
               "sex", "sex_term_id", "enriched_population", "enriched_population_term_id",
               "assay", "assay_term_id",
               "needs_review"]


def _pick_term(items):
    if not items:
        return ("", "", False)
    good = [i for i in items if i.get("term_id") and not i.get("review")]
    it = max(good or items, key=lambda i: i.get("confidence") or 0.0)
    return (it.get("label", "") or "", it.get("term_id", "") or "", bool(it.get("review")))


def sample_metadata_rows(gse, terms, llm, modality="sc-rna", max_samples=200, organism=None,
                         infer=False, use_llm=False, store=None):
    """Harmonize every kept sample of a GEO series -> (rows, skip_reason, harmonized). skip_reason
    is non-empty (rows empty) when the series has NO sample in the requested `modality` (e.g. a
    bulk/microarray dataset the paper merely cited) or none of the requested organism — so we don't
    emit a junk table for it. `harmonized` is the list of full harmonize_sample() dicts (kept so
    --persist can write them to the live KG — Story B3 — rather than only flattening them to CSV).
    If `organism` is given, other species are dropped. If `infer`, the reasoner fills still-missing
    tissue/disease/cell-type labels from the whole record."""
    all_s = gm.fetch_samples(gse, use_llm=use_llm)
    kept = [s for s in all_s if s["modality"] in gm.allowed_modalities(modality)]
    if organism:
        want = pa._organism_curie(organism) or organism.strip().lower()
        kept = [s for s in kept
                if (pa._organism_curie(s.get("organism", "")) or s.get("organism", "").strip().lower()) == want]
    if not kept:
        mods = dict(Counter(s["modality"] for s in all_s)) or "none"
        why = f"no {modality} samples" + (f" for {organism}" if organism else "")
        return [], f"{why} (modalities: {mods})", []
    rows, harmonized = [], []
    for s in kept[:max_samples]:
        h = gm.harmonize_sample(s, terms, llm, infer_missing=infer, store=store)
        harmonized.append(h)                     # kept for --persist (Story B3), not just flattened
        row = {"gse": gse, "gsm": h["gsm"], "sample_title": h["title"],
               "modality": h["modality"], "organism": h["organism"]}
        flagged = []
        for f in ("tissue", "disease", "sex", "cell_type", "assay"):
            of = SAMPLE_FIELD_OUT.get(f, f)          # present cell_type as enriched_population
            label, tid, review = _pick_term(h["harmonized"].get(f))
            row[of], row[of + "_term_id"] = label, tid
            if review and (label or tid):
                flagged.append(of)
        row["needs_review"] = ";".join(flagged)
        rows.append(row)
    return rows, "", harmonized


def _kg_counts(path):
    """(node_count, edge_count) for a KG sqlite file — the before/after numbers the --persist
    dry-run diff reports. A missing/empty DB reads as (0, 0)."""
    import sqlite3
    con = sqlite3.connect(str(path))
    try:
        n = con.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        e = con.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
    except sqlite3.OperationalError:
        n = e = 0
    finally:
        con.close()
    return n, e


def _persist_requested(argv):
    """The Story B3 curator gate. True iff BOTH --kg AND the explicit --persist flag are present.
    Plain --kg (no --persist) returns False, so a normal run writes only scoped synonyms and NEVER
    persists dataset/sample/term nodes or edges to the live KG — persistence is a deliberate act."""
    return "--kg" in argv and "--persist" in argv


def persist_to_live_kg(series, gse_pmid, argv=None):
    """Story B3 — the curator-gated flywheel step. `series` is {gse: [harmonized_sample, ...]}.

    Persistence is DELIBERATE: it runs only when the caller set the explicit --persist gate (plain
    --kg never lands here, so it writes only scoped synonyms). Before touching the live KG it emits
    a before/after COUNT dry-run diff computed on a TEMP COPY — so the curator sees exactly what
    would change — then requires confirmation (--yes for scripting, else an interactive y/N) before
    committing to `ha.KG_DB`. Returns True iff it committed."""
    import shutil
    import tempfile
    argv = sys.argv if argv is None else argv
    if not series:
        print("[persist] nothing harmonized to persist."); return False

    before = _kg_counts(ha.KG_DB)
    tmp_dir = Path(tempfile.mkdtemp())
    dry = tmp_dir / "kg_dryrun.sqlite"
    try:
        shutil.copy2(ha.KG_DB, dry)
        gm.write_to_kg(series, dry, pmids=gse_pmid)        # DRY RUN — temp copy only, live KG untouched
        after = _kg_counts(dry)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    dn, de = after[0] - before[0], after[1] - before[1]
    n_samples = sum(len(v) for v in series.values())
    print("\n[persist] DRY-RUN diff (curator approval required before the live KG is written):")
    print(f"          series      : {', '.join(series)}  ({n_samples} sample(s))")
    print(f"          nodes  : {before[0]} -> {after[0]}  (+{dn})")
    print(f"          edges  : {before[1]} -> {after[1]}  (+{de})")

    if "--yes" in argv:
        confirmed = True
        print("[persist] --yes -> confirmed.")
    else:
        try:
            confirmed = input("[persist] commit these changes to the live KG? [y/N]: ").strip().lower() in ("y", "yes")
        except EOFError:
            print("[persist] non-interactive terminal and no --yes -> aborting (live KG untouched).")
            confirmed = False
    if not confirmed:
        print("[persist] aborted - live KG unchanged."); return False

    gm.write_to_kg(series, ha.KG_DB, pmids=gse_pmid)       # COMMIT
    live = _kg_counts(ha.KG_DB)
    print(f"[persist] committed -> {ha.KG_DB.name}: nodes {live[0]}, edges {live[1]}.")
    return True


def write_sample_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SAMPLE_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in SAMPLE_COLS})


def _geo_series_meta(gse):
    """(linked PMIDs, submission year) for a GEO series — the deterministic provenance signal."""
    try:
        txt = urllib.request.urlopen(f"{GEO}?acc={gse}&targ=self&form=text&view=brief",
                                     timeout=40).read().decode("utf-8", "replace")
    except Exception:
        return [], 0
    pmids = [l.split("=", 1)[1].strip() for l in txt.splitlines() if l.startswith("!Series_pubmed_id")]
    dates = [l.split("=", 1)[1].strip() for l in txt.splitlines() if l.startswith("!Series_submission_date")]
    m = re.search(r"\d{4}", dates[0]) if dates else None
    return pmids, (int(m.group()) if m else 0)


def _llm_deposited(pmcid, gses):
    """OA full text -> reasoner classifies which accessions the authors DEPOSITED. None if no text."""
    xml = pp.fetch_fulltext(pmcid)
    if not xml:
        return None
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", xml))
    low = text.lower()
    spans = []
    for kw in ["data availab", "availability of data", "accession", "deposited", "gene expression omnibus"] \
            + [g.lower() for g in gses]:
        i = 0
        while (j := low.find(kw, i)) >= 0:
            spans.append((max(0, j - 400), j + 400)); i = j + len(kw)
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    excerpt = " … ".join(text[a:b] for a, b in merged)[:8000]
    system = ("Classify which GEO accessions the authors GENERATED and DEPOSITED as part of THIS "
              "study, versus datasets they REUSED from public / previously-published sources (e.g. "
              "'data were deposited under GSE...' = deposited; 'we analyzed public dataset GSE...' / "
              "'obtained from GEO' = reused). "
              'Reply with ONLY JSON: {"deposited":["GSE..."],"reused":["GSE..."]}.')
    out = pa._deepseek_chat_json(system, f"Accessions: {', '.join(gses)}\n\nText:\n{excerpt}",
                                 label="deposited", model=pa._reasoner_model())
    return out.get("deposited") if isinstance(out, dict) else None


def dataset_provenance(paper, gses):
    """Label each linked GSE 'deposited' (this paper's own) or 'reused' (cited public data).
    Deterministic: a GSE whose OWN linked PMID is this paper's == deposited. LLM Data-Availability
    read refines for OA papers. Returns (deposited_list, reused_list, {gse: label})."""
    pmid = paper.get("pmid")
    prov = {}
    for g in gses:
        gp, _ = _geo_series_meta(g)
        prov[g] = "deposited" if (pmid and pmid in gp) else ("reused" if gp else "unknown")
    if paper.get("open_access") and os.environ.get("DEEPSEEK_API_KEY"):
        dep = _llm_deposited(paper.get("pmcid"), gses)
        if dep is not None:
            for g in gses:
                if g in dep:
                    prov[g] = "deposited"
                elif prov[g] == "unknown":
                    prov[g] = "reused"
    for g in gses:
        prov[g] = prov[g] if prov[g] != "unknown" else "reused"
    return [g for g in gses if prov[g] == "deposited"], [g for g in gses if prov[g] == "reused"], prov


def deposits_from_availability(pmcid):
    """OA full text -> the accessions the authors DEPOSITED per the Data-Availability statement.
    Recovers deposits ELink didn't link (e.g. an unlinked scRNA-seq sub-series). None if no text."""
    xml = pp.fetch_fulltext(pmcid)
    if not xml:
        return None
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", xml))
    all_gse = sorted(set(re.findall(r"GSE\d+", text)))
    if not all_gse:
        return []
    low = text.lower()
    spans = []
    for kw in ["data availab", "availability of data", "accession", "deposited",
               "gene expression omnibus"] + [g.lower() for g in all_gse]:
        i = 0
        while (j := low.find(kw, i)) >= 0:
            spans.append((max(0, j - 300), j + 300)); i = j + len(kw)
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    excerpt = " … ".join(text[a:b] for a, b in merged)[:8000]
    system = ("From the paper's data-availability statement, list ONLY the GEO accessions the authors "
              "GENERATED and DEPOSITED in THIS study (exclude datasets merely reused / cited from other "
              'sources). Reply with ONLY JSON: {"deposited":["GSE..."]}.')
    out = pa._deepseek_chat_json(system, f"Accessions in the text: {', '.join(all_gse)}\n\nText:\n{excerpt}",
                                 label="deposits", model=pa._reasoner_model())
    return out.get("deposited") if isinstance(out, dict) else []


def full_deposit_list(paper, include_cited=False):
    """Complete list of accessions the paper DEPOSITED: ELink deposits UNION the (OA) data-availability
    deposits — so an ELink miss like an unlinked scRNA-seq sub-series is recovered. include_cited also
    adds text-scanned (cited/reused) accessions."""
    pmid = paper.get("pmid")
    deps = set(pa.geo_datasets(pmid)) if pmid else set()
    if paper.get("open_access") and os.environ.get("DEEPSEEK_API_KEY"):
        da = deposits_from_availability(paper.get("pmcid"))
        if da:
            deps.update(da)
    if include_cited and pmid:
        deps.update(a for a in pa.epmc_annotations(pmid)["accession"] if a.startswith("GSE"))
    return sorted(deps)


_modality_gate_cache = {}


def _gse_has_modality(gse, wanted, use_llm=False):
    """True if a GEO series has any sample whose modality is in `wanted`. Cached per (GSE, set)."""
    key = (gse, frozenset(wanted))
    if key not in _modality_gate_cache:
        try:
            _modality_gate_cache[key] = any(s.get("modality") in wanted
                                            for s in gm.fetch_samples(gse, use_llm=use_llm))
        except Exception:
            _modality_gate_cache[key] = False
    return _modality_gate_cache[key]


def _elink_modality_deposits(pmid, wanted, use_llm=False):
    """CHEAP gate for wide SELECTION scans: the paper's ELink-linked GEO deposits filtered to the
    wanted modality. No OA full-text recovery — that (slower, and 404s a lot) is reserved for the
    handful of papers actually chosen, in modality_deposits()."""
    if not (pmid and pmid.isdigit()):
        return []
    return [g for g in pa.geo_datasets(pmid) if _gse_has_modality(g, wanted, use_llm)]


def modality_deposits(pmid, wanted, modality_label, use_llm=False):
    """The paper's DEPOSITED GEO series matching the `wanted` modality set. ELink deposits, filtered
    by modality; only if ELink linked NONE do we read the OA data-availability statement to recover
    one (e.g. an unlinked sub-series, as with PMID 41413662 -> GSE236057). Cached per (modality, PMID)."""
    if not (pmid and pmid.isdigit()):
        return []
    cached = pa._cache_get(f"moddep\t{modality_label}\t{pmid}")
    if cached is not None:
        return cached
    elink = pa.geo_datasets(pmid)
    hits = [g for g in elink if _gse_has_modality(g, wanted, use_llm)]
    if not hits and os.environ.get("DEEPSEEK_API_KEY"):   # ELink linked none -> data-availability recovery
        paper = pp.resolve_paper(pmid)
        if paper and paper.get("open_access"):
            for g in (deposits_from_availability(paper.get("pmcid")) or []):
                if g not in elink and _gse_has_modality(g, wanted, use_llm):
                    hits.append(g)
    pa._cache_put(f"moddep\t{modality_label}\t{pmid}", hits)
    return hits


# ---- GEO-FIRST discovery: the union partner for --geo-only -------------------
# Search GEO's deposit registry DIRECTLY, then resolve each series' paper via its reliable
# !Series_pubmed_id reverse link. Finds deposits the publication->ELink forward link misses.
_MODALITY_GEO_KW = {
    "sc-rna":  ['"single cell"', '"single-cell"', '"single nucleus"', '"single-nucleus"', "snRNA", "scRNA"],
    "sc-atac": ['scATAC', '"single cell ATAC"', '"single-nucleus ATAC"', "snATAC", '"single nucleus ATAC"'],
    "spatial": ["spatial", "Visium", "MERFISH", "Xenium", '"Slide-seq"'],
    "bulk":    ['"RNA-seq"'],
    "all":     [],
}
_TOPIC_STOP = {"human", "humans", "mouse", "single", "cell", "cells", "nucleus", "nuclei", "rna",
               "dna", "seq", "rna-seq", "scrna", "snrna", "single-cell", "single-nucleus", "atac",
               "spatial", "bulk", "sequencing", "transcriptomics", "transcriptome", "transcriptomic",
               "data", "dataset", "datasets", "profiling", "analysis"}


def _topic_words(query):
    """Fallback topic extractor (no agent plan): the query's words minus modality/organism/filler."""
    return [t for t in re.findall(r"[A-Za-z][A-Za-z'\-]+", query) if t.lower() not in _TOPIC_STOP]


def _geo_gds_term(query, plan, modality, organism):
    """Compose a GEO DataSets query: (topic) AND "organism"[Organism] AND (modality kw) AND gse[Entry Type]."""
    topic = (plan.get("topic") if plan and plan.get("topic") else "") or " ".join(_topic_words(query))
    parts = []
    if topic.strip():
        parts.append(f"({topic.strip()})")
    if organism:
        parts.append(f'"{organism}"[Organism]')
    kw = []
    for tok in modality.split(","):
        kw += _MODALITY_GEO_KW.get(tok.strip(), [])
    if kw:
        parts.append("(" + " OR ".join(dict.fromkeys(kw)) + ")")
    parts.append("gse[Entry Type]")
    return " AND ".join(parts)


def _gds_uids_to_gse(uids):
    if not uids:
        return []
    try:
        s = pa._get_json(pa._eutil("esummary", db="gds", id=",".join(uids[:100]), retmode="json"))["result"]
    except Exception:
        return []
    return sorted({s.get(u, {}).get("accession", "") for u in uids[:100]
                   if s.get(u, {}).get("accession", "").startswith("GSE")})


def geo_first_discover(query, plan, wanted, modality, organism=None, use_llm=False, retmax=80):
    """GEO-FIRST: query GEO's gds registry for series matching topic+organism+modality, keep those in
    the wanted modality, and resolve each to its paper via the reliable !Series_pubmed_id reverse link.
    Returns {pmid: [GSE, ...]}. Sidesteps ELink's forward-link gaps (finds deposits publications miss)."""
    term = _geo_gds_term(query, plan, modality, organism)
    try:
        es = pa._get_json(pa._eutil("esearch", db="gds", term=term, retmax=retmax, retmode="json"))
        uids = es.get("esearchresult", {}).get("idlist", [])
    except Exception as e:
        print(f"  [GEO-first search failed: {e}]"); return {}
    out = {}
    for gse in _gds_uids_to_gse(uids):
        if not _gse_has_modality(gse, wanted, use_llm):
            continue
        pmids, _ = _geo_series_meta(gse)               # authoritative reverse link (esummary PMIDs unreliable)
        for pmid in pmids:
            if pmid.isdigit() and gse not in out.setdefault(pmid, []):
                out[pmid].append(gse)
    return out


def _fetch_paper(pmid):
    """Full paper dict (title/abstract/oa/…) by PMID via EuropePMC — same shape as search_publications,
    so GEO-first papers rank and flow downstream like the rest. None if not found."""
    res = pa.search_publications(f"EXT_ID:{pmid} AND SRC:MED", 1)
    return res[0] if res else None


def union_geo_first(selected, query, plan, wanted, modality, organism, use_llm, n, have_key):
    """Union GEO-first discoveries into the publication-first `selected` [(paper,[gse])]: merge GSEs per
    PMID, pull papers GEO had but publications missed, re-rank the union by relevance, trim to n."""
    merged = {}                                        # pmid -> [paper, {gse}]
    for p, ds in selected:
        merged[p.get("pmid") or f"nopmid:{id(p)}"] = [p, set(ds or [])]
    hits = geo_first_discover(query, plan, wanted, modality, organism, use_llm)
    added = 0
    for pmid, gses in hits.items():
        if pmid in merged:
            merged[pmid][1].update(gses)               # same paper -> union its deposits
        else:
            paper = _fetch_paper(pmid)
            if paper and paper.get("pmid"):
                merged[pmid] = [paper, set(gses)]
                added += 1
    print(f"  GEO-first union: +{added} paper(s) GEO had that publications/ELink missed "
          f"({len(merged)} total before top-{n})")
    papers = [pv[0] for pv in merged.values()]
    if have_key and len(papers) > 1:
        papers = pa.rank_publications(query, papers)   # re-rank the union by blended relevance
    out = [(p, sorted(merged.get(p.get("pmid") or f"nopmid:{id(p)}", [p, set()])[1])) for p in papers]
    return out[:n]


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ha.load_env_file()
    query = next((a for a in sys.argv[1:] if not a.startswith("--")), None)
    if not query:
        print('usage: py run_pipeline.py "<query>" [--n 6] [--geo-only] '
              '[--modality sc-rna|sc-atac|spatial|bulk|all] [--kg] [--persist [--yes]] '
              '[--select 1,3] [--out-dir results]')
        return
    n = int(ha._arg("--n", "6"))
    geo_only = "--geo-only" in sys.argv
    include_cited = "--include-cited" in sys.argv   # also keep datasets the paper only CITED/reused
    out_dir = Path(ha._arg("--out-dir", str(HERE / "pipeline_out")))
    out_dir.mkdir(parents=True, exist_ok=True)
    have_key = bool(os.environ.get("DEEPSEEK_API_KEY")) and "--mock" not in sys.argv
    pa.enable_cache(str(HERE / "query_cache.json"))
    terms = ha.load_terms(ha.KG_DB)
    llm = ha.deepseek_pick if have_key else None
    use_kg = "--kg" in sys.argv                       # KG-backed harmonization: dict + context + write-back
    # --persist (Story B3) is a SEPARATE, deliberate curator gate: plain --kg only writes scoped
    # synonyms (via add_synonym) and never persists sample/term nodes or edges to the live KG.
    do_persist = _persist_requested(sys.argv)
    kg_store = None
    if use_kg:
        from graph_store import open_store
        kg_store = open_store({"backend": "sqlite", "path": str(ha.KG_DB)})
        print("(--kg: synonym dictionary + context disambiguation + scoped write-back)")
        if do_persist:
            print("(--persist: will offer to persist harmonized non-review assertions to the live KG "
                  "after a dry-run diff)")

    # 1) SEARCH ------------------------------------------------------------
    print(f'[1/5] search: {query!r}  (n={n}{", geo-only" if geo_only else ""})')
    search_q, plan = pa.resolve_search_query(query, have_key)
    if plan:
        print(f'      agent query : {search_q}')

    # modality gate: explicit --modality wins; else the agent's plan; else default sc-rna
    flag_mod = ha._arg("--modality")
    modality = flag_mod or (plan.get("modality") if plan and plan.get("modality") else None) or "sc-rna"
    wanted = gm.allowed_modalities(modality)
    use_llm = have_key
    mod_src = "--modality" if flag_mod else ("agent" if (plan and plan.get("modality")) else "default")
    unknown = [t.strip() for t in modality.split(",") if t.strip() not in gm.MODALITY_SETS]
    if unknown:
        print(f'      [warn] unrecognized modality token(s): {unknown} — known: {", ".join(sorted(gm.MODALITY_SETS))}')
    print(f'      modality    : {modality}  (from {mod_src}) -> keep {{{", ".join(sorted(wanted))}}}')
    organism = ha._arg("--organism") or (plan.get("organism") if plan and plan.get("organism") else None)

    # under --geo-only, gate the candidate pool to papers with a deposit IN THE REQUESTED MODALITY.
    # cheap gate (ELink + modality, no full-text recovery) so a deep scan stays fast + quiet; the
    # thorough gate (with OA data-availability recovery) runs only on the few chosen papers, in step 5.
    gate = (lambda p: _elink_modality_deposits(p.get("pmid"), wanted, use_llm)) if geo_only else None
    selected = pa.select_publications(search_q, n, geo_only=geo_only, fallback_query=query,
                                      rank_request=(query if have_key else None),
                                      include_cited=include_cited, deposit_filter=gate,
                                      gate_label=(f"{modality} GEO-deposit gate" if geo_only else None))
    if geo_only:            # UNION with GEO-first: search GEO's registry directly, resolve papers via
        selected = union_geo_first(selected, query, plan, wanted, modality,  # !Series_pubmed_id (finds
                                   organism, use_llm, n, have_key)            # ELink-missed deposits)
    if not selected:
        print(f'no {modality} deposits found on GEO (neither publications nor direct GEO search) — '
              'try --modality all, drop --geo-only, or raise --n.' if geo_only else 'no papers found.')
        return
    papers = [p for p, _ in selected]

    # 2) ADD to the vector DB ---------------------------------------------
    idx = SemanticIndex(str(HERE / "semantic_index.sqlite"))
    added = idx.upsert(papers)
    print(f'[2/5] vector DB : +{added} new paper(s) (now {len(idx)} indexed)')

    # 3) LIST -------------------------------------------------------------
    print(f'\n[3/5] {len(selected)} candidate publication(s):')
    for i, (p, ds) in enumerate(selected, 1):
        scd = modality_deposits(p["pmid"], wanted, modality, use_llm)   # thorough (cheap when geo-only pre-gated)
        rel = p.get("_final_score")
        print(f'  [{i}] {p["title"][:58]}  ({p.get("year", "")}, PMID {p["pmid"] or "-"})'
              f'{f"  score {rel}" if rel is not None else ""}')
        print(f'      {modality} deposit(s): {", ".join(scd) or "(none — would be skipped)"}')

    # 4) CHOOSE -----------------------------------------------------------
    pmids = [p["pmid"] or "" for p, _ in selected]
    preset = ha._arg("--select")
    if preset is not None:
        sel = pp.parse_selection(preset, len(selected), pmids)
        print(f'[4/5] --select {preset!r} -> {sel}')
    else:
        try:
            sel = pp.parse_selection(input('\n[4/5] choose publication(s) (e.g. 1,3 | range 1-2 | all): '),
                                     len(selected), pmids)
        except EOFError:
            print('\n(non-interactive terminal — pass --select, e.g. --select 1,2)'); return
    if not sel:
        print("nothing selected."); return

    # 5) PER CHOSEN PAPER: metadata CSV + cell types + plan ---------------
    infer = have_key and "--no-infer" not in sys.argv        # organism resolved earlier (needed for GEO-first)
    if organism:
        print(f'\n(sample filter: organism = {organism} — other species dropped)')
    if infer:
        print('(reasoner fills still-missing tissue/disease/cell-type from the whole record — review-flagged)')
    persist_series: dict[str, list] = {}     # {gse: [harmonized_sample, ...]} accumulated for --persist
    gse_pmid: dict[str, str] = {}            # {gse: pmid} for the -reports-> provenance edge
    for i in sel:
        p, datasets = selected[i - 1]
        pmid = p["pmid"] or f"row{i}"
        print(f'\n[5/5] === {pmid}: {p["title"][:58]} ===')
        paper = pp.resolve_paper(pmid) if pmid.isdigit() else None
        # the paper's deposits matching the modality gate (ELink + data-availability recovery, cached)
        use = modality_deposits(pmid, wanted, modality, use_llm) if pmid.isdigit() else (datasets or [])
        if include_cited and paper:
            use = full_deposit_list(paper, include_cited=True)   # everything (incl. off-modality + cited)
        print(f'  {modality} deposit(s): {", ".join(use) or "none — nothing to process"}')
        for gse in use:
            rows, skip, harmonized = sample_metadata_rows(gse, terms, llm, modality=modality,
                                                          organism=organism, infer=infer, use_llm=use_llm,
                                                          store=kg_store)
            if skip:                                    # not single-cell (e.g. cited microarray) -> skip
                print(f'  {gse}: skip — {skip}')
                continue
            write_sample_csv(rows, out_dir / f"{pmid}_{gse}_metadata.csv")
            if do_persist:                              # keep the full dicts for the Story B3 persist step
                persist_series.setdefault(gse, []).extend(harmonized)
                gse_pmid.setdefault(gse, pmid)
            print(f'  {gse}: {len(rows)} sample(s){f" [{organism} only]" if organism else ""} -> {pmid}_{gse}_metadata.csv')
            res = pp.map_barcodes(gse, terms, llm)
            if res.get("found"):
                pp.write_barcode_csv(res, out_dir / f"{pmid}_{gse}_cell_types.csv")
                print(f'        cell types: {res["n_cells"]:,} -> {pmid}_{gse}_cell_types.csv')
            else:
                print(f'        cell types: {res["reason"]}')
        # processing plan (open access only)
        if paper and paper["open_access"]:
            xml = pp.fetch_fulltext(paper["pmcid"])
            plan_json = pp.plan_from_methods(pp.extract_methods(xml), pmid) if xml else None
            (out_dir / f"{pmid}_plan.json").write_text(json.dumps(plan_json, indent=2), encoding="utf-8")
            tag = " (empty — authors under-report)" if pp._plan_is_empty(plan_json) else ""
            print(f'  plan     : {pmid}_plan.json{tag}')
        else:
            print('  plan     : not open access -> no methods/plan')

    if do_persist:                                     # Story B3 — curator-gated live-KG persistence
        persist_to_live_kg(persist_series, gse_pmid)
    if kg_store is not None:
        kg_store.close()
    print(f'\nDone. All outputs in {out_dir}/')


if __name__ == "__main__":
    main()
