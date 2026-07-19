"""
Unified metadata agent: ONE request -> per publication, harmonized metadata from BOTH
the paper AND the repository where its data is stored.

For each paper matching the request it produces one record:
  - FROM THE PAPER      : organism / disease / tissue / assay  (Europe PMC abstract + annotations)
  - DATA IN REPOSITORY  : the GEO dataset(s) the paper deposited, and for each, the sample-level
                          metadata from GEO (tissue / disease / sex / characteristics per GSM)
  ...all harmonized to ontology CURIEs (resolver -> OLS -> DeepSeek) with confidence + provenance.

This just orchestrates the two building blocks (publication_agent + geo_metadata_agent) into
one run and one nested output — so you see paper + repository metadata side by side.

Run:  py metadata_agent.py "human liver single cell atlas" --n 5
      py metadata_agent.py "COVID-19 lung single-nucleus" --n 5 --out result.json --write-kg
      py metadata_agent.py "..." --n 3 --mock --max-samples 20
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "harmonization_agent"))
sys.path.insert(0, str(HERE.parent / "graph_store"))
import harmonize_agent as ha            # noqa: E402
import publication_agent as pa          # noqa: E402  (search + parse-from-paper)
import geo_metadata_agent as gm         # noqa: E402  (parse-from-repository)


def _terms_seen(samples):
    """Distinct harmonized terms across a dataset's samples: field -> ['label (CURIE)', ...]."""
    agg = {}
    for smp in samples:
        for field, items in smp["harmonized"].items():
            for it in items:
                if it["term_id"]:
                    agg.setdefault(field, set()).add(f'{it["label"]} ({it["term_id"]})')
    return {f: sorted(v) for f, v in agg.items()}


def run(query, n, llm, terms, max_samples, allowed, geo_only=False, agent_query=False,
        rank_on=False, weights=None):
    search_query, plan = pa.resolve_search_query(query, agent_query)
    intended_taxon = pa._organism_curie(plan["organism"]) if plan else None
    if plan:
        print(f'  agent-built query : {search_query}'
              + (f'  | organism: {plan["organism"]}' if plan.get("organism") else ""))
    if rank_on:
        print(f'  score weights     : {pa.resolve_weights(weights)}')
    records = []
    for paper, ds in pa.select_publications(search_query, n, geo_only=geo_only, fallback_query=query,
                                            rank_request=(query if rank_on else None), weights=weights):
        rec = pa.parse_and_harmonize(paper, terms, llm, query, datasets=ds,  # metadata FROM THE PAPER
                                     intended_taxon=intended_taxon)
        rec["repository"], rec["dataset_stats"] = {}, {}
        for gse in rec["datasets"]:                                 # metadata FROM THE REPOSITORY
            all_s = gm.fetch_samples(gse)
            kept = [s for s in all_s if s["modality"] in allowed]   # drop bulk/spatial/atac/...
            rec["dataset_stats"][gse] = {"total": len(all_s), "kept": len(kept)}
            rec["repository"][gse] = [gm.harmonize_sample(s, terms, llm) for s in kept[:max_samples]]
        records.append(rec)
    return records


def _paper_line(items):
    return ", ".join(f'{i["label"]} ({i["term_id"]})' for i in items if i["term_id"]) or "-"


def _cell(items):
    """Flatten a list of harmonized items into one CSV cell: raw=>label(CURIE), '?'=review."""
    out = []
    for i in items or []:
        mark = "?" if i.get("review") else ""
        out.append(f'{i["raw"]}=>{i.get("label", "") or ""}({i.get("term_id") or "?"}){mark}')
    return "; ".join(out)


CSV_COLS = ["pmid", "title", "journal", "year", "doi", "link", "relevance", "why",
            "paper_organism", "paper_disease", "paper_tissue", "paper_assay",
            "gse", "gsm", "sample_title", "sample_modality", "sample_organism",
            "sample_tissue", "sample_disease", "sample_sex", "sample_cell_type",
            "sample_assay", "sample_properties"]


def write_csv(records, path):
    """One row per SAMPLE (paper metadata repeated); papers with no dataset get one row."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        w.writeheader()
        for r in records:
            h = r["harmonized"]
            base = {"pmid": r["pmid"], "title": r["title"], "journal": r["journal"],
                    "year": r["year"], "doi": r["doi"], "link": r.get("link", ""),
                    "relevance": r.get("relevance"), "why": r.get("relevance_reason", ""),
                    "paper_organism": "; ".join(o["label"] for o in h["organism"]),
                    "paper_disease": _cell(h["disease"]), "paper_tissue": _cell(h["tissue"]),
                    "paper_assay": _cell(h["assay"])}
            if not r["repository"]:
                w.writerow(base)
                continue
            for gse, samples in r["repository"].items():
                if not samples:
                    w.writerow({**base, "gse": gse})
                    continue
                for smp in samples:
                    sh = smp["harmonized"]
                    w.writerow({**base, "gse": gse, "gsm": smp["gsm"],
                                "sample_title": smp["title"], "sample_modality": smp.get("modality", ""),
                                "sample_organism": smp["organism"],
                                "sample_tissue": _cell(sh.get("tissue")), "sample_disease": _cell(sh.get("disease")),
                                "sample_sex": _cell(sh.get("sex")), "sample_cell_type": _cell(sh.get("cell_type")),
                                "sample_assay": _cell(sh.get("assay")),
                                "sample_properties": "; ".join(f"{k}={v}" for k, v in smp["properties"].items())})
    return path


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ha.load_env_file()
    query = next((a for a in sys.argv[1:] if not a.startswith("--")), None)
    if not query:
        print('usage: py metadata_agent.py "<request>" [--n 5] [--geo-only] [--raw-query] [--no-rank]\n'
              '                             [--weights topical=0.7,data=0.15,recency=0.1,citations=0.05]\n'
              '                             [--no-cache] [--max-samples 20] [--out f.json] [--mock] [--write-kg]')
        return
    n = int(ha._arg("--n", "5"))
    max_samples = int(ha._arg("--max-samples", "20"))
    pa.enable_cache(None if "--no-cache" in sys.argv else ha._arg("--cache", str(HERE / "query_cache.json")))
    geo_only = "--geo-only" in sys.argv
    have_key = bool(os.environ.get("DEEPSEEK_API_KEY")) and "--mock" not in sys.argv
    agent_query = have_key and "--raw-query" not in sys.argv
    rank_on = have_key and "--no-rank" not in sys.argv
    allowed = gm.allowed_modalities(ha._arg("--modality", "sc"))
    terms = ha.load_terms(ha.KG_DB)
    if "--mock" in sys.argv:
        llm, mode = ha.mock_pick, "mock"
    elif os.environ.get("DEEPSEEK_API_KEY"):
        llm, mode = ha.deepseek_pick, f"DeepSeek ({os.environ.get('DEEPSEEK_MODEL', 'deepseek-chat')})"
    else:
        llm, mode = None, "resolver+OLS only"

    print(f'Request: "{query}"  | up to {n} papers'
          f'{" | GEO-deposited only" if geo_only else ""} | modalities: {", ".join(sorted(allowed))} | LLM: {mode}\n')
    weights = pa.parse_weights_arg(ha._arg("--weights"))
    records = run(query, n, llm, terms, max_samples, allowed, geo_only=geo_only,
                  agent_query=agent_query, rank_on=rank_on, weights=weights)

    for i, r in enumerate(records, 1):
        h = r["harmonized"]
        print(f'[{i}] {r["title"][:78]}')
        print(f'    {r["journal"]} {r["year"]} | PMID {r["pmid"] or "-"} | doi {r["doi"] or "-"}')
        print(f'    FROM THE PAPER:')
        print(f'       organism : {", ".join(o["label"] for o in h["organism"])}')
        print(f'       disease  : {_paper_line(h["disease"])}')
        print(f'       tissue   : {_paper_line(h["tissue"])}')
        print(f'       assay    : {_paper_line(h["assay"])}')
        if not r["repository"]:
            print(f'    DATA IN REPOSITORY: (no GEO dataset linked to this paper)')
        for gse, samples in r["repository"].items():
            agg = _terms_seen(samples)
            st = r["dataset_stats"].get(gse, {})
            mods = ",".join(sorted({s["modality"] for s in samples})) or "-"
            print(f'    DATA IN REPOSITORY: GEO {gse} - {st.get("kept", len(samples))}/{st.get("total", "?")} '
                  f'samples kept [{mods}]:')
            for field in ("tissue", "disease", "sex", "cell_type", "assay"):
                if agg.get(field):
                    print(f'       {field:9}: {", ".join(agg[field])}')
        print()

    out_path = ha._arg("--out")
    if out_path:
        if out_path.lower().endswith(".csv"):
            write_csv(records, out_path)          # flat: one row per sample
        else:
            Path(out_path).write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"Wrote {out_path}")
    if "--write-kg" in sys.argv:
        pa.write_to_kg(records, HERE / "metadata_agent.sqlite")
        gm.write_to_kg({gse: s for r in records for gse, s in r["repository"].items()},
                       HERE / "metadata_agent.sqlite")
        print(f"Wrote KG -> metadata_agent.sqlite (export with ../graph_store/export_to_cypher.py)")
    if ha.USAGE["calls"]:
        print(f'\nLLM token usage: total {ha.USAGE["total"]:,} over {ha.USAGE["calls"]} calls'
              f'{" (ESTIMATED, mock)" if ha.USAGE["estimated"] else ""}')


if __name__ == "__main__":
    main()
