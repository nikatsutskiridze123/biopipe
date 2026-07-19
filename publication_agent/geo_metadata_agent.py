"""
GEO sample-metadata harmonizer — the next hop after publication_agent.

Given GEO series (GSE) accessions (typed directly, or read from a publication_agent
--out JSON), fetch each series' SAMPLE metadata from GEO (plain text, no deps),
classify each characteristic (tissue / disease / sex / cell type / assay / age / ...),
and harmonize the ontology-backed ones via the harmonization agent.

    GSE -> GEO sample records (GSM + !Sample_characteristics_ch1 = key: value)
        -> classify keys -> harmonize values (resolver -> OLS -> DeepSeek)
        -> JSON + (optional) KG: Dataset -HAS_SAMPLE-> Sample -FROM_TISSUE/HAS_DISEASE/...-> term

Scope: SAMPLE-level metadata (what GEO exposes as text). Per-BARCODE obs (author cell
types) lives inside each dataset's h5ad/supplement -> that needs anndata + a download;
this agent lists the samples/accessions and leaves that as the documented final hop.

Run:  py geo_metadata_agent.py GSE115469 --mock
      py geo_metadata_agent.py GSE267831 --out samples.json --write-kg
      py geo_metadata_agent.py --from covid.json --mock        # datasets from publication_agent
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "harmonization_agent"))
sys.path.insert(0, str(HERE.parent / "graph_store"))
import harmonize_agent as ha  # noqa: E402
from graph_store import Edge, Node, open_store  # noqa: E402

ORG = {"Homo sapiens": "NCBITaxon:9606", "Mus musculus": "NCBITaxon:10090"}
SEX = {"male": "PATO:0000384", "m": "PATO:0000384", "female": "PATO:0000383", "f": "PATO:0000383"}
FIELD_KEYS = [
    ("tissue", ["tissue", "organ", "source", "anatomic", "biopsy", "region"]),
    ("disease", ["disease", "diagnos", "condition", "status", "phenotype", "health", "group"]),
    ("cell_type", ["cell type", "celltype", "cell_type", "cell population", "subset", "lineage", "sorted"]),
    ("assay", ["assay", "platform", "library", "protocol", "chemistry", "technology", "kit"]),
    ("sex", ["sex", "gender"]),
    ("age", ["age"]),
]

# Disease/condition values that denote ABSENCE of disease -> CELLxGENE "normal"
# (PATO:0000461). Mapped by rule because a MONDO ontology search has no "normal"
# term, so "healthy"/"control" would otherwise resolve to nothing.
HEALTHY_WORDS = ["healthy", "normal", "non tumor", "non tumour", "nontumor",
                 "non diseased", "nondiseased", "disease free", "no disease",
                 "unaffected", "control", "ctrl", "adjacent normal", "non malignant",
                 "non lesional", "healthy control"]

# Specific disease-NAME tokens that, when they co-occur with a healthy word in the SAME
# value, mean the sample is diseased-but-uninvolved (e.g. "Baseline Non Lesional Psoriasis
# Skin") rather than truly normal — so the healthy rule must NOT fire and the value is routed
# to the disease harmonizer instead (-> psoriasis MONDO:0005083, not PATO:0000461). Confirmed
# audit bug, GSE228421. Deliberately EXCLUDES generic oncology modifiers (tumor / cancer /
# carcinoma / malignant / lesion): those are exactly the words in legitimate tumor-adjacent-
# normal labels ("adjacent normal", "non tumor"), which must stay normal. The matched healthy
# phrases are stripped before this scan, so "non lesional"/"non diseased" never trip it alone.
DISEASE_TOKENS = ["psoriasis", "psoriatic", "dermatitis", "eczema", "atopic",
                  "diabetes", "diabetic", "alzheimer", "parkinson", "sclerosis",
                  "arthritis", "rheumatoid", "colitis", "crohn", "lupus", "asthma",
                  "copd", "fibrosis", "cirrhosis", "hepatitis", "nephritis",
                  "pneumonia", "sepsis", "ulcerative", "vitiligo", "covid"]
NORMAL_ID, NORMAL_LABEL = "PATO:0000461", "normal"


def is_healthy_value(val):
    """True if a disease/condition value denotes the absence of disease.

    A healthy word only wins when NO specific disease NAME co-occurs: "non lesional" in
    "Baseline Non Lesional Psoriasis Skin" must NOT read as normal, because "psoriasis" is
    present -> the sample is diseased-but-uninvolved skin (route to the disease harmonizer).
    The matched healthy phrases are removed BEFORE scanning for a disease token, so qualifiers
    like "non tumor"/"non lesional"/"adjacent normal" don't trip the scan on their own and the
    tumor-adjacent-normal convention is preserved."""
    v = re.sub(r"[^a-z0-9 ]+", " ", str(val).lower())
    v = f" {' '.join(v.split())} "
    matched = [w for w in HEALTHY_WORDS if f" {w} " in v]
    if not matched:
        return False
    # strip longest healthy phrases first so "adjacent normal" isn't broken by "normal"
    residual = v
    for w in sorted(matched, key=len, reverse=True):
        residual = residual.replace(f" {w} ", "  ")
        residual = f" {' '.join(residual.split())} "
    return not any(t in residual for t in DISEASE_TOKENS)


def _normal_disease(raw, review):
    """A disease item pinned to PATO:0000461 'normal'. review=False when an explicit
    healthy value was stated; review=True when it is INFERRED from a missing field."""
    return {"raw": raw, "term_id": NORMAL_ID, "label": NORMAL_LABEL,
            "method": "assumed:normal" if review else "rule:normal",
            "confidence": 0.5 if review else 0.95, "review": review}

# ---- modality classification (which technology a GEO sample actually is) ----
SPATIAL_KW = ["visium", "spaceranger", "space ranger", "spatial transcriptom", "slide-seq",
              "slideseq", "geomx", "merfish", "xenium", "cosmx", "stereo-seq", "spatial gene expression"]
SC_KW = ["single cell", "single-cell", "chromium", "cellranger", "cell ranger", "drop-seq",
         "dropseq", "smart-seq", "smartseq", "scrna", "10x 3", "10x 5", "10x genomics 3", "10x genomics 5"]
SN_KW = ["single nucleus", "single-nucleus", "single-nuclei", "single nuclei", "snrna", "nucleus rna"]
# single-cell-resolution cues that apply to a non-RNA assay (ATAC) — used to tell single-cell
# ATAC (scATAC / snATAC / multiome) apart from BULK ATAC.
SC_ATAC_KW = ["scatac", "sc-atac", "snatac", "sn-atac", "single cell atac", "single-cell atac",
              "single nucleus atac", "single-nucleus atac", "single-cell chromatin", "sci-atac",
              "cellranger-atac", "cellranger atac", "cellranger-arc", "10x multiome", "multiome"]

# Tissue words to look for in a sample TITLE when no tissue characteristic/source_name is given
# (e.g. a sample named "Blood1" -> blood). Fallback only, so it can't override a real annotation.
TISSUE_WORDS = ["blood", "liver", "lung", "brain", "kidney", "heart", "pancreas", "intestine",
                "colon", "skin", "spleen", "bone marrow", "marrow", "lymph node", "muscle",
                "placenta", "retina", "breast", "prostate", "bladder", "stomach", "adipose",
                "thymus", "tonsil", "cortex", "hippocampus", "tumor", "tumour"]


def classify_modality(smp, use_llm=False):
    """Return single-cell | single-nucleus | scatac | spatial | bulk | atac | other, from GEO
    fields. 'scatac' = single-cell/nucleus ATAC; 'atac' = bulk ATAC; 'bulk' = bulk RNA-seq.
    A keyword pass decides most samples; if it lands on 'other' and `use_llm` is set (and a
    DEEPSEEK_API_KEY is present), one cached LLM call breaks the tie."""
    src = smp.get("library_source", "").lower()
    strat = smp.get("library_strategy", "").lower()
    blob = " ".join([smp.get("title", ""), src, strat, smp.get("protocol", ""),
                     " ".join(smp.get("characteristics", {}).values())]).lower()
    if any(k in blob for k in SPATIAL_KW):
        return "spatial"                       # Visium etc. are 'transcriptomic' too, so check first
    is_sn = any(k in blob for k in SN_KW)
    sc_cue = (is_sn or ("single cell" in src) or any(k in blob for k in SC_KW)
              or any(k in blob for k in SC_ATAC_KW))
    if "atac" in blob:
        return "scatac" if sc_cue else "atac"  # single-cell ATAC vs bulk ATAC
    if sc_cue:
        return "single-nucleus" if is_sn else "single-cell"
    if "rna-seq" in strat or "rna seq" in strat or src == "transcriptomic":
        return "bulk"
    if use_llm:
        return _llm_modality(smp) or "other"
    return "other"


# User-facing modality GROUPS (select one or several, comma-separated, e.g. "sc-rna,sc-atac").
# Each maps to the set of per-sample labels classify_modality() emits.
MODALITY_SETS = {
    "sc-rna": {"single-cell", "single-nucleus"},   # scRNA-seq + snRNA-seq
    "sc-atac": {"scatac"},                          # single-cell / single-nucleus ATAC
    "spatial": {"spatial"},                         # spatial transcriptomics
    "bulk": {"bulk", "atac"},                       # bulk RNA-seq + bulk ATAC
    "all": {"single-cell", "single-nucleus", "scatac", "spatial", "bulk", "atac", "other"},
    # aliases / fine-grained selectors (back-compat: 'sc' == 'sc-rna')
    "sc": {"single-cell", "single-nucleus"},
    "single-cell": {"single-cell"}, "single-nucleus": {"single-nucleus"},
    "scatac": {"scatac"}, "atac": {"atac"}, "bulk-rna": {"bulk"},
}


def allowed_modalities(arg):
    if not arg:
        return MODALITY_SETS["sc"]
    out = set()
    for a in arg.split(","):
        out |= MODALITY_SETS.get(a.strip(), {a.strip()})
    return out


def _get_text(url, timeout=45):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def classify(key):
    k = key.lower()
    for field, cues in FIELD_KEYS:
        if any(c in k for c in cues):
            return field
    return "other"


def fetch_samples(gse, use_llm=False):
    # view=quick includes library_strategy/source + extract_protocol/data_processing (for modality)
    url = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=gsm&form=text&view=quick"
    try:
        txt = _get_text(url)
    except Exception as e:
        print(f"  [GEO fetch error for {gse}: {e}]"); return []
    samples, cur = [], None
    for line in txt.splitlines():
        if line.startswith("^SAMPLE"):
            cur = {"gsm": line.split("=", 1)[1].strip(), "title": "", "source_name": "",
                   "organism": "", "characteristics": {}, "library_strategy": "",
                   "library_source": "", "protocol": ""}
            samples.append(cur)
        elif cur is None:
            continue
        elif line.startswith("!Sample_title"):
            cur["title"] = line.split("=", 1)[1].strip()
        elif line.startswith("!Sample_source_name_ch1"):
            cur["source_name"] = line.split("=", 1)[1].strip()
        elif line.startswith("!Sample_organism_ch1"):
            cur["organism"] = line.split("=", 1)[1].strip()
        elif line.startswith("!Sample_library_strategy"):
            cur["library_strategy"] = line.split("=", 1)[1].strip()
        elif line.startswith("!Sample_library_source"):
            cur["library_source"] = line.split("=", 1)[1].strip()
        elif line.startswith(("!Sample_extract_protocol", "!Sample_data_processing")):
            if len(cur["protocol"]) < 2500:
                cur["protocol"] += " " + line.split("=", 1)[1].strip()
        elif line.startswith("!Sample_characteristics_ch1"):
            v = line.split("=", 1)[1].strip()
            if ":" in v:
                k, val = v.split(":", 1)
                cur["characteristics"][k.strip().lower()] = val.strip()
    for s in samples:
        s["modality"] = classify_modality(s, use_llm=use_llm)
    return samples


_hcache = {}


def _h(field, val, terms, llm, store=None, context=None):
    """Harmonize a value once and cache it — samples in a series share many values. With a `store`,
    disambiguation is CONTEXT-AWARE, so the cache key includes the context scope: an 'AD' in a brain
    sample and an 'AD' in a skin sample must not share a cached result."""
    scope = ha._scope_of(context) if (store is not None and context) else ""
    key = (field, val.strip().lower(), scope)
    if key not in _hcache:
        r = ha.harmonize_one(field, val, terms, llm, store=store, context=context)
        _hcache[key] = {"raw": val, "term_id": r["term_id"], "label": r["label"],
                        "method": r["method"], "confidence": r["confidence"], "review": r["review"]}
    return dict(_hcache[key], raw=val)


# ---- LLM inference: reason still-missing labels from the WHOLE sample record ----
def _sample_context(smp):
    lines = [f'title: {smp.get("title", "")}']
    if smp.get("source_name"):
        lines.append(f'source_name: {smp["source_name"]}')
    if smp.get("organism"):
        lines.append(f'organism: {smp["organism"]}')
    for k, v in smp.get("characteristics", {}).items():
        lines.append(f'{k}: {v}')
    if smp.get("protocol"):
        lines.append(f'protocol: {smp["protocol"][:400]}')
    return "\n".join(lines)


def _deepseek_json(system, user, label="infer"):
    """Reasoner chat -> JSON, on harmonize_agent's retry/throttle. None if no key / failure."""
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        return None
    model = os.environ.get("DEEPSEEK_REASONER_MODEL",
                           os.environ.get("DEEPSEEK_MODEL", "deepseek-reasoner"))
    base = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    body = {"model": model, "temperature": 0, "stream": False,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    out = ha._llm_request(f"{base}/chat/completions", body, headers,
                          parse=lambda d: d["choices"][0]["message"]["content"],
                          usage=ha._deepseek_usage, tag=f"deepseek:{model}", label=label)
    return out if isinstance(out, dict) else None


_infer_cache = {}


def infer_fields(smp, missing):
    """Reason free-text labels for `missing` fields from the whole sample record. Returns
    {field: label} for confidently-inferred ones. Cached by the DIGIT-STRIPPED context, so
    'Blood1'/'Blood2'/... cost one call. {} if no key / nothing inferable."""
    if not missing or not os.environ.get("DEEPSEEK_API_KEY"):
        return {}
    ctx = _sample_context(smp)
    sig = (tuple(missing), re.sub(r"\d+", "#", ctx.lower()))
    if sig in _infer_cache:
        return _infer_cache[sig]
    keys = ", ".join(missing)
    schema = ", ".join(f'"{f}":"<label or null>"' for f in missing)
    system = (
        "You are a single-cell RNA-seq metadata curator. From a GEO SAMPLE record, infer the "
        f"biological label for each field: {keys}. Reason from ALL fields (title, source_name, "
        "characteristics, protocol) — e.g. 'PBMC' or 'CD45+ sorted' -> tissue blood; 'TLH' -> "
        "liver; a healthy/normal donor -> disease normal. Infer ONLY what the record clearly "
        "implies; use null when not determinable (do NOT guess). "
        f'Reply with ONLY JSON: {{{schema}}}.')
    out = _deepseek_json(system, "SAMPLE RECORD:\n" + ctx)
    res = {}
    if isinstance(out, dict):
        for f in missing:
            v = out.get(f)
            if v and str(v).strip().lower() not in ("null", "none", "na", ""):
                res[f] = str(v).strip()
    _infer_cache[sig] = res
    return res


_modality_cache = {}
_MODALITY_LABELS = {"single-cell", "single-nucleus", "scatac", "spatial", "bulk", "atac", "other"}


def _llm_modality(smp):
    """Reasoner tie-break for a sample the keyword pass couldn't place. Returns one canonical
    modality label or None. Cached by digit-stripped context; None if no key / invalid reply."""
    if not os.environ.get("DEEPSEEK_API_KEY"):
        return None
    ctx = _sample_context(smp)
    sig = re.sub(r"\d+", "#", ctx.lower())
    if sig in _modality_cache:
        return _modality_cache[sig]
    system = (
        "Classify the sequencing MODALITY of this GEO sample from its fields. Choose EXACTLY one:\n"
        "  single-cell    = single-cell RNA-seq (scRNA-seq; 10x 3'/5', Smart-seq, Drop-seq)\n"
        "  single-nucleus = single-nucleus RNA-seq (snRNA-seq)\n"
        "  scatac         = single-cell / single-nucleus ATAC-seq (chromatin accessibility)\n"
        "  spatial        = spatial transcriptomics (Visium, Xenium, MERFISH, Slide-seq, ...)\n"
        "  bulk           = bulk RNA-seq (a whole-tissue library, not single-cell)\n"
        "  atac           = bulk ATAC-seq\n"
        "  other          = anything else / not determinable\n"
        'Reply with ONLY JSON: {"modality":"<one label>"}.')
    out = _deepseek_json(system, "SAMPLE RECORD:\n" + ctx, label="modality")
    lab = str((out or {}).get("modality", "")).strip().lower() if isinstance(out, dict) else ""
    res = lab if lab in _MODALITY_LABELS else None
    _modality_cache[sig] = res
    return res


def _harmonize_inferred(field, label, terms, llm):
    """Ground an LLM-inferred label to an ontology term — always review-flagged (it's inferred)."""
    if field == "disease" and is_healthy_value(label):
        return _normal_disease(f"inferred: {label}", review=True)
    r = ha.harmonize_one(field, label, terms, llm)
    return dict(r, raw=f"inferred: {label}", review=True,
                method="llm-inferred/" + str(r.get("method", "")))


def harmonize_sample(smp, terms, llm, assume_healthy=True, infer_missing=False, store=None):
    out = {"gsm": smp["gsm"], "title": smp["title"], "modality": smp.get("modality", ""),
           "organism": ORG.get(smp["organism"], smp["organism"]),
           "properties": {}, "harmonized": {}}
    # context for KG-aware disambiguation: the raw record (title/source_name/organism + any
    # tissue/disease/cell_type characteristics) — lets an ambiguous alias resolve by its setting.
    ctx = {"title": smp.get("title", ""), "source_name": smp.get("source_name", ""),
           "organism": ORG.get(smp["organism"], smp["organism"])}
    for k, v in smp["characteristics"].items():
        f = classify(k)
        if f in ("tissue", "disease", "cell_type", "assay") and v and f not in ctx:
            ctx[f] = v
    tissue_vals = []
    for key, val in smp["characteristics"].items():
        field = classify(key)
        if field == "tissue":
            tissue_vals.append(val)
        elif field == "disease":
            item = _normal_disease(val, review=False) if is_healthy_value(val) \
                else _h("disease", val, terms, llm, store, ctx)
            out["harmonized"].setdefault("disease", []).append(item)
        elif field in ("cell_type", "assay"):
            out["harmonized"].setdefault(field, []).append(_h(field, val, terms, llm, store, ctx))
        elif field == "sex":
            tid = SEX.get(val.strip().lower(), "")
            out["harmonized"].setdefault("sex", []).append(
                {"raw": val, "term_id": tid, "label": "male" if tid.endswith("384") else "female" if tid else "",
                 "method": "map", "confidence": 1.0 if tid else 0.0, "review": not tid})
        elif field == "age":
            out["properties"]["age"] = val
        else:
            out["properties"][key] = val
    if smp["source_name"]:
        tissue_vals.append(smp["source_name"])
    if not tissue_vals:                          # tissue not stated -> infer it from the sample TITLE
        title = str(smp.get("title", "")).lower()
        tissue_vals += [w for w in TISSUE_WORDS if w in title]
    for tv in dict.fromkeys(tissue_vals):
        out["harmonized"].setdefault("tissue", []).append(_h("tissue", tv, terms, llm, store, ctx))
    # Still-missing biological labels -> let the reasoner infer them from the whole record.
    if infer_missing:
        need = [f for f in ("tissue", "disease", "cell_type") if not out["harmonized"].get(f)]
        for field, label in infer_fields(smp, need).items():
            out["harmonized"].setdefault(field, []).append(_harmonize_inferred(field, label, terms, llm))
    # No disease stated anywhere -> INFER normal (review-flagged: absence != proof of health).
    if assume_healthy and not out["harmonized"].get("disease"):
        out["harmonized"]["disease"] = [_normal_disease("(no disease annotation)", review=True)]
    return out


REL = {"tissue": "from_tissue", "disease": "has_disease", "assay": "generated_by",
       "sex": "has_sex", "cell_type": "has_author_cell_type"}


def _supersede_stale(store, src, rel, source, keep_dsts, ts):
    """Story B3 supersede rule. Mark any existing `src -rel-> term` edge (same `source`) whose
    dst is NOT in `keep_dsts` as superseded=true + a timestamp — a correction that re-points the
    field to a new term_id must not leave the stale assertion live (term_card excludes superseded).
    Idempotent: still-current dsts and already-superseded edges are left untouched, so a re-persist
    with the SAME term_id supersedes nothing. Backend-agnostic (upsert on the same edge key)."""
    for edge, _nbr in store.neighbors(src, rel=rel, direction="out"):
        if edge.props.get("source", "") != source:
            continue
        if edge.dst in keep_dsts or edge.props.get("superseded"):
            continue
        newprops = dict(edge.props)
        newprops["superseded"] = True
        newprops["superseded_at"] = ts
        store.add_edge(Edge(edge.src, edge.dst, edge.rel, newprops))


def write_to_kg(series, db_path, pmids=None):
    """Persist harmonized sample->term assertions to a KG (Story B3: close the loop).

    series : {gse: [harmonized_sample_dict, ...]} — the dicts harmonize_sample() emits.
    pmids  : optional {gse: pmid}. When a real (digit) PMID is known, a provenance edge
             publication(PMID:pmid) -reports-> dataset(GEO:gse) is written and the PMID is
             stamped into every sample->term edge's `evidence` so term-card evidence is
             attributable to the paper it came from.

    Guarantees:
      * grounding skip — an item with a blank term_id OR review=True is NEVER written, so the
        live KG never gains an unverified assertion;
      * idempotent — nodes upsert on node_id, edges on (src,dst,rel,source); a second persist of
        the same series creates no duplicate nodes/edges and makes zero network/LLM calls;
      * supersede — a re-persist that corrects a field's term_id marks the prior edge superseded
        (see _supersede_stale); term_card excludes superseded edges.
    """
    pmids = pmids or {}
    ts = datetime.now(timezone.utc).isoformat()
    s = open_store({"backend": "sqlite", "path": str(db_path)})
    for gse, samples in series.items():
        ds = f"GEO:{gse}"
        s.add_node(Node(ds, "dataset", gse))
        pmid = pmids.get(gse)
        if pmid and str(pmid).isdigit():          # provenance: which paper reports this dataset
            pub = f"PMID:{pmid}"
            s.add_node(Node(pub, "publication", pub, props={"pmid": str(pmid)}))
            s.add_edge(Edge(pub, ds, "reports", {"source": "geo"}))
        for smp in samples:
            sid = f"sample:{smp['gsm']}"
            s.add_node(Node(sid, "sample", smp["title"][:60] or smp["gsm"], props=smp["properties"]))
            s.add_edge(Edge(ds, sid, "has_sample", {"source": "geo"}))
            s.add_node(Node(f"GEO:{smp['gsm']}", "accession", smp["gsm"], props={"repository": "GEO"}))
            s.add_edge(Edge(sid, f"GEO:{smp['gsm']}", "has_accession", {"source": "geo"}))
            if smp["organism"].startswith("NCBITaxon:"):
                s.add_edge(Edge(sid, smp["organism"], "in_organism", {"source": "geo"}))
            new_dsts: dict[tuple, set] = {}       # (rel, source) -> term_ids asserted THIS run
            for field, items in smp["harmonized"].items():
                rel = REL.get(field, "mentions")
                for it in items:
                    if not it["term_id"] or it["review"]:     # grounding skip (blank/review)
                        continue
                    if not s.get_node(it["term_id"]):
                        s.add_node(Node(it["term_id"], "term", it["label"],
                                        field if field != "sex" else "sex"))
                    evidence = json.dumps({"raw": it.get("raw", ""), "method": it.get("method", ""),
                                           "pmid": str(pmid) if pmid else ""}, ensure_ascii=False)
                    s.add_edge(Edge(sid, it["term_id"], rel,
                                    {"source": "geo", "confidence": it["confidence"],
                                     "evidence": evidence}))
                    new_dsts.setdefault((rel, "geo"), set()).add(it["term_id"])
            for (rel, source), keep in new_dsts.items():       # retire corrected/stale assertions
                _supersede_stale(s, sid, rel, source, keep, ts)
    s.close()


def _fmt(items):
    return ", ".join(f'{i["raw"]}->{i["term_id"] or "?"}{" (review)" if i["review"] else ""}'
                     for i in items) or "-"


def main():
    ha.load_env_file()
    gses = [a for a in sys.argv[1:] if a.upper().startswith("GSE")]
    from_json = ha._arg("--from")
    if from_json:
        pubs = json.loads(Path(from_json).read_text(encoding="utf-8"))
        gses += [d for p in pubs for d in p.get("datasets", [])]
    gses = list(dict.fromkeys(gses))
    if not gses:
        print('usage: py geo_metadata_agent.py GSE12345 [GSE...] [--from pubs.json] [--mock] [--out f.json] [--write-kg]')
        return

    terms = ha.load_terms(ha.KG_DB)
    if "--mock" in sys.argv:
        llm, mode = ha.mock_pick, "mock"
    elif os.environ.get("DEEPSEEK_API_KEY"):
        llm, mode = ha.deepseek_pick, f"DeepSeek ({os.environ.get('DEEPSEEK_MODEL', 'deepseek-chat')})"
    else:
        llm, mode = None, "resolver+OLS only"
    print(f"Harmonizing samples from {len(gses)} series | LLM: {mode}\n")

    max_samples = int(ha._arg("--max-samples", "200"))
    allowed = allowed_modalities(ha._arg("--modality", "sc"))
    assume_healthy = "--no-assume-healthy" not in sys.argv
    print(f"Keeping modalities: {', '.join(sorted(allowed))}  (--modality to change; 'all' for everything)")
    print(f"Unannotated disease -> normal (PATO:0000461), review-flagged: "
          f"{'on' if assume_healthy else 'OFF (--no-assume-healthy)'}\n")
    series = {}
    for gse in gses:
        all_s = fetch_samples(gse)
        kept = [s for s in all_s if s["modality"] in allowed]
        skipped = Counter(s["modality"] for s in all_s if s["modality"] not in allowed)
        cap = f", capped to {max_samples}" if len(kept) > max_samples else ""
        skip = f"; skipped {dict(skipped)}" if skipped else ""
        print(f"=== {gse}: {len(all_s)} samples -> {len(kept)} kept{cap}{skip} ===")
        series[gse] = [harmonize_sample(s, terms, llm, assume_healthy) for s in kept[:max_samples]]
        for smp in series[gse][:6]:
            h = smp["harmonized"]
            props = " ".join(f"{k}={v}" for k, v in smp["properties"].items())
            print(f'  {smp["gsm"]} [{smp["modality"]}] "{smp["title"][:38]}"  organism={smp["organism"]}  {props}')
            for field in ("tissue", "disease", "sex", "cell_type", "assay"):
                if h.get(field):
                    print(f'      {field:9}: {_fmt(h[field])}')
        if len(series[gse]) > 6:
            print(f"  ... (+{len(series[gse]) - 6} more samples)")
        print()

    out_path = ha._arg("--out")
    if out_path:
        Path(out_path).write_text(json.dumps(series, indent=2), encoding="utf-8")
        print(f"Wrote {out_path}")
    if "--write-kg" in sys.argv:
        kg = HERE / "geo_samples_harmonized.sqlite"
        write_to_kg(series, kg)
        print(f"Wrote KG -> {kg.name} (export with ../graph_store/export_to_cypher.py)")
    if ha.USAGE["calls"]:
        print(f'\nLLM token usage: total {ha.USAGE["total"]:,} over {ha.USAGE["calls"]} calls'
              f'{" (ESTIMATED, mock)" if ha.USAGE["estimated"] else ""}')


if __name__ == "__main__":
    main()
