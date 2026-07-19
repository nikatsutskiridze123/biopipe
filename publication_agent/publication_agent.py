"""
Publication harmonization agent: a user request -> find papers -> parse -> harmonize.

  1. SEARCH     Europe PMC for the user's request -> top-N papers (title, abstract, doi, pmid)
  2. PARSE      per paper: Europe PMC annotations (organism -> NCBITaxon, disease, accession
                numbers), GEO datasets via NCBI ELink, and assay/tissue by keyword scan
  3. HARMONIZE  map each extracted disease/tissue/assay string to an ontology CURIE via the
                harmonization agent (resolver -> OLS -> DeepSeek), with confidence + provenance
  4. OUTPUT     a JSON report; optionally write Publication/Dataset/OntologyTerm into the KG

Reuses harmonization_agent (resolver/OLS/LLM, .env key) + graph_store (KG).
All data sources are free public APIs (EBI Europe PMC + OLS, NCBI E-utilities).

Run:  py publication_agent.py "Parkinson's disease single cell RNA-seq" --n 5
      py publication_agent.py "COVID-19 lung single-nucleus" --n 8 --out covid_lung.json
      py publication_agent.py "..." --n 5 --mock          # no LLM call (resolver+OLS+mock)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "harmonization_agent"))
sys.path.insert(0, str(HERE.parent / "graph_store"))
import harmonize_agent as ha  # noqa: E402  (resolver / OLS / LLM / .env / KG terms)
from graph_store import Edge, Node, open_store  # noqa: E402

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
# Species we treat as legitimate STUDY organisms (+ display labels). Anything else a
# paper's annotations scoop up — taxonomic ranks like Metazoa/Rodentia, or reagent-host
# species like goat/rabbit named in the Methods — is noise, dropped by _filter_organisms.
TAXA = {
    "NCBITaxon:9606": "Homo sapiens", "NCBITaxon:10090": "Mus musculus",
    "NCBITaxon:10116": "Rattus norvegicus", "NCBITaxon:7955": "Danio rerio",
    "NCBITaxon:9544": "Macaca mulatta", "NCBITaxon:9541": "Macaca fascicularis",
    "NCBITaxon:9598": "Pan troglodytes", "NCBITaxon:9823": "Sus scrofa",
    "NCBITaxon:9615": "Canis lupus familiaris", "NCBITaxon:7227": "Drosophila melanogaster",
    "NCBITaxon:6239": "Caenorhabditis elegans",
}
ORGANISM_ALIASES = {  # common names / synonyms the agent might return -> CURIE
    "human": "NCBITaxon:9606", "mouse": "NCBITaxon:10090", "house mouse": "NCBITaxon:10090",
    "rat": "NCBITaxon:10116", "zebrafish": "NCBITaxon:7955", "rhesus macaque": "NCBITaxon:9544",
    "cynomolgus monkey": "NCBITaxon:9541", "pig": "NCBITaxon:9823", "dog": "NCBITaxon:9615",
    "chimpanzee": "NCBITaxon:9598", "fruit fly": "NCBITaxon:7227",
}
TISSUE_WORDS = ["lung", "liver", "brain", "blood", "kidney", "heart", "pancreas", "intestine",
                "colon", "skin", "spleen", "bone marrow", "lymph node", "substantia nigra",
                "muscle", "placenta", "retina", "breast", "prostate", "bladder"]


def _get_json(url, timeout=40):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def _eutil(endpoint, **params):
    params.setdefault("tool", "PubHarmonizer")
    params.setdefault("email", "you@example.com")
    return f"{EUTILS}{endpoint}.fcgi?{urllib.parse.urlencode(params)}"


# ---- reproducible-rerun cache: memoize the LLM planner + ranker outputs -----
# The two non-deterministic steps (query planning, ranking) drift run-to-run even at
# temperature 0. Caching their output keyed by input makes identical reruns replay the exact
# same result with zero LLM calls. Enabled from main() (default on; --no-cache disables).
_CACHE = None
_CACHE_PATH = None


def enable_cache(path):
    """Turn on the planner/ranker cache backed by a JSON file at `path` (None disables it)."""
    global _CACHE, _CACHE_PATH
    _CACHE_PATH = path
    if not path:
        _CACHE = None
        return
    try:
        _CACHE = json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}
    except Exception:
        _CACHE = {}


def _cache_get(key):
    return _CACHE.get(key) if _CACHE is not None else None


def _cache_put(key, value):
    if _CACHE is None:
        return
    _CACHE[key] = value
    if _CACHE_PATH:
        try:
            Path(_CACHE_PATH).write_text(json.dumps(_CACHE), encoding="utf-8")
        except Exception:
            pass


# ---- 0. plan: the AGENT turns a plain request into a Europe PMC query -------
QUERY_FIELDS = "TITLE_ABS, TITLE, ABSTRACT, METHODS, AUTH, JOURNAL, PUB_YEAR, KW"


def _reasoner_model():
    """The DeepSeek REASONING model for planning/ranking (default deepseek-reasoner),
    resolved independently of DEEPSEEK_MODEL (which the harmonizer uses for term
    disambiguation). Set DEEPSEEK_REASONER_MODEL to override."""
    return os.environ.get("DEEPSEEK_REASONER_MODEL", "deepseek-reasoner")


def _deepseek_chat_json(system, user, label="query-planner", model=None):
    """One DeepSeek chat -> JSON call, reusing harmonize_agent's retry/throttle/usage.
    model=None falls back to DEEPSEEK_MODEL. Returns the parsed dict, or None on no key/fail."""
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        return None
    model = model or os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
    base = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    body = {"model": model, "temperature": 0, "stream": False,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    return ha._llm_request(f"{base}/chat/completions", body, headers,
                           parse=lambda d: d["choices"][0]["message"]["content"],
                           usage=ha._deepseek_usage, tag=f"deepseek:{model}", label=label)


def plan_epmc_query(user_request):
    """Agent step: translate a biologist's plain-language request into a structured
    Europe PMC query (+ the intended organism). Returns a dict or None (no LLM)."""
    system = (
        "You convert a biologist's plain-language request into a Europe PMC literature "
        "search query. Europe PMC supports field-qualified terms and booleans: "
        f"{QUERY_FIELDS}; quoted \"phrases\"; AND/OR/NOT; parentheses; PUB_YEAR:2015-2026. "
        "Build a query that captures the intent but FAVORS RECALL — do not over-narrow. "
        "Put topical concepts in TITLE_ABS, OR-ing synonyms (e.g. \"single cell\" OR scRNA-seq). "
        "Do not invent field names beyond those listed. "
        "Set `modality` to the assay resolution the user is asking for — one of: "
        "sc-rna (single-cell/single-nucleus RNA-seq), sc-atac (single-cell ATAC-seq), "
        "spatial (spatial transcriptomics), bulk (bulk RNA/ATAC), all (no preference) — "
        "or empty if the request implies none. "
        "Set `topic` to the core disease/subject phrase for a data-REGISTRY (GEO) search — plain "
        "words, no field tags, no modality or organism words (e.g. 'Alzheimer disease', 'liver "
        "cirrhosis'); empty if the request names no specific subject. "
        'Reply with ONLY JSON: {"epmc_query":"<query>","organism":"<scientific name or empty>",'
        '"modality":"<sc-rna|sc-atac|spatial|bulk|all or empty>","topic":"<disease/subject or empty>",'
        '"reasoning":"<one sentence>"}')
    cached = _cache_get("plan.v3\t" + user_request)
    if cached:                               # reproducible rerun: same request -> same plan
        return cached
    out = _deepseek_chat_json(system, f'Request: "{user_request}"',
                              label="query-planner", model=_reasoner_model())
    if not out or not out.get("epmc_query"):
        return None
    _cache_put("plan.v3\t" + user_request, out)
    return out


def resolve_search_query(user_request, use_agent):
    """Return (search_query, plan). With use_agent + an LLM key, the agent builds a
    structured EPMC query; otherwise search_query == user_request (raw keywords)."""
    plan = plan_epmc_query(user_request) if use_agent else None
    return (plan["epmc_query"] if plan else user_request), plan


# Final relevance = weighted blend. `topical` (the reasoner's semantic JUDGEMENT of the abstract)
# dominates; the rest are deterministic nudges. `citations` is LOW on purpose (single-cell papers
# are usually <2 yr old, so citedByCount is near-zero and age-confounded); `data` is higher (a
# deposited dataset aligns with atlas-building). Weights need not sum to 1 (auto-renormalized).
# Override any weight via env RELEVANCE_W_<KEY> or the --weights flag.
# NB: embeddings power semantic RETRIEVAL (SemanticIndex / --semantic-retrieval), NOT re-scoring
# here — a semantic score term would just duplicate `topical`, which judges meaning better.
RELEVANCE_WEIGHTS = {"topical": 0.70, "data": 0.15, "recency": 0.10, "citations": 0.05}


def resolve_weights(overrides=None):
    """Final scoring weights. Precedence: CLI overrides > env (RELEVANCE_W_*) > defaults.
    Always renormalized to sum to 1.0, so you can pass any positive numbers (even 7,3,1,1)."""
    w = dict(RELEVANCE_WEIGHTS)
    for k in w:                                          # env layer (persistent config)
        env = os.environ.get(f"RELEVANCE_W_{k.upper()}")
        if env is not None:
            try:
                w[k] = float(env)
            except ValueError:
                print(f"  [ignoring RELEVANCE_W_{k.upper()}={env!r}: not a number]")
    for k, v in (overrides or {}).items():               # CLI layer (wins)
        if k in w:
            w[k] = v
    w = {k: (v if (isinstance(v, (int, float)) and math.isfinite(v) and v > 0) else 0.0)
         for k, v in w.items()}                           # non-finite / negative -> no signal
    total = sum(w.values())
    if total <= 0:                                        # all-zero / degenerate -> fall back to defaults
        w, total = dict(RELEVANCE_WEIGHTS), sum(RELEVANCE_WEIGHTS.values())
    return {k: round(v / total, 4) for k, v in w.items()}


def parse_weights_arg(s):
    """Parse --weights 'topical=0.7,data=0.15,recency=0.1,citations=0.05' -> {key: float}.
    Only the keys you list are overridden; unknown keys / non-numbers are skipped with a note."""
    out = {}
    for part in (s or "").split(","):
        part = part.strip()
        if not part or "=" not in part:
            continue
        k, v = part.split("=", 1)
        k = k.strip().lower()
        if k not in RELEVANCE_WEIGHTS:
            print(f"  [ignoring unknown weight '{k}'; valid keys: {', '.join(RELEVANCE_WEIGHTS)}]")
            continue
        try:
            fv = float(v)
        except ValueError:
            print(f"  [ignoring weight '{part}': '{v}' is not a number]")
            continue
        if not math.isfinite(fv) or fv < 0:           # reject inf/nan/negative -> would break the blend
            print(f"  [ignoring weight '{part}': must be a finite value >= 0]")
            continue
        out[k] = fv
    return out


def _minmax(values):
    """Min-max normalize to [0,1]; if all equal (no spread), everyone gets 0.0 (no signal)."""
    lo, hi = min(values), max(values)
    return [0.0] * len(values) if hi <= lo else [(v - lo) / (hi - lo) for v in values]


# --- optional embedding-based semantic similarity (true vector search) --------
# OFF unless an OpenAI-compatible embeddings endpoint is configured AND the semantic weight > 0.
# Stdlib-only (urllib POST + pure-Python cosine), matching the rest of this codebase.
def _embedding_config():
    """(base_url, api_key, model) if an embeddings endpoint is configured, else None.
    Configure via env: EMBEDDING_BASE_URL, EMBEDDING_API_KEY (or OPENAI_API_KEY), EMBEDDING_MODEL."""
    base = os.environ.get("EMBEDDING_BASE_URL")
    key = os.environ.get("EMBEDDING_API_KEY") or os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
    return (base.rstrip("/"), key, model) if (base and key) else None


def _embed(texts):
    """Embed a list of strings via an OpenAI-compatible POST /embeddings. Returns a list of
    float vectors aligned with `texts`, or None if unconfigured / the call fails."""
    cfg = _embedding_config()
    if not cfg:
        return None
    base, key, model = cfg
    body = json.dumps({"model": model, "input": texts}).encode()
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    try:
        req = urllib.request.Request(f"{base}/embeddings", data=body, headers=headers)
        with urllib.request.urlopen(req, timeout=int(os.environ.get("EMBEDDING_TIMEOUT", "180"))) as r:
            data = json.load(r)
        vecs = [d["embedding"] for d in data.get("data", [])]
        return vecs if len(vecs) == len(texts) else None
    except Exception as e:
        print(f"  [embedding call failed: {e}]")
        return None


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def score_relevance(papers, weights=None):
    """Blend each paper's reasoner topical score with deterministic signals into a final 0-100
    `_final_score`, then sort by it (PMID as a stable tie-break). Signals, all pool-normalized:
      topical   - the reasoner's 0-100 relevance (its semantic judgement of the abstract)
      citations - citations-per-year (age-normalized so a new paper isn't punished), log-scaled
      recency   - newer publication year ranks higher
      data      - 1.0 if Europe PMC flags an associated dataset, else 0.0
    Pool-normalization means these only matter when the candidates actually differ on them.
    (Embeddings power semantic RETRIEVAL via SemanticIndex, not re-scoring here — that would just
    duplicate `topical`, which judges meaning better.)"""
    if not papers:
        return papers
    w = resolve_weights(weights)             # weights = partial overrides (or None)
    years = [int(p.get("year") or 0) for p in papers]
    ref = max(years) or 1                                 # pool-relative "now" (no wall-clock dep)
    cites_per_yr = [int(p.get("citations") or 0) / max(1, ref - (y or ref) + 1)
                    for p, y in zip(papers, years)]
    cite_n = _minmax([math.log1p(c) for c in cites_per_yr])
    rec_n = _minmax([float(y) for y in years])
    for i, p in enumerate(papers):
        topical = (p.get("_relevance") or 0) / 100.0
        data = 1.0 if p.get("has_data") else 0.0
        final = (w["topical"] * topical + w["citations"] * cite_n[i]
                 + w["recency"] * rec_n[i] + w["data"] * data)
        p["_final_score"] = round(100 * final, 1)
        p["_score_parts"] = {"topical": p.get("_relevance"), "citations": int(p.get("citations") or 0),
                             "cite_n": round(cite_n[i], 2), "recency_n": round(rec_n[i], 2),
                             "data": int(data)}
    papers.sort(key=lambda p: (-(p.get("_final_score") or 0.0), p.get("pmid") or ""))
    return papers


def rank_publications(user_request, papers, model=None, weights=None):
    """Agent step: RE-RANK candidate papers by relevance to the request, using the reasoner
    model. Without this, results come back in Europe PMC's keyword-relevance order, so a paper
    that merely mentions the topic in passing can rank high. The model reads each title+abstract
    and scores topical relevance, demoting tangential keyword matches.

    Returns papers most-relevant first, each annotated with `_relevance` (0-100) and
    `_relevance_reason`. Falls back to the input (Europe PMC) order if no LLM / call fails.
    Cached by (request, candidate PMIDs): an identical rerun replays the same scores with no
    LLM call (see enable_cache), which is what makes reruns reproducible."""
    if not papers or not os.environ.get("DEEPSEEK_API_KEY"):
        return papers
    pmids = [p.get("pmid") or f"_idx{i}" for i, p in enumerate(papers)]
    ckey = "rank\t" + user_request + "\t" + ",".join(sorted(pmids))
    scores = _cache_get(ckey)                # {pmid: {"score":.., "reason":..}} or None
    if not scores:
        lines = [f'[{i}] ({p.get("year","")}) {p.get("title","")}\n    '
                 f'{" ".join((p.get("abstract") or "").split())[:400] or "(no abstract)"}'
                 for i, p in enumerate(papers)]
        system = (
            "You rank biomedical papers by how well EACH matches a researcher's request. "
            "Score topical relevance 0-100: the paper's PRIMARY subject must match the request's "
            "disease / tissue / assay intent. A paper that only mentions the topic in passing — as "
            "one example application, or a method paper merely tested on that disease — is LOW "
            "relevance even when the keywords match. "
            'Reply with ONLY JSON: {"ranked":[{"idx":<int>,"score":<0-100>,"reason":"<short>"}]}, '
            "with every candidate index included exactly once, most relevant first.")
        user = f'Request: "{user_request}"\n\nCandidates:\n' + "\n".join(lines)
        out = _deepseek_chat_json(system, user, label="ranker", model=model or _reasoner_model())
        order = out.get("ranked") if isinstance(out, dict) else None
        if not order:
            return papers                   # fallback: keep Europe PMC relevance order
        scores = {}
        for r in order:
            i = r.get("idx")
            if isinstance(i, int) and 0 <= i < len(papers):
                scores[pmids[i]] = {"score": r.get("score"), "reason": r.get("reason")}
        _cache_put(ckey, scores)
    ranked = [dict(p, _relevance=(scores.get(pmids[i]) or {}).get("score"),
                   _relevance_reason=(scores.get(pmids[i]) or {}).get("reason"))
              for i, p in enumerate(papers)]
    return score_relevance(ranked, weights)  # blend topical + citations/recency/data, then sort


# ---- 1. search -------------------------------------------------------------
def search_publications(query, n=5):
    url = EPMC + "search?" + urllib.parse.urlencode(
        {"query": query, "resultType": "core", "pageSize": n, "format": "json"})
    try:
        data = _get_json(url)
    except Exception as e:
        print(f"  [search error: {e}]"); return []
    out = []
    for r in data.get("resultList", {}).get("result", []):
        out.append({
            "pmid": r.get("pmid", ""), "title": r.get("title", ""),
            "journal": (r.get("journalInfo") or {}).get("journal", {}).get("title", ""),
            "year": r.get("pubYear", ""), "doi": r.get("doi", ""),
            "abstract": r.get("abstractText", ""),
            "citations": r.get("citedByCount", 0),          # bibliometric signal (age-confounded)
            "has_data": r.get("hasData") == "Y",            # EPMC flags associated data
            "open_access": r.get("isOpenAccess") == "Y",
        })
    return out


# ---- 2. parse --------------------------------------------------------------
def _organism_curie(name):
    """Resolve an organism name (scientific or common) to an NCBITaxon CURIE, or None."""
    if not name:
        return None
    key = name.strip().lower()
    for cid, label in TAXA.items():
        if label.lower() == key:
            return cid
    return ORGANISM_ALIASES.get(key)


def _filter_organisms(orgs, intended_taxon=None):
    """Keep only real study organisms. Drops taxonomic ranks (Metazoa, Rodentia, ...) and
    reagent-host species (goat/rabbit/...) that Europe PMC's NER scoops up. If the agent
    named an organism and it survived the filter, pin the result to just that one."""
    model = [o for o in orgs if o in TAXA]
    if intended_taxon and intended_taxon in model:
        return [intended_taxon]
    return model or orgs        # never return empty if the paper really named an organism


def _looks_like_acronym(s):
    core = s.replace(".", "").strip()
    return len(core) <= 4 and core.isupper()


def _rank_diseases(counts, top=3):
    """From {disease_text: mention_count}, keep the most-mentioned readable names; drop bare
    acronyms ('AH') and leading-punctuation fragments ('-associated cirrhosis'). Frequency,
    not alphabet, decides — so the prominent disease wins over an alphabetically-early scrap."""
    cleaned = Counter()
    for text, cnt in counts.items():
        t = text.strip().strip("-–—,;:").strip()
        if len(t) < 4 or _looks_like_acronym(t) or not t[:1].isalnum():
            continue
        cleaned[t] += cnt
    ranked = sorted(cleaned.items(), key=lambda kv: (-kv[1], -len(kv[0])))
    if ranked:
        return [t for t, _ in ranked[:top]]
    return [counts.most_common(1)[0][0]] if counts else []   # fallback: the least-bad single


def epmc_annotations(pmid, intended_taxon=None):
    """Organisms -> NCBITaxon CURIEs (filtered to real study organisms); Diseases -> text
    (frequency-ranked, acronyms/fragments dropped); Accession Numbers -> GEO/SRA ids.
    intended_taxon (from the agent's query plan) pins organisms to that species."""
    url = (EPMC.replace("/webservices/rest/", "/") + "annotations_api/annotationsByArticleIds"
           f"?articleIds=MED%3A{pmid}&format=JSON")
    try:
        data = _get_json(url)
    except Exception:
        return {"organism": [], "organism_all": [], "disease": [], "accession": []}
    orgs, dis, acc = set(), Counter(), set()
    for art in data:
        for ann in art.get("annotations", []):
            typ, exact = ann.get("type", ""), (ann.get("exact") or "").strip()
            for tag in ann.get("tags", []):
                uri = tag.get("uri", "")
                if typ == "Organisms" and "taxonomy" in uri:
                    orgs.add("NCBITaxon:" + uri.rstrip("/").split("/")[-1])
            if typ == "Diseases" and exact:
                dis[exact] += 1
            elif typ.replace(" ", "").lower().startswith("accession") and exact:
                acc.add(exact)
    return {"organism": _filter_organisms(sorted(orgs), intended_taxon),
            "organism_all": sorted(orgs), "disease": _rank_diseases(dis),
            "accession": sorted(acc)}


def geo_datasets(pmid):
    """GEO series produced by a paper, via NCBI ELink pubmed->gds."""
    try:
        el = _get_json(_eutil("elink", dbfrom="pubmed", db="gds", id=pmid, retmode="json"))
        uids = [l for ls in el.get("linksets", []) for db in ls.get("linksetdbs", [])
                if db.get("dbto") == "gds" for l in db.get("links", [])]
        if not uids:
            return []
        time.sleep(0.34)
        s = _get_json(_eutil("esummary", db="gds", id=",".join(uids[:20]), retmode="json"))["result"]
        return sorted({s.get(u, {}).get("accession", "") for u in uids[:20]
                       if s.get(u, {}).get("accession", "").startswith("GSE")})
    except Exception:
        return []


def scan_assays(text):
    t = text.lower()
    found = []
    if any(k in t for k in ("single-nucleus", "single nucleus", "snrna")):
        found.append("single-nucleus RNA sequencing")
    if "smart-seq" in t or "smartseq" in t:
        found.append("Smart-seq2")
    if "10x" in t or "chromium" in t:
        found.append("10x")
    if not found and any(k in t for k in ("single-cell rna", "single cell rna", "scrna")):
        found.append("single-cell RNA sequencing")
    return found


def scan_tissues(text):
    t = text.lower()
    return [w for w in TISSUE_WORDS if w in t][:3]


def paper_link(paper):
    """A clickable URL for a paper: DOI first (most durable), then PubMed. '' if neither."""
    if paper.get("doi"):
        return f"https://doi.org/{paper['doi']}"
    if paper.get("pmid"):
        return f"https://pubmed.ncbi.nlm.nih.gov/{paper['pmid']}/"
    return ""


# ---- 2b. select: keep only papers that deposited data in GEO (optional) ----
def paper_datasets(paper, include_cited=False):
    """GEO series a paper DEPOSITED, via NCBI ELink pubmed->gds — GEO's OWN link, i.e. the paper's
    own data. A re-analysis paper that only REUSED public datasets links NONE here (its cited GSEs
    are found only by scanning the text, which is why the old accession fallback let re-analyses
    pass --geo-only). include_cited=True also appends those text-scanned (cited/reused) accessions."""
    pmid = paper.get("pmid")
    if not pmid:
        return []                              # no PMID -> cannot verify a GEO deposit
    ds = list(geo_datasets(pmid))              # ELink = the paper's deposits
    if include_cited:
        for a in epmc_annotations(pmid)["accession"]:
            if a.startswith("GSE") and a not in ds:
                ds.append(a)
    return ds


def _dedupe_by_pmid(papers):
    """Union helper: keep first occurrence per PMID (keyword results come first, so their
    fresher metadata wins). Papers with no PMID can't be deduped, so they're all kept."""
    seen, out = set(), []
    for p in papers:
        key = p.get("pmid") or id(p)
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def select_publications(query, n, geo_only=False, pool_mult=6, max_pool=60,
                        fallback_query=None, rank_request=None, weights=None,
                        semantic_index=None, include_cited=False,
                        deposit_filter=None, gate_label=None):
    """Return up to n (paper, datasets) pairs for the query.
    geo_only=False -> the top n papers, datasets left None (computed later in parse).
    geo_only=True  -> scan a larger candidate pool and keep only papers with >=1 GEO
    series, stopping at n. Over-fetches because most papers deposit no GEO data.
    fallback_query -> if `query` (e.g. an agent-built one) returns nothing, retry with it.
    rank_request   -> if set, the reasoner re-ranks the candidate pool by relevance to that
    plain-language request BEFORE the geo gate / top-n cut, so tangential matches sink.
    deposit_filter -> callable(paper)->[GSE...] replacing the default any-deposit gate (e.g. a
    modality gate). A stricter gate yields fewer hits, so the pool is fetched deeper. `datasets`
    in each kept pair is this callable's return. gate_label names the gate in the summary line."""
    def _search(size):
        papers = search_publications(query, size)
        if not papers and fallback_query and query != fallback_query:
            print("  (query returned 0 results -> raw-keyword fallback)")
            papers = search_publications(fallback_query, size)
        return papers
    want_pool = geo_only or bool(rank_request) or semantic_index is not None
    mult = pool_mult * 2 if deposit_filter else pool_mult   # a modality gate yields fewer -> fetch deeper
    pool = min(max_pool, max(n * mult, n)) if want_pool else n
    candidates = _search(pool)
    if semantic_index is not None and rank_request:        # HYBRID: add semantically-retrieved papers
        sem = semantic_index.search(rank_request, k=pool)
        before = len(candidates)
        candidates = _dedupe_by_pmid(candidates + sem)
        try:
            semantic_index.upsert(candidates)              # accumulating cache: grow the index
        except Exception as e:
            print(f"  [index upsert skipped: {e}]")
        print(f"  hybrid retrieval: {before} keyword + {len(sem)} semantic "
              f"-> {len(candidates)} unique candidate(s)")
    if rank_request:
        candidates = rank_publications(rank_request, candidates, weights=weights)
        top = candidates[0].get("_final_score") if candidates else None
        print(f"  reasoner-ranked {len(candidates)} candidate(s) by blended relevance"
              f"{f' (top final score {top})' if top is not None else ''}")
    if not geo_only:
        return [(p, None) for p in candidates[:n]]
    kept, scanned = [], 0
    for p in candidates:
        scanned += 1
        ds = deposit_filter(p) if deposit_filter else paper_datasets(p, include_cited)
        if ds:
            kept.append((p, ds))
            if len(kept) >= n:
                break
    tag = gate_label or ("GEO-linked-only" if include_cited else "GEO-deposited-only")
    print(f"  {tag}: scanned {scanned}/{len(candidates)} candidate(s) -> {len(kept)} kept "
          f"(dropped papers that only reused public data or deposited other modalities)")
    return kept


# ---- 3. harmonize ----------------------------------------------------------
def harmonize_values(field, values, terms, llm):
    out = []
    for v in dict.fromkeys(values):
        r = ha.harmonize_one(field, v, terms, llm)
        out.append({"raw": v, "term_id": r["term_id"], "label": r["label"],
                    "method": r["method"], "confidence": r["confidence"], "review": r["review"]})
    return out


def parse_and_harmonize(paper, terms, llm, query, datasets=None, intended_taxon=None):
    pmid = paper["pmid"]
    text = f'{paper["title"]} {paper["abstract"]}'
    epmc = (epmc_annotations(pmid, intended_taxon) if pmid
            else {"organism": [], "organism_all": [], "disease": [], "accession": []})
    if datasets is None:                       # not precomputed by the GEO-only selector
        datasets = (geo_datasets(pmid) if pmid else []) or [a for a in epmc["accession"] if a.startswith("GSE")]
    organisms = epmc["organism"] or ["NCBITaxon:9606"]
    diseases = epmc["disease"] or [query]
    return {
        "pmid": pmid, "title": paper["title"], "journal": paper["journal"],
        "year": paper["year"], "doi": paper["doi"], "link": paper_link(paper),
        "relevance": paper.get("_final_score"), "relevance_reason": paper.get("_relevance_reason"),
        "datasets": datasets,
        "harmonized": {
            "organism": [{"term_id": o, "label": TAXA.get(o, o)} for o in organisms],
            "disease": harmonize_values("disease", diseases, terms, llm),
            "tissue": harmonize_values("tissue", scan_tissues(text), terms, llm),
            "assay": harmonize_values("assay", scan_assays(text), terms, llm),
        },
    }


# ---- 4. write to KG (optional) --------------------------------------------
def write_to_kg(results, db_path):
    s = open_store({"backend": "sqlite", "path": str(db_path)})
    for r in results:
        if not r["pmid"]:
            continue
        pub = f"PMID:{r['pmid']}"
        s.add_node(Node(pub, "publication", r["title"][:80],
                        props={"doi": r["doi"], "journal": r["journal"], "year": r["year"]}))
        for ds in r["datasets"]:
            s.add_node(Node(f"GEO:{ds}", "dataset", ds))
            s.add_edge(Edge(pub, f"GEO:{ds}", "reports", {"source": "elink"}))
        for field, items in r["harmonized"].items():
            for it in items:
                tid = it["term_id"]
                if not tid or it.get("review"):
                    continue
                if not s.get_node(tid):
                    s.add_node(Node(tid, "term", it["label"], field))
                s.add_edge(Edge(pub, tid, "mentions",
                                {"source": "agent", "confidence": it.get("confidence", 0)}))
    s.close()


def _fmt(items):
    return ", ".join(f'{i["raw"]}->{i["term_id"] or "?"}{" (review)" if i.get("review") else ""}'
                     for i in items) or "-"


def main():
    ha.load_env_file()
    query = next((a for a in sys.argv[1:] if not a.startswith("--")), None)
    if not query:
        print('usage: py publication_agent.py "<request>" [--n 5] [--geo-only] [--raw-query] [--no-rank]\n'
              '                                 [--weights topical=0.7,data=0.15,recency=0.1,citations=0.05]\n'
              '                                 [--semantic-retrieval [--index path]] [--no-cache] [--out file.json] [--mock] [--write-kg]')
        return
    n = int(ha._arg("--n", "5"))
    out_path = ha._arg("--out")
    cache_path = None if "--no-cache" in sys.argv else ha._arg("--cache", str(HERE / "query_cache.json"))
    enable_cache(cache_path)
    terms = ha.load_terms(ha.KG_DB)
    if "--mock" in sys.argv:
        llm, mode = ha.mock_pick, "mock"
    elif os.environ.get("DEEPSEEK_API_KEY"):
        llm, mode = ha.deepseek_pick, f"DeepSeek ({os.environ.get('DEEPSEEK_MODEL', 'deepseek-chat')})"
    elif os.environ.get("GEMINI_API_KEY"):
        llm, mode = ha.gemini_pick, "Gemini"
    else:
        llm, mode = None, "resolver+OLS only"

    geo_only = "--geo-only" in sys.argv
    have_key = bool(os.environ.get("DEEPSEEK_API_KEY")) and "--mock" not in sys.argv
    agent_query = have_key and "--raw-query" not in sys.argv
    rank_on = have_key and "--no-rank" not in sys.argv
    print(f'Request: "{query}"  | up to {n} papers'
          f'{" | GEO-deposited only" if geo_only else ""}'
          f'{f" | reasoner-ranked ({_reasoner_model()})" if rank_on else ""} | harmonizer LLM: {mode}')

    search_query, plan = resolve_search_query(query, agent_query)
    intended_taxon = _organism_curie(plan["organism"]) if plan else None
    if plan:
        print(f'  agent-built query : {search_query}')
        if plan.get("organism"):
            print(f'  intended organism : {plan["organism"]}'
                  f'{f" ({intended_taxon})" if intended_taxon else " (unmapped)"}')
    else:
        print(f'  query (raw keywords): {search_query}')
    weights_override = parse_weights_arg(ha._arg("--weights"))
    if rank_on:
        print(f'  score weights     : {resolve_weights(weights_override)}')
    if cache_path and (agent_query or rank_on):
        print(f'  reproducible cache: {Path(cache_path).name}  (--no-cache to force fresh)')
    sem_index = None
    if "--semantic-retrieval" in sys.argv:
        if not rank_on:
            print("  [--semantic-retrieval needs ranking on; ignoring (--no-rank / no key)]")
        else:
            from semantic_index import SemanticIndex   # lazy import avoids a circular import
            idx_path = ha._arg("--index", str(HERE / "semantic_index.sqlite"))
            sem_index = SemanticIndex(idx_path)
            print(f'  semantic retrieval: ON  (index holds {len(sem_index)} papers)')
    print()
    selected = select_publications(search_query, n, geo_only=geo_only, fallback_query=query,
                                   rank_request=(query if rank_on else None),
                                   weights=weights_override, semantic_index=sem_index)
    print(f"Selected {len(selected)} paper(s). Parsing + harmonizing...\n")

    results = []
    for i, (p, ds) in enumerate(selected, 1):
        r = parse_and_harmonize(p, terms, llm, query, datasets=ds, intended_taxon=intended_taxon)
        results.append(r)
        h = r["harmonized"]
        parts = p.get("_score_parts") or {}
        rel_s = (f'  [score {p.get("_final_score")} = topical {parts.get("topical")}, '
                 f'cites {parts.get("citations")}, data {parts.get("data")}]'
                 if p.get("_final_score") is not None else "")
        print(f'[{i}] {r["title"][:60]}  ({r["journal"]} {r["year"]}, PMID {r["pmid"] or "-"}){rel_s}')
        if r.get("relevance_reason"):
            print(f'    why     : {r["relevance_reason"]}')
        print(f'    link    : {r["link"] or "-"}')
        print(f'    organism: {", ".join(o["label"] for o in h["organism"])}')
        print(f'    disease : {_fmt(h["disease"])}')
        print(f'    tissue  : {_fmt(h["tissue"])}')
        print(f'    assay   : {_fmt(h["assay"])}')
        print(f'    datasets: {", ".join(r["datasets"]) or "-"}\n')

    if out_path:
        Path(out_path).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote {out_path}")
    if "--write-kg" in sys.argv:
        kg = HERE / "publications_harmonized.sqlite"
        write_to_kg(results, kg)
        print(f"Wrote {len(results)} publications into {kg.name} "
              f"(export with ../graph_store/export_to_cypher.py)")
    if ha.USAGE["calls"]:
        print(f'\nLLM token usage: total {ha.USAGE["total"]:,} over {ha.USAGE["calls"]} calls'
              f'{" (ESTIMATED, mock)" if ha.USAGE["estimated"] else ""}')


if __name__ == "__main__":
    main()
