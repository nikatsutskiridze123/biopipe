"""
Metadata harmonization agent — resolver -> OLS -> Gemini Flash, grounded on the KG.

Given UNSEEN raw metadata (messy author labels / disease / tissue strings), harmonize
each to an ontology term with provenance:

  1. LOCAL RESOLVER   exact / token-subset / fuzzy against the KG's known terms.
  2. OLS RETRIEVAL    for anything below threshold, search OLS (cl/mondo/uberon/efo)
                      so the agent can reach terms NOT yet in the graph (e.g. Kupffer).
  3. LLM DISAMBIG.    DeepSeek (default) or Gemini picks the best CURIE from the retrieved
                      candidates (RAG-grounded -> a REAL id, not hallucinated) + confidence.
  4. WRITE-BACK       each confident result becomes a :Mapping node (status=suggested);
                      low-confidence -> human review. (This is the human-in-the-loop.)

The LLM key is read from the ENVIRONMENT (.env or real env) — never hardcoded/logged.
  DeepSeek:  DEEPSEEK_API_KEY=...   (default model deepseek-chat; OpenAI-compatible)
  Gemini:    GEMINI_API_KEY=...     (used only if no DeepSeek key is set)
  No key:    runs resolver+OLS and flags what needs the LLM.
  --mock:    simulates the LLM (top OLS candidate) — no API call. Not a real model.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "graph_store"))
from graph_store import Edge, Node, open_store  # noqa: E402

HERE = Path(__file__).parent
KG_DB = HERE.parent / "knowledge_graph" / "knowledge_graph.sqlite"
OUT_DB = HERE / "harmonized.sqlite"
FIELD_ONTOLOGY = {"cell_type": "cl", "disease": "mondo", "tissue": "uberon", "assay": "efo"}
ACCEPT = 0.90   # resolver auto-accept; below this -> OLS + LLM
REVIEW = 0.85   # below this -> human review flag

# ---- UNSEEN input: messy metadata the agent has never been given before -------
UNSEEN = [
    ("cell_type", "T-cell"),                        # easy   -> resolver
    ("cell_type", "hepatocytes"),                   # easy   -> resolver
    ("tissue", "liver tissue"),                     # easy   -> resolver (token subset)
    ("cell_type", "CD8+ cytotoxic T lymphocytes"),  # hard   -> OLS + LLM (CD8 T cell)
    ("cell_type", "Kupffer cells"),                 # NOVEL  -> OLS + LLM (not in graph)
    ("cell_type", "alveolar type 1 cells"),         # NOVEL  -> OLS + LLM (AT1)
    ("cell_type", "hepatic stellate cells"),        # NOVEL  -> OLS + LLM
    ("disease", "SARS-CoV-2 infection"),            # hard   -> OLS + LLM (COVID-19)
]


def load_unseen(path):
    """Read (field, value) rows from a CSV. 2 columns = field,value; 1 column (or an
    unknown field) defaults to cell_type. A 'field,value' header row is skipped."""
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.reader(f)):
            cells = [c.strip() for c in row if c.strip()]
            if not cells:
                continue
            if i == 0 and cells[0].lower() in ("field", "type", "column"):
                continue
            if len(cells) >= 2 and cells[0] in FIELD_ONTOLOGY:
                rows.append((cells[0], cells[1]))
            else:
                rows.append(("cell_type", cells[-1]))
    return rows


def normalize(s):
    return " ".join(re.sub(r"[-_/.,+]", " ", s.strip().lower()).split())


def slug(s):
    return re.sub(r"\W+", "_", s.lower()).strip("_")


def load_terms(db):
    s = open_store({"backend": "sqlite", "path": str(db)})
    out = {}
    for r in s.query("SELECT node_id, field, label FROM nodes WHERE kind='term'"):
        out.setdefault(r["field"] or "other", []).append((r["node_id"], r["label"]))
    s.close()
    return out


def resolve_local(field, raw, terms):
    n = normalize(raw)
    best = (None, None, 0.0, "resolver:none")
    for tid, label in terms.get(field, []):
        nl = normalize(label)
        if n == nl:
            return (tid, label, 1.0, "resolver:exact")
        rt, lt = set(n.split()), set(nl.split())
        score = 0.9 if (lt and (lt <= rt or rt <= lt)) else SequenceMatcher(None, n, nl).ratio()
        if score > best[2]:
            best = (tid, label, round(score, 2), "resolver:fuzzy")
    return best


def ols_candidates(field, raw, rows=6):
    onto = FIELD_ONTOLOGY.get(field, "cl")
    url = (f"https://www.ebi.ac.uk/ols4/api/search?q={urllib.parse.quote(raw)}"
           f"&ontology={onto}&rows={rows}")
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            docs = json.load(r).get("response", {}).get("docs", [])
        # OLS's &ontology= filter includes classes IMPORTED into that ontology (e.g. MONDO
        # imports the PATO quality "fibrotic") returned with their NATIVE id. Keep only terms
        # whose id namespace IS the requested ontology, so a disease field can't resolve to a
        # PATO trait, a tissue can't grab a CL id, etc.
        prefix = onto.upper() + ":"
        return [(d["obo_id"], d.get("label", "")) for d in docs
                if d.get("obo_id") and not d.get("is_obsolete")
                and d["obo_id"].upper().startswith(prefix)]
    except Exception:
        return []


_last_llm_call = [0.0]
USAGE = {"calls": 0, "prompt": 0, "completion": 0, "total": 0, "cache_hit": 0, "estimated": False}


def _est_tokens(text):
    return max(1, len(text) // 4)   # ~4 chars/token, for mock/pre-flight estimates only


def _record_usage(u, estimated=False):
    USAGE["calls"] += 1
    USAGE["prompt"] += u.get("prompt", 0)
    USAGE["completion"] += u.get("completion", 0)
    USAGE["total"] += u.get("total", 0) or (u.get("prompt", 0) + u.get("completion", 0))
    USAGE["cache_hit"] += u.get("cache_hit", 0)
    if estimated:
        USAGE["estimated"] = True


def _deepseek_usage(data):
    u = data.get("usage") or {}
    return {"prompt": u.get("prompt_tokens", 0), "completion": u.get("completion_tokens", 0),
            "total": u.get("total_tokens", 0), "cache_hit": u.get("prompt_cache_hit_tokens", 0)}


def _gemini_usage(data):
    u = data.get("usageMetadata") or {}
    return {"prompt": u.get("promptTokenCount", 0), "completion": u.get("candidatesTokenCount", 0),
            "total": u.get("totalTokenCount", 0)}


def _throttle_llm():
    """Keep >= LLM_MIN_INTERVAL seconds between API calls (polite pacing / rate limits)."""
    interval = float(os.environ.get("LLM_MIN_INTERVAL", "1"))
    wait = interval - (time.monotonic() - _last_llm_call[0])
    if wait > 0:
        time.sleep(wait)
    _last_llm_call[0] = time.monotonic()


def _harmonize_prompt(field, raw, candidates):
    cand_txt = "\n".join(f"- {c} : {l}" for c, l in candidates) or "(none found)"
    return (f'You harmonize single-cell RNA-seq metadata to ontologies. Map the raw '
            f'{field} label "{raw}" to EXACTLY ONE of the candidate ontology terms below '
            f'(choose the single best biological match), or set is_novel=true if none fit. '
            f'Do not invent ids outside the list.\nCandidates:\n{cand_txt}\n\n'
            'Reply with ONLY a json object: {"term_id":"<CURIE from list or empty>",'
            '"label":"<its label>","confidence":<0..1>,"is_novel":<true|false>,'
            '"reasoning":"<one sentence>"}')


def _llm_request(url, body, headers, parse, usage, tag, label):
    """Shared POST with throttle + retry/backoff on 429/500/503. Returns dict or None."""
    max_retries = int(os.environ.get("LLM_MAX_RETRIES", "4"))
    backoff = 3.0
    for attempt in range(max_retries + 1):
        _throttle_llm()
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
            with urllib.request.urlopen(req, timeout=90) as r:
                data = json.load(r)
            out = json.loads(parse(data))
            _record_usage(usage(data))
            out["method"] = tag
            return out
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 503) and attempt < max_retries:
                ra = e.headers.get("Retry-After")
                wait = float(ra) if (ra and str(ra).strip().isdigit()) else backoff
                print(f"   [{label} {e.code}; waiting {wait:.0f}s (retry {attempt + 1}/{max_retries})]")
                time.sleep(wait)
                backoff = min(backoff * 2, 60)
                continue
            try:
                detail = e.read().decode("utf-8", "replace")[:180]
            except Exception:
                detail = e.reason
            print(f"   [{label} error: HTTP {e.code} {detail}]")
            return None
        except Exception as e:
            print(f"   [{label} error: {e}]")
            return None
    return None


def _deepseek_map(prompt, label="deepseek"):
    """POST a mapper prompt to DeepSeek -> parsed JSON dict (or None). Shared by both pickers."""
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        return None
    model = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
    base = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a precise biomedical ontology mapper. Reply with one JSON object only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0, "response_format": {"type": "json_object"}, "stream": False,
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    return _llm_request(f"{base}/chat/completions", body, headers,
                        parse=lambda d: d["choices"][0]["message"]["content"],
                        usage=_deepseek_usage, tag=f"deepseek:{model}", label=label)


def deepseek_pick(field, raw, candidates):
    """Disambiguate via DeepSeek (context-free prompt). Reads DEEPSEEK_API_KEY."""
    return _deepseek_map(_harmonize_prompt(field, raw, candidates))


def gemini_pick(field, raw, candidates):
    """Disambiguate via Gemini (kept as a fallback). Reads GEMINI_API_KEY."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
    body = {"contents": [{"parts": [{"text": _harmonize_prompt(field, raw, candidates)}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    return _llm_request(url, body, {"Content-Type": "application/json"},
                        parse=lambda d: d["candidates"][0]["content"]["parts"][0]["text"],
                        usage=_gemini_usage, tag=f"gemini:{model}", label="gemini")


def mock_pick(field, raw, candidates):
    # estimate what a real call would cost (rough, so --mock can pre-flight token usage)
    _record_usage({"prompt": _est_tokens(_harmonize_prompt(field, raw, candidates)),
                   "completion": 40}, estimated=True)
    if not candidates:
        return {"term_id": "", "label": "", "confidence": 0.0, "is_novel": True,
                "reasoning": "no OLS candidate", "method": "mock"}
    tid, label = candidates[0]
    return {"term_id": tid, "label": label, "confidence": 0.75, "is_novel": False,
            "reasoning": f'top OLS candidate for "{raw}"', "method": "mock(top-OLS)"}


# ---- KG-context disambiguation: sample context + per-candidate term cards ----
def _fmt_context(context):
    if not context:
        return "(none)"
    order = ["title", "source_name", "tissue", "organism", "cell_type", "disease", "assay"]
    seen, lines = set(), []
    for k in order:
        if context.get(k):
            lines.append(f"{k}: {context[k]}"); seen.add(k)
    for k, v in context.items():
        if k not in seen and v and not str(k).startswith("_"):
            lines.append(f"{k}: {v}")
    return "\n".join(lines) or "(none)"


def _harmonize_prompt_ctx(field, raw, candidates, cards, ctx_txt):
    cand_txt = "\n".join(f"- {c} : {l}" for c, l in candidates) or "(none found)"
    cards_txt = "\n\n".join(cards) or "(no graph patterns yet)"
    return (f'You harmonize single-cell RNA-seq metadata to ontologies, and you USE CONTEXT to '
            f'disambiguate. Map the raw {field} label "{raw}" to EXACTLY ONE candidate ontology term '
            f'below (best biological match), or is_novel=true if none fit. Break ties with the SAMPLE '
            f"CONTEXT and each candidate's USAGE PATTERN — e.g. an ambiguous abbreviation in a brain "
            f'sample is the nervous-system disease, not a skin one. Do not invent ids outside the list.\n\n'
            f'SAMPLE CONTEXT:\n{ctx_txt}\n\nCANDIDATES:\n{cand_txt}\n\n'
            f'CANDIDATE USAGE PATTERNS (from the knowledge graph):\n{cards_txt}\n\n'
            'Reply with ONLY a json object: {"term_id":"<CURIE from list or empty>",'
            '"label":"<its label>","confidence":<0..1>,"is_novel":<true|false>,'
            '"reasoning":"<one sentence>"}')


_SYSTEM_OF = {"brain": "nervous_system", "cortex": "nervous_system", "hippocamp": "nervous_system",
              "cerebell": "nervous_system", "spinal": "nervous_system", "neuron": "nervous_system",
              "nerv": "nervous_system", "skin": "integumentary", "epiderm": "integumentary",
              "derm": "integumentary", "liver": "hepatic", "hepat": "hepatic", "lung": "respiratory",
              "kidney": "renal", "renal": "renal", "blood": "hematologic", "pbmc": "hematologic",
              "heart": "cardiac", "cardi": "cardiac", "intestin": "digestive", "colon": "digestive",
              "gut": "digestive", "pancrea": "digestive"}


_UBERON_RE = re.compile(r"UBERON:\d+", re.IGNORECASE)


def _tissue_curie(context):
    """A GROUNDED UBERON tissue CURIE from the sample context, if one is present — explicit id keys
    first (tissue_id/tissue_curie/tissue_ontology_term_id), then a bare UBERON CURIE embedded in the
    tissue text. Returns None for ungrounded free-text tissue (-> the substring/raw fallback path).
    Normalizes the prefix to upper-case 'UBERON:' so the lookup is case-tolerant."""
    ctx = context or {}
    for k in ("tissue_id", "tissue_curie", "tissue_ontology_term_id"):
        v = str(ctx.get(k, "")).strip()
        if v.upper().startswith("UBERON:"):
            return v.upper()
    m = _UBERON_RE.search(str(ctx.get("tissue", "")))
    return m.group(0).upper() if m else None


def _scope_of(context, store=None):
    """A coarse anatomical scope tag from the sample context (tissue/title), e.g. brain ->
    nervous_system; falls back to the raw tissue word. Used to scope a written-back synonym.

    Story B1: when the tissue is GROUNDED to a UBERON CURIE and a `store` is supplied, the scope is
    derived from ontology ANCESTRY (kg_terms.anatomical_scope) — structurally, not by substring — so
    tissues the _SYSTEM_OF map misses still scope correctly. For UNGROUNDED free-text tissue (or no
    store, or an ancestry walk that reaches no anchor) the behavior is BYTE-IDENTICAL to before:
    the _SYSTEM_OF substring map, then the raw tissue word. Pure graph read (0 network, 0 LLM)."""
    if store is not None:
        curie = _tissue_curie(context)
        if curie:
            import kg_terms as kt
            scope = kt.anatomical_scope(store, curie)
            if scope:                      # grounded + anchor reached -> ancestry wins (no substring)
                return scope
    blob = " ".join(str((context or {}).get(k, "")) for k in ("tissue", "source_name", "title")).lower()
    for k, v in _SYSTEM_OF.items():
        if k in blob:
            return v
    return str((context or {}).get("tissue", "")).strip().lower()


def _context_scopes(context, store=None):
    s = {_scope_of(context, store)}
    if (context or {}).get("tissue"):
        s.add(str(context["tissue"]).strip().lower())
    return {x for x in s if x}


def _make_evidence(field, tier, chosen_term_id, ordered_candidates, *, context=None,
                   reasoning="", scope=None, ols=None, kg_dict=None, term_cards=None,
                   marker_overlaps=None, store=None):
    """Assemble the per-mapping evidence trail from values ALREADY computed in harmonize_one —
    NO new LLM/OLS calls, and it NEVER influences which term_id is chosen (additive metadata only).
    Stores no secrets (no API keys, no prompt text): only the grounding trail a reviewer or the
    gold-set diff needs. Shape (see Story A2): tier, ordered_candidate_curies, chosen_term_id,
    field_namespace, scope, context_scopes, reasoning (+ ols_candidates / kg_dict_candidates /
    term_cards when they were part of the decision)."""
    # de-dup candidate CURIEs, preserve order (the pool the pick was grounded in)
    ordered, seen = [], set()
    for c in ordered_candidates or []:
        if c and c not in seen:
            seen.add(c); ordered.append(c)
    ev = {
        "tier": tier,
        "ordered_candidate_curies": ordered,
        "chosen_term_id": chosen_term_id or "",
        "field_namespace": (FIELD_ONTOLOGY.get(field, "") or "").upper(),
        "scope": (scope if scope is not None else _scope_of(context, store)) or "",
        "context_scopes": sorted(_context_scopes(context, store)),
        "reasoning": reasoning or "",
    }
    if ols is not None:
        ev["ols_candidates"] = [[c, l] for c, l in ols]
    if kg_dict is not None:
        ev["kg_dict_candidates"] = [
            {"term_id": k.get("term_id"), "scope": k.get("scope") or "",
             "source": k.get("source") or ""} for k in kg_dict]
    if term_cards:
        ev["term_cards"] = list(term_cards)
    # Story A4b — author-marker overlap that pre-ranked the pool (additive; ties to A2).
    # Recorded only when markers were actually scored; None/empty leaves the trail unchanged.
    if marker_overlaps:
        ev["marker_overlap"] = {c: marker_overlaps[c] for c in ordered if c in marker_overlaps}
        ev["chosen_marker_overlap"] = marker_overlaps.get(chosen_term_id or "", 0)
    return ev


def _is_short_alias(raw):
    return len(normalize(raw).replace(" ", "")) <= 4


def _kg_deterministic(kg, context, store=None):
    """A dictionary hit resolves deterministically (no LLM) only when exactly ONE term survives:
    an UNSCOPED synonym always applies; a SCOPED synonym applies only if its scope matches the
    sample's context. So a written-back 'AD @ nervous_system' will NOT fire on a skin sample."""
    if not kg:
        return None
    scopes = _context_scopes(context, store)
    valid = [c for c in kg if not (c.get("scope") or "") or (c["scope"] or "").lower() in scopes]
    return valid[0] if len({c["term_id"] for c in valid}) == 1 else None


def _disambiguate_ctx(field, raw, cands, store, context, overlaps=None):
    """Context-aware pick: render a term card per candidate, hand the LLM the sample context too.
    Returns (pick, cards) so the rendered term cards feed the evidence trail (no recompute).
    `overlaps` (Story A4b): {term_id: author-marker overlap count}. When present, each card is
    annotated with its query-marker overlap so the LLM sees the biological tie-break signal.
    When None/empty the cards are BYTE-IDENTICAL to the pre-A4b output (additive)."""
    import kg_terms as kt
    cards = []
    for tid, _ in cands[:6]:
        card = kt.render_card(kt.term_card(store, tid))
        if overlaps and tid in overlaps:
            card += f"\n  query-marker overlap: {overlaps[tid]} shared gene(s)"
        cards.append(card)
    pick = _deepseek_map(_harmonize_prompt_ctx(field, raw, cands, cards, _fmt_context(context)),
                         label="deepseek-ctx")
    return pick, cards


def harmonize_one(field, raw, terms, llm_fn, store=None, context=None,
                  query_markers=None, abstain_low_overlap=False):
    """Harmonize ONE (field, raw) label -> result dict.
    store   -> enables the KG resolver dictionary (scoped-synonym candidates), term-card context
               for disambiguation, and scoped write-back of verified mappings.
    context -> the raw sample record (title / tissue / organism / characteristics) that disambiguates
               an ambiguous alias (e.g. 'AD' in a brain sample -> Alzheimer, not atopic dermatitis).
    query_markers (Story A4b) -> optional iterable of author marker gene ids for THIS label. When
               non-empty AND store is present, candidate CL terms are STABLE-SORTED by author-marker
               overlap (desc) before disambiguation and the overlap is recorded in the evidence trail
               (ties to A2). Pure graph read (0 network, 0 LLM). Empty/None -> the pool ordering and
               the chosen term_id are BYTE-IDENTICAL to the pre-A4b path (strictly additive).
    abstain_low_overlap (Story A4b) -> when True AND query_markers is non-empty AND the top candidate
               has ~zero marker overlap, ABSTAIN (term_id='', review=True, method='low-marker-overlap',
               candidates listed) instead of guessing. DEFAULT False: the A4b coverage probe measured
               only ~29% of gold cell-type labels as marker-recoverable, so enabling abstention by
               default would flood review on an inert signal. Kept behind this flag until a canonical
               marker layer (gene->CL marker_of) raises coverage. See 1-4b-marker-overlap.md."""
    query_markers = set(query_markers) if query_markers else set()
    use_markers = bool(store is not None and query_markers)
    tid, label, score, method = resolve_local(field, raw, terms)
    if score >= ACCEPT:
        ev = _make_evidence(field, method, tid, [tid], context=context,
                            reasoning=f"local resolver match (score={score})", store=store)
        return dict(field=field, raw=raw, term_id=tid, label=label,
                    confidence=score, method=method, review=score < REVIEW, reasoning="",
                    evidence=ev)

    # ---- tier 1: KG dictionary (scoped-synonym candidates) -----------------
    kg = store.lookup_synonyms(raw, field) if store is not None else []
    det = _kg_deterministic(kg, context, store)
    if det:
        node = store.get_node(det["term_id"])
        reasoning = f'dictionary hit (scope={det.get("scope") or "any"}; {det.get("source") or "kg"})'
        cand_ids = [det["term_id"]] + [k["term_id"] for k in kg]
        ev = _make_evidence(field, "kg-dict", det["term_id"], cand_ids, context=context,
                            reasoning=reasoning, kg_dict=kg, store=store)
        return dict(field=field, raw=raw, term_id=det["term_id"],
                    label=det.get("label") or (node.label if node else ""),
                    confidence=det.get("confidence") or 0.9, method="kg-dict", review=False,
                    reasoning=reasoning, evidence=ev)

    # ---- tier 2: candidate pool = KG synonyms + OLS + local graph ----------
    def _label_of(t):
        n = store.get_node(t) if store is not None else None
        return n.label if n else t
    graph_good = [(t, l) for t, l in terms.get(field, [])
                  if SequenceMatcher(None, normalize(raw), normalize(l)).ratio() > 0.6]
    ols = ols_candidates(field, raw)         # capture once -> reused verbatim in the evidence trail
    cands, seen = [], set()
    for c in ([(k["term_id"], _label_of(k["term_id"])) for k in kg]
              + ols + graph_good):
        if c[0] and c[0] not in seen:
            seen.add(c[0]); cands.append(c)

    # ---- Story A4b: marker-overlap PRE-RANK (only when author markers were supplied) ------
    # Score each candidate CL term's author-marker set against the query markers and STABLE-sort
    # by overlap desc. list.sort() is stable, so equal-overlap candidates keep their prior order
    # (deterministic: same input -> same order). Gated on `use_markers`, so the no-markers path
    # never touches `cands` and stays byte-identical. Pure graph walk (0 network, 0 LLM).
    overlaps = {}
    if use_markers:
        import kg_terms as kt
        for tid, _ in cands:
            overlaps[tid], _jac = kt.marker_overlap(query_markers, kt._markers_for_term(store, tid))
        cands.sort(key=lambda c: -overlaps.get(c[0], 0))
    cand_ids = [c[0] for c in cands]
    ev_overlaps = overlaps or None            # only threaded into evidence when markers were scored

    # ---- Story A4b: ABSTENTION on ~zero overlap (coverage-gated behind abstain_low_overlap) ----
    # If author markers exist but the best candidate shares no marker with them, defer rather than
    # surface a low-evidence guess. DEFAULT-OFF (see docstring / coverage probe). Sits beside the
    # acronym guard; blank chosen id, competing candidates listed for the reviewer.
    if use_markers and abstain_low_overlap and cands and overlaps.get(cands[0][0], 0) <= 0:
        opts = ", ".join(c[0] for c in cands[:4])
        reason = f"near-zero marker overlap for '{raw}' — deferring; candidates: {opts}"
        ev = _make_evidence(field, "low-marker-overlap", "", cand_ids, context=context,
                            reasoning=reason, ols=ols, kg_dict=kg, marker_overlaps=ev_overlaps, store=store)
        return dict(field=field, raw=raw, term_id="", label="", confidence=0.0,
                    method="low-marker-overlap", review=True, reasoning=reason, evidence=ev)

    # ---- tier 3: disambiguate (context + term-card patterns beat context-free)
    cards = []
    if llm_fn and store is not None and context:
        pick, cards = _disambiguate_ctx(field, raw, cands, store, context, overlaps=ev_overlaps)
    elif llm_fn:
        pick = llm_fn(field, raw, cands)
    else:
        pick = None

    if pick and pick.get("term_id") and not pick.get("is_novel"):
        import kg_terms as kt
        conf = float(pick.get("confidence", 0.6))
        method = pick.get("method", "llm")
        reasoning = pick.get("reasoning", "")

        # ---- Story B2: grounding assertion — code-enforce the previously prompt-only "do not
        # invent ids" guarantee. An LLM term_id absent from the retrieved candidate pool `cands`
        # is ungrounded (hallucinated); REJECT it (blank id, route to review) rather than surface a
        # possibly-invented CURIE as the answer. Only checked when there IS a pool to ground against.
        if cand_ids and pick["term_id"] not in cand_ids:
            reason = (f"LLM returned {pick['term_id']} not in candidate pool "
                      f"[{', '.join(cand_ids[:4])}] — ungrounded id, rejecting")
            ev = _make_evidence(field, method + "+ungrounded", "", cand_ids, context=context,
                                reasoning=reason, ols=ols, kg_dict=kg, term_cards=cards,
                                marker_overlaps=ev_overlaps, store=store)
            ev["entailment"] = {"status": "ungrounded", "reason": reason, "arm": "grounding"}
            return dict(field=field, raw=raw, term_id="", label="", confidence=0.0,
                        method=method + "+ungrounded", review=True, reasoning=reason, evidence=ev)

        # ---- Story B2: entailment gate — cross-check the pick vs KG lineage + markers BEFORE
        # accepting it. Read-only graph walk (0 network/LLM). ADDITIVE where there is no conflict:
        # on 'ok'/'abstain' the term_id/label/confidence/method/review are byte-identical to pre-B2
        # (only evidence['entailment'] is added). Downgrade ONLY on a positive contradiction.
        entail = kt.entailment_check(store, field, pick["term_id"], context,
                                     cands=cands, query_markers=query_markers)
        review = conf < REVIEW
        if entail.status == "conflict":
            method = method + "+entail-fail"
            review = True                                     # excluded from write_back's confident commit
            conf = min(conf, REVIEW - 0.01)                   # never surface it as confidence>=REVIEW
            reasoning = f"{reasoning} | entailment conflict: {entail.reason}".strip(" |")

        ev = _make_evidence(field, method, pick["term_id"], cand_ids,
                            context=context, reasoning=reasoning,
                            ols=ols, kg_dict=kg, term_cards=cards, marker_overlaps=ev_overlaps, store=store)
        ev["entailment"] = {"status": entail.status, "reason": entail.reason, "arm": entail.arm}
        res = dict(field=field, raw=raw, term_id=pick["term_id"], label=pick.get("label", ""),
                   confidence=conf, method=method,
                   review=review, reasoning=reasoning, evidence=ev)
        # learn the abbreviation + its label — but ONLY when the pick was NOT contradicted by the
        # gate (B2): a downgraded pick must never be taught back into the resolver dictionary.
        if (store is not None and context and conf >= REVIEW and _is_short_alias(raw)
                and entail.status != "conflict"):
            store.add_synonym(pick["term_id"], raw, field=field, scope=_scope_of(context, store),
                              source="agent-verified", confidence=conf,
                              label=pick.get("label", ""))
        return res

    # ---- acronym guard: a short ambiguous alias we could not resolve -> review with a BLANK term
    # (never surface a wrong candidate as if it were the answer); list the options for the reviewer.
    top = cands[0] if cands else ("", "")
    if _is_short_alias(raw) and len({c[0] for c in cands}) > 1:
        opts = ", ".join(c[0] for c in cands[:4])
        reason = f"ambiguous short alias '{raw}' — needs context; candidates: {opts}"
        # chosen_term_id stays BLANK: the competing candidates are listed, none surfaced as the answer.
        ev = _make_evidence(field, "ambiguous-acronym", "", cand_ids, context=context,
                            reasoning=reason, ols=ols, kg_dict=kg, marker_overlaps=ev_overlaps, store=store)
        return dict(field=field, raw=raw, term_id="", label="", confidence=0.0,
                    method="ambiguous-acronym", review=True, reasoning=reason, evidence=ev)

    if not llm_fn:
        method, reason = "needs-LLM", "no LLM key set (DEEPSEEK_API_KEY)"
    elif pick is None:
        method, reason = "ols-fallback", "LLM unavailable (rate-limited?) - top OLS candidate, verify"
    else:
        method, reason = "novel", pick.get("reasoning", "no candidate fit")
    ev = _make_evidence(field, method, top[0], cand_ids, context=context,
                        reasoning=reason, ols=ols, kg_dict=kg, marker_overlaps=ev_overlaps, store=store)
    return dict(field=field, raw=raw, term_id=top[0], label=top[1],
                confidence=0.0, method=method, review=True, reasoning=reason, evidence=ev)


def harmonize(unseen, terms, llm_fn):
    return [harmonize_one(f, r, terms, llm_fn) for f, r in unseen]


def _cache_key(field, raw):
    return f"{field}\t{raw}"


def load_cache(path):
    if path and Path(path).exists():
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_cache(path, cache):
    if path:
        Path(path).write_text(json.dumps(cache), encoding="utf-8")


def run_batch(unseen, terms, llm_fn, cache, cache_path=None, save_every=25):
    """Resolve each DISTINCT label once (cache-backed, resumable); expand to per-row results."""
    distinct = list(dict.fromkeys(unseen))
    todo = [p for p in distinct if _cache_key(*p) not in cache]
    for n, (field, raw) in enumerate(todo, 1):
        cache[_cache_key(field, raw)] = harmonize_one(field, raw, terms, llm_fn)
        if n % save_every == 0:                       # periodic save -> crash-resumable
            save_cache(cache_path, cache)
            print(f"  ... resolved {n:,}/{len(todo):,} new distinct labels")
    save_cache(cache_path, cache)
    results = [cache[_cache_key(f, r)] for f, r in unseen]
    return results, len(distinct), len(distinct) - len(todo), len(todo)


def write_output_csv(unseen, cache, path):
    cols = ["field", "raw_value", "term_id", "term_label", "method", "confidence", "needs_review", "reasoning"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for field, raw in unseen:
            r = cache[_cache_key(field, raw)]
            w.writerow([field, raw, r["term_id"], r["label"], r["method"],
                        r["confidence"], int(r["review"]), r.get("reasoning", "")])


def write_back(results, kg_db=None, out_db=None):
    """Commit confident, non-review mappings to a COPY of the KG as :Mapping nodes. Each committed
    mapping carries its evidence trail: result['evidence'] is JSON-serialized into edges.evidence
    on the maps_to edge (and mirrored onto has_mapping) so every persisted mapping is auditable.
    kg_db/out_db override the module defaults (used by tests to stay off the live KG)."""
    src = Path(kg_db) if kg_db else KG_DB
    dst = Path(out_db) if out_db else OUT_DB
    shutil.copy(src, dst)
    s = open_store({"backend": "sqlite", "path": str(dst)})
    committed = 0
    for r in results:
        if not r["term_id"] or r["review"]:
            continue
        aid, mid = f"unseen:{slug(r['raw'])}", f"map:unseen:{slug(r['raw'])}"
        ev_json = json.dumps(r.get("evidence") or {}, ensure_ascii=False)   # compact grounding trail
        s.add_node(Node(aid, "author_celltype", r["raw"],
                        props={"original_label": r["raw"], "source": "unseen input"}))
        if not s.get_node(r["term_id"]):                   # agent may introduce a NEW ontology term
            s.add_node(Node(r["term_id"], "term", r["label"] or r["term_id"], r["field"]))
        s.add_node(Node(mid, "mapping", r["method"],
                        props={"confidence": r["confidence"], "method": r["method"], "status": "suggested"}))
        s.add_edge(Edge(aid, mid, "has_mapping", {"source": "agent", "evidence": ev_json}))
        s.add_edge(Edge(mid, r["term_id"], "maps_to",
                        {"source": "agent", "confidence": r["confidence"], "evidence": ev_json}))
        committed += 1
    s.close()
    return committed


def load_env_file(path=None):
    """Minimal .env loader (stdlib; no python-dotenv needed). Reads KEY=VALUE lines
    from .env next to this script or at the project root. Real environment variables
    WIN over .env (setdefault), so an explicit `$env:GEMINI_API_KEY` still overrides."""
    paths = [Path(path)] if path else [HERE / ".env", HERE.parent.parent / ".env"]
    for p in paths:
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            return str(p)
    return None


def _arg(flag, default=None):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")   # OLS labels / dashes print cleanly on Windows
    except Exception:
        pass
    loaded = load_env_file()
    if loaded:
        print(f"(loaded env from {loaded})")
    terms = load_terms(KG_DB)

    inp = _arg("--input")
    limit = _arg("--limit")
    out_path = _arg("--output", "harmonized.csv")
    cache_path = None if "--no-cache" in sys.argv else _arg("--cache", str(HERE / "harmonize_cache.json"))

    unseen = load_unseen(inp) if inp else list(UNSEEN)
    if limit:
        unseen = unseen[:int(limit)]

    if "--mock" in sys.argv:                 # --mock always wins: never calls the real API
        llm, mode = mock_pick, "MOCK (top-OLS candidate; no API call; token counts ESTIMATED)"
    elif os.environ.get("DEEPSEEK_API_KEY"):
        llm, mode = deepseek_pick, f"DeepSeek ({os.environ.get('DEEPSEEK_MODEL', 'deepseek-chat')})"
    elif os.environ.get("GEMINI_API_KEY"):
        llm, mode = gemini_pick, f"Gemini ({os.environ.get('GEMINI_MODEL', 'gemini-2.0-flash')})"
    else:
        llm, mode = None, "resolver+OLS only  (set DEEPSEEK_API_KEY or GEMINI_API_KEY)"

    distinct = list(dict.fromkeys(unseen))
    src = f"from {inp}" if inp else "(built-in demo set)"
    print(f"Harmonization agent | {len(unseen):,} rows ({len(distinct):,} distinct) {src} | LLM: {mode}")
    if cache_path:
        print(f"  cache: {cache_path}  (delete to force a fresh run)")
    print()

    cache = load_cache(cache_path)
    results, n_distinct, hits, new = run_batch(unseen, terms, llm, cache, cache_path)

    for field, raw in distinct[:20]:         # preview a sample; full results go to the CSV
        r = cache[_cache_key(field, raw)]
        flag = "  <-- REVIEW" if r["review"] else ""
        print(f'  [{r["field"]:9}] "{r["raw"]}" -> {r["term_id"] or "(unresolved)"} {r["label"]}'
              f'  [{r["method"]}, conf={r["confidence"]}]{flag}')
    if len(distinct) > 20:
        print(f"  ... (+{len(distinct) - 20:,} more distinct labels)")

    write_output_csv(unseen, cache, out_path)
    distinct_results = [cache[_cache_key(f, r)] for f, r in distinct]
    committed = write_back(distinct_results)

    resolver_n = sum(1 for r in distinct_results if str(r["method"]).startswith("resolver"))
    review_n = sum(1 for r in distinct_results if r["review"])
    print(f'\nWrote {len(unseen):,} rows -> {out_path}')
    print(f'  {n_distinct:,} distinct labels: {hits:,} from cache, {new:,} newly resolved')
    print(f'  {resolver_n:,} by resolver (0 tokens) | {review_n:,} need review | '
          f'{committed:,} confident committed to {OUT_DB.name}')
    if USAGE["calls"]:
        tag = "  [ESTIMATED - mock, not a real API call]" if USAGE["estimated"] else ""
        avg = USAGE["total"] // USAGE["calls"]
        print(f'Token usage{tag} (this run, newly-resolved labels only):')
        print(f'  prompt {USAGE["prompt"]:,} + completion {USAGE["completion"]:,} = '
              f'total {USAGE["total"]:,}  ({avg:,}/call over {USAGE["calls"]} LLM calls)')
        if USAGE["cache_hit"]:
            print(f'  DeepSeek prompt-cache hits: {USAGE["cache_hit"]:,} tokens (billed cheaper)')
        print(f'  ~{avg:,} tokens per new LLM label; re-runs reuse the cache -> 0 tokens for seen labels.')
        print('  cost = prompt*(input rate) + completion*(output rate); see api-docs.deepseek.com/pricing')
    else:
        where = Path(cache_path).name if cache_path else "the cache"
        print(f'No new LLM calls this run -> 0 tokens: all {n_distinct} distinct labels came from {where}.')
        print(f'  To measure real token usage, force a fresh run: add --no-cache (or delete {where}).')


if __name__ == "__main__":
    main()
