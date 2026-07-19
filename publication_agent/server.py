#!/usr/bin/env python
"""server.py -- a tiny local-first web UI that runs the WHOLE publication -> GEO ->
harmonize pipeline from a browser tab, AND lets a curator correct mappings back into the KG.
Zero third-party dependencies: Python stdlib only.

    py -X utf8 server.py        # opens http://127.0.0.1:8765

Design (from the party-mode session-3 ground-truth trace + curation model):
  * IN-PROCESS: imports run_pipeline and calls its leaf functions -- never main() --
    so the interactive input() prompts are never hit.
  * TWO-PHASE, REORDER-PROOF: /search runs steps 1-3 ONCE and parks the candidate list
    in memory (SESSIONS); /run indexes the SAME in-memory tuples. No second search.
  * CURATION: every harmonized sample is retained in memory (HARMONIZED). A curator edits a
    flagged cell -> POST /correct re-persists that ONE field via the existing write_to_kg +
    _supersede_stale path (the old edge is retired, the new one written), and optionally teaches
    the resolver (add_synonym) so future runs auto-fix. The corrected cell turns curator-verified.
  * enriched_population (not "cell_type") at the sample level: a sort/enrichment label of the
    SUSPENSION. Curator-multi: the machine proposes <=1; the curator builds the true set as chips.
  * Streams progress over Server-Sent Events (single writer thread, heartbeat, single-run lock).
  * The DeepSeek key stays server-side; the browser only ever sees the boolean HAVE_KEY.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
import queue
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "harmonization_agent"))
import run_pipeline as rp  # noqa: E402  (re-exports rp.pa / rp.pp / rp.gm / rp.ha / rp.SemanticIndex)

HOST, PORT = "127.0.0.1", 8765
OUT_DIR = HERE / "pipeline_out"

def _use_system_trust():
    """Route HTTPS verification through the OS trust store (macOS Keychain / Windows cert store),
    so every urllib call (DeepSeek, EuropePMC, NCBI, OLS) works behind a TLS-inspecting corporate
    proxy whose root CA the OS trusts but Python's bundled certifi does not (SSL:
    CERTIFICATE_VERIFY_FAILED). truststore.inject_into_ssl() patches ssl process-wide, so this one
    call fixes all downstream requests. No-op if `truststore` is absent -> pip install truststore."""
    try:
        import truststore
        truststore.inject_into_ssl()
        return True
    except ModuleNotFoundError:
        print("[note] truststore not installed; if HTTPS fails behind a corporate TLS proxy, run: "
              "python3 -m pip install truststore", file=sys.stderr)
        return False
    except Exception:
        return False


# ---- startup: the same env / cache / terms wiring run_pipeline.main() does --------------
_use_system_trust()          # OS trust store -> HTTPS works behind a corporate TLS proxy (Mac Keychain)
rp.ha.load_env_file()
rp.pa.enable_cache(str(HERE / "query_cache.json"))
TERMS = rp.ha.load_terms(rp.ha.KG_DB)
HAVE_KEY = bool(os.environ.get("DEEPSEEK_API_KEY"))
LLM = rp.ha.deepseek_pick if HAVE_KEY else None
SAMPLE_COLS = rp.SAMPLE_COLS
# Effective ranking weights (env RELEVANCE_W_* or defaults), captured as percentages BEFORE any search
# mutates env — so the UI can show a user's real .env config instead of silently overriding it.
DEFAULT_WEIGHTS_PCT = {k: int(round(v * 100)) for k, v in rp.pa.resolve_weights(None).items()}

# UI field name -> harmonizer/KG/OLS internal field. Only enriched_population differs (it is the
# sample-level presentation of the internal `cell_type` label; see run_pipeline.SAMPLE_FIELD_OUT).
FIELD_UI_TO_INTERNAL = {v: k for k, v in rp.SAMPLE_FIELD_OUT.items()}
EDITABLE_FIELDS = ("tissue", "disease", "enriched_population", "assay")   # ontology-backed; sex stays a dict-map

SESSIONS: dict[str, dict] = {}            # job_id -> {selected, modality, wanted, organism, include_cited, infer}
HARMONIZED: dict[tuple, dict] = {}        # (gse, gsm) -> harmonize_sample() dict, for corrections
ORIG_ALIAS: dict[tuple, str] = {}         # (gse, gsm, field) -> author's real raw label, for safe teaching
GSE_PMID: dict[str, str] = {}             # gse -> pmid, for the -reports-> provenance edge
JOB_LOCK = threading.Lock()               # one pipeline job at a time
KG_LOCK = threading.Lock()                # serialize KG writes (corrections) among themselves
CSV_LOCK = threading.Lock()               # serialize metadata-CSV rewrites (atomic via temp + os.replace)
CANCEL = threading.Event()                # set by /cancel (or a client hangup) to stop the in-flight job
_ACTIVE_KILL = [None]                      # kill fn for the current subprocess, so /cancel can stop a build
_JOB_N = [0]


def _new_job_id() -> str:
    _JOB_N[0] += 1
    return f"job{_JOB_N[0]}"


def _real_raw(items):
    """The author's real raw string for a field, skipping SYNTHETIC values (reasoner-inferred or
    assumed-normal) so 'teach the resolver' never persists a dead alias like 'inferred: liver' that
    no future GEO record could ever match."""
    for it in items:
        r = (it.get("raw") or "").strip()
        if r and not r.lower().startswith(("inferred:", "assumed")) and r != "(no disease annotation)":
            return r
    return ""


class _StdoutShim:
    """Line-buffers pipeline prints and pushes them onto the event queue as `log` events."""

    def __init__(self, q):
        self.q, self.buf = q, ""

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.strip():
                self.q.put({"type": "log", "text": line})

    def flush(self):
        pass


# ---- PHASE 1 worker: steps 1-3, headless (never enters main()) --------------------------
def _search_worker(q, query, n, geo_only, modality_flag, organism_flag, include_cited, infer, weights_str):
    search_q, plan = rp.pa.resolve_search_query(query, HAVE_KEY)
    modality = modality_flag or (plan.get("modality") if plan and plan.get("modality") else None) or "sc-rna"
    wanted = rp.gm.allowed_modalities(modality)
    organism = organism_flag or (plan.get("organism") if plan and plan.get("organism") else None)
    use_llm = HAVE_KEY
    gate = (lambda p: rp._elink_modality_deposits(p.get("pmid"), wanted, use_llm)) if geo_only else None

    # ranking weights: pass to the primary re-rank AND mirror into env so the GEO-first union's
    # rank_publications(weights=None) honors them too (resolve_weights precedence: overrides > env > defaults;
    # values are renormalized, so raw percentages are fine). Absent keys are cleared so nothing leaks run-to-run.
    wdict = rp.pa.parse_weights_arg(weights_str) if weights_str else None
    for k in rp.pa.RELEVANCE_WEIGHTS:
        ek = f"RELEVANCE_W_{k.upper()}"
        if wdict and k in wdict:
            os.environ[ek] = str(wdict[k])
        else:
            os.environ.pop(ek, None)

    detail = f"n={n}{', geo-only' if geo_only else ''}, modality {modality}"
    if organism:
        detail += f", organism {organism}"
    if include_cited:
        detail += ", +cited"
    if wdict:
        eff = rp.pa.resolve_weights(wdict)
        detail += ", weights " + " ".join(f"{k}={int(round(v * 100))}%" for k, v in eff.items())
    q.put({"type": "log", "text": f"[1/3] search {query!r} ({detail})"})
    selected = rp.pa.select_publications(
        search_q, n, geo_only=geo_only, fallback_query=query,
        rank_request=(query if HAVE_KEY else None), include_cited=include_cited,
        deposit_filter=gate, weights=wdict, gate_label=(f"{modality} GEO-deposit gate" if geo_only else None))
    if CANCEL.is_set():
        q.put({"type": "cancelled"}); return
    if geo_only:
        selected = rp.union_geo_first(selected, query, plan, wanted, modality, organism, use_llm, n, HAVE_KEY)
    if CANCEL.is_set():
        q.put({"type": "cancelled"}); return
    if not selected:
        q.put({"type": "candidates", "job_id": None, "candidates": [], "llm": HAVE_KEY, "modality": modality})
        return

    q.put({"type": "log", "text": f"[2/3] index {len(selected)} paper(s)"})
    rp.SemanticIndex(str(HERE / "semantic_index.sqlite")).upsert([p for p, _ in selected])

    q.put({"type": "log", "text": "[3/3] score deposits"})
    cands = []
    for i, (p, _ds) in enumerate(selected, 1):
        if CANCEL.is_set():
            q.put({"type": "cancelled"}); return
        deposits = rp.modality_deposits(p["pmid"], wanted, modality, use_llm)
        cands.append({"idx": i, "pmid": p.get("pmid") or "", "title": p.get("title", ""),
                      "year": p.get("year", ""), "score": p.get("_final_score"), "deposits": deposits})

    job_id = _new_job_id()
    SESSIONS[job_id] = {"selected": selected, "modality": modality, "wanted": sorted(wanted),
                        "organism": organism, "include_cited": include_cited, "infer": infer}
    q.put({"type": "candidates", "job_id": job_id, "candidates": cands, "llm": HAVE_KEY, "modality": modality})


# ---- PHASE 2 worker: step 5 over the held-in-memory selection ---------------------------
def _run_worker(q, job_id, picks):
    sess = SESSIONS.get(job_id)
    if not sess:
        q.put({"type": "error", "text": "unknown session -- the server restarted; run a new search."})
        return
    selected = sess["selected"]
    modality, wanted = sess["modality"], set(sess["wanted"])
    organism, use_llm = sess["organism"], HAVE_KEY
    infer = HAVE_KEY and sess.get("infer", True)            # Advanced: infer missing fields (review-flagged)
    include_cited = sess.get("include_cited", False)        # Advanced: also process cited/reused deposits
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for i in picks:
        if CANCEL.is_set():
            q.put({"type": "cancelled"}); return
        if not (1 <= i <= len(selected)):
            continue
        p, datasets = selected[i - 1]                      # the SAME tuple search stored -> reorder-proof
        pmid = p.get("pmid") or f"row{i}"
        q.put({"type": "paper", "pmid": pmid, "title": p.get("title", "")})
        paper = rp.pp.resolve_paper(pmid) if str(pmid).isdigit() else None
        use = rp.modality_deposits(pmid, wanted, modality, use_llm) if str(pmid).isdigit() else (datasets or [])
        if include_cited and paper:                        # everything the paper deposited OR cited/reused
            use = rp.full_deposit_list(paper, include_cited=True)
        if not use:
            q.put({"type": "log", "text": f"  {pmid}: no {modality} deposit -- nothing to process"})

        for gse in use:
            if CANCEL.is_set():
                q.put({"type": "cancelled"}); return
            rows, skip, harmonized = rp.sample_metadata_rows(
                gse, TERMS, LLM, modality=modality, organism=organism,
                infer=infer, use_llm=use_llm, store=None)
            if skip:
                q.put({"type": "gse_skip", "gse": gse, "reason": skip})
                continue
            rp.write_sample_csv(rows, OUT_DIR / f"{pmid}_{gse}_metadata.csv")
            for h in harmonized:                           # retain full dicts so /correct can re-persist
                HARMONIZED[(gse, h["gsm"])] = h
                for fld, its in h["harmonized"].items():   # stash the real author alias for safe teaching
                    ra = _real_raw(its)
                    if ra:
                        ORIG_ALIAS[(gse, h["gsm"], fld)] = ra
            if str(pmid).isdigit():
                GSE_PMID[gse] = pmid
            n_review = sum(1 for r in rows if r.get("needs_review"))
            q.put({"type": "metadata", "gse": gse, "pmid": pmid, "n": len(rows),
                   "needs_review": n_review, "rows": rows, "file": f"{pmid}_{gse}_metadata.csv"})

            res = rp.pp.map_barcodes(gse, TERMS, LLM)
            if res.get("found"):
                rp.pp.write_barcode_csv(res, OUT_DIR / f"{pmid}_{gse}_cell_types.csv")
                q.put({"type": "cell_types", "gse": gse, "n_cells": res.get("n_cells"),
                       "distinct": res.get("distinct_types") or [], "file": f"{pmid}_{gse}_cell_types.csv"})
            else:
                q.put({"type": "cell_types_none", "gse": gse, "reason": res.get("reason", "")})

        if paper and paper.get("open_access"):
            xml = rp.pp.fetch_fulltext(paper["pmcid"])
            plan_json = rp.pp.plan_from_methods(rp.pp.extract_methods(xml), pmid) if xml else None
            (OUT_DIR / f"{pmid}_plan.json").write_text(json.dumps(plan_json, indent=2), encoding="utf-8")
            q.put({"type": "plan", "pmid": pmid, "empty": rp.pp._plan_is_empty(plan_json),
                   "file": f"{pmid}_plan.json"})
        else:
            q.put({"type": "plan_none", "pmid": pmid})

    q.put({"type": "done"})


# ---- curator correction: re-persist ONE field via the existing supersede path -----------
def _supersede_field(gsm, internal, db_path):
    """Curator cleared a field (e.g. a negative sort gate maps to no clean population): retire the
    machine's assertion without writing a replacement. Harmless if nothing was ever persisted."""
    st = rp.gm.open_store({"backend": "sqlite", "path": str(db_path)})
    try:
        rel = rp.gm.REL.get(internal, "mentions")
        ts = _dt.datetime.now(_dt.timezone.utc).isoformat()
        rp.gm._supersede_stale(st, f"sample:{gsm}", rel, "geo", set(), ts)
    finally:
        st.close()


def apply_correction(gse, gsm, ui_field, chosen, teach, db_path):
    """Persist a curator's correction of ONE sample field to the KG.

    `chosen` is the curator's set of {term_id, label} (multiple only for enriched_population). We
    build a one-field harmonized sample and hand it to write_to_kg, which writes the new edge(s),
    marks the curator's set verified (review=False, method=curator), and supersedes any prior edge
    for that field not in the set. Optional `teach` adds a scoped synonym so future runs auto-map.
    Surgical: only the corrected field is persisted, so nothing else about the sample is committed."""
    internal = FIELD_UI_TO_INTERNAL.get(ui_field, ui_field)
    h = HARMONIZED.get((gse, gsm))
    if not h:
        raise ValueError("sample not in this session (server restarted?) — re-run the pipeline")
    prev = h["harmonized"].get(internal, [])
    raw_alias = ORIG_ALIAS.get((gse, gsm, internal)) or _real_raw(prev)    # author's real label; survives clears
    items = [{"raw": raw_alias, "term_id": c["term_id"], "label": c.get("label", ""),
              "method": "curator", "confidence": 1.0, "review": False}
             for c in chosen if c.get("term_id")]
    pmid = GSE_PMID.get(gse)

    with KG_LOCK:
        if items:
            smp = {"gsm": h["gsm"], "title": h.get("title", ""), "modality": h.get("modality", ""),
                   "organism": h.get("organism", ""), "properties": h.get("properties", {}),
                   "harmonized": {internal: items}}
            rp.gm.write_to_kg({gse: [smp]}, db_path, pmids=({gse: pmid} if pmid else None))
        else:
            _supersede_field(gsm, internal, db_path)       # curator cleared the field

        taught = False
        if teach and raw_alias and items:
            st = rp.gm.open_store({"backend": "sqlite", "path": str(db_path)})
            try:
                tis = h.get("harmonized", {}).get("tissue", [])
                tis_raw = next((it.get("raw") or it.get("label") for it in tis if (it.get("raw") or it.get("label"))), "")
                ctx = {"title": h.get("title", ""), "organism": h.get("organism", ""),
                       "source_name": (h.get("properties") or {}).get("source_name", ""), "tissue": tis_raw}
                scope = rp.ha._scope_of(ctx, st)           # CONTEXT-SCOPED, never global -> no acronym collisions
                for it in items:
                    st.add_synonym(it["term_id"], raw_alias, field=internal, scope=scope,
                                   source="curator", confidence=1.0, label=it["label"])
                taught = True
            finally:
                st.close()

    h["harmonized"][internal] = items                      # reflect the correction in the live session
    return {"field": ui_field, "terms": [{"term_id": it["term_id"], "label": it["label"]} for it in items],
            "taught": taught}


# ---- QC / processing plan: view -> (DeepSeek-propose if missing) -> edit -> save the qc file ----
# The qc file IS the paper_plan schema subset; the atlas pipeline (atlas_pipeline/qc.py) consumes
# <pmid>_qc.json to filter/process the built .h5ad on the Mac (gpt-oss for local mechanical steps).
QC_TEMPLATE = {
    "cell_filters": {"min_genes": None, "max_genes": None, "max_pct_mito": None, "min_cells": None},
    "doublet_removal": None, "normalization": None,
    "clustering": {"method": None, "resolution": None}, "batch_correction": None,
}
QC_DEFAULTS = {   # community-standard scRNA-seq defaults, used when there is no LLM key (still review-flagged)
    "cell_filters": {"min_genes": 200, "max_genes": 6000, "max_pct_mito": 10.0, "min_cells": 3},
    "doublet_removal": "scrublet", "normalization": "log1p CP10k",
    "clustering": {"method": "leiden", "resolution": 1.0}, "batch_correction": "harmony",
}


def _blank_qc():
    return json.loads(json.dumps(QC_TEMPLATE))


def _qc_from_plan(plan):
    """Pull the QC/processing subset out of a paper_plan plan.json (identical keys)."""
    plan, qc = plan or {}, _blank_qc()
    if isinstance(plan.get("cell_filters"), dict):
        qc["cell_filters"].update({k: plan["cell_filters"].get(k) for k in qc["cell_filters"]})
    if isinstance(plan.get("clustering"), dict):
        qc["clustering"].update({k: plan["clustering"].get(k) for k in qc["clustering"]})
    for k in ("doublet_removal", "normalization", "batch_correction"):
        if plan.get(k) is not None:
            qc[k] = plan[k]
    return qc


def _qc_is_empty(qc):
    return not any(v is not None for v in (qc.get("cell_filters") or {}).values())


def load_qc(pmid):
    """Prefer a saved <pmid>_qc.json (curator's), else the extracted <pmid>_plan.json QC, else blank."""
    saved = OUT_DIR / f"{pmid}_qc.json"
    if saved.exists():
        try:
            return json.loads(saved.read_text(encoding="utf-8")), "saved"
        except Exception:
            pass
    planf = OUT_DIR / f"{pmid}_plan.json"
    if planf.exists():
        try:
            qc = _qc_from_plan(json.loads(planf.read_text(encoding="utf-8")))
            return qc, ("paper-methods" if not _qc_is_empty(qc) else "empty")
        except Exception:
            pass
    return _blank_qc(), "empty"


def propose_qc(context):
    """DeepSeek proposes DEFAULT scRNA-seq QC/processing params (for human review, not ground truth).
    Falls back to community-standard QC_DEFAULTS with no LLM key. Returns (qc, rationale)."""
    if not HAVE_KEY:
        return json.loads(json.dumps(QC_DEFAULTS)), {"_note": "resolver defaults (no LLM key)"}
    system = ("You propose DEFAULT single-cell RNA-seq QC and processing parameters for a study, for HUMAN "
              "REVIEW (not ground truth). Use sensible community-standard values suited to the organism/tissue. "
              'Return ONLY JSON: {"cell_filters":{"min_genes":int,"max_genes":int,"max_pct_mito":number,'
              '"min_cells":int},"doublet_removal":str,"normalization":str,'
              '"clustering":{"method":str,"resolution":number},"batch_correction":str,'
              '"rationale":{"<field>":"<one short reason>"}}.')
    user = (f"Study title: {context.get('title', '')}\norganism: {context.get('organism', '')}\n"
            f"tissue: {context.get('tissue', '')}\nassay: {context.get('assay', '')}")
    out = rp.pa._deepseek_chat_json(system, user, label="propose-qc", model=rp.pa._reasoner_model())
    if not isinstance(out, dict):
        return json.loads(json.dumps(QC_DEFAULTS)), {"_note": "LLM unavailable -> resolver defaults"}
    rationale = out.pop("rationale", {}) if isinstance(out.get("rationale"), dict) else {}
    merged = _blank_qc()
    for k, v in out.items():
        if k in merged:
            merged[k] = v
    return merged, rationale


def save_qc(pmid, qc):
    """Write the curator's finalized qc file -> <pmid>_qc.json (what the atlas build consumes)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{pmid}_qc.json"
    path.write_text(json.dumps(qc, indent=2), encoding="utf-8")
    return path.name


def _update_metadata_csv(gse, gsm, ui_field, terms):
    """Keep <pmid>_<gse>_metadata.csv in sync with a curator correction, so the atlas UMAP overlay
    colors cells with the corrected value. No-op if the pmid/CSV is unknown."""
    import csv as _csv
    pmid = GSE_PMID.get(gse)
    if not pmid:
        return
    path = OUT_DIR / f"{pmid}_{gse}_metadata.csv"
    if not path.exists():
        return
    labels = ";".join(t.get("label", "") for t in terms if t.get("label"))
    tids = ";".join(t.get("term_id", "") for t in terms if t.get("term_id"))
    cols = rp.SAMPLE_COLS
    with CSV_LOCK:
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(_csv.DictReader(f))
        for r in rows:
            if r.get("gsm") == gsm:
                r[ui_field] = labels
                if (ui_field + "_term_id") in cols:
                    r[ui_field + "_term_id"] = tids
                r["needs_review"] = ";".join(f for f in (r.get("needs_review") or "").split(";")
                                             if f and f != ui_field)   # curator-verified -> unflag
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in cols})
        os.replace(tmp, path)                            # atomic: the atlas overlay never reads a half-written file


# ---- Build & process: run the atlas build + QC + clustering + UMAP, stream plots back --------
# Shells out to atlas_pipeline/process.py with THIS interpreter, so it only works where the sci
# stack (scanpy/anndata/umap/leidenalg/matplotlib) + gpt-oss/Ollama live -- i.e. run the UI on the
# Mac build machine. Progress streams as log events; each finished PNG streams as a base64 plot event.
def _process_worker(q, gse, pmid, plots, max_cells, gene):
    import base64
    import importlib.util
    import subprocess

    if importlib.util.find_spec("scanpy") is None:      # gate: no sci stack in THIS Python
        q.put({"type": "error", "text": "processing needs the sci stack in the Python running this UI "
               "(run the UI on the Mac build machine), e.g. pip install scanpy anndata leidenalg umap-learn matplotlib"})
        return
    qc_path = OUT_DIR / f"{pmid}_qc.json"
    if not qc_path.exists():
        q.put({"type": "error", "text": f"no {pmid}_qc.json yet — set and Save the QC first"})
        return
    proc_py = HERE.parent / "atlas_pipeline" / "process.py"
    if not proc_py.exists():
        q.put({"type": "error", "text": "atlas_pipeline/process.py not found"})
        return

    cmd = [sys.executable, str(proc_py), "--gse", gse, "--qc", str(qc_path), "--plots", plots or "umap_cluster"]
    if max_cells:
        cmd += ["--max-cells", str(max_cells)]
    if gene:
        cmd += ["--gene", gene]
    q.put({"type": "log", "text": f"$ process {gse}  (plots: {plots})  — this can take several minutes"})
    proc = subprocess.Popen(cmd, cwd=str(proc_py.parent), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", bufsize=1)
    q.put({"type": "_proc", "kill": proc.kill})         # let _stream kill this build if the client hangs up
    _ACTIVE_KILL[0] = proc.kill                          # ...and let /cancel reach it
    try:
        for line in proc.stdout:                         # stream stdout; ::PLOT:: lines become image events
            line = line.rstrip("\n")
            if line.startswith("::PLOT::"):
                kind, _, path = line[len("::PLOT::"):].partition("::")
                try:
                    b = Path(path).read_bytes()
                    q.put({"type": "plot", "kind": kind, "data": "data:image/png;base64," + base64.b64encode(b).decode()})
                except Exception as e:
                    q.put({"type": "log", "text": f"[plot {kind} unreadable: {e}]"})
            elif line.strip():
                q.put({"type": "log", "text": line})
    finally:
        _ACTIVE_KILL[0] = None
    proc.wait()
    if CANCEL.is_set():
        q.put({"type": "cancelled"})
    elif proc.returncode:
        q.put({"type": "error", "text": f"process exited with code {proc.returncode} (see log above)"})
    else:
        q.put({"type": "done"})


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_a):        # the browser IS the log; keep the console quiet
        pass

    def do_GET(self):
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        if u.path == "/":
            return self._html()
        if u.path == "/cols":
            return self._json({"cols": SAMPLE_COLS, "llm": HAVE_KEY, "editable": list(EDITABLE_FIELDS),
                               "weights": DEFAULT_WEIGHTS_PCT})
        if u.path == "/terms":
            ui_field = (qs.get("field", [""])[0] or "").strip()
            raw = (qs.get("q", [""])[0] or "").strip()
            if not raw:
                return self._json({"candidates": []})
            internal = FIELD_UI_TO_INTERNAL.get(ui_field, ui_field)
            try:
                cands = rp.ha.ols_candidates(internal, raw)     # [(obo_id, label), ...]
            except Exception as e:
                return self._json({"error": f"{type(e).__name__}: {e}", "candidates": []})
            return self._json({"candidates": [{"term_id": t, "label": lab} for t, lab in cands]})
        if u.path == "/qc":
            pmid = (qs.get("pmid", [""])[0] or "").strip()
            if not pmid:
                return self._json({"error": "need pmid"}, 400)
            qc, source = load_qc(pmid)
            return self._json({"qc": qc, "source": source})
        if u.path == "/search":
            query = (qs.get("q", [""])[0] or "").strip()
            if not query:
                return self._json({"error": "empty query"}, 400)
            n = _int(qs.get("n", ["6"])[0], 6)
            geo_only = qs.get("geo_only", ["1"])[0] in ("1", "true", "on", "yes")
            modality = (qs.get("modality", [""])[0] or "").strip() or None
            organism = (qs.get("organism", [""])[0] or "").strip() or None
            include_cited = qs.get("include_cited", ["0"])[0] in ("1", "true", "on", "yes")
            infer = qs.get("infer", ["1"])[0] in ("1", "true", "on", "yes")     # default on
            weights = (qs.get("weights", [""])[0] or "").strip()               # "topical=70,data=15,recency=10,citations=5"
            return self._stream(_search_worker, query, n, geo_only, modality, organism, include_cited, infer, weights)
        if u.path == "/run":
            job_id = qs.get("job_id", [""])[0]
            picks = [int(x) for x in qs.get("pick", []) if x.isdigit()]
            if not job_id or not picks:
                return self._json({"error": "need job_id and at least one pick"}, 400)
            return self._stream(_run_worker, job_id, picks)
        if u.path == "/process":
            gse = (qs.get("gse", [""])[0] or "").strip()
            pmid = (qs.get("pmid", [""])[0] or "").strip()
            if not (gse.startswith("GSE") and gse[3:].isdigit()) or not pmid.isdigit():
                return self._json({"error": "bad gse/pmid (need GSE#### and a numeric PMID)"}, 400)
            plots = (qs.get("plots", [""])[0] or "").strip() or "umap_cluster"
            max_cells = _int(qs.get("max_cells", ["20000"])[0], 20000)
            if max_cells <= 0:                             # 0/blank must still cap the heavy steps (OOM guard)
                max_cells = 20000
            gene = (qs.get("gene", [""])[0] or "").strip()
            if gene and not all(c.isalnum() or c in ".-_" for c in gene):
                gene = ""                                  # drop anything that isn't a plain gene symbol
            return self._stream(_process_worker, gse, pmid, plots, max_cells, gene)
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        length = _int(self.headers.get("Content-Length", 0), 0)
        try:
            p = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            return self._json({"error": "bad json"}, 400)

        if u.path == "/cancel":                            # stop the in-flight search / run / build
            CANCEL.set()
            _safe_kill(_ACTIVE_KILL[0])
            return self._json({"ok": True})

        if u.path == "/correct":
            gse, gsm, field = p.get("gse"), p.get("gsm"), p.get("field")
            if not (gse and gsm and field):
                return self._json({"error": "need gse, gsm, field"}, 400)
            if field not in EDITABLE_FIELDS:
                return self._json({"error": f"{field} is not editable"}, 400)
            terms = [t for t in (p.get("terms") or []) if isinstance(t, dict) and t.get("term_id")]
            try:
                res = apply_correction(gse, gsm, field, terms, bool(p.get("teach")), rp.ha.KG_DB)
            except Exception as e:
                return self._json({"error": f"{type(e).__name__}: {e}"}, 400)
            _update_metadata_csv(gse, gsm, field, res.get("terms", []))   # keep CSV curated for the UMAP overlay
            return self._json({"ok": True, **res})

        if u.path == "/propose_qc":                        # DeepSeek proposes QC defaults for review
            try:
                qc, rationale = propose_qc(p.get("context") or {})
            except Exception as e:
                return self._json({"error": f"{type(e).__name__}: {e}"}, 400)
            return self._json({"ok": True, "qc": qc, "rationale": rationale})

        if u.path == "/qc":                                # save the curator's finalized qc file
            pmid = (p.get("pmid") or "").strip()
            qc = p.get("qc")
            if not pmid or not isinstance(qc, dict):
                return self._json({"error": "need pmid and qc object"}, 400)
            try:
                fname = save_qc(pmid, qc)
            except Exception as e:
                return self._json({"error": f"{type(e).__name__}: {e}"}, 400)
            return self._json({"ok": True, "file": fname})

        self._json({"error": "not found"}, 404)

    # ---- response helpers ----
    def _html(self):
        try:
            body = (HERE / "index.html").read_bytes()
        except FileNotFoundError:
            return self._json({"error": "index.html missing next to server.py"}, 500)
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self._raw(body)

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self._raw(body)

    def _stream(self, worker, *args):
        if not JOB_LOCK.acquire(blocking=False):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.end_headers()
            self._sse({"type": "error", "text": "busy -- a run is already in progress; wait for it to finish."})
            self._sse({"type": "done"})
            return
        try:
            CANCEL.clear()                                 # fresh job -> clear any prior cancel signal
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            q: queue.Queue = queue.Queue()

            def run():
                try:
                    with contextlib.redirect_stdout(_StdoutShim(q)):
                        worker(q, *args)
                except Exception as e:  # a worker crash must not silently hang the stream
                    q.put({"type": "error", "text": f"{type(e).__name__}: {e}"})
                finally:
                    q.put({"type": "_end"})

            threading.Thread(target=run, daemon=True).start()
            dead = False                                   # client hung up; keep DRAINING so the lock is
            killfn = None                                  # held for the worker's true lifetime -- but if a
            while True:                                    # worker registered a subprocess, kill it on hangup
                try:
                    ev = q.get(timeout=15)
                except queue.Empty:
                    if not dead and not self._raw(b": ping\n\n"):   # heartbeat across silent LLM/download gaps
                        dead = True
                        CANCEL.set()                       # client gone -> cancel the in-process worker too
                        _safe_kill(killfn)                 # ...and don't leave a build orphaned + locked
                    continue
                t = ev.get("type")
                if t == "_end":                            # worker finished -> safe to release the lock
                    break
                if t == "_proc":                           # worker handed us a cancelable subprocess
                    killfn = ev.get("kill")
                    if dead:
                        _safe_kill(killfn)
                    continue
                if not dead and not self._sse(ev):
                    dead = True
                    CANCEL.set()
                    _safe_kill(killfn)
        finally:
            JOB_LOCK.release()

    def _sse(self, obj) -> bool:
        return self._raw(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))

    def _raw(self, b: bytes) -> bool:
        try:
            self.wfile.write(b)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionError, OSError):
            return False


def _int(v, default):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _safe_kill(fn):
    if fn:
        try:
            fn()
        except Exception:
            pass


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}"
    print(f"pipeline UI -> {url}   (LLM {'active' if HAVE_KEY else 'OFF: resolver+OLS only'})")
    print("Ctrl-C to stop.")
    with contextlib.suppress(Exception):
        import webbrowser
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye.")
        srv.shutdown()


if __name__ == "__main__":
    main()
