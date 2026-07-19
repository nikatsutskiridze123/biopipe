# BioPipe

**Find public single-cell data, curate its metadata into ontology terms, and reprocess it
the way the authors actually did — with a human in the loop.**

Public single-cell data is abundant and nearly unusable in aggregate. Every GEO submission
invents its own vocabulary: `T-cell`, `T cell`, `CD3+ lymphocyte`, `Tcell_1` all mean the same
thing, and `AD` means Alzheimer's in one study and adenoma in the next. Reusing someone else's
data means hand-curating thousands of free-text labels into ontology terms, then guessing at the
QC thresholds the paper only half-reported.

BioPipe does that curation with an LLM agent, grounds every answer in a knowledge graph so it
can't invent ontology IDs, puts a human in front of anything it isn't sure about, and applies
the paper's own QC plan deterministically.

```
"human liver cirrhosis single cell"
   │
   ▼  [1] SEARCH      Europe PMC → ranked papers → GEO accessions (NCBI ELink)
   ▼  [2] HARMONIZE   free-text labels → UBERON / MONDO / CL / EFO / PATO CURIEs
   ▼  [3] CURATE      human fixes flagged mappings in the UI → written back to the KG
   ▼  [4] ASSEMBLE    download one GEO series → its samples merged into one .h5ad
   ▼  [5] QC          the paper's own QC plan, extracted → editable → applied deterministically
   ▼  [6] PROCESS     HVG → PCA → neighbors → Leiden → UMAP colored by the curated metadata
   │
   ▼
one QC'd, annotated .h5ad per study  +  a provenance-bearing knowledge graph
```

## What makes it work

**A three-tier confidence cascade, not one big prompt.** Each label goes through the cheapest
tier that can answer it:

| Tier | Method | Cost | Handles |
|------|--------|------|---------|
| 1 | Local resolver — exact / token-subset / fuzzy vs. KG terms | 0 tokens | `T-cell` → `CL:0000084` |
| 2 | OLS retrieval — search cl/mondo/uberon/efo | 0 tokens | terms the graph has never seen |
| 3 | LLM disambiguation — DeepSeek picks from the candidate list | ~213 tok/call | genuine ambiguity |

Only labels the resolver can't handle ever reach the LLM, and results are cached per distinct
label — so **30,000 rows cost ~7,000 tokens**, and re-runs cost zero. The bigger the KG grows,
the cheaper harmonization gets.

**Grounding beats lexical search.** The top lexical hit for `"SARS-CoV-2 infection"` is
`MONDO:0100233` *long COVID-19* — wrong. Handed both candidates, the model picks
`MONDO:0100096` COVID-19. The model may only choose from KG/OLS candidates, so it
cannot hallucinate an ontology ID that doesn't exist.

**The human is in the loop by default.** Anything below 0.85 confidence is flagged, never
auto-committed. Corrections you make in the UI are written back to the knowledge graph — and
because the UMAP is colored from that graph, your fix visibly re-colors the plot.

**QC is deterministic.** BioPipe extracts the QC plan the paper's authors actually reported,
shows it to you, and lets you override it. Thresholds come straight from that file — the local
model handles mechanical build decisions (file grouping), never threshold choices.

## Scope — what BioPipe does *not* do yet

Being precise about this, because the name of the game is reusable data, not impressive claims:

- **No cross-study integration.** Each GEO series is processed **independently** into its own
  `.h5ad`. There is no batch correction, no label transfer, no merged reference object. Step [4]
  merges the *samples within one series*; it does not merge studies. Building a true integrated
  **atlas** requires that step, and it is the next milestone — not a current feature.
- **Single-cell RNA-seq only.** The modality gate currently exists to *exclude*: it detects bulk
  and other modalities in a mixed GEO series and filters them out so the scRNA matrices assemble
  cleanly. **scATAC-seq, spatial, and bulk support are roadmap**, not implemented.
- **Study-level metadata harmonization.** Organism, disease, tissue, and assay are harmonized
  from abstracts and text-mined annotations. **Cell-type-level** harmonization needs each
  dataset's actual `obs`/supplement — that path exists but is far less exercised.
- **Some QC fields are recorded, not applied.** `doublet_removal`, `clustering.method`, and
  `batch_correction` are captured in the QC file and summary for provenance, but `qc.py`
  currently applies cell/gene filters and normalization only.

## Roadmap

| Next | Why it matters |
|------|----------------|
| Cross-study integration (scVI / Harmony) → real atlas building | The point of harmonizing metadata is combining studies; right now that payoff is unrealized |
| Cell-type-level harmonization from `obs` | Study-level terms don't let you query "show me all Kupffer cells across studies" |
| scATAC-seq, spatial, bulk | The modality gate already classifies them — it just drops them today |
| Apply doublet removal + batch correction | Close the gap between what the QC file records and what runs |

## Quickstart

```bash
git clone https://github.com/nikatsutskiridze123/biopipe.git && cd biopipe
cp .env.example .env          # add DEEPSEEK_API_KEY

# 1. Prove the logic works — offline, no key, no sci stack, ~15s
cd harmonization_agent && py -m unittest discover -p "test_*.py"

# 2. Seed the knowledge graph that tier 1 resolves against
cd ../knowledge_graph && py build_graph.py

# 3. Harmonize 43 real labels without spending a token
cd ../harmonization_agent && py harmonize_agent.py --input sample_labels.csv --mock
#    -> 10 by resolver (0 tokens) | 33 need review | 10 committed to the KG

# 4. Launch the curation UI
cd ../publication_agent && py -X utf8 server.py     # → http://127.0.0.1:8765
```

> Step 2 matters: the KG is a build artifact, not a checked-in file. Skip it and tier 1 has
> nothing to resolve against, so every label falls through to the LLM tier.

Full setup, including the local `gpt-oss` model and the processing run, is in
[QUICKSTART.md](QUICKSTART.md).

## Layout

| Directory | What it does |
|-----------|--------------|
| [`publication_agent/`](publication_agent) | Paper search, metadata extraction, curation UI (`server.py`), pipeline runner |
| [`harmonization_agent/`](harmonization_agent) | The three-tier harmonizer + accuracy scorer + 78 tests |
| [`atlas_pipeline/`](atlas_pipeline) | GEO download → `.h5ad` assembly → QC → Leiden/UMAP processing |
| [`graph_store/`](graph_store) | Backend-agnostic KG store (SQLite default, Neo4j optional) |
| [`knowledge_graph/`](knowledge_graph) | KG seeding + ontology lineage traversal (`ancestors`/`descendants`) |

> `atlas_pipeline/` is named for where it's headed, not what it does today — see **Scope** above.
> It currently builds one processed dataset per study.

## Model routing

| Role | Model | Where | Used for |
|------|-------|-------|----------|
| Reasoning | DeepSeek | cloud | dataset search, metadata extraction, QC proposal |
| Bulk / mechanical | gpt-oss-20b | local (Ollama) | download orchestration, `.h5ad` assembly |

Both are reached through one OpenAI-compatible `llm_fn`, so routing is a `base_url` +
model-name swap. Only metadata strings and candidate ontology terms are sent to the cloud
API — never raw expression data.

## Tests

98 tests, fully offline — no network, no LLM, no API key:

```bash
cd harmonization_agent && py -m unittest discover -p "test_*.py"   # 78 tests
cd ../publication_agent && py -m unittest discover -p "test_*.py"  # 20 tests
cd ../atlas_pipeline && py qc.py --selftest && py process.py --selftest
```

Harmonization accuracy is **measured, not assumed** — see `harmonization_agent/score_accuracy.py`
and `gold_labels.csv`. A semantic audit of high-confidence mappings found real errors; the
entailment gate and marker-overlap cross-checks exist because of it.
