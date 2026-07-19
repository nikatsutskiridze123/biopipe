# Single-Cell Atlas Builder

**From a research question to a validated, ontology-grounded `.h5ad` atlas — with a human in the loop.**

Public single-cell data is abundant and nearly unusable in aggregate. Every GEO submission
invents its own vocabulary: `T-cell`, `T cell`, `CD3+ lymphocyte`, `Tcell_1` all mean the same
thing, and `AD` means Alzheimer's in one study and adenoma in the next. Combining studies means
someone hand-curates thousands of free-text labels into ontology terms.

This pipeline does that curation with an LLM agent, grounds every answer in a knowledge graph
so it can't invent ontology IDs, and puts a human in front of anything it isn't sure about.

```
"human liver cirrhosis single cell"
   │
   ▼  [1] SEARCH      Europe PMC → ranked papers → GEO accessions (NCBI ELink)
   ▼  [2] HARMONIZE   free-text labels → UBERON / MONDO / CL / EFO / PATO CURIEs
   ▼  [3] CURATE      human fixes flagged mappings in the UI → written back to the KG
   ▼  [4] BUILD       GEO download → assemble .h5ad  (local gpt-oss handles file grouping)
   ▼  [5] QC          the paper's own QC plan, extracted → editable → applied deterministically
   ▼  [6] PROCESS     HVG → PCA → neighbors → Leiden → UMAP colored by the curated metadata
   │
   ▼
validated .h5ad  +  provenance-bearing knowledge graph
```

## What makes it work

**A three-tier confidence cascade, not one big prompt.** Each label goes through the cheapest
tier that can answer it:

| Tier | Method | Cost | Handles |
|------|--------|------|---------|
| 1 | Local resolver — exact / token-subset / fuzzy vs. KG terms | 0 tokens | `T-cell` → `CL:0000084` |
| 2 | OLS retrieval — search cl/mondo/uberon/efo | 0 tokens | terms the graph has never seen |
| 3 | LLM disambiguation — DeepSeek picks from the candidate list | ~220 tok/call | genuine ambiguity |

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

**QC is deterministic.** The pipeline extracts the QC plan the paper's authors actually
reported, shows it to you, and lets you override it. Thresholds come straight from that file —
the local model handles mechanical build decisions (file grouping), never threshold choices.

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

Full setup, including the local `gpt-oss` model and the atlas build, is in
[QUICKSTART.md](QUICKSTART.md).

## Layout

| Directory | What it does |
|-----------|--------------|
| [`publication_agent/`](publication_agent) | Paper search, metadata extraction, curation UI (`server.py`), pipeline runner |
| [`harmonization_agent/`](harmonization_agent) | The three-tier harmonizer + accuracy scorer + 78 tests |
| [`atlas_pipeline/`](atlas_pipeline) | GEO download → `.h5ad` assembly → QC → Leiden/UMAP processing |
| [`graph_store/`](graph_store) | Backend-agnostic KG store (SQLite default, Neo4j optional) |
| [`knowledge_graph/`](knowledge_graph) | KG seeding + ontology lineage traversal (`ancestors`/`descendants`) |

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

## Honest limits

- **Study-level metadata is harmonized from abstracts and text-mined annotations.**
  Cell-type-level harmonization reads each dataset's actual `obs`/supplement — that path
  exists but is less exercised.
- **Doublet removal, clustering method, and batch correction** are recorded in the QC file
  and summary, but `qc.py` currently applies cell/gene filters and normalization only.
- **Harmonization accuracy is measured, not assumed** — see `harmonization_agent/score_accuracy.py`
  and `gold_labels.csv`. A semantic audit of confident mappings found real errors; the
  entailment gate and marker-overlap cross-checks exist because of it.
- **The two halves talk via a file** (`<pmid>_qc.json`). There's no live cross-machine trigger.
