# BioPipe

**Find public GEO datasets, curate their metadata into ontology terms, and reprocess them the
way the authors actually did — with a human in the loop.**

Public sequencing data is abundant and nearly unusable in aggregate. Every GEO submission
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
   ▼  [2] CLASSIFY    each GEO sample → one of 7 modalities → gate to what you asked for
   ▼  [3] HARMONIZE   free-text labels → UBERON / MONDO / CL / EFO / PATO CURIEs
   ▼  [4] CURATE      human fixes flagged mappings in the UI → written back to the KG
   ▼  [5] ASSEMBLE    download one GEO series → its samples merged into one .h5ad
   ▼  [6] QC          the paper's own QC plan, extracted → editable → applied deterministically
   ▼  [7] PROCESS     HVG → PCA → neighbors → Leiden → UMAP colored by the curated metadata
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

## Scope — what runs today

BioPipe is **modality-general infrastructure with a single-cell RNA-seq processing tail.**
That distinction is the honest one, so here it is stage by stage:

| Stage | Modality support today |
|-------|------------------------|
| Paper search + ranking | **Any** — nothing in the query path is assay-specific |
| GEO sample classification | **7 modalities** — `single-cell`, `single-nucleus`, `scatac`, `spatial`, `bulk`, `atac`, `other` |
| Modality gate (`--modality`) | **`sc-rna` · `sc-atac` · `spatial` · `bulk` · `all`** |
| Ontology harmonization | **Any** — UBERON/MONDO/CL/EFO terms don't depend on assay |
| Knowledge graph | **Any** |
| `.h5ad` assembly | **scRNA-seq only** — expects 10x-style count matrices |
| QC | **scRNA-seq only** — `min_genes` / `max_genes` / `max_pct_mito` (`MT-` prefix) |
| Processing | **scRNA-seq only** — HVG → PCA → neighbors → Leiden → UMAP |

Discovery, classification, and curation already work for scATAC, spatial, and bulk **today** —
`--modality spatial` returns correctly classified, harmonized samples. What stops at scRNA-seq
is the assembly-and-processing tail.

Two further limits worth stating plainly:

- **No cross-study integration.** Each GEO series is processed **independently** into its own
  `.h5ad`. There is no batch correction, no label transfer, no merged reference object. Step [5]
  merges the *samples within one series*; it does not merge studies. Building a true integrated
  **atlas** requires that, and it is a milestone — not a current feature.
- **Study-level metadata harmonization.** Organism, disease, tissue, and assay are harmonized
  from abstracts and text-mined annotations. **Cell-type-level** harmonization needs each
  dataset's actual `obs`/supplement — that path exists but is far less exercised.

## Roadmap

Discovery and harmonization are already done for every modality below. Each row is the
**processing tail** that's missing — not a from-scratch build.

| Modality | Already there | What it needs |
|----------|---------------|---------------|
| **scATAC-seq** | classified as `scatac`; `--modality sc-atac` selects it | peak × cell matrix assembler; ATAC QC (TSS enrichment, fragments-in-peaks) in place of genes/mito; LSI in place of PCA |
| **Spatial** | classified as `spatial` (Visium checked before transcriptomic) | spot coordinates → `obsm['spatial']`; image handling; spot-level rather than cell-level QC |
| **Bulk RNA-seq** | classified as `bulk` | sample × gene assembly; skip the cell-level QC path entirely; differential expression in place of clustering |

Independent of modality:

| Next | Why it matters |
|------|----------------|
| Cross-study integration (scVI / Harmony) | The point of harmonizing metadata is combining studies; that payoff is currently unrealized |
| Cell-type-level harmonization from `obs` | Study-level terms don't let you ask "show me all Kupffer cells across studies" |
| Apply `doublet_removal` + `batch_correction` | Close the gap between what the QC file records and what actually runs |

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

| Directory | What it does | Modality |
|-----------|--------------|----------|
| [`publication_agent/`](publication_agent) | Paper search, modality classification, metadata extraction, curation UI (`server.py`) | any |
| [`harmonization_agent/`](harmonization_agent) | The three-tier harmonizer + accuracy scorer + 78 tests | any |
| [`graph_store/`](graph_store) | Backend-agnostic KG store (SQLite default, Neo4j optional) | any |
| [`knowledge_graph/`](knowledge_graph) | KG seeding + ontology lineage traversal (`ancestors`/`descendants`) | any |
| [`atlas_pipeline/`](atlas_pipeline) | GEO download → `.h5ad` assembly → QC → Leiden/UMAP processing | scRNA-seq |

> `atlas_pipeline/` is named for where it's headed, not what it does today — see **Scope**.
> It currently builds one processed scRNA-seq dataset per study.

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
