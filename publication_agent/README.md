# Publication harmonization agent

Turns a **user request** into harmonized, ontology-grounded study metadata:

```
"Parkinson's disease single cell" ─▶ SEARCH (Europe PMC)  ─▶ top-N papers
                                   ─▶ PARSE  (EPMC annotations + NCBI ELink)
                                        organism→NCBITaxon · disease · datasets(GEO) · assay/tissue
                                   ─▶ HARMONIZE (resolver → OLS → DeepSeek)  → CURIEs + confidence
                                   ─▶ OUTPUT  console + JSON + (optional) KG
```

Reuses `../harmonization_agent` (the resolver/OLS/LLM tiers + `.env` key) and `../graph_store`
(the KG). All data sources are free public APIs — **Europe PMC** (search + text-mined
annotations), **NCBI E-utilities** (ELink → GEO datasets), **EBI OLS** (ontology terms).

## Run

```powershell
py publication_agent.py "Parkinson's disease single cell RNA-seq" --n 5
py publication_agent.py "COVID-19 lung single-nucleus" --n 8 --out covid.json --write-kg
py publication_agent.py "liver atlas scRNA-seq" --n 5 --mock          # no LLM call
```

Flags: `--n N` (papers) · `--out file.json` · `--write-kg` (builds
`publications_harmonized.sqlite` = Publication→REPORTS→Dataset + Publication→MENTIONS→OntologyTerm)
· `--mock` (no API call). The LLM tier is chosen from `.env` (DeepSeek if `DEEPSEEK_API_KEY`
is set, else Gemini, else resolver+OLS only) — same key/config as the harmonization agent.

## What it extracts & harmonizes (study level)
- **organism** → NCBITaxon (directly from Europe PMC organism annotations)
- **disease** → MONDO (Europe PMC disease annotations / the request), via the harmonizer
- **tissue** → UBERON (keyword scan of title+abstract), via the harmonizer
- **assay** → EFO (10x / Smart-seq / single-nucleus / scRNA keyword scan), via the harmonizer
- **datasets** → GEO GSE accessions (NCBI ELink `pubmed→gds`, + EPMC accession annotations)

Each harmonized term carries `term_id`, `label`, `method`, `confidence`, and a `review` flag
(low-confidence → human review), just like the harmonization agent.

## Modality classification (assay-agnostic)

`geo_metadata_agent.classify_modality()` labels every GEO sample as one of
`single-cell` · `single-nucleus` · `scatac` · `spatial` · `bulk` · `atac` · `other`, and
`--modality` selects groups from them:

```
sc-rna   -> single-cell, single-nucleus      spatial -> spatial
sc-atac  -> scatac                           bulk    -> bulk, atac
all      -> everything (gate disabled)
```

Nothing in search, classification, or harmonization assumes single-cell RNA-seq — those stages
work for every modality above today. The scRNA-seq limit lives downstream, in `.h5ad` assembly
and processing (see the root README's **Scope**).

## Scope & next step
This harmonizes **study-level** metadata straight from abstracts + text-mined annotations.
**Cell-type-level** harmonization needs each dataset's actual `obs`/supplement (author cell
labels): the natural next step is `datasets → download h5ad → harmonize obs cell types`. This
agent produces the `Publication → Dataset` provenance that feeds it.

Tip: `--mock` picks the top *lexical* OLS hit (so it may mislabel e.g. `Parkinson's` to a
variant and flag it for review). **Real DeepSeek** reads the candidate list and disambiguates
(e.g. → `MONDO:0005180` Parkinson disease) with higher confidence — that's the point of the LLM tier.
