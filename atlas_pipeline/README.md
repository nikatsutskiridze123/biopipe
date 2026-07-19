# atlas_pipeline — end-to-end GEO → h5ad → annotated dataset

The orchestrated front end that feeds the existing metadata/KG agents.

> **Scope.** Each GEO series is processed **independently** into its own `.h5ad`. Studies are
> never merged, and no batch correction or label transfer runs — so this produces annotated
> per-study datasets, not an integrated atlas. The directory is named for where it's headed.

```
[1] geo_download    search a relevant, ASSEMBLABLE scRNA GSE → download raw supplement
[2] build_h5ad      assemble raw files → AnnData (.h5ad)
[3] attach_metadata harmonize GEO metadata → CELLxGENE-style obs (reuses harmonization + KG)
```

### Whole pipeline from a specification (N studies, each built separately) — `run_atlas.py`

Search a free-text spec, let DeepSeek pick the N most relevant *assemblable* studies,
and run all three stages on each. One study failing is skipped; the rest still build.
`--n 3` yields three independent `.h5ad` files, not one combined object.

```bash
python3 run_atlas.py --query "human liver fibrosis single-cell RNA-seq" --n 3 --dry-run   # preview the picks
python3 run_atlas.py --query "human liver fibrosis single-cell RNA-seq" --n 3 --organism "Homo sapiens"
```

Produces `data/<GSE>/<GSE>.annotated.h5ad` for each study, plus an end-of-run summary.

### One study at a time

```bash
python3 geo_download.py   --gse GSE136103     # -> data/GSE136103/ + manifest.json
python3 build_h5ad.py     --gse GSE136103     # -> data/GSE136103/GSE136103.h5ad
python3 attach_metadata.py --gse GSE136103    # -> data/GSE136103/GSE136103.annotated.h5ad
```

## Model routing (`llm.py`)

One OpenAI-compatible client, two roles — routing is a `base_url` + model swap:

| role | model | endpoint | used by |
|------|-------|----------|---------|
| `reasoning` | DeepSeek | `https://api.deepseek.com` | dataset relevance, metadata extraction |
| `local` | gpt-oss-20b | Ollama `http://localhost:11434/v1` | assembly decisions (stage 2) |

No key / Ollama down → `chat()` returns `None` and callers fall back to a
deterministic path, so every stage stays runnable offline with `--mock`.

## Stage 1 — `geo_download.py`

Only accepts a series whose **supplementary files already contain a count matrix**
(10x MTX, CellRanger `.h5`, tabular counts, a RAW tar, or an author `.h5ad`).
SRA-only series (FASTQ needing alignment) are flagged and skipped — stage 2 is never
handed something it can't build. DeepSeek picks the most relevant assemblable series;
format is re-checked against the real supplement filenames before download.

```bash
py geo_download.py --query "human liver cirrhosis single-cell" --dry-run   # search+classify, no download
py geo_download.py --gse GSE136103                                          # fetch a specific series
py geo_download.py --query "..." --mock                                     # no LLM (deterministic pick)
py geo_download.py --query "..." --write-kg                                 # + Dataset node in the KG
```

Output per series: `data/<GSE>/` with the downloaded matrix files and a
`manifest.json` (chosen series, detected format, extracted metadata, file list) —
the input contract for stage 2.

## Stage 2 — `build_h5ad.py`

Untars the RAW supplement, re-detects the real layout, groups files into per-sample
matrices (deterministic; gpt-oss-20b `role="local"` only as an ambiguous-grouping
fallback), reads each with a scanpy-free `mmread` path (transposes genes×cells →
cells×genes, Ensembl IDs as `var` index per CELLxGENE), and `anndata.concat`s them
into `data/<GSE>/<GSE>.h5ad`. Needs the `requirements.txt` stack.

**Mixed-modality studies:** many GEO series bundle bulk + single-cell in one RAW tar.
Stage 2 keeps only single-cell GSMs (via `geo_metadata_agent`'s modality classifier);
`--modality all` disables the gate. File grouping is keyed by **GSM** and matches role
tokens (`matrix`/`barcodes`/`features`) anywhere in the name, so non-canonical layouts
like `GSM…_matrix_Patient1.mtx.gz` are handled, not just `matrix.mtx.gz`.

## Stage 3 — `attach_metadata.py`

Harmonizes the series' GEO sample characteristics (tissue / disease / sex / assay /
organism) to ontology CURIEs via **DeepSeek** (`role="reasoning"`), grounded on the KG,
then writes them onto `obs` as paired columns — `<field>` (label), `<field>_ontology_term_id`
(CURIE), `author_<field>` (raw), plus `_confidence` / `_needs_review`. Sample fields
broadcast by GSM; per-cell author cell types harmonized individually with
`--author-celltype-col`. Output: `data/<GSE>/<GSE>.annotated.h5ad`. Reuses
`geo_metadata_agent` + `harmonize_agent` verbatim.

> Verified test target: **GSE136103** (Ramachandran et al., human liver cirrhosis;
> RAW tar of 10x MTX). Use `py geo_download.py --gse GSE136103` for the smoke run.
