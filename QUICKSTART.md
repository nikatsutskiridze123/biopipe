# Running the pipeline, the curation UI, and the atlas build

Two halves:

- **Part A — the curation & QC UI** (`publication_agent/server.py`): search → pick papers →
  harmonize metadata → **correct mappings** → **set / propose / save the QC plan**. Runs
  anywhere with Python + a DeepSeek key. Writes `pipeline_out/<pmid>_qc.json`.
- **Part B — the atlas build** (`atlas_pipeline/`): download GEO → build `.h5ad` →
  **apply the QC plan** (`qc.py`) → attach metadata. This is where the local **gpt-oss** model
  runs (via Ollama), so run it on a machine that has gpt-oss.

The hand-off between them is a **file**: the `<pmid>_qc.json` the UI writes is what `qc.py`
consumes. No live cross-machine trigger — copy the file over, or keep both on one machine.

---

## 0. Prerequisites

```bash
python3 --version            # 3.11+

# --- DeepSeek key (cloud reasoning: search, metadata, QC-propose) ---
cp .env.example .env
#   then edit .env and set:  DEEPSEEK_API_KEY=sk-...

# --- gpt-oss local model (Part B only) via Ollama ---
brew install ollama          # or https://ollama.com/download
ollama serve &               # OpenAI-compatible server on :11434
ollama pull gpt-oss:20b

# --- Scientific stack. Needed for Part B, and for Part C's in-UI build button
#     (install into the SAME python that runs the UI): ---
python3 -m pip install anndata scanpy scipy numpy matplotlib leidenalg umap-learn
python3 -m pip install truststore     # only if behind a corporate TLS proxy (macOS Keychain)
```

`atlas_pipeline/llm.py` routing (defaults shown; override in `.env`):

```
role="reasoning" -> DeepSeek   DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL=https://api.deepseek.com, DEEPSEEK_MODEL=deepseek-chat
role="local"     -> gpt-oss    OLLAMA_BASE_URL=http://localhost:11434/v1, OLLAMA_MODEL=gpt-oss:20b
```

> On Windows, use the `py` launcher instead of `python3`.

---

## Part A — the curation & QC UI

```bash
cd publication_agent
python3 -X utf8 server.py            # opens http://127.0.0.1:8765
```

In the browser:

1. Type a query (e.g. `human liver cirrhosis single cell`), pick modality / organism /
   ranking-weights under **Advanced**, then **Search**.
2. Tick the paper(s), **Run pipeline on selected**.
3. Per paper you get:
   - **metadata** — flagged cells are editable; a fix writes back to the knowledge graph.
   - **QC & processing** — the plan extracted from the paper's methods. **Edit / override** it,
     or if the authors under-reported, click **Propose defaults (DeepSeek)**. Then **Save QC** →
     `pipeline_out/<pmid>_qc.json`.

The QC file schema (nulls = "not set", applied as no-ops downstream):

```json
{ "cell_filters": {"min_genes": 200, "max_genes": 6000, "max_pct_mito": 10.0, "min_cells": 3},
  "doublet_removal": "scrublet", "normalization": "log1p CP10k",
  "clustering": {"method": "leiden", "resolution": 1.0}, "batch_correction": "harmony" }
```

---

## Part B — build the atlas and apply the QC plan

Make sure `ollama serve` is running and `gpt-oss:20b` is pulled.

```bash
cd atlas_pipeline

# [1]+[2] download GEO and assemble the .h5ad (gpt-oss handles ambiguous file grouping)
python3 run_atlas.py --query "human liver cirrhosis single-cell RNA-seq" --n 1 --organism "Homo sapiens"
#   -> data/<GSE>/<GSE>.h5ad

# [2.5] apply YOUR qc file to the built .h5ad (deterministic filters + QC plots)
python3 qc.py \
    --h5ad data/<GSE>/<GSE>.h5ad \
    --qc   ../publication_agent/pipeline_out/<pmid>_qc.json \
    --plots
#   -> data/<GSE>/<GSE>.qc.h5ad  +  <GSE>.qc_summary.json  +  qc_violin.png / qc_scatter.png
```

`qc.py` applies **exactly** what's in the QC file — `min_genes` / `max_genes` / `max_pct_mito`
filter cells, `min_cells` filters genes, and a `log1p`/`CP`-style `normalization` value triggers
`normalize_total` + `log1p`. Null fields are skipped. Sanity-check the logic with no sci stack:

```bash
python3 qc.py --selftest
```

---

## Part C — one-click "Build & process → UMAP" from the UI

If the UI runs on the machine that has scanpy + Ollama, each paper gets a **Build & process**
panel: pick the GSE, a cell cap, an optional gene, and which plots you want — including
**UMAP colored by metadata** (disease / tissue / cell type / sex / sample), not just clusters.

Click **Build & process** and the server shells out to `atlas_pipeline/process.py`, which
downloads → builds the `.h5ad` → **attaches harmonized metadata to `obs` (overlaying your saved
corrections from `<pmid>_<gse>_metadata.csv`)** → applies your `<pmid>_qc.json` → HVG → PCA →
neighbors → Leiden → UMAP, streaming each finished plot back into the page.

So after you fix a mapping in the metadata table, **that corrected value is what colors the
UMAP**. A **Cancel** button stops the in-flight search / run / build. On a machine without
scanpy the button returns a clear "run on the build machine" message instead of failing.

Equivalent from the CLI:

```bash
cd atlas_pipeline
python3 process.py --gse <GSE> --qc ../publication_agent/pipeline_out/<pmid>_qc.json \
    --plots umap_cluster,umap_sample,qc_violin --max-cells 20000
python3 process.py --selftest        # pure-logic checks, no sci stack needed
```

## Notes & honest limits

- **Deterministic QC.** Thresholds come straight from the QC file — gpt-oss is used for
  *mechanical* build decisions (file grouping), not for choosing thresholds. "Process the same
  way as the QC file" is literal.
- **DeepSeek vs gpt-oss.** Search / metadata / QC-propose use DeepSeek (cloud); the build's
  local steps use gpt-oss (Ollama). Both are OpenAI-compatible; routing is a base-url swap.
- **Cross-machine.** Part A and Part B talk via the `<pmid>_qc.json` file only.
- **Doublet removal / clustering / batch correction** are recorded in the QC file and summary
  but left to the downstream analysis step; `qc.py` applies cell/gene filters + normalization.
