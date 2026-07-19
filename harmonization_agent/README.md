# Metadata harmonization agent

Harmonizes **unseen** dataset metadata to ontology terms, grounded on the unified
knowledge graph, in three tiers with a human-in-the-loop gate.

**Assay-agnostic.** It maps free-text `cell_type` / `disease` / `tissue` / `assay` labels to
UBERON / MONDO / CL / EFO / PATO regardless of modality — nothing here assumes single-cell
RNA-seq, so scATAC, spatial, and bulk metadata harmonize through the same path.

```
raw label ──▶ 1. LOCAL RESOLVER  exact / token-subset / fuzzy vs KG terms   (cheap, auto-commit ≥0.90)
          ──▶ 2. OLS RETRIEVAL   search cl/mondo/uberon/efo for candidates    (reaches terms not in the graph)
          ──▶ 3. LLM DISAMBIG.   DeepSeek (default) / Gemini picks the best   (from the candidate list)
          ──▶ 4. WRITE-BACK      :Mapping node (status=suggested); <0.85 → human review
```

## Setup

```powershell
copy .env.example .env      # then edit .env and paste your key
```
`.env` (pick one provider):
```
DEEPSEEK_API_KEY=sk-...        # primary (OpenAI-compatible)
DEEPSEEK_MODEL=deepseek-chat   # or deepseek-reasoner
# GEMINI_API_KEY=...           # used only if no DeepSeek key
```

## Run (bigger data → CSV out)

```powershell
py harmonize_agent.py --input labels.csv --output harmonized.csv      # CSV in -> CSV out
py harmonize_agent.py --input labels.csv --mock                        # free token ESTIMATE, no API call
py harmonize_agent.py --input labels.csv --limit 500                   # cost-controlled test on a subset
```

Flags: `--input <csv>` (rows of `field,value`; field ∈ cell_type/disease/tissue/assay;
single column defaults to cell_type) · `--output <csv>` (default `harmonized.csv`) ·
`--limit N` · `--cache <json>` (default `harmonize_cache.json`; `--no-cache` to disable) ·
`--mock` (no API call). Output CSV columns:
`field, raw_value, term_id, term_label, method, confidence, needs_review, reasoning`.

**Scales by de-duplication.** Each **distinct** label is resolved once and cached, then
mapped back to every input row. Real metadata repeats labels heavily, so cost is tiny:

```
Wrote 30,000 rows -> harmonized.csv
  43 distinct labels: 0 from cache, 43 newly resolved
  10 by resolver (0 tokens) | 33 need review | ...
Token usage: total 7,268  (220/call over 33 LLM calls)   # 30k rows ≈ 7k tokens
```

The `harmonize_cache.json` persists across runs — so re-runs (and crash recovery) cost
**0 tokens** for anything already resolved. Only labels the resolver can't handle ever
hit the LLM, so the bigger your KG grows, the cheaper harmonization gets. Real runs
report exact tokens from the provider `usage` field (DeepSeek also reports prompt-cache
hits, billed cheaper); `--mock` gives a free `chars/4` estimate first.

Output → `harmonized.sqlite` (a copy of the KG with the agent's `:Mapping` nodes added,
`status="suggested"`), exportable to Neo4j via `../graph_store/export_to_cypher.py`.

## Provider

- **DeepSeek** (default): OpenAI-compatible `POST https://api.deepseek.com/chat/completions`,
  model `deepseek-chat`, `response_format: json_object`, temperature 0. No SDK — stdlib `urllib`.
- **Gemini** (fallback): used only if `DEEPSEEK_API_KEY` is unset and `GEMINI_API_KEY` is set.
- Both share throttle (`LLM_MIN_INTERVAL`, default 1 s) + retry/backoff on 429/500/503
  (`LLM_MAX_RETRIES`, default 4). On persistent failure the agent falls back to the top
  OLS candidate labelled `ols-fallback` (flagged for review) — never blocks.

## Why three tiers (the `SARS-CoV-2` lesson)

- The **resolver** cheaply nails easy cases (`T-cell`→`CL:0000084`) — no LLM needed.
- **OLS** lets the agent reach terms the graph has never seen (`Kupffer cells`→`CL:0000091`).
- The **LLM** is needed for **disambiguation**: the top lexical OLS hit for
  `"SARS-CoV-2 infection"` is `MONDO:0100233` *long COVID-19* — wrong. Given both
  candidates, the model picks `MONDO:0100096` COVID-19. Lexical search alone isn't enough.
- **Everything LLM-suggested is flagged for review** (`conf < 0.85`) and is **not**
  auto-committed. Only high-confidence resolver hits commit automatically.

## Safety

The API key is read from the environment (`.env` or a real env var) — never written to
code, never printed. Only metadata strings + candidate ontology terms are sent to the
API (never raw expression data). RAG-grounding (the model must pick from the supplied
candidate list) prevents hallucinated ontology ids.
