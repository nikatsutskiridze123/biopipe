"""
SemanticIndex — a local vector index over a paper corpus, for semantic RETRIEVAL.

This adds semantic RETRIEVAL (find papers keyword search never returned) on top of the
semantic RE-SCORING already in publication_agent (which only re-ranks papers keyword search
DID return). Together they form hybrid retrieval:

    keyword (Europe PMC, live)  ∪  semantic (this index)  ->  dedupe  ->  rank_publications

Phase 1 (this file): SQLite storage + brute-force cosine. Stdlib only — vectors are packed
float32 blobs (array module); cosine is publication_agent._cosine. Embeddings come from the
same pluggable endpoint as the re-scoring signal (publication_agent._embed), so it needs
EMBEDDING_BASE_URL + EMBEDDING_API_KEY configured to actually embed anything.

Swap-in later (Phase 3): replace search()'s brute-force loop with sqlite-vec / FAISS, and/or
store the vectors on the KG's Publication nodes. The interface (upsert / search / __len__)
stays the same, so callers don't change.

CLI:  py semantic_index.py --stats [--index path]     # inspect an index
"""
from __future__ import annotations

import os
import sqlite3
import sys
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import publication_agent as pa   # noqa: E402  reuse _embed / _cosine / _embedding_config

SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_vectors (
    pmid        TEXT PRIMARY KEY,
    title       TEXT,
    journal     TEXT,
    year        TEXT,
    doi         TEXT,
    abstract    TEXT,
    citations   INTEGER DEFAULT 0,
    has_data    INTEGER DEFAULT 0,
    open_access INTEGER DEFAULT 0,
    model       TEXT,               -- which embedding model produced vec (consistency guard)
    dim         INTEGER,
    vec         BLOB                 -- packed float32
);
"""


def _doc_text(p):
    """The text we embed for a paper: title + a slice of abstract."""
    return f'{p.get("title", "")}. {(p.get("abstract") or "")[:1000]}'


def _pack(vec):
    return array("f", vec).tobytes()


def _unpack(blob):
    a = array("f")
    a.frombytes(blob)
    return a.tolist()


def _current_model():
    cfg = pa._embedding_config()
    return cfg[2] if cfg else None


class SemanticIndex:
    """Upsert-first vector store keyed by PMID. Papers without a PMID are skipped."""

    def __init__(self, path):
        self.path = str(path)
        self.con = sqlite3.connect(self.path)
        self.con.row_factory = sqlite3.Row
        self.con.executescript(SCHEMA)

    def __len__(self):
        return self.con.execute("SELECT COUNT(*) FROM paper_vectors").fetchone()[0]

    def has(self, pmid):
        return self.con.execute("SELECT 1 FROM paper_vectors WHERE pmid=?",
                                (pmid,)).fetchone() is not None

    def stats(self):
        rows = self.con.execute(
            "SELECT model, COUNT(*) n, MIN(dim) dim FROM paper_vectors GROUP BY model").fetchall()
        return {"count": len(self), "by_model": [(r["model"], r["n"], r["dim"]) for r in rows]}

    def upsert(self, papers, skip_existing=True, batch=None):
        """Embed (title+abstract) and store each paper, in sub-batches so a slow CPU embedder
        doesn't time out on a big list and each batch is committed as progress. Returns the count
        newly embedded (may be partial if a batch fails). No-op (0) if no endpoint / all failed."""
        batch = batch or int(os.environ.get("EMBEDDING_BATCH", "32"))
        todo = [p for p in papers
                if p.get("pmid") and not (skip_existing and self.has(p["pmid"]))]
        if not todo:
            return 0
        model, stored = _current_model(), 0
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            vecs = pa._embed([_doc_text(p) for p in chunk])
            if not vecs:                      # endpoint down / timeout -> keep prior batches, stop
                break
            rows = [(p["pmid"], p.get("title", ""), p.get("journal", ""), str(p.get("year", "")),
                     p.get("doi", ""), p.get("abstract", ""), int(p.get("citations") or 0),
                     1 if p.get("has_data") else 0, 1 if p.get("open_access") else 0,
                     model, len(v), _pack(v))
                    for p, v in zip(chunk, vecs)]
            self.con.executemany(
                """INSERT INTO paper_vectors
                   (pmid,title,journal,year,doi,abstract,citations,has_data,open_access,model,dim,vec)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(pmid) DO UPDATE SET
                     citations=excluded.citations, has_data=excluded.has_data,
                     open_access=excluded.open_access, model=excluded.model,
                     dim=excluded.dim, vec=excluded.vec""", rows)
            self.con.commit()
            stored += len(rows)
        return stored

    def search(self, query, k=25):
        """Embed the query and return the k nearest papers by cosine, as paper dicts (the same
        shape search_publications returns, so they flow through the pipeline unchanged). Empty
        list if the index is empty or no embeddings endpoint is configured."""
        if len(self) == 0:
            return []
        qv = pa._embed([query])
        if not qv:
            return []
        cur, idx_models = _current_model(), [r[0] for r in
                                             self.con.execute("SELECT DISTINCT model FROM paper_vectors")]
        if cur and idx_models and cur not in idx_models:
            print(f"  [warning: index built with {idx_models}, querying with '{cur}' "
                  f"-> similarities may be meaningless; rebuild the index]")
        q = qv[0]
        scored = [(pa._cosine(q, _unpack(r["vec"])), r)
                  for r in self.con.execute("SELECT * FROM paper_vectors")]
        scored.sort(key=lambda t: -t[0])
        out = []
        for sim, r in scored[:k]:
            out.append({"pmid": r["pmid"], "title": r["title"], "journal": r["journal"],
                        "year": r["year"], "doi": r["doi"], "abstract": r["abstract"],
                        "citations": r["citations"], "has_data": bool(r["has_data"]),
                        "open_access": bool(r["open_access"]), "_semantic_sim": round(sim, 4)})
        return out

    def close(self):
        self.con.commit()
        self.con.close()


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    path = argv[argv.index("--index") + 1] if "--index" in argv else str(
        Path(__file__).resolve().parent / "semantic_index.sqlite")
    idx = SemanticIndex(path)
    st = idx.stats()
    print(f"index: {path}")
    print(f"  papers: {st['count']}")
    for model, n, dim in st["by_model"]:
        print(f"    {n:>6} embedded with model={model or '(unknown)'} dim={dim}")
    idx.close()


if __name__ == "__main__":
    main()
