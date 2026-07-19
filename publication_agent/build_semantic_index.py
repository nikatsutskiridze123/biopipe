"""
build_semantic_index.py — offline ingestion for the semantic-retrieval index (Phase 1).

Fetches papers from Europe PMC for one or more queries and embeds them into a local
SemanticIndex, giving semantic retrieval a corpus to search. Run it periodically to refresh
(new papers get added; existing PMIDs are skipped unless their metadata changed).

Needs an embeddings endpoint configured (EMBEDDING_BASE_URL + EMBEDDING_API_KEY, see
publication_agent._embedding_config); without one, nothing is embedded and it says so.

Run:
    py build_semantic_index.py --query "single cell RNA-seq liver" --n 300
    py build_semantic_index.py --query "single cell" --query "spatial transcriptomics" --n 500
    py build_semantic_index.py --stats                    # just show what's indexed
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "harmonization_agent"))
import harmonize_agent as ha          # noqa: E402  (.env loader, _arg)
import publication_agent as pa        # noqa: E402  (search_publications, _embedding_config)
from semantic_index import SemanticIndex   # noqa: E402

DEFAULT_INDEX = HERE / "semantic_index.sqlite"


def collect_queries(argv):
    """Every `--query X` on the command line (repeatable)."""
    return [argv[i + 1] for i, a in enumerate(argv) if a == "--query" and i + 1 < len(argv)]


def main():
    ha.load_env_file()
    index_path = ha._arg("--index", str(DEFAULT_INDEX))
    idx = SemanticIndex(index_path)

    if "--stats" in sys.argv:
        st = idx.stats()
        print(f"index: {index_path}\n  papers: {st['count']}")
        for model, n, dim in st["by_model"]:
            print(f"    {n:>6} embedded with model={model or '(unknown)'} dim={dim}")
        idx.close()
        return

    queries = collect_queries(sys.argv)
    if not queries:
        print('usage: py build_semantic_index.py --query "<q>" [--query "<q2>" ...] [--n 300] [--index path]')
        print('       py build_semantic_index.py --stats')
        idx.close()
        return

    if not pa._embedding_config():
        print("No embeddings endpoint configured — set EMBEDDING_BASE_URL + EMBEDDING_API_KEY")
        print("(or OPENAI_API_KEY) in the .env. Nothing embedded.")
        idx.close()
        return

    n = int(ha._arg("--n", "300"))
    print(f"Building semantic index -> {index_path}  (start: {len(idx)} papers)\n")
    total_new = 0
    for q in queries:
        papers = pa.search_publications(q, n)
        new = idx.upsert(papers)
        total_new += new
        print(f'  "{q}": fetched {len(papers)}, embedded {new} new')
    print(f"\nDone. +{total_new} new; index now holds {len(idx)} papers.")
    idx.close()


if __name__ == "__main__":
    main()
