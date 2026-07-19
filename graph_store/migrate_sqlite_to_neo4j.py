"""
Migrate the existing SQLite KG (nodes/edges/synonyms) into a local Neo4j.

Streams every row through the SAME GraphStore.add_node / add_edge path the app
uses, so migration and live ingestion share one code path (no drift). Idempotent:
MERGE means re-running is safe and converges. Synonyms become a `synonyms` list
property on the OntologyTerm node (kept queryable without extra node types).

Usage (Windows PowerShell):
    pip install neo4j
    py migrate_sqlite_to_neo4j.py `
        --sqlite ../knowledge_graph/knowledge_graph.sqlite `
        --uri bolt://localhost:7687 --user neo4j --password <pw>

Dry-run against SQLite only (no Neo4j needed), prints what WOULD be written:
    py migrate_sqlite_to_neo4j.py --sqlite ../knowledge_graph/knowledge_graph.sqlite --dry-run
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from graph_store import Edge, Node, Neo4jBackend


def _cols(con, table):
    return [r[1] for r in con.execute(f"PRAGMA table_info({table})")]


def read_nodes(con) -> list[Node]:
    cols = _cols(con, "nodes")
    has_props = "props" in cols        # pub demo yes; metadata demo has 'ontology' instead
    out = []
    for r in con.execute("SELECT * FROM nodes").fetchall():
        row = dict(zip(cols, r))
        props = {}
        if has_props and row.get("props"):
            props = json.loads(row["props"])
        # metadata demo stored the ontology namespace in an 'ontology' column
        if row.get("ontology"):
            props["ontology"] = row["ontology"]
        out.append(Node(
            node_id=row["node_id"], kind=row["kind"], label=row["label"],
            field=row.get("field"), props=props,
        ))
    return out


def read_edges(con) -> list[Edge]:
    cols = _cols(con, "edges")
    out = []
    for r in con.execute("SELECT * FROM edges").fetchall():
        row = dict(zip(cols, r))
        props = {}
        if row.get("props"):
            props = json.loads(row["props"])
        # promote the various provenance columns from BOTH demos into edge props
        for k in ("source", "confidence", "evidence", "method", "curator"):
            if row.get(k) is not None:
                props[k] = row[k]
        props.setdefault("source", props.get("method") or "legacy")
        out.append(Edge(row["src"], row["dst"], row["rel"], props))
    return out


def read_synonyms(con) -> dict[str, list[str]]:
    if not con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='synonyms'"
    ).fetchone():
        return {}
    syn: dict[str, list[str]] = {}
    for term_id, s in con.execute("SELECT term_id, synonym FROM synonyms"):
        syn.setdefault(term_id, []).append(s)
    return syn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sqlite", required=True)
    ap.add_argument("--uri", default="bolt://localhost:7687")
    ap.add_argument("--user", default="neo4j")
    ap.add_argument("--password", default="neo4j")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    con = sqlite3.connect(args.sqlite)
    nodes = read_nodes(con)
    edges = read_edges(con)
    syns = read_synonyms(con)
    # fold synonyms onto their term node as a list property
    by_id = {n.node_id: n for n in nodes}
    for tid, slist in syns.items():
        if tid in by_id:
            by_id[tid].props["synonyms"] = slist

    print(f"Read {len(nodes)} nodes, {len(edges)} edges, "
          f"{sum(len(v) for v in syns.values())} synonyms from {args.sqlite}")

    if args.dry_run:
        kinds: dict[str, int] = {}
        for n in nodes:
            kinds[n.kind] = kinds.get(n.kind, 0) + 1
        rels: dict[str, int] = {}
        for e in edges:
            rels[e.rel] = rels.get(e.rel, 0) + 1
        print("  node kinds:", kinds)
        print("  edge rels: ", rels)
        print("  (dry-run: nothing written to Neo4j)")
        return

    store = Neo4jBackend(uri=args.uri, auth=(args.user, args.password))
    store.init_schema()
    store.add_nodes(nodes)   # MERGE — dedupes across both graphs on node_id
    store.add_edges(edges)   # MERGE on (src,dst,rel,source) — keeps multi-source
    store.close()
    print("Migration complete (idempotent — safe to re-run).")


if __name__ == "__main__":
    main()
