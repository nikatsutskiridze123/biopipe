"""
Export a KG SQLite DB to a Neo4j .cypher seed file.

Reads any KG SQLite database through GraphStore and emits idiomatic Neo4j MERGE
statements (with :Entity base label + role + facet labels, exactly as
Neo4jBackend would create them). Load the output in Neo4j Browser / cypher-shell:

    py export_to_cypher.py ../knowledge_graph/knowledge_graph.sqlite > kg.cypher
    # then in Neo4j:  :source pub_kg.cypher     (Browser)   or
    #   cypher-shell -u neo4j -p <pw> -f pub_kg.cypher
"""

from __future__ import annotations

import sys
from pathlib import Path

# Cypher/data may contain non-cp1252 characters; force UTF-8 stdout on Windows.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:  # pragma: no cover - very old Python
    pass

sys.path.insert(0, str(Path(__file__).parent))
from graph_store import Neo4jBackend, open_store  # reuse label maps + readers


def cy_str(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, (int, float)):
        return repr(v)
    return "'" + str(v).replace("\\", "\\\\").replace("'", "\\'") + "'"


def labels_for(kind: str, field: str | None) -> str:
    labels = ["Entity", Neo4jBackend.KIND_LABEL.get(kind, "Entity")]
    if kind == "term" and field in Neo4jBackend.FIELD_LABEL:
        labels.append(Neo4jBackend.FIELD_LABEL[field])
    return ":".join(dict.fromkeys(labels))


def main(db_path: str) -> None:
    store = open_store({"backend": "sqlite", "path": db_path})
    out = []
    out.append("// --- constraints (run once) ---")
    out.append("CREATE CONSTRAINT entity_id IF NOT EXISTS "
               "FOR (n:Entity) REQUIRE n.node_id IS UNIQUE;\n")

    out.append("// --- nodes ---")
    for r in store.query("SELECT node_id, kind, field, label FROM nodes ORDER BY kind, node_id"):
        lbls = labels_for(r["kind"], r["field"])
        props = f"node_id:{cy_str(r['node_id'])}, label:{cy_str(r['label'])}, kind:{cy_str(r['kind'])}"
        if r["field"]:
            props += f", field:{cy_str(r['field'])}"
        out.append(f"MERGE (n:{lbls} {{node_id:{cy_str(r['node_id'])}}}) SET n += {{{props}}};")

    out.append("\n// --- relationships ---")
    # column-tolerant: pull provenance columns that exist in either demo schema
    cols = {c["name"] for c in store.query("PRAGMA table_info(edges)")}
    sel = ", ".join(["src", "dst", "rel"] + [c for c in ("source", "confidence", "evidence") if c in cols])
    for r in store.query(f"SELECT {sel} FROM edges ORDER BY rel, src"):
        rel = r["rel"].upper()
        eprops = []
        for k in ("source", "confidence", "evidence"):
            if k in r and r[k] is not None:
                eprops.append(f"{k}:{cy_str(r[k])}")
        pstr = f" {{{', '.join(eprops)}}}" if eprops else ""
        out.append(
            f"MATCH (a:Entity {{node_id:{cy_str(r['src'])}}}), "
            f"(b:Entity {{node_id:{cy_str(r['dst'])}}}) "
            f"MERGE (a)-[r:{rel}{pstr}]->(b);"
        )
    store.close()
    print("\n".join(out))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(f"usage: py {Path(__file__).name} <kg.sqlite> > out.cypher")
    main(sys.argv[1])
