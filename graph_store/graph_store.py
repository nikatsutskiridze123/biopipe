"""
GraphStore — the store abstraction for the Single-Cell Atlas Builder KG.

One interface, two backends:
  * SqliteBackend  — wraps the nodes/edges/synonyms tables directly, so every
    producer (harmonization_agent, publication_agent) writes through one schema.
    Traversal still via networkx if desired.
  * Neo4jBackend   — same interface over the neo4j Bolt driver against a LOCAL
    Neo4j (Desktop or Community on Windows), Cypher under the hood.

The app codes to GraphStore only; you swap backends by config. Node/edge shapes
are the union of what both demos already emit, so nothing is lost in migration:

    node:  node_id, kind, label, field?, props(dict)
    edge:  src, dst, rel, props(dict)   # props carries source/confidence/
                                        # evidence/method/curator — provenance

Uniqueness / dedup rule (both backends): a node is keyed by node_id (an ontology
CURIE like CL:0000084, or PMID:*, NCBIGene:*, GEO:*, venue:*, atlas:*). Same
biology from two graphs collapses to ONE node because both use the ontology ID.
An edge is keyed by (src, dst, rel, source) so the SAME assertion from two
sources (CellMarker2 vs PanglaoDB) is kept as two provenance-bearing edges.
"""

from __future__ import annotations

import json
import sqlite3
from abc import ABC, abstractmethod
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional


# --------------------------------------------------------------------- records
@dataclass(frozen=True)
class Node:
    node_id: str
    kind: str                       # publication|dataset|gene|term|venue|author|atlas
    label: str
    field: Optional[str] = None     # cell_type|tissue|disease|assay|organism (terms only)
    props: dict[str, Any] = dc_field(default_factory=dict)


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    rel: str                        # produced|mentions|reports_marker|marker_of|...
    props: dict[str, Any] = dc_field(default_factory=dict)  # source/confidence/evidence/...


# --------------------------------------------------------------- the interface
class GraphStore(ABC):
    """Backend-agnostic property-graph store. Upsert-first, provenance-aware."""

    # ---- writes (idempotent: safe to replay ingestion) --------------------
    @abstractmethod
    def add_node(self, node: Node) -> None: ...

    @abstractmethod
    def add_edge(self, edge: Edge) -> None: ...

    def upsert_node(self, node: Node) -> None:
        """Insert or merge on node_id; later props win (shallow-merge)."""
        self.add_node(node)

    def upsert_edge(self, edge: Edge) -> None:
        """Insert or merge on (src, dst, rel, source)."""
        self.add_edge(edge)

    def add_nodes(self, nodes: Iterable[Node]) -> None:
        for n in nodes:
            self.upsert_node(n)

    def add_edges(self, edges: Iterable[Edge]) -> None:
        for e in edges:
            self.upsert_edge(e)

    # ---- reads ------------------------------------------------------------
    @abstractmethod
    def get_node(self, node_id: str) -> Optional[Node]: ...

    @abstractmethod
    def neighbors(
        self, node_id: str, rel: Optional[str] = None, direction: str = "out"
    ) -> list[tuple[Edge, Node]]:
        """Adjacent (edge, node) pairs. direction: out|in|both."""

    @abstractmethod
    def query(self, statement: str, **params: Any) -> list[dict[str, Any]]:
        """Backend-native query.
        Neo4jBackend: `statement` is Cypher.
        SqliteBackend: `statement` is SQL over the nodes/edges/synonyms tables.
        High-level app code should prefer the typed helpers over raw query()."""

    # ---- lineage --------------------------------------------------------
    def ancestors(
        self,
        node_id: str,
        rels: Iterable[str] = ("is_a", "part_of"),
        max_depth: Optional[int] = None,
    ) -> set[str]:
        """Ancestor CURIEs reachable from `node_id` by walking OUTGOING is_a/part_of edges —
        the lineage-UP mirror of build_graph.descendants(), which walks direction='in'. The
        start node is excluded; `max_depth` bounds the hops (None = unbounded).

        Backend-agnostic: implemented purely on top of neighbors(), so SqliteBackend and
        Neo4jBackend expose identical lineage. Pure graph read (0 network, 0 LLM) and
        sparse-graph safe (an isolated node yields an empty set, never an error)."""
        rels = tuple(rels)
        seen: set[str] = set()
        frontier: list[tuple[str, int]] = [(node_id, 0)]
        while frontier:
            cur, depth = frontier.pop()
            if max_depth is not None and depth >= max_depth:
                continue
            for rel in rels:
                for _edge, nbr in self.neighbors(cur, rel, "out"):
                    if nbr.node_id != node_id and nbr.node_id not in seen:
                        seen.add(nbr.node_id)
                        frontier.append((nbr.node_id, depth + 1))
        return seen

    def close(self) -> None:  # optional override
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ===================================================================== SQLite
class SqliteBackend(GraphStore):
    """Wraps the existing SQLite nodes/edges/synonyms schema.

    Column mapping (superset of both demos; both remain readable):
        nodes(node_id, kind, field, label, props JSON)
        edges(src, dst, rel, source, confidence, evidence, props JSON)
        synonyms(term_id, synonym)

    The metadata demo's edge columns (method, curator) and the pub demo's
    (source, confidence, evidence) all live under edges.props as JSON, with the
    three most-queried provenance columns (source, confidence, evidence)
    promoted to real columns for indexing. Legacy DBs are read as-is."""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS nodes (
        node_id TEXT PRIMARY KEY,
        kind    TEXT NOT NULL,
        field   TEXT,
        label   TEXT NOT NULL,
        props   TEXT
    );
    CREATE TABLE IF NOT EXISTS edges (
        src        TEXT NOT NULL,
        dst        TEXT NOT NULL,
        rel        TEXT NOT NULL,
        source     TEXT NOT NULL DEFAULT '',
        confidence REAL,
        evidence   TEXT,
        props      TEXT,
        PRIMARY KEY (src, dst, rel, source)
    );
    CREATE TABLE IF NOT EXISTS synonyms ( term_id TEXT, synonym TEXT );
    CREATE INDEX IF NOT EXISTS ix_nodes_kind  ON nodes(kind);
    CREATE INDEX IF NOT EXISTS ix_nodes_field ON nodes(field);
    CREATE INDEX IF NOT EXISTS ix_edges_dst_rel ON edges(dst, rel);
    CREATE INDEX IF NOT EXISTS ix_edges_src_rel ON edges(src, rel);
    """

    def __init__(self, path: str | Path):
        self.con = sqlite3.connect(str(path))
        self.con.row_factory = sqlite3.Row
        self.con.executescript(self.SCHEMA)
        self._migrate_synonyms()

    def add_node(self, node: Node) -> None:
        self.con.execute(
            """INSERT INTO nodes(node_id, kind, field, label, props)
               VALUES (?,?,?,?,?)
               ON CONFLICT(node_id) DO UPDATE SET
                 label=excluded.label,
                 field=COALESCE(excluded.field, nodes.field),
                 props=excluded.props""",
            (node.node_id, node.kind, node.field, node.label,
             json.dumps(node.props) if node.props else None),
        )
        self.con.commit()

    def add_edge(self, edge: Edge) -> None:
        p = dict(edge.props)
        self.con.execute(
            """INSERT INTO edges(src, dst, rel, source, confidence, evidence, props)
               VALUES (?,?,?,?,?,?,?)
               ON CONFLICT(src, dst, rel, source) DO UPDATE SET
                 confidence=excluded.confidence,
                 evidence=excluded.evidence,
                 props=excluded.props""",
            (edge.src, edge.dst, edge.rel, p.get("source", ""),
             p.get("confidence"), p.get("evidence"),
             json.dumps(p) if p else None),
        )
        self.con.commit()

    # ---- resolver dictionary (context-scoped synonyms) ----------------------
    @staticmethod
    def _norm_syn(s):
        return " ".join(str(s).strip().lower().split())

    def _migrate_synonyms(self):
        """Grow the legacy synonyms(term_id, synonym) table into a context-scoped resolver
        dictionary: + field, scope, source, confidence. ALTER ADD is safe to re-run."""
        cols = {r[1] for r in self.con.execute("PRAGMA table_info(synonyms)").fetchall()}
        for name, decl in (("field", "TEXT DEFAULT ''"), ("scope", "TEXT DEFAULT ''"),
                           ("source", "TEXT DEFAULT ''"), ("confidence", "REAL"),
                           ("label", "TEXT DEFAULT ''")):
            if name not in cols:
                self.con.execute(f"ALTER TABLE synonyms ADD COLUMN {name} {decl}")
        self.con.execute("CREATE INDEX IF NOT EXISTS ix_syn_lookup ON synonyms(synonym, field)")
        self.con.commit()

    def add_synonym(self, term_id, synonym, field="", scope="", source="", confidence=None, label=""):
        """Upsert a (scoped) alias -> term_id (+ its canonical label, so the dictionary is
        self-describing). De-dupes on (term_id, synonym, field, scope), so a bare 'ad' can map to
        different terms under different scopes without collision."""
        syn = self._norm_syn(synonym)
        field, scope, source, label = field or "", scope or "", source or "", label or ""
        if not (term_id and syn):
            return
        row = self.con.execute(
            "SELECT rowid FROM synonyms WHERE term_id=? AND synonym=? AND field=? AND scope=?",
            (term_id, syn, field, scope)).fetchone()
        if row:
            self.con.execute("UPDATE synonyms SET source=?, confidence=?, label=COALESCE(NULLIF(?,''), label) "
                             "WHERE rowid=?", (source, confidence, label, row[0]))
        else:
            self.con.execute(
                "INSERT INTO synonyms(term_id, synonym, field, scope, source, confidence, label) "
                "VALUES (?,?,?,?,?,?,?)", (term_id, syn, field, scope, source, confidence, label))
        self.con.commit()

    def lookup_synonyms(self, synonym, field=None):
        """Candidate rows for a raw alias (normalized). Field-scoped when `field` is given, but
        field-agnostic rows (field='') always match. Returns list of dicts."""
        syn = self._norm_syn(synonym)
        sel = "SELECT term_id, field, scope, source, confidence, label FROM synonyms WHERE synonym=?"
        keys = ("term_id", "field", "scope", "source", "confidence", "label")
        if field:
            rows = self.con.execute(sel + " AND (field=? OR field='' OR field IS NULL)", (syn, field)).fetchall()
        else:
            rows = self.con.execute(sel, (syn,)).fetchall()
        return [dict(zip(keys, r)) for r in rows]

    def get_node(self, node_id: str) -> Optional[Node]:
        r = self.con.execute("SELECT * FROM nodes WHERE node_id=?", (node_id,)).fetchone()
        return self._row_to_node(r) if r else None

    def neighbors(self, node_id, rel=None, direction="out"):
        out: list[tuple[Edge, Node]] = []
        clauses = {
            "out": ("src", "dst"),
            "in": ("dst", "src"),
        }
        pairs = [clauses["out"], clauses["in"]] if direction == "both" else [clauses[direction]]
        for anchor, other in pairs:
            sql = f"SELECT * FROM edges WHERE {anchor}=?"
            args: list[Any] = [node_id]
            if rel:
                sql += " AND rel=?"
                args.append(rel)
            for e in self.con.execute(sql, args).fetchall():
                nbr = self.get_node(e[other])
                if nbr:
                    out.append((self._row_to_edge(e), nbr))
        return out

    def query(self, statement: str, **params: Any) -> list[dict[str, Any]]:
        cur = self.con.execute(statement, params or {})
        cols = [c[0] for c in cur.description] if cur.description else []
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def close(self):
        self.con.close()

    @staticmethod
    def _get(r: sqlite3.Row, key: str, default=None):
        """Column-tolerant access: legacy demo tables lack some columns."""
        return r[key] if key in r.keys() else default

    @classmethod
    def _row_to_node(cls, r: sqlite3.Row) -> Node:
        props = json.loads(r["props"]) if cls._get(r, "props") else {}
        if cls._get(r, "ontology"):          # metadata demo schema
            props.setdefault("ontology", r["ontology"])
        return Node(r["node_id"], r["kind"], r["label"], cls._get(r, "field"), props)

    @classmethod
    def _row_to_edge(cls, r: sqlite3.Row) -> Edge:
        p = json.loads(r["props"]) if cls._get(r, "props") else {}
        # promote any provenance columns present in either demo schema
        for k in ("source", "confidence", "evidence", "method", "curator"):
            v = cls._get(r, k)
            if v is not None:
                p.setdefault(k, v)
        p.setdefault("source", p.get("method") or "")
        return Edge(r["src"], r["dst"], r["rel"], p)


# ====================================================================== Neo4j
class Neo4jBackend(GraphStore):
    """Same interface over a LOCAL Neo4j via the Bolt driver.

        pip install neo4j            # 6.2.0 (May 2026); Python 3.10-3.14
        uri  = "bolt://localhost:7687"   (or neo4j://localhost:7687)
        auth = ("neo4j", "<password>")   set on first login

    Nodes carry a base :Entity label (so one uniqueness constraint covers all)
    PLUS a role label from kind (Publication|Dataset|Gene|OntologyTerm|Venue|
    Author|Atlas). OntologyTerm additionally gets a facet label from `field`
    (:CellType|:Tissue|:Disease|:Assay|:Organism) so disease-subclass queries
    can scope to :Disease. Relationship type = rel.upper(); provenance lives in
    relationship properties (source/confidence/evidence/method/curator)."""

    KIND_LABEL = {
        "publication": "Publication", "dataset": "Dataset", "gene": "Gene",
        "term": "OntologyTerm", "venue": "Venue", "author": "Author",
        "atlas": "Atlas", "donor": "Donor", "sample": "Sample",
        "author_celltype": "AuthorCellType", "mapping": "Mapping",
        "clinical_state": "ClinicalState", "metadata": "MetadataEntry",
        "measurement": "Measurement", "clinical_variable": "ClinicalVariable",
        "cell_state": "CellState", "accession": "Accession",
    }
    FIELD_LABEL = {
        "cell_type": "CellType", "tissue": "Tissue", "disease": "Disease",
        "assay": "Assay", "organism": "Organism", "sex": "Sex",
        "ethnicity": "Ethnicity", "drug": "Drug", "activation_state": "ActivationState",
        # note: clinical states are now their own :ClinicalState kind, not a term facet.
    }

    def __init__(self, uri="bolt://localhost:7687", auth=("neo4j", "neo4j"),
                 database="neo4j"):
        from neo4j import GraphDatabase  # imported lazily so SQLite path needs no driver
        self.driver = GraphDatabase.driver(uri, auth=auth)
        self.database = database
        self.driver.verify_connectivity()

    # ---- one-time DDL: run once against a fresh database -------------------
    CONSTRAINTS = [
        # unique node id across the whole graph — the dedup guarantee
        "CREATE CONSTRAINT entity_id IF NOT EXISTS "
        "FOR (n:Entity) REQUIRE n.node_id IS UNIQUE",
        # fast lookup of ontology terms by their CURIE / ontology
        "CREATE INDEX term_field IF NOT EXISTS "
        "FOR (n:OntologyTerm) ON (n.field)",
        "CREATE INDEX pub_year IF NOT EXISTS FOR (n:Publication) ON (n.year)",
        "CREATE INDEX gene_symbol IF NOT EXISTS FOR (n:Gene) ON (n.label)",
    ]

    def init_schema(self) -> None:
        with self.driver.session(database=self.database) as s:
            for stmt in self.CONSTRAINTS:
                s.run(stmt)

    def _labels(self, node: Node) -> str:
        labels = ["Entity", self.KIND_LABEL.get(node.kind, "Entity")]
        if node.kind == "term" and node.field in self.FIELD_LABEL:
            labels.append(self.FIELD_LABEL[node.field])
        return ":".join(dict.fromkeys(labels))  # dedupe, preserve order

    def add_node(self, node: Node) -> None:
        # MERGE on node_id (never duplicate an ontology term), then set props.
        # field=coalesce(...) mirrors SqliteBackend's COALESCE so re-ingesting a
        # node with field=None does NOT wipe an existing facet (backend parity).
        cypher = (
            f"MERGE (n:Entity {{node_id: $node_id}}) "
            f"SET n:{self._labels(node)}, n.kind=$kind, n.label=$label, "
            f"    n.field=coalesce($field, n.field), n += $props"
        )
        with self.driver.session(database=self.database) as s:
            s.run(cypher, node_id=node.node_id, kind=node.kind,
                  label=node.label, field=node.field, props=node.props or {})

    def add_edge(self, edge: Edge) -> None:
        rel = edge.rel.upper()
        source = edge.props.get("source", "")
        cypher = (
            "MATCH (a:Entity {node_id:$src}), (b:Entity {node_id:$dst}) "
            f"MERGE (a)-[r:{rel} {{source:$source}}]->(b) "
            "SET r += $props"
        )
        with self.driver.session(database=self.database) as s:
            s.run(cypher, src=edge.src, dst=edge.dst, source=source,
                  props=edge.props or {})

    def get_node(self, node_id: str) -> Optional[Node]:
        rows = self.query(
            "MATCH (n:Entity {node_id:$id}) RETURN n.node_id AS node_id, "
            "n.kind AS kind, n.label AS label, n.field AS field, "
            "properties(n) AS props", id=node_id)
        if not rows:
            return None
        r = rows[0]
        props = {k: v for k, v in (r["props"] or {}).items()
                 if k not in {"node_id", "kind", "label", "field"}}
        return Node(r["node_id"], r["kind"], r["label"], r["field"], props)

    def neighbors(self, node_id, rel=None, direction="out"):
        rel_pat = f":{rel.upper()}" if rel else ""
        arrow = {"out": ("-", "->"), "in": ("<-", "-"), "both": ("-", "-")}[direction]
        cypher = (
            f"MATCH (a:Entity {{node_id:$id}}){arrow[0]}[r{rel_pat}]{arrow[1]}(b:Entity) "
            "RETURN type(r) AS rel, properties(r) AS eprops, "
            "b.node_id AS node_id, b.kind AS kind, b.label AS label, "
            "b.field AS field, properties(b) AS nprops"
        )
        out = []
        for r in self.query(cypher, id=node_id):
            nprops = {k: v for k, v in (r["nprops"] or {}).items()
                      if k not in {"node_id", "kind", "label", "field"}}
            out.append((
                Edge(node_id, r["node_id"], r["rel"].lower(), r["eprops"] or {}),
                Node(r["node_id"], r["kind"], r["label"], r["field"], nprops),
            ))
        return out

    def query(self, statement: str, **params: Any) -> list[dict[str, Any]]:
        records, _, _ = self.driver.execute_query(
            statement, database_=self.database, **params)
        return [r.data() for r in records]

    def close(self):
        self.driver.close()


# ------------------------------------------------------------ backend factory
def open_store(config: dict) -> GraphStore:
    """config = {"backend": "sqlite", "path": "kg.sqlite"}  (default)
             or {"backend": "neo4j", "uri": ..., "user": ..., "password": ...}"""
    backend = config.get("backend", "sqlite")
    if backend == "sqlite":
        return SqliteBackend(config["path"])
    if backend == "neo4j":
        store = Neo4jBackend(
            uri=config.get("uri", "bolt://localhost:7687"),
            auth=(config.get("user", "neo4j"), config["password"]),
            database=config.get("database", "neo4j"),
        )
        return store
    raise ValueError(f"unknown backend: {backend}")
