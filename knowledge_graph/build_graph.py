"""
THE knowledge graph — unified, multi-study, built through the GraphStore.

Ingests TWO real published studies into ONE graph over a SHARED ontology backbone,
so the whole point of a KG shows up: author labels from different papers converge on
the same Cell Ontology nodes, while every fact keeps full provenance.

  Study A  MacParland 2018  liver  scRNA (10x)   GSE115469  PMID 30348985  (all normal)
  Study B  Melms 2021       lung   snRNA         GSE171524  PMID 33915568  (COVID + control)

All CURIEs OLS4-verified; bibliographic + GSM accessions fetched live from NCBI.
Instance nodes (sample/donor/author/mapping) are study-scoped; ontology/gene/state
nodes are GLOBAL, so shared biology dedupes to one node across studies.

Run:  py build_graph.py
Then: py ../graph_store/export_to_cypher.py knowledge_graph.sqlite > knowledge_graph.cypher
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "graph_store"))
from graph_store import Edge, Node, open_store  # noqa: E402

DB = Path(__file__).parent / "knowledge_graph.sqlite"

# ---- shared ontology backbone (one node per CURIE, reused across studies) -----
SHARED_TERMS = [
    ("NCBITaxon:9606", "organism", "Homo sapiens"),
    ("UBERON:0002107", "tissue", "liver"),
    ("UBERON:0002048", "tissue", "lung"),
    ("UBERON:0000178", "tissue", "blood"),
    ("PATO:0000461", "disease", "normal"),
    ("MONDO:0100096", "disease", "COVID-19"),
    ("EFO:0009899", "assay", "10x 3' v2"),
    ("EFO:0009809", "assay", "single nucleus RNA sequencing"),
    ("CL:0000182", "cell_type", "hepatocyte"),
    ("CL:0000235", "cell_type", "macrophage"),
    ("CL:0000583", "cell_type", "alveolar macrophage"),
    ("CL:0000115", "cell_type", "endothelial cell"),
    ("CL:1000398", "cell_type", "endothelial cell of hepatic sinusoid"),
    ("CL:1000488", "cell_type", "cholangiocyte"),
    ("CL:0000084", "cell_type", "T cell"),
    ("CL:0000789", "cell_type", "alpha-beta T cell"),
    ("CL:0000798", "cell_type", "gamma-delta T cell"),
    ("CL:0000624", "cell_type", "CD4-positive, alpha-beta T cell"),
    ("CL:0000625", "cell_type", "CD8-positive, alpha-beta T cell"),
    ("CL:0000576", "cell_type", "monocyte"),
    ("CL:0000451", "cell_type", "dendritic cell"),
    ("CL:0000623", "cell_type", "natural killer cell"),
    ("CL:0000236", "cell_type", "B cell"),
    ("CL:0000785", "cell_type", "mature B cell"),                # granular (OLS-verified)
    ("CL:0000066", "cell_type", "epithelial cell"),
    ("CL:0002063", "cell_type", "pulmonary alveolar type 2 cell"),  # granular AT2 (OLS-verified)
    ("CL:0000863", "activation_state", "M1 / inflammatory macrophage"),
    ("CL:0000890", "activation_state", "M2 / anti-inflammatory macrophage"),
]
HIER = [
    ("CL:0000583", "CL:0000235", "is_a"),   # alveolar macrophage -> macrophage
    ("CL:1000398", "CL:0000115", "is_a"),   # LSEC                -> endothelial cell
    ("CL:0000789", "CL:0000084", "is_a"),   # alpha-beta T cell   -> T cell
    ("CL:0000798", "CL:0000084", "is_a"),   # gamma-delta T cell  -> T cell
    ("CL:0000785", "CL:0000236", "is_a"),   # mature B cell       -> B cell (transitive; direct parent CL:0001201)
    ("CL:0002063", "CL:0000066", "is_a"),   # AT2 pneumocyte      -> epithelial cell (transitive; direct parent CL:0000322)
    ("CL:0000624", "CL:0000789", "is_a"),   # CD4+ ab T cell      -> alpha-beta T cell
    ("CL:0000625", "CL:0000789", "is_a"),   # CD8+ ab T cell      -> alpha-beta T cell
]
CELL_STATES = [
    ("state:inflammatory", "inflammatory", "CL:0000863"),
    ("state:non_inflammatory", "non-inflammatory", "CL:0000890"),
]
GENES = {
    "213": "ALB", "335": "APOA1", "7276": "TTR", "968": "CD68", "8685": "MARCO",
    "9332": "CD163", "4069": "LYZ", "6279": "S100A8", "5175": "PECAM1", "7450": "VWF",
    "947": "CD34", "4072": "EPCAM", "3880": "KRT19", "6662": "SOX9", "915": "CD3D",
    "916": "CD3E", "925": "CD8A", "4818": "NKG7", "10578": "GNLY", "3824": "KLRD1",
    "973": "CD79A", "931": "MS4A1", "974": "CD79B", "6440": "SFTPC",
    "3575": "IL7R", "929": "CD14", "2205": "FCER1A",
}

# ---- study specs (real; sample = (name, gsm, donor, disease_curie)) -----------
STUDIES = [
    {
        "pmid": "PMID:30348985", "gse": "GEO:GSE115469",
        "title": "Single cell RNA sequencing of human liver reveals distinct intrahepatic macrophage populations",
        "journal": "Nature Communications", "year": 2018, "doi": "10.1038/s41467-018-06318-7",
        "organism": "NCBITaxon:9606", "tissue": "UBERON:0002107", "assay": "EFO:0009899", "n_cells": 8444,
        "samples": [(f"P{i}TLH", g, f"D{i}", "PATO:0000461")
                    for i, g in enumerate(["GSM3178782", "GSM3178783", "GSM3178784", "GSM3178785", "GSM3178786"], 1)],
        "populations": [
            ("Hepatocytes", "CL:0000182", None, 0.98, "exact", ["213", "335", "7276"]),
            ("Non-inflammatory Macrophages", "CL:0000235", "state:non_inflammatory", 0.95, "exact", ["968", "8685", "9332"]),
            ("Inflammatory Macrophages", "CL:0000235", "state:inflammatory", 0.95, "exact", ["968", "4069", "6279"]),
            ("Liver Sinusoidal Endothelial Cells", "CL:1000398", None, 0.95, "exact", ["5175", "7450"]),
            ("Cholangiocytes", "CL:1000488", None, 0.95, "exact", ["4072", "3880", "6662"]),
            ("Alpha-Beta T Cells", "CL:0000789", None, 0.95, "exact", ["915", "916", "925"]),
            ("Gamma-Delta T Cells", "CL:0000798", None, 0.95, "exact", ["915"]),
            ("NK-like Cells", "CL:0000623", None, 0.86, "curator", ["4818", "10578", "3824"]),
            ("Mature B Cells", "CL:0000785", None, 0.95, "exact", ["973", "931", "974"]),
        ],
    },
    {
        "pmid": "PMID:33915568", "gse": "GEO:GSE171524",
        "title": "A molecular single-cell lung atlas of lethal COVID-19",
        "journal": "Nature", "year": 2021, "doi": "10.1038/s41586-021-03569-1",
        "organism": "NCBITaxon:9606", "tissue": "UBERON:0002048", "assay": "EFO:0009809", "n_cells": 116000,
        "samples": [
            ("L01cov", "GSM5226581", "L01", "MONDO:0100096"),
            ("L07cov", "GSM5226587", "L07", "MONDO:0100096"),
            ("L10cov", "GSM5226590", "L10", "MONDO:0100096"),
            ("L13cov", "GSM5226593", "L13", "MONDO:0100096"),
            ("C53ctr", "GSM5226576", "C53", "PATO:0000461"),
        ],
        "populations": [
            ("Alveolar Macrophages", "CL:0000583", None, 0.95, "exact", ["8685", "968"]),
            ("Monocyte-derived Macrophages", "CL:0000235", "state:inflammatory", 0.90, "curator", ["968", "4069"]),
            ("T cells", "CL:0000084", None, 0.92, "exact", ["915", "925"]),
            ("B cells", "CL:0000236", None, 0.95, "exact", ["973", "931"]),
            ("NK cells", "CL:0000623", None, 0.92, "exact", ["4818", "10578"]),
            # AT2-specific term; kept curator conf because "/ Epithelial cells" hints at a mixed cluster
            ("AT2 / Epithelial cells", "CL:0002063", None, 0.88, "curator", ["4072", "6440"]),
            ("Endothelial cells", "CL:0000115", None, 0.90, "curator", ["5175", "7450"]),
        ],
    },
    {
        "pmid": "PMID:29227470", "gse": "GEO:GSE96583",
        "title": "Multiplexed droplet single-cell RNA-sequencing using natural genetic variation",
        "journal": "Nature Biotechnology", "year": 2018, "doi": "10.1038/nbt.4042",
        "organism": "NCBITaxon:9606", "tissue": "UBERON:0000178", "assay": "EFO:0009899", "n_cells": 29065,
        "samples": [
            ("batch1_A", "GSM2560245", "K1A", "PATO:0000461"),
            ("batch1_B", "GSM2560246", "K1B", "PATO:0000461"),
            ("batch1_C", "GSM2560247", "K1C", "PATO:0000461"),
            ("batch2_ctrl", "GSM2560248", "K2", "PATO:0000461"),
            ("batch2_stim_IFNb", "GSM2560249", "K2", "PATO:0000461"),  # IFN-beta stimulated
        ],
        "populations": [
            ("CD4 T cells", "CL:0000624", None, 0.92, "exact", ["915", "3575"]),
            ("CD8 T cells", "CL:0000625", None, 0.92, "exact", ["915", "925"]),
            ("B cells", "CL:0000236", None, 0.95, "exact", ["973", "931"]),
            ("NK cells", "CL:0000623", None, 0.92, "exact", ["4818", "10578"]),
            ("CD14+ Monocytes", "CL:0000576", None, 0.90, "exact", ["929", "4069"]),
            ("Dendritic cells", "CL:0000451", None, 0.90, "exact", ["2205", "4069"]),
        ],
    },
]


def slug(x):
    return re.sub(r"\W+", "_", x.lower()).strip("_")


def prov(source, reported_by="author", confidence=1.0, column=None):
    p = {"source": source, "reported_by": reported_by, "confidence": confidence}
    if column:
        p["column"] = column
    return p


def map_evidence(label, cl, method, conf):
    """Compact grounding trail for a curated author-label -> ontology mapping, matching the
    harmonizer's evidence shape (Story A2). Serialized into edges.evidence so a rebuilt live KG
    stops being 0/evidence and each maps_to edge is auditable/diffable like an agent-written one."""
    return json.dumps({
        "tier": method,
        "ordered_candidate_curies": [cl],
        "chosen_term_id": cl,
        "field_namespace": cl.split(":")[0],
        "scope": "",
        "context_scopes": [],
        "reasoning": f'curated {method} mapping of "{label}" -> {cl}',
    }, ensure_ascii=False)


def ingest_study(s, spec):
    pmid, dsid = spec["pmid"], spec["gse"]
    short = dsid.split(":")[-1]
    s.add_node(Node(pmid, "publication", spec["title"],
                    props={"doi": spec["doi"], "journal": spec["journal"], "year": spec["year"]}))
    s.add_node(Node(dsid, "dataset", short,
                    props={"n_cells": spec["n_cells"], "assay": spec["assay"], "tissue": spec["tissue"]}))
    s.add_edge(Edge(pmid, dsid, "reports", prov("elink", "ncbi")))
    s.add_edge(Edge(dsid, spec["organism"], "in_organism", prov("cxg")))
    s.add_edge(Edge(dsid, spec["assay"], "generated_by", prov("GEO", column="platform")))

    for name, gsm, donor, disease in spec["samples"]:
        sid = f"sample:{short}:{name}"
        did = f"donor:{short}:{donor}"
        acc = f"GEO:{gsm}"
        s.add_node(Node(sid, "sample", name, props={"geo_accession": gsm}))
        s.add_node(Node(did, "donor", donor))
        s.add_node(Node(acc, "accession", gsm, props={"repository": "GEO",
                        "url": f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gsm}"}))
        s.add_edge(Edge(dsid, sid, "has_sample", prov("GEO", "ncbi")))
        s.add_edge(Edge(sid, did, "from_donor", prov("curation")))
        s.add_edge(Edge(sid, acc, "has_accession", prov("GEO eSummary", "ncbi")))
        s.add_edge(Edge(sid, spec["tissue"], "from_tissue", prov("GEO", column="source_name")))
        s.add_edge(Edge(sid, disease, "has_disease", prov("GEO", column="disease")))

    for label, cl, state, conf, method, markers in spec["populations"]:
        aid, mid = f"act:{short}:{slug(label)}", f"map:{short}:{slug(label)}"
        s.add_node(Node(aid, "author_celltype", label,
                        props={"original_label": label, "source_column": "cluster_annotation"}))
        s.add_edge(Edge(dsid, aid, "has_author_cell_type", prov("GEO", column="cluster_annotation")))
        s.add_node(Node(mid, "mapping", f"{method} -> {cl}",
                        props={"confidence": conf, "method": method, "status": "accepted"}))
        ev = map_evidence(label, cl, method, conf)
        s.add_edge(Edge(aid, mid, "has_mapping", {**prov("resolver", method, conf), "evidence": ev}))
        s.add_edge(Edge(mid, cl, "maps_to", {**prov("resolver", method, conf), "evidence": ev}))
        if state:
            s.add_edge(Edge(aid, state, "has_cell_state", prov("resolver", method, conf)))
        for g in markers:
            s.add_edge(Edge(aid, f"NCBIGene:{g}", "expresses_marker", prov("author", column="markers")))


def build():
    if DB.exists():
        DB.unlink()
    s = open_store({"backend": "sqlite", "path": str(DB)})
    for cid, facet, label in SHARED_TERMS:
        s.add_node(Node(cid, "term", label, facet))
    for a, b, rel in HIER:
        s.add_edge(Edge(a, b, rel, prov("ontology", "obo")))
    for sid, label, xref in CELL_STATES:
        s.add_node(Node(sid, "cell_state", label, props={"xref": xref}))
        s.add_edge(Edge(sid, xref, "xref", prov("ontology", "obo")))
    for g, sym in GENES.items():
        s.add_node(Node(f"NCBIGene:{g}", "gene", sym))
    for spec in STUDIES:
        ingest_study(s, spec)
    s.close()


# ---------------------------------------------------------------- queries
def descendants(s, node_id, rel="is_a"):
    seen, stack = {node_id}, [node_id]
    while stack:
        for _, n in s.neighbors(stack.pop(), rel, "in"):
            if n.node_id not in seen:
                seen.add(n.node_id); stack.append(n.node_id)
    return seen


def ancestors(store_or_conn, node_id, rels=("is_a", "part_of"), max_depth=None):
    """Ancestor CURIEs of node_id via OUTGOING is_a/part_of edges — the lineage-UP mirror of
    descendants() (which walks direction='in'). Delegates to GraphStore.ancestors so SQLite and
    Neo4j expose IDENTICAL lineage; falls back to a raw neighbor walk for any store-like object
    without the method. Pure graph read (0 network, 0 LLM)."""
    if hasattr(store_or_conn, "ancestors"):
        return store_or_conn.ancestors(node_id, rels=rels, max_depth=max_depth)
    rels = tuple(rels)
    seen, frontier = set(), [(node_id, 0)]
    while frontier:
        cur, depth = frontier.pop()
        if max_depth is not None and depth >= max_depth:
            continue
        for rel in rels:
            for _, n in store_or_conn.neighbors(cur, rel, "out"):
                if n.node_id != node_id and n.node_id not in seen:
                    seen.add(n.node_id); frontier.append((n.node_id, depth + 1))
    return seen


def study_of(s, author_id):
    ds = [n for _, n in s.neighbors(author_id, "has_author_cell_type", "in")]
    return ds[0].label if ds else "?"


def authors_for_term(s, term_id):
    """(study, author_label, via_term) for term_id OR any subclass, across all studies."""
    out = []
    for t in descendants(s, term_id):
        for _, m in s.neighbors(t, "maps_to", "in"):
            for _, a in s.neighbors(m.node_id, "has_mapping", "in"):
                out.append((study_of(s, a.node_id), a.props["original_label"], s.get_node(t).label))
    return out


def main():
    build()
    s = open_store({"backend": "sqlite", "path": str(DB)})
    counts = {r["kind"]: r["c"] for r in s.query("SELECT kind, count(*) c FROM nodes GROUP BY kind")}
    n_edges = s.query("SELECT count(*) c FROM edges")[0]["c"]
    print(f"THE knowledge graph: {sum(counts.values())} nodes, {n_edges} edges across {len(STUDIES)} studies")
    print(f"  {counts}\n")

    print("== Cross-study convergence: author labels -> B cell (CL:0000236) ==")
    for study, label, via in authors_for_term(s, "CL:0000236"):
        print(f'  {study:11} "{label}"  -> {via}')
    print("  -> two papers, different words, ONE ontology node.\n")

    print("== Which studies contain macrophages? (CL:0000235 + subclasses, via is_a) ==")
    seen = defaultdict(list)
    for study, label, via in authors_for_term(s, "CL:0000235"):
        seen[study].append(f"{label} [{via}]")
    for study, labels in seen.items():
        print(f"  {study}: {', '.join(labels)}")

    print("\n== Disease dimension: which samples have COVID-19 (MONDO:0100096)? ==")
    for _, smp in [(e, n) for e, n in s.neighbors("MONDO:0100096", "has_disease", "in")]:
        ds = [n for _, n in s.neighbors(smp.node_id, "has_sample", "in")][0]
        print(f"  {ds.label}/{smp.label}  (GSM {smp.props.get('geo_accession')})")

    print("\n== Full provenance spine (one COVID lung sample) ==")
    smp = [n for _, n in s.neighbors("MONDO:0100096", "has_disease", "in")][0]
    acc = [n for _, n in s.neighbors(smp.node_id, "has_accession", "out")][0]
    ds = [n for _, n in s.neighbors(smp.node_id, "has_sample", "in")][0]
    pub = [n for _, n in s.neighbors(ds.node_id, "reports", "in")][0]
    print(f"  {smp.label} -> {acc.node_id} -> {ds.label} -> {pub.node_id}")
    print(f"     '{pub.label[:55]}...' ({pub.props['journal']} {pub.props['year']})")
    s.close()


if __name__ == "__main__":
    main()
