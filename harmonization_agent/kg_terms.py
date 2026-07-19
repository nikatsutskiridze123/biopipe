"""kg_terms.py — KG-backed term intelligence for metadata harmonization.

Two things the harmonizer leans on, both pure graph reads (no network, no LLM):

  * candidates_from_kg() — a raw label's candidate CURIEs from the graph's SYNONYM DICTIONARY
    (context-scoped). This is RECALL: it lists what a label *could* mean, never commits.

  * term_card() — a compact PATTERN for one term, aggregated from its STUDY-CENTRIC
    neighborhood: which tissues / cell types / organisms co-occur with it, across how many
    datasets. This is the context an LLM (or a graph-proximity rule) disambiguates over.
    Degrades gracefully — an empty/sparse graph yields a card with just label + field, so
    resolution can fall back to ontology structure.

Relationship names mirror geo_metadata_agent.write_to_kg():
    dataset -has_sample-> sample
    sample  -from_tissue/has_disease/has_author_cell_type/in_organism/generated_by-> term
So a term's pattern = walk INCOMING edges (sample -> this term) -> each sample's OTHER terms.

  * _markers_for_term() / the term-card markers panel (Story A4a) — a candidate CL term's
    known marker genes, walked over the TRANSITIVE resolver path
        CL  <-maps_to-  mapping  <-has_mapping-  act(author cell type)  -expresses_marker->  gene
    (author/act -has_mapping-> mapping -maps_to-> CL is how build_graph/enriched_kg write it,
    so from a CL term we walk those two edges INCOMING, then expresses_marker OUTGOING). This
    gives the disambiguation prompt a biological signal before any scoring exists, and A4b
    reuses marker_overlap() over the same sets.

  MARKER-SIGNAL LIMITATION (A4a/A4b): the KG today has 0 gene->CL `marker_of` edges — all
  marker edges hang off author (`act`) nodes via expresses_marker, so this panel reflects what
  *some author* called a marker for a label that resolved to this CL term, NOT a canonical CL
  signature. That makes it a study-biased tie-breaker, not a primary signal. The real unlock is
  an optional predecessor that seeds a canonical marker layer (CellMarker / PanglaoDB) as
  gene->CL marker_of edges; until then treat overlap as a hint only. The walk is a pure graph
  read (0 network, 0 LLM) and degrades gracefully: a term with no marker support yields an empty
  panel, never an error, so a sparse graph is safe.
"""
from __future__ import annotations

import re
from collections import Counter, namedtuple

# edge rel  ->  metadata field it grounds
REL_FIELD = {"from_tissue": "tissue", "has_disease": "disease",
             "has_author_cell_type": "cell_type", "in_organism": "organism",
             "generated_by": "assay", "has_sex": "sex"}

ACRONYM_MAXLEN = 4          # tokens this short are treated as abbreviations (ambiguous)


def candidates_from_kg(store, raw, field=None):
    """Candidate synonym rows for a raw label from the graph's dictionary (term_id/field/scope/
    source/confidence). Empty list if the dictionary has nothing — caller then falls back to OLS."""
    return store.lookup_synonyms(raw, field)


def is_ambiguous_acronym(raw, candidates):
    """True when a SHORT alias (<=ACRONYM_MAXLEN chars, e.g. 'AD') maps to more than one term.
    Such a hit must NOT auto-resolve — it needs the sample's context to pick a candidate."""
    core = str(raw).strip().replace(".", "")
    return len(core) <= ACRONYM_MAXLEN and len({c["term_id"] for c in candidates}) > 1


def _samples_for_term(store, term_id):
    """Sample nodes annotated with this term (incoming edges: sample -REL-> term). Superseded
    edges (Story B3 — an assertion a later correction re-pointed away) are excluded, so a
    corrected mapping stops contributing study evidence to the stale term's card."""
    return [n for e, n in store.neighbors(term_id, direction="in")
            if n.kind == "sample" and not e.props.get("superseded")]


def _markers_for_term(store, term_id):
    """Marker genes of a candidate CL term, walked over the TRANSITIVE resolver path
        CL  <-maps_to-  mapping  <-has_mapping-  act  -expresses_marker->  gene
    Returns a Counter keyed by gene node_id (e.g. 'NCBIGene:213'), whose count is the number of
    distinct author (act) nodes that assert that gene as a marker for a label resolving to this
    term — i.e. author-support, NOT a canonical CL marker_of signature (see module docstring).

    Pure graph read (0 network, 0 LLM). Sparse-graph safe: a term with no mapping/marker path
    yields an empty Counter, never an error. A4b reuses this via set(_markers_for_term(...))."""
    support: dict[str, set] = {}
    for _, mapping in store.neighbors(term_id, rel="maps_to", direction="in"):
        for _, act in store.neighbors(mapping.node_id, rel="has_mapping", direction="in"):
            for _, gene in store.neighbors(act.node_id, rel="expresses_marker", direction="out"):
                support.setdefault(gene.node_id, set()).add(act.node_id)
    return Counter({gid: len(acts) for gid, acts in support.items()})


def marker_overlap(query_markers, term_markers):
    """(overlap_count, jaccard) between two marker-gene id sets. Order-independent; empty inputs
    give (0, 0.0). Shared primitive for Story A4b's marker-overlap pre-rank / abstention."""
    q, t = set(query_markers), set(term_markers)
    inter = q & t
    union = q | t
    jaccard = len(inter) / len(union) if union else 0.0
    return len(inter), jaccard


def term_card(store, term_id, top_k=4):
    """Aggregate a term's study-centric pattern into a dict: co-occurring tissues / cell types /
    organisms / co-diseases (with counts) across the samples annotated with this term, plus how
    many samples and datasets support it. Sparse graph -> zeroed counts (still valid)."""
    node = store.get_node(term_id)
    co = {"tissue": Counter(), "cell_type": Counter(), "organism": Counter(), "disease": Counter()}
    datasets = set()
    marker_counts = _markers_for_term(store, term_id)     # gene_id -> author-support (Story A4a)
    markers = []                                          # displayed panel: (gene label|id, support)
    for gid, n in marker_counts.most_common(top_k):
        gnode = store.get_node(gid)
        markers.append((gnode.label if gnode and gnode.label else gid, n))
    samples = _samples_for_term(store, term_id)
    for smp in samples:
        for edge, nbr in store.neighbors(smp.node_id, direction="out"):
            if edge.props.get("superseded"):                    # a retired assertion — Story B3
                continue
            f = REL_FIELD.get(edge.rel)
            if f in co and nbr.node_id != term_id:              # a co-occurring term on this sample
                co[f][nbr.label or nbr.node_id] += 1
        for _, owner in store.neighbors(smp.node_id, rel="has_sample", direction="in"):
            if owner.kind == "dataset":
                datasets.add(owner.node_id)
    return {
        "term_id": term_id,
        "label": node.label if node else term_id,
        "field": node.field if node else None,
        "n_samples": len(samples),
        "n_datasets": len(datasets),
        "tissues": co["tissue"].most_common(top_k),
        "cell_types": co["cell_type"].most_common(top_k),
        "organisms": co["organism"].most_common(top_k),
        "co_diseases": co["disease"].most_common(top_k),
        "markers": markers,                        # [(gene, support)] — author-marker panel (A4a)
        "marker_ids": set(marker_counts),          # full gene-id set (A4b marker_overlap reuse)
        "n_markers": len(marker_counts),
    }


def render_card(card):
    """Compact text of a term card for an LLM prompt — only non-empty lines, counts inline."""
    def fmt(pairs):
        return " · ".join(f"{lab} ×{n}" for lab, n in pairs)
    head = f'{card["label"]} ({card["term_id"]}'
    head += f', {card["field"]})' if card["field"] else ")"
    lines = [head]
    if card["n_samples"]:
        lines.append(f'  seen in {card["n_datasets"]} dataset(s) / {card["n_samples"]} sample(s)')
        for key, tag in (("tissues", "tissues"), ("cell_types", "cell types"),
                         ("organisms", "organisms"), ("co_diseases", "co-diseases")):
            if card[key]:
                lines.append(f'  {tag}: {fmt(card[key])}')
    else:
        lines.append("  (no study evidence yet — disambiguate from ontology structure)")
    # marker panel (Story A4a) — independent of study evidence; empty = graceful no-op, no error.
    if card.get("markers"):
        panel = fmt(card["markers"])
        more = f' (+{card["n_markers"] - len(card["markers"])} more)' if card["n_markers"] > len(card["markers"]) else ""
        lines.append(f'  author markers: {panel}{more}')
    return "\n".join(lines)


# ---- Story B1: ancestry-derived anatomical scope -----------------------------
# Coarse anatomical-system ANCHORS (UBERON system / signature-organ CURIEs) mapped to the SAME
# tags harmonize_agent._SYSTEM_OF emits. A grounded tissue/disease CURIE resolves to its system by
# walking part_of/is_a ancestry until it reaches one of these — structurally, not by substring. So a
# hippocampus CURIE reaches the nervous-system anchor and scopes to 'nervous_system' with zero string
# matching. Both a system-level anchor and its signature organ are listed so short chains still land.
_SYSTEM_ANCHORS = {
    "UBERON:0001016": "nervous_system",   # nervous system
    "UBERON:0001017": "nervous_system",   # central nervous system
    "UBERON:0000955": "nervous_system",   # brain
    "UBERON:0002416": "integumentary",    # integumental system
    "UBERON:0002097": "integumentary",    # skin of body
    "UBERON:0002107": "hepatic",          # liver
    "UBERON:0001004": "respiratory",      # respiratory system
    "UBERON:0002048": "respiratory",      # lung
    "UBERON:0001008": "renal",            # renal system
    "UBERON:0002113": "renal",            # kidney
    "UBERON:0002390": "hematologic",      # hematopoietic system
    "UBERON:0000178": "hematologic",      # blood
    "UBERON:0001009": "cardiac",          # cardiovascular system
    "UBERON:0000948": "cardiac",          # heart
    "UBERON:0001007": "digestive",        # digestive system
    "UBERON:0000160": "digestive",        # intestine
}


def anatomical_scope(store, term_curie, anchors=None):
    """Resolve a tissue/disease CURIE to its coarse anatomical-system tag — the same vocabulary
    harmonize_agent._SYSTEM_OF emits (nervous_system/integumentary/hepatic/respiratory/renal/
    hematologic/cardiac/digestive) — by walking part_of/is_a ancestry to a system-anchor CURIE.
    Returns '' when no anchor is reached (caller then falls back to the substring/raw path).

    Pure graph read (0 network, 0 LLM); sparse-graph safe. Deterministic: the ancestry set (plus
    the term itself, so an anchor CURIE scopes to itself) is tested against the anchors in insertion
    order, so the same graph always yields the same tag."""
    if not term_curie:
        return ""
    anchors = anchors if anchors is not None else _SYSTEM_ANCHORS
    lineage = {term_curie} | store.ancestors(term_curie, rels=("part_of", "is_a"))
    for anchor, tag in anchors.items():
        if anchor in lineage:
            return tag
    return ""


# ---- Story B2: graph cross-check / entailment gate ---------------------------
# EntailResult.status ∈ {'ok', 'conflict', 'abstain'}:
#   'conflict' -> a POSITIVE contradiction was found; the caller downgrades the pick -> review.
#   'ok'       -> an arm had evidence and it was CONSISTENT with the pick (accept unchanged).
#   'abstain'  -> neither arm had evidence to reason over (accept unchanged). NEVER a downgrade.
# The invariant the whole increment leans on: downgrade ONLY on a positive contradiction, never on
# absence of evidence — so a well-formed high-confidence pick over a sparse neighborhood is accepted.
EntailResult = namedtuple("EntailResult", ("status", "reason", "arm"))

# A SIBLING candidate must share at least this many author markers with the sample for the marker
# arm to treat a near-zero-overlap pick as a *strong* contradiction (vs. a weak/tie-break hint).
MARKER_CONFLICT_MIN = 2

_UBERON_RE = re.compile(r"UBERON:\d+", re.IGNORECASE)


def _context_tissue_curie(context):
    """A GROUNDED UBERON tissue CURIE from the sample context, if present (explicit id keys first,
    then a bare UBERON CURIE embedded in the tissue text). Returns None for ungrounded free-text —
    the lineage arm then has no anchor and abstains. Mirrors harmonize_agent._tissue_curie so the
    gate stays a pure kg_terms read with no circular import."""
    ctx = context or {}
    for k in ("tissue_id", "tissue_curie", "tissue_ontology_term_id"):
        v = str(ctx.get(k, "")).strip()
        if v.upper().startswith("UBERON:"):
            return v.upper()
    m = _UBERON_RE.search(str(ctx.get("tissue", "")))
    return m.group(0).upper() if m else None


def entailment_check(store, field, term_id, context, *, cands=None, query_markers=None):
    """Cross-check an LLM's pick against KG STRUCTURE before it is accepted (Story B2 / FR-KG5).

    Two arms, each firing 'conflict' only on a POSITIVE contradiction (else it contributes 'ok'
    when it had evidence, or nothing when it did not):

      * MARKER arm (headline): the sample's author `query_markers` vs. each candidate CL term's
        marker set (via _markers_for_term). If the markers strongly overlap a SIBLING/other
        candidate (>= MARKER_CONFLICT_MIN shared) but have ~zero overlap with the PICKED term, the
        pick is likely the wrong sibling — e.g. CD8A/CD8B markers but the pick is CL:0000624
        (CD4+ T cell) while sibling CL:0000625 (CD8+ T cell) is in the pool. -> conflict.

      * LINEAGE arm (conservative): the picked term's ancestry-derived organ-system
        (anatomical_scope, walking is_a/part_of) vs. the sample's grounded tissue system. If BOTH
        resolve to a system and they DIFFER (e.g. a brain/CNS term for a skin sample) -> conflict.
        Because the imported anatomical backbone is thin (many systems have no anchor path), an
        unresolved system on either side ABSTAINS rather than guessing — no downgrade on absence.

    Returns EntailResult(status, reason, arm). Pure graph read (0 network, 0 LLM); READ-ONLY —
    never mutates the store. Sparse-graph safe: an isolated pick yields status='abstain'."""
    if not term_id or store is None:
        return EntailResult("abstain", "no term / no store to reason over", "none")

    had_evidence = False

    # ---- MARKER arm (checked first: the strongest, most specific signal) ----
    q = {m for m in (query_markers or ()) if m}
    if q:
        pick_ov = marker_overlap(q, _markers_for_term(store, term_id))[0]
        siblings = []                                  # (candidate_curie, overlap_count)
        for c in (cands or []):
            cid = c[0] if isinstance(c, (tuple, list)) else c
            if cid and cid != term_id:
                siblings.append((cid, marker_overlap(q, _markers_for_term(store, cid))[0]))
        best_id, best_ov = max(siblings, key=lambda s: s[1], default=(None, 0))
        if pick_ov > 0 or best_ov > 0:                 # some marker evidence exists to reason over
            had_evidence = True
            if pick_ov <= 0 and best_ov >= MARKER_CONFLICT_MIN:
                reason = (f"author markers overlap sibling {best_id} ({best_ov} shared) but ~zero "
                          f"for the pick {term_id} (0 shared) — likely the wrong sibling")
                return EntailResult("conflict", reason, "marker")

    # ---- LINEAGE arm (conservative: only a clear ancestry contradiction fires) ----
    term_sys = anatomical_scope(store, term_id)
    ctx_curie = _context_tissue_curie(context)
    ctx_sys = anatomical_scope(store, ctx_curie) if ctx_curie else ""
    if term_sys and ctx_sys:                           # both sides resolved to a system anchor
        had_evidence = True
        if term_sys != ctx_sys:
            reason = (f"pick {term_id} resolves to '{term_sys}' but the sample tissue {ctx_curie} "
                      f"resolves to '{ctx_sys}' — anatomical-system mismatch")
            return EntailResult("conflict", reason, "lineage")

    if had_evidence:
        return EntailResult("ok", "consistent with KG lineage/markers", "checked")
    return EntailResult("abstain", "no lineage or marker evidence for this pick", "none")
