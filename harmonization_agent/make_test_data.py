"""
Generate a realistic test CSV for the harmonization agent, with a TARGET number of
DISTINCT labels (the thing that actually costs tokens).

Distinct labels are built from real cell-type/disease/tissue/assay concepts crossed
with messy real-world variation: casing, separators (space/_/-/.), pluralisation,
and marker/state prefixes (CD8+, FOXP3+, activated, cycling, exhausted, ...) — the
kind of noise real author `obs` columns actually contain. Row count only affects
file size; distinct count drives LLM cost.

Run:  py make_test_data.py                     # 30000 rows, 1000 distinct -> test_30k.csv
      py make_test_data.py 300000 1000         # 300k rows, ~1000 distinct -> test_300k.csv
      py make_test_data.py 30000 300 small.csv # custom rows / distinct / output
"""
import csv
import random
import sys
from pathlib import Path

random.seed(7)
N_ROWS = 30_000
N_DISTINCT = 1000

IMMUNE = [
    "T cell", "CD4 T cell", "CD8 T cell", "regulatory T cell", "gamma delta T cell",
    "helper T cell", "cytotoxic T cell", "memory T cell", "naive T cell", "follicular helper T cell",
    "B cell", "plasma cell", "plasmablast", "germinal center B cell",
    "natural killer cell", "NK cell", "innate lymphoid cell",
    "monocyte", "macrophage", "dendritic cell", "plasmacytoid dendritic cell",
    "conventional dendritic cell", "mast cell", "neutrophil", "eosinophil", "basophil",
    "Kupffer cell", "alveolar macrophage", "microglial cell", "Langerhans cell",
]
NON_IMMUNE = [
    "hepatocyte", "cholangiocyte", "hepatic stellate cell", "endothelial cell",
    "lymphatic endothelial cell", "fibroblast", "myofibroblast", "pericyte",
    "smooth muscle cell", "epithelial cell", "alveolar type 1 cell", "alveolar type 2 cell",
    "ciliated cell", "club cell", "goblet cell", "basal cell", "secretory cell",
    "enterocyte", "Paneth cell", "tuft cell", "cardiomyocyte", "adipocyte", "chondrocyte",
    "osteoblast", "keratinocyte", "melanocyte", "neuron", "astrocyte", "oligodendrocyte",
    "Schwann cell", "podocyte", "proximal tubule cell", "erythrocyte", "platelet",
    "megakaryocyte", "erythroid progenitor cell", "hematopoietic stem cell",
    "mesothelial cell", "enteroendocrine cell",
]
STATES = ["activated", "cycling", "proliferating", "naive", "memory", "exhausted",
          "resting", "mature", "immature", "tissue-resident", "infiltrating", "stressed"]
MARKERS = ["CD4+", "CD8+", "CD14+", "CD16+", "FOXP3+", "CD25+", "PD-1+", "CD45+", "HLA-DR+"]

DISEASES = [("COVID-19", 10), ("SARS-CoV-2 infection", 5), ("healthy control", 12), ("normal", 8),
            ("idiopathic pulmonary fibrosis", 6), ("IPF", 4), ("lung adenocarcinoma", 5),
            ("LUAD", 3), ("liver cirrhosis", 5), ("sepsis", 4), ("type 2 diabetes", 3),
            ("rheumatoid arthritis", 3), ("ulcerative colitis", 3)]
TISSUES = [("lung", 10), ("lung parenchyma", 5), ("liver", 10), ("peripheral blood", 10),
           ("PBMC", 6), ("blood", 6), ("bronchus", 3), ("kidney", 4), ("colon", 4), ("skin", 3)]
ASSAYS = [("10x 3' v3", 8), ("10x 5'", 4), ("Smart-seq2", 5),
          ("single-nucleus RNA-seq", 6), ("CITE-seq", 3), ("10x multiome", 3)]


def spelling(phrase):
    """Apply messy real-world spelling variation to a canonical phrase."""
    s = random.choice([" ", "_", "-", "."]).join(phrase.split())
    r = random.random()
    if r < 0.30:
        s = s.lower()
    elif r < 0.45:
        s = s.upper()
    elif r < 0.62:
        s = s.title()
    if random.random() < 0.5 and not s.lower().endswith("s"):
        s += "s"
    return s


def build_cell_vocab(target):
    """Build ~target distinct cell-type labels (base concept + optional marker/state + spelling)."""
    vocab = {}
    tries = 0
    while len(vocab) < target and tries < target * 60:
        tries += 1
        immune = random.random() < 0.55
        base = random.choice(IMMUNE if immune else NON_IMMUNE)
        parts = []
        if immune and random.random() < 0.35:
            parts.append(random.choice(MARKERS))
        if random.random() < 0.45:
            parts.append(random.choice(STATES))
        parts.append(base)
        label = spelling(" ".join(parts))
        if label in vocab:
            continue
        vocab[label] = random.randint(20, 60) if len(parts) == 1 else random.randint(1, 6)
    return vocab


def _sample(vals, wts, k):
    return random.choices(vals, weights=wts, k=k)


def main(n_rows=N_ROWS, n_distinct=N_DISTINCT, out=None):
    out = out or (Path(__file__).parent / f"test_{n_rows // 1000}k.csv")
    cells = build_cell_vocab(n_distinct)
    fields = [("cell_type", list(cells.items()), 85),
              ("disease", DISEASES, 6), ("tissue", TISSUES, 5), ("assay", ASSAYS, 4)]
    fnames = [f[0] for f in fields]
    fweights = [f[2] for f in fields]
    vocab = {f[0]: ([v for v, _ in f[1]], [w for _, w in f[1]]) for f in fields}

    seen = set()
    row_fields = _sample(fnames, fweights, n_rows)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["field", "value"])
        for field in row_fields:
            vals, wts = vocab[field]
            value = random.choices(vals, weights=wts, k=1)[0]
            seen.add((field, value))
            w.writerow([field, value])
    print(f"Wrote {Path(out).name}: {n_rows:,} rows, {len(seen)} distinct labels "
          f"(this is what costs tokens; ~{len(cells)} of them are cell types).")


if __name__ == "__main__":
    rows = int(sys.argv[1]) if len(sys.argv) > 1 else N_ROWS
    distinct = int(sys.argv[2]) if len(sys.argv) > 2 else N_DISTINCT
    dest = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    main(rows, distinct, dest)
