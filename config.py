"""Paths and frozen analysis parameters shared by every script in this repository."""

import os

ROOT = os.environ.get("PTK2_ROOT", os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
GSEA = os.path.join(RESULTS, "gsea")
FIGURES = os.path.join(ROOT, "figures")

for _d in (DATA, RESULTS, GSEA, FIGURES):
    os.makedirs(_d, exist_ok=True)

CORRELATIONS = os.path.join(DATA, "pancancer_PTK2_correlations.parquet")
HGNC = os.path.join(DATA, "hgnc_complete_set.txt")
SINGLECELL = os.path.join(RESULTS, "Fig7B_per_patient_trans44.csv")
SINGLECELL_BULK = os.path.join(RESULTS, "Fig7_singlecell_vs_bulk_trans44.csv")
CNV_PARTIAL = os.path.join(RESULTS, "cnv_partial_correlation.csv")

GENE = "PTK2"
R_FLOOR = 0.30
FDR_MAX = 0.05
TOP_N = 500
MIN_COHORT_N = 100
REC_RULE = 0.50
CUT_OVERRIDE = 6
N_PERM = 1000
N_PERM_BAND = 10000
TOP_PER_WEAK = 15
MIN_D_GENES = 5
CAP_PER_CLASS = True
MIN_BAND = 3
SEED = 0

GSEA_LIBRARIES = ["GO_Biological_Process_2023", "MSigDB_Hallmark_2020"]
TF_LIBRARY = "TF_Perturbations_Followed_by_Expression"
GSEA_N_PERM = 200
GSEA_MIN_SET = 15
GSEA_MAX_SET = 500
GSEA_THREADS = 4
MIN_TESTED = 5
MIN_SIG = 2

PUBLISHED_CYTOBANDS = ["2q33.1", "6p24.3", "2p14", "13q14.11", "5q13.2",
                       "2p15", "2p25.1", "1q42.3", "3q26.33", "3q27.2"]

ALPHA = 0.05
MM = 1 / 25.4
INK = "#000000"
MUTED = "#3d3d3d"
GRID = "#d9d9d9"
BAR = "#4a6fa5"
RED = "#c0272d"
GREY = "#9a9a9a"
BLUE = "#2b5d8a"

FONT = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.linewidth": .5,
    "xtick.major.width": .5,
    "ytick.major.width": .5,
    "axes.edgecolor": MUTED,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "savefig.dpi": 600,
    "figure.dpi": 150,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def out(name):
    return os.path.join(RESULTS, name)


def gsea(name):
    return os.path.join(GSEA, name)


def figure(name):
    return os.path.join(FIGURES, name)
