"""Draw Figure 6, the cis and trans co-expression heatmaps with the conforming score, and Supplementary Figure S3."""

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.cluster.hierarchy import linkage, leaves_list

import config as cfg

SHOW_TIERS = True
CLUSTER_COLS = True
ROW_BY_PANEL = True
SHOW_BANDS = True
TIER_NAME = {"Strong": "Strongly\nconforming",
             "Intermediate": "Conforming",
             "Weak": "Non-\nconforming"}

BIN_W, BIN_MAX = 0.10, 0.90
BOUNDS = [round(x, 2) for x in np.arange(0.0, BIN_MAX + 1e-9, BIN_W)]
STEPS = ["#fff5f0", "#fee0d2", "#fcbba1", "#fc9272", "#fb6a4a",
         "#ef3b2c", "#cb181d", "#a50f15", "#67000d"][:len(BOUNDS) - 1]
ZERO_GREY, NA_COLOR = "#c2c2c2", "#f2f2f2"
CELL_LW = .35

mpl.rcParams.update(dict(cfg.FONT, **{
    "font.size": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7}))

cmap = ListedColormap(STEPS)
cmap.set_bad(NA_COLOR)
cmap.set_under(ZERO_GREY)
cmap.set_over(STEPS[-1])
norm = BoundaryNorm(BOUNDS, cmap.N)


def load():
    a = pd.read_csv(cfg.out("fig6A_cis_matrix.csv"), index_col=0)
    b = pd.read_csv(cfg.out("fig6B_trans_matrix.csv"), index_col=0)
    sc = pd.read_csv(cfg.out("fig6C_scores.csv"))
    d = pd.read_csv(cfg.out("fig6D_weak_topgenes.csv"), index_col=0)
    gs = pd.read_csv(cfg.out("GENESET_FROZEN.csv"))
    current = dict(zip(gs.gene, gs.get("symbol_current", gs.gene)))
    band = dict(zip(gs.gene, gs.get("cytoband", pd.Series("", index=gs.index))))
    bands_b = [str(band.get(c, "") or "") for c in b.columns]
    bands_d = [str(band.get(c, "") or "") for c in d.columns]
    for m in (a, b, d):
        m.columns = [current.get(c, c) for c in m.columns]
    order = sc.cohort.tolist()
    return a.reindex(order), b, sc, d, bands_b, bands_d


def cluster_cols(m, extra=None):
    if not CLUSTER_COLS or m.shape[1] < 3:
        return (m, extra) if extra is not None else m
    idx = leaves_list(linkage(m.fillna(0.0).T.values, method="average",
                              metric="euclidean"))
    out = m.iloc[:, idx]
    return (out, [extra[i] for i in idx]) if extra is not None else out


def rank_rows(m):
    if not ROW_BY_PANEL:
        return m
    return m.loc[m.mean(axis=1).sort_values(ascending=False).index]


def cellgrid(ax, m):
    ax.set_yticks(np.arange(-.5, len(m), 1), minor=True)
    if m.shape[1] <= 110:
        ax.set_xticks(np.arange(-.5, m.shape[1], 1), minor=True)
    ax.grid(which="minor", color="black", lw=CELL_LW)
    ax.tick_params(which="minor", length=0)


def heat(ax, m, xlab, fs, sc=None, bands=None, tiers=False, ylab_fs=7):
    im = ax.imshow(np.ma.masked_invalid(m.values), aspect="auto", cmap=cmap,
                   norm=norm, interpolation="nearest")
    ax.set_yticks(range(len(m)))
    ax.set_yticklabels(m.index, fontsize=ylab_fs, color=cfg.INK)
    ax.set_xticks(range(m.shape[1]))
    ax.set_xticklabels(m.columns, rotation=90, fontsize=fs, color=cfg.INK)
    ax.set_xlabel(xlab, labelpad=3)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    cellgrid(ax, m)
    if bands:
        top = ax.secondary_xaxis("top")
        top.set_xticks(range(m.shape[1]))
        top.set_xticklabels(bands, rotation=90, fontsize=fs - .5, color=cfg.MUTED)
        top.tick_params(length=0)
        for sp in top.spines.values():
            sp.set_visible(False)
    if tiers and SHOW_TIERS:
        t = sc.tier.tolist()
        for i in range(1, len(t)):
            if t[i] != t[i - 1]:
                ax.axhline(i - .5, color="w", lw=1.6, zorder=5)
    return im


def colourbar(fig, im, rect):
    cb = fig.colorbar(im, cax=fig.add_axes(rect), orientation="horizontal",
                      spacing="uniform", ticks=BOUNDS, extend="min")
    cb.set_label("Spearman $\\rho$ with PTK2   (grey: $\\rho\\leq$0)",
                 labelpad=2, fontsize=7)
    cb.ax.tick_params(labelsize=6, length=2, width=.5, colors=cfg.INK)
    cb.outline.set_linewidth(.5)


def score_panel(fig, ax, sc, bw, right, y_note):
    y = np.arange(len(sc))
    ax.barh(y, sc.mean_r_trans, height=.70, color=cfg.BAR, edgecolor="none", zorder=3)
    ax.scatter(sc.null_mean + 1.96 * sc.null_sd, y, marker="|", s=26,
               linewidths=.9, color=cfg.INK, zorder=4)
    ax.set_ylim(len(sc) - .5, -.5)
    ax.set_yticks([])
    ax.set_xlim(0, sc.mean_r_trans.max() * 1.16)
    ax.set_xlabel("Mean $\\rho$", labelpad=3)
    ax.grid(axis="x", color=cfg.GRID, lw=.4, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for yy, zz in zip(y, sc.z):
        ax.text(.985, yy, f"{zz:.0f}", transform=ax.get_yaxis_transform(),
                va="center", ha="right", fontsize=6, color=cfg.INK)
    if SHOW_TIERS:
        t = sc.tier.tolist()
        for i in range(1, len(t)):
            if t[i] != t[i - 1]:
                ax.axhline(i - .5, color=cfg.GRID, lw=.6)
    fig.text(bw + .055, y_note,
             "bar: observed    |: 95th percentile of the\n"
             "expression-matched null    numeral: z",
             fontsize=6, color=cfg.MUTED, ha="left", va="top", linespacing=1.6)


def tier_brackets(fig, sc, y0, y1, xb):
    tl = sc.tier.astype(str).tolist()
    rowh = (y1 - y0) / len(tl)
    i = 0
    while i < len(tl):
        j = i
        while j + 1 < len(tl) and tl[j + 1] == tl[i]:
            j += 1
        top, bot = y1 - i * rowh, y1 - (j + 1) * rowh
        fig.add_artist(plt.Line2D([xb, xb], [bot + .003, top - .003],
                                  color=cfg.INK, lw=.9))
        for yy in (bot + .003, top - .003):
            fig.add_artist(plt.Line2D([xb, xb + .006], [yy, yy],
                                      color=cfg.INK, lw=.9))
        fig.text(xb - .008, (top + bot) / 2, TIER_NAME.get(tl[i], tl[i]),
                 fontsize=6.5, color=cfg.INK, ha="right", va="center",
                 linespacing=1.3)
        i = j + 1


def main():
    a, b, sc, d, bands_b, bands_d = load()
    b, bands_b = cluster_cols(b, bands_b)
    d, bands_d = cluster_cols(d, bands_d)
    d = rank_rows(d)

    rank = a.mean(axis=0).sort_values(ascending=False).index
    half = int(np.ceil(len(rank) / 2))
    a_main = rank_rows(cluster_cols(a[rank[:half]]))
    a_supp = rank_rows(cluster_cols(a[rank[half:]]))
    print(f"cis split: {a_main.shape[1]} in Figure 6a, {a_supp.shape[1]} in "
          f"Supplementary Figure S3 (ranked by mean correlation)")
    print(f"value range: cis {np.nanmin(a.values):+.3f} to {np.nanmax(a.values):+.3f} · "
          f"trans {np.nanmin(b.values):+.3f} to {np.nanmax(b.values):+.3f}")
    print(f"{int((a.values < 0).sum() + (b.values < 0).sum())} cells <= 0 in grey; "
          f"{len(STEPS)} bins of {BIN_W} from 0 to {BIN_MAX}")

    ordered = "clustered by co-expression profile" if CLUSTER_COLS else \
              "ordered by mean correlation"
    rows = "cohorts ranked by this panel's mean" if ROW_BY_PANEL else \
           "cohorts in trans-score order"

    fh = 245.0
    fig = plt.figure(figsize=(180 * cfg.MM, fh * cfg.MM))
    left, right, bw, tl = .075, .985, .700, .170

    def y(mm):
        return mm / fh

    def lab(x, mm, t):
        fig.text(x, y(mm), t, fontsize=10, fontweight="bold", va="bottom")

    ax_a = fig.add_axes([left, y(197), right - left, y(42)])
    im_a = heat(ax_a, a_main,
                f"{a_main.shape[1]} of {a.shape[1]} chromosome 8q (cis) "
                f"transcripts, {ordered}; {rows}\nremaining {a_supp.shape[1]} "
                "in Supplementary Figure S3", fs=5)
    lab(.008, 240, "a")
    colourbar(fig, im_a, [right - .23, y(162), .23, y(3)])

    ax_b = fig.add_axes([tl, y(92), bw - tl, y(42)])
    heat(ax_b, b, f"{b.shape[1]} transcripts of the consensus trans program, "
         f"{ordered}", fs=6, sc=sc,
         bands=bands_b if SHOW_BANDS else None, tiers=True)
    lab(.008, 152, "b")
    if SHOW_TIERS:
        tier_brackets(fig, sc, y(92), y(134), .118)

    ax_c = fig.add_axes([bw + .055, y(92), right - bw - .055, y(42)])
    score_panel(fig, ax_c, sc, bw, right, y(78))
    lab(bw + .012, 152, "c")

    ax_d = fig.add_axes([left, y(29), right - left, y(17)])
    im_d = heat(ax_d, d, f"{d.shape[1]} transcripts, top "
                f"{d.shape[1] // max(len(d), 1)} per cohort, none belonging to "
                f"the consensus program, {ordered}", fs=5.5,
                bands=bands_d if SHOW_BANDS else None)
    lab(.008, 68, "d")
    colourbar(fig, im_d, [right - .23, y(62), .23, y(3)])

    for ext in ("pdf", "png"):
        fig.savefig(cfg.figure(f"Figure6.{ext}"), bbox_inches="tight", facecolor="w")
    print(f"written Figure6.pdf  ({a_main.shape[1]} cis, {b.shape[1]} trans, "
          f"{d.shape[1]} panel-d genes)")
    print("row order a:", " > ".join(a_main.index[:5]), "...")
    print("row order d:", " > ".join(d.index))
    plt.close(fig)

    sh = 100.0
    fig_s = plt.figure(figsize=(180 * cfg.MM, sh * cfg.MM))

    def ys(mm):
        return mm / sh

    ax_s = fig_s.add_axes([left, ys(38), right - left, ys(42)])
    im_s = heat(ax_s, a_supp, f"the remaining {a_supp.shape[1]} of {a.shape[1]} "
                f"chromosome 8q (cis) transcripts, {ordered}; {rows}", fs=5)
    fig_s.text(.008, ys(92), "Supplementary Figure S3", fontsize=10,
               fontweight="bold", va="bottom")
    fig_s.text(.008, ys(89), "PTK2 co-expression with the chromosome 8q "
               "transcripts not shown in Figure 6a. Same colour scale, "
               "clustering and\ncohort ranking; together the two panels cover "
               f"all {a.shape[1]} cis transcripts.", fontsize=6.5,
               color=cfg.INK, va="top", linespacing=1.5)
    colourbar(fig_s, im_s, [right - .23, ys(14), .23, ys(3)])
    for ext in ("pdf", "png"):
        fig_s.savefig(cfg.figure(f"FigureS3_cis.{ext}"), bbox_inches="tight",
                      facecolor="w")
    print(f"written FigureS3_cis.pdf  ({a_supp.shape[1]} cis genes)")
    plt.close(fig_s)


if __name__ == "__main__":
    main()
