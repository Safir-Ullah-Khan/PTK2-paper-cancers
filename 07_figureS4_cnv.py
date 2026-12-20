"""Draw Supplementary Figure S4, the copy-number control comparing raw and partial correlations for the cis and trans sets."""

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

import config as cfg

ADJ = "adj_both"
C_CIS, C_TRANS = "#b2182b", "#2166ac"
TIERMARK = {"Strong": "o", "Intermediate": "s", "Weak": "^"}

mpl.rcParams.update(dict(cfg.FONT, **{
    "font.size": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7}))


def dumbbell(ax, r, cls, colour, title, lo, hi):
    d = r[r.cls == cls].sort_values("raw", ascending=True).reset_index(drop=True)
    y = np.arange(len(d))
    for yy, row in zip(y, d.itertuples()):
        ax.plot([row.raw, getattr(row, ADJ)], [yy, yy], color=cfg.MUTED, lw=.7,
                zorder=2, solid_capstyle="round")
    ax.scatter(d.raw, y, s=16, facecolor="white", edgecolor=cfg.MUTED,
               linewidths=.7, zorder=3, label="raw")
    for tier, marker in TIERMARK.items():
        s = d[d.tier == tier]
        if len(s):
            ax.scatter(s[ADJ], s.index, s=20, marker=marker, color=colour,
                       edgecolor="none", zorder=4, label=f"adjusted · {tier}")
    ax.axvline(0, color=cfg.INK, lw=.6, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(d.cohort, fontsize=6.5)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("mean Spearman $\\rho$ with PTK2")
    ax.set_title(title, fontsize=8, pad=4)
    ax.grid(axis="x", color=cfg.GRID, lw=.4, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    med = (1 - d[ADJ] / d["raw"]).median()
    ax.text(.98, .02, f"median change  {-med:+.0%}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.5, color=colour)


def main():
    r = pd.read_csv(cfg.CNV_PARTIAL)
    lo = min(0.0, r[["raw", ADJ]].min().min()) - .02
    hi = r[["raw", ADJ]].max().max() + .04

    fig = plt.figure(figsize=(180 * cfg.MM, 115 * cfg.MM))
    ax_a = fig.add_axes([.095, .175, .345, .700])
    dumbbell(ax_a, r, "cis", C_CIS, "cis: 8q transcripts  \u2014  positive control", lo, hi)
    fig.text(.012, .915, "a", fontsize=10, fontweight="bold", va="bottom")
    ax_b = fig.add_axes([.560, .175, .345, .700])
    dumbbell(ax_b, r, "trans", C_TRANS, "trans: the consensus program", lo, hi)
    fig.text(.478, .915, "b", fontsize=10, fontweight="bold", va="bottom")

    handles, labels = ax_a.get_legend_handles_labels()
    ax_a.legend(handles, labels, frameon=False, fontsize=6, loc="upper left",
                bbox_to_anchor=(.015, .99), handletextpad=.4, labelspacing=.3)

    fig.text(.095, .095,
             "Open circles: raw correlation.  Filled: after removing 8q arm copy "
             "number and genome-wide aneuploidy (partial Spearman);\nmarker shape "
             "gives the conforming tier.  Cis transcripts lie on 8q and attenuate "
             "as they must, confirming the covariate works.\nThe trans program "
             "does not attenuate, so it is not explained by amplicon dosage.",
             fontsize=6.5, color=cfg.INK, va="top", linespacing=1.6)

    for ext in ("pdf", "png"):
        fig.savefig(cfg.figure(f"FigureS4_cnv.{ext}"), bbox_inches="tight",
                    facecolor="w")

    c, t = r[r.cls == "cis"], r[r.cls == "trans"]
    print(f"cis   median attenuation {(1 - c[ADJ] / c['raw']).median():+.1%}  (control)")
    print(f"trans median attenuation {(1 - t[ADJ] / t['raw']).median():+.1%}")
    for tier in ("Strong", "Intermediate", "Weak"):
        s = t[t.tier == tier]
        print(f"  trans {tier:12s} raw {s.raw.mean():.3f} -> {s[ADJ].mean():.3f}")
    plt.close(fig)


if __name__ == "__main__":
    main()
