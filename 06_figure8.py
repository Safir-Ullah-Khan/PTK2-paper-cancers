"""Draw Figure 8, the chromosome-arm enrichment, the tier pathway contrast, pathway sharing and transcription factors."""

import re

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

import config as cfg

TOP_TERMS = 10
FDR_CUT = 0.05
C_STRONG, C_WEAK, C_MID = "#b2182b", "#2166ac", "#9e9e9e"

mpl.rcParams.update(dict(cfg.FONT, **{
    "font.size": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "xtick.major.size": 2, "ytick.major.size": 2}))


def shorten(t, n=34):
    t = re.sub(r"\s*\(GO:\d+\)\s*$", "", str(t))
    return t if len(t) <= n else t[:n - 1] + "\u2026"


def clean(ax, keep=("left", "bottom")):
    for s in ax.spines:
        if s not in keep:
            ax.spines[s].set_visible(False)


def load():
    arm = pd.read_csv(cfg.out("fig7_arm_enrichment.csv"))
    contrast = pd.read_csv(cfg.gsea("gsea_tier_contrast.csv"))
    per_cohort = pd.read_csv(cfg.gsea("gsea_per_cohort.csv"))
    try:
        tf = pd.read_csv(cfg.gsea("tf_overlap.csv"))
    except FileNotFoundError:
        tf = pd.DataFrame()
    try:
        bands = pd.read_csv(cfg.out("fig7_cytoband_enrichment.csv"))
    except FileNotFoundError:
        bands = pd.DataFrame()
    return arm, contrast, per_cohort, tf, bands


def panel_a(fig, arm, bands):
    ax = fig.add_axes([.085, .690, .270, .255])
    a = arm.sort_values("fold")
    cols = [C_STRONG if q < FDR_CUT else C_MID for q in a.fdr]
    y = np.arange(len(a))
    ax.barh(y, a.fold, color=cols, height=.68, edgecolor="none", zorder=3)
    ax.axvline(1, color=cfg.INK, lw=.6, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(a.key, fontsize=7)
    ax.set_xlabel("fold enrichment over the tested gene background")
    ax.grid(axis="x", color=cfg.GRID, lw=.4, zorder=0)
    ax.set_axisbelow(True)
    clean(ax, keep=("bottom",))
    ax.tick_params(axis="y", length=0)
    for y_, r in zip(y, a.itertuples()):
        ax.text(r.fold + .12, y_, f"{int(r.observed)}/{r.expected:.1f}   "
                f"q={r.fdr:.3f}", va="center", fontsize=5.5,
                color=cfg.INK if r.fdr < FDR_CUT else cfg.MUTED)
    ax.set_xlim(0, a.fold.max() * 1.55)
    nb = int((bands.fdr < FDR_CUT).sum()) if len(bands) and "fdr" in bands else 0
    fig.text(.085, .638, f"red: FDR < {FDR_CUT};  observed/expected shown\n"
             f"at cytoband resolution, {nb} bands reach FDR < {FDR_CUT}",
             fontsize=5.5, color=cfg.MUTED, va="top")
    return ax


def panel_b(fig, contrast):
    ax = fig.add_axes([.620, .690, .270, .255])
    up = contrast[contrast.n_sig_Strong >= 2].nlargest(TOP_TERMS, "delta_NES")
    dn = contrast[contrast.n_sig_Weak >= 2].nsmallest(TOP_TERMS, "delta_NES")
    sel = pd.concat([dn.iloc[::-1], up]).reset_index(drop=True)
    y = np.arange(len(sel))
    cl = [C_STRONG if d > 0 else C_WEAK for d in sel.delta_NES]
    ax.hlines(y, 0, sel.delta_NES, color=cl, lw=1.6, zorder=3)
    size = 6 + 3.2 * np.maximum(sel.n_sig_Strong, sel.n_sig_Weak)
    ax.scatter(sel.delta_NES, y, s=size, color=cl, zorder=4, edgecolor="none")
    ax.axvline(0, color=cfg.INK, lw=.6)
    ax.set_yticks(y)
    ax.set_yticklabels([shorten(t) for t in sel.Term], fontsize=5.5)
    ax.set_xlabel("$\\Delta$NES   (conforming $-$ nonconforming)")
    ax.grid(axis="x", color=cfg.GRID, lw=.4, zorder=0)
    ax.set_axisbelow(True)
    clean(ax, keep=("bottom",))
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-.8, len(sel) - .2)
    fig.text(.620, .638, "marker size: cohorts reaching FDR < 0.05\n"
             "red: higher in conforming;  blue: higher in nonconforming",
             fontsize=5.5, color=cfg.MUTED, va="top")
    return ax


def panel_c(fig, per_cohort):
    ax = fig.add_axes([.085, .300, .270, .225])
    per_cohort["sig"] = pd.to_numeric(per_cohort["FDR q-val"],
                                      errors="coerce") < FDR_CUT
    rec = (per_cohort[per_cohort.sig]
           .groupby(["tier", "Term"], observed=True).cohort.nunique()
           .reset_index(name="k"))
    tab = (rec.pivot_table(index="k", columns="tier", values="Term",
                           aggfunc="count").fillna(0).astype(int))
    tab.to_csv(cfg.gsea("gsea_term_sharing.csv"))
    order = [t for t in ("Strong", "Intermediate", "Weak") if t in tab.columns]
    colour = {"Strong": C_STRONG, "Intermediate": C_MID, "Weak": C_WEAK}
    w = .8 / len(order)
    for i, t in enumerate(order):
        ax.bar(tab.index + (i - (len(order) - 1) / 2) * w, tab[t], width=w,
               color=colour[t], label=t, edgecolor="none", zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(sorted(tab.index))
    ax.set_xlabel("cohorts within the tier reaching FDR < 0.05")
    ax.set_ylabel("pathways")
    ax.grid(axis="y", color=cfg.GRID, lw=.4, zorder=0)
    ax.set_axisbelow(True)
    clean(ax)
    ax.legend(frameon=False, fontsize=6, loc="upper right", handlelength=1.1)
    hi = {t: int(tab.loc[tab.index >= 6, t].sum()) if (tab.index >= 6).any() else 0
          for t in order}
    fig.text(.085, .250, "pathways shared by 6+ cohorts of the tier:  " +
             ",  ".join(f"{t} {hi[t]}" for t in order) +
             "\na tier with none is a position on a gradient, not a group",
             fontsize=5.5, color=cfg.MUTED, va="top")
    return ax


def panel_d(fig, tf):
    ax = fig.add_axes([.620, .300, .270, .225])
    if len(tf):
        tf["tf"] = tf.Term.astype(str).str.split().str[0]
        g = tf.groupby("tf")[["in_trans_program", "in_PTK2_top"]].any()
        both = sorted(g.index[g.in_trans_program & g.in_PTK2_top])
        tonly = sorted(g.index[g.in_trans_program & ~g.in_PTK2_top])
        ponly = sorted(g.index[~g.in_trans_program & g.in_PTK2_top])
        ax.bar([0, 1, 2], [len(tonly), len(both), len(ponly)],
               color=[C_STRONG, "#7b3294", C_MID], width=.62,
               edgecolor="none", zorder=3)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["trans program\nonly", "shared",
                            "PTK2 top\ncorrelates only"], fontsize=6.5)
        ax.set_ylabel("transcription factors (adj. $P$ < 0.05)")
        ax.grid(axis="y", color=cfg.GRID, lw=.4, zorder=0)
        ax.set_axisbelow(True)
        clean(ax)
        for x_, n_ in zip([0, 1, 2], [len(tonly), len(both), len(ponly)]):
            ax.text(x_, n_ + .4, str(n_), ha="center", fontsize=7, color=cfg.INK)
        ax.set_ylim(0, max(len(tonly), len(both), len(ponly)) * 1.25)

        def wrap(names, per=8):
            return "\n".join(", ".join(names[i:i + per])
                             for i in range(0, len(names), per))

        fig.text(.620, .250, "shared: " + wrap(both) + "\ntrans only: " +
                 wrap(tonly), fontsize=5.5, color=cfg.INK, va="top",
                 linespacing=1.6)
        print(f"TF panel: {len(tonly)} trans-only, {len(both)} shared, "
              f"{len(ponly)} PTK2-only")
    else:
        ax.text(.5, .5, "tf_overlap.csv not found", ha="center",
                transform=ax.transAxes)
    fig.text(.620, .178, "compared with PTK2's own top pan-cancer correlates, "
             "matched in size\nand built without the recurrence requirement",
             fontsize=5.5, color=cfg.MUTED, va="top", linespacing=1.5)
    return ax


def main():
    arm, contrast, per_cohort, tf, bands = load()
    fig = plt.figure(figsize=(180 * cfg.MM, 182 * cfg.MM))

    def lab(x, y, t):
        fig.text(x, y, t, fontsize=10, fontweight="bold", va="bottom")

    panel_a(fig, arm, bands)
    lab(.010, .952, "a")
    panel_b(fig, contrast)
    lab(.470, .952, "b")
    panel_c(fig, per_cohort)
    lab(.010, .540, "c")
    panel_d(fig, tf)
    lab(.470, .540, "d")

    for ext in ("pdf", "png"):
        fig.savefig(cfg.figure(f"Figure8.{ext}"), bbox_inches="tight", facecolor="w")
    print("written Figure8.pdf and .png")
    print("arm enrichment, FDR<0.05:",
          ", ".join(f"{r.key} {r.fold:.1f}x"
                    for r in arm[arm.fdr < FDR_CUT].itertuples()))
    plt.close(fig)


if __name__ == "__main__":
    main()
