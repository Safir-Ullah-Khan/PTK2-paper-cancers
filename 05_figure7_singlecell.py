"""Draw Figure 7, the within-tumour single-cell co-expression result, and Supplementary Figure S5."""

import json

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg

matplotlib.rcParams.update(dict(cfg.FONT, **{
    "font.size": 9, "axes.linewidth": .9, "axes.titlecolor": cfg.INK,
    "xtick.labelcolor": cfg.INK, "ytick.labelcolor": cfg.INK,
    "xtick.major.width": .9, "ytick.major.width": .9}))


def despine(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def load():
    p = pd.read_csv(cfg.SINGLECELL)
    d = p.dropna(subset=["z"]).copy()
    d["sig"] = d.p < cfg.ALPHA
    bad = d.cancer.str.contains("gallbladder|cholangio", case=False, na=False)
    d.loc[bad, "tcga"] = ""
    d["label"] = d.patient.astype(str).str.replace(r"-1[A-Z]$", "", regex=True)
    return p, d


def panel_a(fig, gs, d, n_tot, n_sig, wilcoxon_p):
    s = d[d.sig].sort_values("z", ascending=False)
    ax = fig.add_subplot(gs[0, :])
    ax.bar(range(len(s)), s.z, color=cfg.RED, edgecolor="none", width=.80)
    ax.axhline(0, color=cfg.INK, lw=1.0)
    ax.axhline(stats.norm.ppf(1 - cfg.ALPHA), ls="--", color=cfg.INK, lw=.9)
    ax.set_xlim(-.8, len(s) - .2)
    ax.set_xticks(range(len(s)))
    ax.set_xticklabels(s.label, rotation=90, fontsize=4.2, color=cfg.INK)
    ax.tick_params(axis="x", length=1.8, pad=1.5)
    ax.tick_params(axis="y", labelsize=9)
    ax.set_ylabel("z vs expression-matched null", fontsize=10, labelpad=6)
    ax.set_title(f"{n_sig} of {n_tot} tumours ({n_sig / n_tot:.0%}) exceed their "
                 f"own null   ·   median z = {d.z.median():+.2f}   ·   "
                 f"Wilcoxon p = {wilcoxon_p:.0e}\nsignificant tumours shown; the "
                 f"{n_tot - n_sig} non-significant tumours are listed in Table S16",
                 fontsize=9, pad=9, color=cfg.INK)
    despine(ax)
    return ax


def panel_b(fig, gs, d):
    ax = fig.add_subplot(gs[1, 0])
    g = d[d.tcga != ""]
    order = g.groupby("tcga").z.median().sort_values().index.tolist()
    jit = np.random.default_rng(cfg.SEED)
    for i, c in enumerate(order):
        sub = g[g.tcga == c]
        ax.scatter(sub.z, np.full(len(sub), i) + jit.normal(0, .11, len(sub)),
                   s=13, color=np.where(sub.sig, cfg.RED, cfg.GREY),
                   edgecolor="none", alpha=.9, zorder=2)
        ax.plot([sub.z.median()] * 2, [i - .34, i + .34], color=cfg.INK, lw=2.2,
                solid_capstyle="butt", zorder=4)
    ax.axvline(stats.norm.ppf(1 - cfg.ALPHA), ls="--", color=cfg.INK, lw=.9, zorder=1)
    ax.axvline(0, color=cfg.INK, lw=.9, zorder=1)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{c}  ({(g.tcga == c).sum()})" for c in order],
                       fontsize=9, color=cfg.INK)
    ax.set_ylim(-.7, len(order) - .3)
    ax.set_xlabel("z vs expression-matched null", fontsize=10, labelpad=4)
    ax.tick_params(axis="x", labelsize=9)
    zmax = float(g.z.max())
    ax.set_xlim(float(g.z.min()) - .4, zmax + 1.7)
    for i, c in enumerate(order):
        ax.text(zmax + .35, i, f"{g[g.tcga == c].sig.mean():.0%}", fontsize=8.5,
                va="center", ha="left", color=cfg.INK)
    ax.text(zmax + .35, len(order) - .3, "sig.", fontsize=8.5, va="center",
            ha="left", color=cfg.INK, fontweight="bold")
    despine(ax)
    return ax


def panel_c(fig, gs, d, paired_p):
    ax = fig.add_subplot(gs[1, 1])
    b = d.dropna(subset=["mean_r", "bg_mean_r"])
    for _, r in b.iterrows():
        ax.plot([0, 1], [r.bg_mean_r, r.mean_r], color="#dcdcdc", lw=.3, zorder=1)
    ax.scatter(np.zeros(len(b)), b.bg_mean_r, s=11, color=cfg.GREY,
               edgecolor="none", zorder=2)
    ax.scatter(np.ones(len(b)), b.mean_r, s=11, color=cfg.RED,
               edgecolor="none", zorder=2)
    mb, mt = b.bg_mean_r.median(), b.mean_r.median()
    ax.plot([0, 1], [mb, mt], color=cfg.INK, lw=2.6, zorder=4, solid_capstyle="round")
    ax.scatter([0, 1], [mb, mt], s=34, color=cfg.INK, zorder=5)
    ax.annotate(f"{mb:.3f}", (0, mb), xytext=(-9, 0), textcoords="offset points",
                fontsize=8.5, ha="right", va="center", color=cfg.INK)
    ax.annotate(f"{mt:.3f}", (1, mt), xytext=(9, 0), textcoords="offset points",
                fontsize=8.5, ha="left", va="center", color=cfg.INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["background\n300 random genes",
                        "trans consensus\n44 genes"], fontsize=9, color=cfg.INK)
    ax.set_xlim(-.55, 1.55)
    ax.set_ylabel("mean r with PTK2 across metacells", fontsize=10, labelpad=6)
    ax.tick_params(axis="y", labelsize=9)
    ax.set_title(f"paired within tumour · n = {len(b)} · p = {paired_p:.0e}",
                 fontsize=9, pad=8, color=cfg.INK)
    despine(ax)
    return ax, mb, mt


def diagnostic(fig, cell, x, y, xlabel, colour=None, colour_label=None):
    ax = fig.add_subplot(cell)
    sm = ax.scatter(x, y, c=(cfg.RED if colour is None else colour), s=20,
                    cmap=None if colour is None else "viridis",
                    edgecolor=cfg.INK, linewidth=.3)
    r, p = stats.spearmanr(x, y)
    ax.axhline(stats.norm.ppf(1 - cfg.ALPHA), ls="--", color=cfg.INK, lw=.9)
    ax.set_xlabel(xlabel, fontsize=10, labelpad=4)
    ax.set_ylabel("z vs expression-matched null", fontsize=10, labelpad=5)
    ax.tick_params(labelsize=9)
    ax.set_title(f"$\\rho$ = {r:+.2f}, p = " +
                 (f"{p:.0e}" if p < .001 else f"{p:.3f}"),
                 fontsize=9.5, pad=7, color=cfg.INK)
    despine(ax)
    if colour_label is not None:
        cb = fig.colorbar(sm, ax=ax, fraction=.045, pad=.03)
        cb.set_label(colour_label, fontsize=9)
        cb.ax.tick_params(labelsize=8)
        cb.outline.set_edgecolor(cfg.INK)
    return ax


def main():
    p, d = load()
    n_tot, n_sig = len(d), int(d.sig.sum())
    n_drop = int(p.z.isna().sum())
    wilcoxon_p = stats.wilcoxon(d.score - d.null_mean, alternative="greater").pvalue
    paired_p = stats.wilcoxon(d.mean_r, d.bg_mean_r, alternative="greater").pvalue
    print(f"{n_tot} scored · {n_sig} significant ({n_sig / n_tot:.0%}) · "
          f"median z {d.z.median():+.2f}")

    fig = plt.figure(figsize=(180 * cfg.MM, 172 * cfg.MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.50, 1.0], hspace=.60,
                          wspace=.38, left=.105, right=.975, top=.955, bottom=.075)
    ax_a = panel_a(fig, gs, d, n_tot, n_sig, wilcoxon_p)
    ax_b = panel_b(fig, gs, d)
    ax_c, mb, mt = panel_c(fig, gs, d, paired_p)
    for lab, ax, dx in (("a", ax_a, -.085), ("b", ax_b, -.34), ("c", ax_c, -.26)):
        ax.text(dx, 1.03, lab, transform=ax.transAxes, fontsize=13,
                fontweight="bold", va="bottom", ha="left", color=cfg.INK)
    for ext in ("pdf", "png"):
        fig.savefig(cfg.figure(f"Figure7_singlecell.{ext}"), bbox_inches="tight")
    print("written Figure7_singlecell.pdf / .png")
    plt.close(fig)

    f2 = plt.figure(figsize=(180 * cfg.MM, 150 * cfg.MM))
    g2 = f2.add_gridspec(2, 2, hspace=.42, wspace=.34, left=.105, right=.955,
                         top=.945, bottom=.085)
    a1 = diagnostic(f2, g2[0, 0], d.ptk2_detect, d.z, "PTK2 detection rate",
                    colour=d.ptk2_cv, colour_label="PTK2 CV across metacells")
    a2 = diagnostic(f2, g2[0, 1], d.ptk2_cv, d.z, "PTK2 CV across metacells")
    a3 = diagnostic(f2, g2[1, 0], d.n_meta, d.z, "metacells per tumour")

    a4 = f2.add_subplot(g2[1, 1])
    x = pd.read_csv(cfg.SINGLECELL_BULK)
    bz = "z" if "z" in x.columns else [c for c in x.columns if c.endswith("_z")][0]
    a4.scatter(x[bz], x.sc_median_z, s=46, color=cfg.BLUE, edgecolor=cfg.INK,
               linewidth=.5, zorder=3)
    for _, r in x.iterrows():
        a4.annotate(r.tcga, (r[bz], r.sc_median_z), fontsize=8.5, xytext=(5, 4),
                    textcoords="offset points", color=cfg.INK)
    rr, pp = stats.spearmanr(x[bz], x.sc_median_z)
    a4.set_xlabel("bulk cohort score (z vs null)", fontsize=10, labelpad=4)
    a4.set_ylabel("single-cell median z", fontsize=10, labelpad=5)
    a4.tick_params(labelsize=9)
    a4.set_title(f"$\\rho$ = {rr:+.2f}, p = {pp:.2f}  (n = {len(x)} cohorts)",
                 fontsize=9.5, pad=7, color=cfg.INK)
    a4.margins(.14)
    despine(a4)
    for lab, ax in zip("abcd", [a1, a2, a3, a4]):
        ax.text(-.19, 1.03, lab, transform=ax.transAxes, fontsize=13,
                fontweight="bold", va="bottom", ha="left", color=cfg.INK)
    for ext in ("pdf", "png"):
        f2.savefig(cfg.figure(f"FigureS5_singlecell_diagnostics.{ext}"),
                   bbox_inches="tight")
    print("written FigureS5_singlecell_diagnostics.pdf / .png")
    plt.close(f2)

    rm, pm = stats.spearmanr(d.n_meta, d.z)
    rd, pd_ = stats.spearmanr(d.ptk2_detect, d.z)
    rc, pc = stats.spearmanr(d.ptk2_cv, d.z)
    g = d[d.tcga != ""]
    per = (g.groupby("tcga").agg(n=("z", "size"), median_z=("z", "median"),
                                 frac_sig=("sig", "mean")).round(3)
           .sort_values("median_z", ascending=False))
    print("\nNUMBERS FOR THE RESULTS TEXT")
    print(f"  scored / attempted  : {n_tot} / {len(p)}   ({n_drop} below target floor)")
    print(f"  significant         : {n_sig} ({n_sig / n_tot:.0%})")
    print(f"  median z            : {d.z.median():+.2f}   Wilcoxon p = {wilcoxon_p:.2e}")
    print(f"  target vs random    : p = {paired_p:.2e}  (median {mb:.3f} -> {mt:.3f})")
    print(f"  z vs metacells      : rho = {rm:+.3f}, p = {pm:.3f}")
    print(f"  z vs detection      : rho = {rd:+.3f}, p = {pd_:.2e}")
    print(f"  z vs PTK2 CV        : rho = {rc:+.3f}, p = {pc:.3f}")
    print(f"  bulk concordance    : rho = {rr:+.3f}, p = {pp:.3f} (n = {len(x)})")
    print("\n" + per.to_string())

    json.dump(dict(n_scored=n_tot, n_sig=n_sig, frac_sig=round(n_sig / n_tot, 4),
                   median_z=round(float(d.z.median()), 3),
                   wilcoxon_p=float(wilcoxon_p), target_vs_random_p=float(paired_p),
                   rho_meta=round(rm, 3), rho_detect=round(rd, 3),
                   rho_cv=round(rc, 3), bulk_rho=round(float(rr), 3),
                   bulk_p=round(float(pp), 3), n_not_scored=n_drop),
              open(cfg.out("fig7_summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
