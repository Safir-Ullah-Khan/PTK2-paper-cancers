"""Rebuild the GSEA tier contrast and the transcription-factor analysis from the saved per-cohort results, averaging each term only over the cohorts where it was tested."""

import numpy as np
import pandas as pd
import gseapy

import config as cfg


def canonical_symbols(hg, in_data):
    live = set(hg.symbol.dropna())
    cand = {}
    for col, rank in (("alias_symbol", 1), ("prev_symbol", 2)):
        if col not in hg.columns:
            continue
        sub = hg[[col, "symbol"]].dropna()
        for names, cur in zip(sub[col].astype(str), sub.symbol.astype(str)):
            for a in names.split("|"):
                a = a.strip()
                if a and a not in live:
                    cand.setdefault(a, {}).setdefault(rank, set()).add(cur)
    canon = {}
    for old in in_data - live:
        t = (cand.get(old) or {}).get(2) or (cand.get(old) or {}).get(1)
        if t and len(t) == 1 and next(iter(t)) not in in_data:
            canon[old] = next(iter(t))
    return canon


def contrast(g):
    agg = (g.groupby(["library", "Term", "tier"], observed=True)
           .agg(mean_NES=("NES", "mean"), n_tested=("cohort", "nunique"),
                n_sig=("sig", "sum")).reset_index())
    w = agg.pivot_table(index=["library", "Term"], columns="tier",
                        values=["mean_NES", "n_tested", "n_sig"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    for c in ("mean_NES_Strong", "mean_NES_Weak", "n_tested_Strong",
              "n_tested_Weak", "n_sig_Strong", "n_sig_Weak"):
        if c not in w.columns:
            w[c] = np.nan
    w = w.reset_index()
    before = len(w)
    w = w[(w.n_tested_Strong >= cfg.MIN_TESTED) & (w.n_tested_Weak >= cfg.MIN_TESTED)]
    print(f"terms comparable across both tiers: {len(w):,} of {before:,} "
          f"(dropped {before - len(w):,} tested in fewer than {cfg.MIN_TESTED} "
          "cohorts of either tier)")
    w["delta_NES"] = w.mean_NES_Strong - w.mean_NES_Weak
    return w.sort_values("delta_NES", ascending=False)


def enrichr(genes, label, background):
    try:
        d = gseapy.enrichr(gene_list=list(genes), gene_sets=cfg.TF_LIBRARY,
                           background=list(background), outdir=None).results.copy()
    except Exception as ex:
        print(f"{label}: FAILED {type(ex).__name__}: {ex}")
        return pd.DataFrame()
    d["Adjusted P-value"] = pd.to_numeric(d["Adjusted P-value"], errors="coerce")
    d = d.sort_values("Adjusted P-value")
    d["source"] = label
    show = [c for c in ("Term", "Overlap", "Odds Ratio", "Combined Score",
                        "P-value", "Adjusted P-value") if c in d.columns]
    print(f"\n{label}: {int((d['Adjusted P-value'] < 0.05).sum())} TFs at "
          f"adj p<0.05 of {len(d)} tested")
    print(d.head(12)[show].round(4).to_string(index=False))
    return d


def main():
    g = pd.read_csv(cfg.gsea("gsea_per_cohort.csv"))
    scores = pd.read_csv(cfg.out("cohort_scores_frozen.csv"))
    gs = pd.read_csv(cfg.out("GENESET_FROZEN.csv"))
    cor = pd.read_parquet(cfg.CORRELATIONS)

    for c in ("NES", "FDR q-val"):
        g[c] = pd.to_numeric(g[c], errors="coerce")
    g = g.dropna(subset=["NES"])
    g["sig"] = g["FDR q-val"] < 0.05
    if "tier" not in g.columns:
        g = g.merge(scores[["cohort", "tier"]], on="cohort", how="left")
    print(f"cohorts per tier: {scores.tier.value_counts().to_dict()}")

    w = contrast(g)
    w.round(3).to_csv(cfg.gsea("gsea_tier_contrast.csv"), index=False)

    cols = ["Term", "mean_NES_Strong", "mean_NES_Weak", "n_sig_Strong",
            "n_sig_Weak", "delta_NES"]
    up = w[w.n_sig_Strong >= cfg.MIN_SIG].head(15)
    dn = w[w.n_sig_Weak >= cfg.MIN_SIG].tail(15).iloc[::-1]
    print(f"\n=== enriched in CONFORMING cohorts (significant in >={cfg.MIN_SIG}) ===")
    print(up[cols].round(2).to_string(index=False) if len(up) else "  none")
    print(f"\n=== enriched in NONCONFORMING cohorts (significant in >={cfg.MIN_SIG}) ===")
    print(dn[cols].round(2).to_string(index=False) if len(dn) else "  none")

    rec = (g[g.sig].groupby(["tier", "Term"], observed=True).cohort.nunique()
           .reset_index(name="k"))
    print("\nterms significant in k cohorts of a tier")
    print(rec.pivot_table(index="k", columns="tier", values="Term",
                          aggfunc="count").fillna(0).astype(int).to_string())

    hg = pd.read_csv(cfg.HGNC, sep="\t", low_memory=False)
    canon = canonical_symbols(hg, set(cor.gene.unique()))
    trans = sorted({canon.get(x, x) for x in gs.loc[gs["class"] == "trans", "gene"]})
    background = [l.strip() for l in open(cfg.out("geneset_background_current.txt"))
                  if l.strip()]

    t_tf = enrichr(trans, "trans program", background)
    pan = (cor.groupby("gene").r.mean().rename(index=canon)
           .groupby(level=0).max().sort_values(ascending=False))
    ptk2_top = [x for x in pan.index if x in set(background)][:len(trans)]
    p_tf = enrichr(ptk2_top, "PTK2 top correlates", background)

    if len(t_tf) and len(p_tf):
        a = set(t_tf.loc[t_tf["Adjusted P-value"] < .05, "Term"])
        b = set(p_tf.loc[p_tf["Adjusted P-value"] < .05, "Term"])
        print(f"\nTF overlap: {len(a & b)} shared · {len(a - b)} unique to the "
              f"trans program · {len(b - a)} unique to PTK2 top correlates")
        if a & b:
            print("  shared: " + ", ".join(sorted(a & b)[:15]))
        if a - b:
            print("  trans only: " + ", ".join(sorted(a - b)[:15]))
        pd.DataFrame({"Term": sorted(a | b),
                      "in_trans_program": [t in a for t in sorted(a | b)],
                      "in_PTK2_top": [t in b for t in sorted(a | b)]}
                     ).to_csv(cfg.gsea("tf_overlap.csv"), index=False)
    pd.concat([t_tf, p_tf], ignore_index=True).to_csv(
        cfg.gsea("tf_enrichment.csv"), index=False)
    print("\nrewritten: gsea_tier_contrast.csv, tf_enrichment.csv, tf_overlap.csv")


if __name__ == "__main__":
    main()
