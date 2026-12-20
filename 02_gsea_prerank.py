"""Run preranked GSEA on every cohort and the transcription-factor enrichment on the frozen trans program."""

import json
import warnings

import pandas as pd
import gseapy

import config as cfg

warnings.filterwarnings("ignore")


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


def ranked(cor, cohort, canon):
    s = cor[cor.cohort == cohort].set_index("gene").r.dropna()
    s = s.rename(index=canon)
    return s.groupby(level=0).max().sort_values(ascending=False)


def prerank_all(cor, scores, canon):
    rows = []
    for i, coh in enumerate(scores.cohort, 1):
        rnk = ranked(cor, coh, canon)
        print(f"[{i}/{len(scores)}] {coh}  {len(rnk):,} genes", flush=True)
        for lib in cfg.GSEA_LIBRARIES:
            try:
                pre = gseapy.prerank(rnk=rnk, gene_sets=lib,
                                     permutation_num=cfg.GSEA_N_PERM,
                                     min_size=cfg.GSEA_MIN_SET,
                                     max_size=cfg.GSEA_MAX_SET,
                                     threads=cfg.GSEA_THREADS, seed=cfg.SEED,
                                     no_plot=True, outdir=None)
            except Exception as e:
                print(f"    {lib}: FAILED {type(e).__name__}: {e}")
                continue
            d = pre.res2d.copy()
            d["cohort"], d["library"] = coh, lib
            rows.append(d)
            top = d.reindex(d.NES.astype(float).abs()
                            .sort_values(ascending=False).index).head(2)
            for _, r in top.iterrows():
                print(f"    {lib[:18]:18s} NES={float(r.NES):+5.2f} "
                      f"FDR={float(r['FDR q-val']):.3f}  {str(r.Term)[:58]}")
    if not rows:
        raise SystemExit("no GSEA results - check network access to Enrichr")
    return pd.concat(rows, ignore_index=True)


def tier_contrast(g):
    g["sig"] = g["FDR q-val"] < 0.05
    agg = (g.groupby(["library", "Term", "tier"], observed=True)
           .agg(mean_NES=("NES", "mean"), n_sig=("sig", "sum"),
                n_cohorts=("cohort", "nunique")).reset_index())
    p = agg.pivot_table(index=["library", "Term"], columns="tier",
                        values=["mean_NES", "n_sig"]).fillna(0)
    p.columns = [f"{a}_{b}" for a, b in p.columns]
    for col in ("mean_NES_Strong", "mean_NES_Weak", "n_sig_Strong", "n_sig_Weak"):
        if col not in p.columns:
            p[col] = 0.0
    p["delta_NES"] = p.mean_NES_Strong - p.mean_NES_Weak
    return p.reset_index().sort_values("delta_NES", ascending=False)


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
    print(d.head(10)[show].round(4).to_string(index=False))
    return d


def main():
    cor = pd.read_parquet(cfg.CORRELATIONS)
    gs = pd.read_csv(cfg.out("GENESET_FROZEN.csv"))
    scores = pd.read_csv(cfg.out("cohort_scores_frozen.csv"))
    meta = json.load(open(cfg.out("geneset_frozen.json")))
    print(f"frozen set: {meta['n_trans']} trans · {meta['n_cis']} cis · "
          f"cut k>={meta['recurrence_cut']} of {meta['n_definers']}")

    hg = pd.read_csv(cfg.HGNC, sep="\t", low_memory=False)
    canon = canonical_symbols(hg, set(cor.gene.unique()))
    trans = sorted({canon.get(g, g) for g in gs.loc[gs["class"] == "trans", "gene"]})
    background = [l.strip() for l in open(cfg.out("geneset_background_current.txt"))
                  if l.strip()]
    print(f"current symbols: {len(trans)} trans · {len(background):,} background")

    g = prerank_all(cor, scores, canon)
    for c in ("NES", "FDR q-val", "NOM p-val"):
        g[c] = pd.to_numeric(g[c], errors="coerce")
    g = g.merge(scores[["cohort", "tier", "mean_r_trans"]], on="cohort", how="left")
    g.to_csv(cfg.gsea("gsea_per_cohort.csv"), index=False)

    p = tier_contrast(g)
    p.to_csv(cfg.gsea("gsea_tier_contrast.csv"), index=False)
    print("\n=== terms strongest in CONFORMING cohorts (Strong tier) ===")
    print(p.head(15)[["Term", "mean_NES_Strong", "mean_NES_Weak",
                      "n_sig_Strong", "delta_NES"]].round(2).to_string(index=False))
    print("\n=== terms strongest in NONCONFORMING cohorts (Weak tier) ===")
    print(p.tail(15)[["Term", "mean_NES_Strong", "mean_NES_Weak",
                      "n_sig_Weak", "delta_NES"]].round(2).to_string(index=False))

    t_tf = enrichr(trans, "trans program", background)
    pan = (cor.groupby("gene").r.mean().rename(index=canon)
           .groupby(level=0).max().sort_values(ascending=False))
    ptk2_top = [g_ for g_ in pan.index if g_ in set(background)][:len(trans)]
    p_tf = enrichr(ptk2_top, "PTK2 top correlates", background)

    if len(t_tf) and len(p_tf):
        a = set(t_tf.loc[t_tf["Adjusted P-value"] < 0.05, "Term"])
        b = set(p_tf.loc[p_tf["Adjusted P-value"] < 0.05, "Term"])
        print(f"\nTF overlap: {len(a & b)} shared · {len(a - b)} unique to the "
              f"trans program · {len(b - a)} unique to PTK2 top correlates")
        if a & b:
            print("  shared: " + ", ".join(sorted(a & b)[:12]))
        pd.DataFrame({"Term": sorted(a | b),
                      "in_trans_program": [t in a for t in sorted(a | b)],
                      "in_PTK2_top": [t in b for t in sorted(a | b)]}
                     ).to_csv(cfg.gsea("tf_overlap.csv"), index=False)
    pd.concat([t_tf, p_tf], ignore_index=True).to_csv(
        cfg.gsea("tf_enrichment.csv"), index=False)
    print("\nwritten: gsea_per_cohort.csv, gsea_tier_contrast.csv, "
          "tf_enrichment.csv, tf_overlap.csv")


if __name__ == "__main__":
    main()
