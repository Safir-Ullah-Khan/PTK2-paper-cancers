"""Freeze the PTK2 co-expression gene set and write every Figure 6 panel matrix and the chromosome enrichment tables."""

import json
import re

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

import config as cfg

rng = np.random.default_rng(cfg.SEED)


def load_locations(path):
    hg = pd.read_csv(path, sep="\t", low_memory=False)
    loc = {s: str(l) for s, l in zip(hg.symbol, hg.location) if pd.notna(l)}
    n_primary = len(loc)
    for col in ("prev_symbol", "alias_symbol"):
        if col not in hg.columns:
            continue
        sub = hg[[col, "location"]].dropna()
        for names, l in zip(sub[col].astype(str), sub.location.astype(str)):
            for a in names.split("|"):
                a = a.strip()
                if a and a not in loc:
                    loc[a] = l
    print(f"symbol map: {n_primary:,} current + {len(loc) - n_primary:,} "
          f"retired/alias = {len(loc):,}")
    return hg, loc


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
                if not a or a in live:
                    continue
                cand.setdefault(a, {}).setdefault(rank, set()).add(cur)
    canon, ambig, collide = {}, [], []
    for old in in_data - live:
        best = cand.get(old)
        if not best:
            continue
        tgt = best.get(2) or best.get(1)
        if len(tgt) != 1:
            ambig.append(old)
            continue
        new = next(iter(tgt))
        if new in in_data:
            collide.append((old, new))
            continue
        canon[old] = new
    print(f"canonical symbols: {len(canon):,} of {len(in_data):,} genes renamed · "
          f"{len(ambig):,} ambiguous left as-is · {len(collide):,} collided with a "
          f"symbol already in the matrix")
    return canon


def make_cyto(loc):
    def cyto(g):
        m = re.match(r"^(\d+|X|Y)([pq])(\d+(?:\.\d+)?)", loc.get(g, ""))
        return f"{m.group(1)}{m.group(2)}{m.group(3)}" if m else ""
    return cyto


def make_arm(loc):
    def arm(g):
        m = re.match(r"^(\d+|X|Y)([pq])", loc.get(g, ""))
        return f"{m.group(1)}{m.group(2)}" if m else ""
    return arm


def make_klass(loc):
    def klass(g):
        l = loc.get(g)
        if l is None or not re.match(r"^(\d+|X|Y)[pq]", l):
            return "unknown"
        return "cis" if l.startswith("8q") else "trans"
    return klass


def recurrence(cor, kl, definers):
    passing = cor[(cor.r >= cfg.R_FLOOR) & (cor.fdr < cfg.FDR_MAX)].copy()
    passing["class"] = passing.gene.map(kl)
    passing = passing[passing["class"] != "unknown"]
    keys = ["cohort", "class"] if cfg.CAP_PER_CLASS else ["cohort"]
    cap = (passing[passing.cohort.isin(definers)]
           .sort_values("r", ascending=False)
           .groupby(keys, group_keys=False).head(cfg.TOP_N))
    print(f"contribution cap: top {cfg.TOP_N} per cohort"
          f"{' within each class' if cfg.CAP_PER_CLASS else ' across both classes'}")
    return cap, cap.groupby(["gene", "class"]).cohort.nunique().reset_index(name="k")


def permutation_floor(cap, universe):
    sizes = cap.groupby("cohort").size().to_dict()
    nulls = []
    for _ in range(200):
        cnt = {}
        for _c, kk in sizes.items():
            for g in rng.choice(universe, kk, replace=False):
                cnt[g] = cnt.get(g, 0) + 1
        nulls.append(np.percentile(list(cnt.values()), 99.9) if cnt else 0)
    return int(max(3, np.ceil(np.mean(nulls)) + 1))


def cohort_scores(cor, wide, ncoh, definers, trans, cis):
    rows = []
    for coh in sorted(ncoh.index):
        have = wide.loc[coh].dropna()
        t = [g for g in trans if g in have.index]
        c = [g for g in cis if g in have.index]
        if len(t) < 15:
            continue
        me = cor[cor.cohort == coh].set_index("gene")["mean_expr"]
        pool = me.drop(labels=t, errors="ignore")
        edges = np.percentile(pool.values, np.linspace(0, 100, 11))
        pb = np.clip(np.digitize(pool.values, edges[1:-1]), 0, 9)
        pools = {b: pool.index[pb == b].to_numpy() for b in range(10)}
        tb = np.clip(np.digitize(me[t].values, edges[1:-1]), 0, 9)
        obs = have[t].mean()
        null = np.array([
            have.reindex([pools[b][rng.integers(len(pools[b]))] if len(pools[b])
                          else pool.index[rng.integers(len(pool))]
                          for b in tb]).mean()
            for _ in range(cfg.N_PERM)])
        rows.append(dict(
            cohort=coh, n=int(ncoh[coh]), defines=coh in definers,
            mean_r_trans=obs, mean_r_cis=have[c].mean() if c else np.nan,
            n_trans=len(t), n_cis=len(c),
            null_mean=null.mean(), null_sd=null.std(),
            z=(obs - null.mean()) / (null.std() + 1e-12),
            p=(np.sum(null >= obs) + 1) / (cfg.N_PERM + 1)))
    sc = pd.DataFrame(rows).sort_values("mean_r_trans", ascending=False)
    sc["tier"] = pd.qcut(sc.mean_r_trans, 3,
                         labels=["Weak", "Intermediate", "Strong"])
    assert sc.iloc[0].tier == "Strong" and sc.iloc[-1].tier == "Weak", "tiers inverted"
    return sc


def panel_d(cor, wide, sc, kl, frozen, rc, cyto):
    weak = sc[sc.tier == "Weak"].cohort.tolist()
    picks = {}
    for coh in weak:
        s = (cor[(cor.cohort == coh) & (~cor.gene.isin(frozen)) &
                 (cor.fdr < cfg.FDR_MAX) & (cor.r >= cfg.R_FLOOR) &
                 (cor.gene.map(kl) == "trans")]
             .set_index("gene").r.dropna().sort_values(ascending=False))
        picks[coh] = s.head(cfg.TOP_PER_WEAK)
    thin = [c for c in weak if len(picks[c]) < cfg.MIN_D_GENES]
    if thin:
        print(f"\npanel D drops {thin}: fewer than {cfg.MIN_D_GENES} genes outside "
              f"the consensus ({ {c: len(picks[c]) for c in thin} })")
        for c in thin:
            picks.pop(c)
        weak = [c for c in weak if c not in thin]
    genes_d = sorted({g for s in picks.values() for g in s.index})
    d = wide.loc[weak, [g for g in genes_d if g in wide.columns]]
    print(f"\npanel D: {len(genes_d)} distinct genes across {len(weak)} weak "
          f"cohorts ({weak})")
    shared = sum(1 for g in genes_d
                 if sum(g in s.index for s in picks.values()) > 1)
    print(f"  {shared} appear in more than one weak cohort")
    rec = dict(zip(rc.gene, rc.k))
    for coh in weak:
        print(f"    {coh:5s} " + ", ".join(
            f"{g}({r:.2f},k={rec.get(g, 0)})" for g, r in picks[coh].head(8).items()))
    kd = pd.Series([rec.get(g, 0) for g in genes_d])
    print(f"  recurrence of panel D genes: median k={kd.median():.0f}, "
          f"{int((kd <= 1).sum())}/{len(kd)} private to one cohort")
    long = pd.concat([picks[c].rename("r").to_frame().assign(cohort=c).reset_index()
                      for c in weak])
    long["recurrence_k"] = long.gene.map(rec).fillna(0).astype(int)
    long["cytoband"] = long.gene.map(cyto)
    return d, long


def enrich(genes, keyfn, label, background):
    bgk = np.array([keyfn(g) for g in background])
    k = len(genes)
    keys = sorted(set(bgk))
    idx = {kk: i for i, kk in enumerate(keys)}
    null = np.zeros((cfg.N_PERM_BAND, len(keys)), dtype=np.int16)
    for i in range(cfg.N_PERM_BAND):
        u, c = np.unique(bgk[rng.integers(0, len(bgk), k)], return_counts=True)
        for uu, cc in zip(u, c):
            null[i, idx[uu]] = cc
    obs = pd.Series([keyfn(g) for g in genes]).value_counts()
    out = []
    for kk, no in obs.items():
        if no < cfg.MIN_BAND or kk not in idx:
            continue
        col = null[:, idx[kk]]
        out.append(dict(key=kk, observed=int(no), expected=round(col.mean(), 2),
                        fold=round(no / max(col.mean(), 1e-9), 2),
                        bg=int((bgk == kk).sum()),
                        p=(np.sum(col >= no) + 1) / (cfg.N_PERM_BAND + 1)))
    if not out:
        print(f"\n{label}: no unit reached the {cfg.MIN_BAND}-gene floor")
        return pd.DataFrame(columns=["key", "observed", "expected", "fold",
                                     "bg", "p", "fdr"])
    d = pd.DataFrame(out).sort_values("p")
    d["fdr"] = multipletests(d.p, method="fdr_bh")[1]
    print(f"\n{label}: {int((d.fdr < 0.05).sum())} enriched at FDR<0.05 of {len(d)} tested")
    return d


def main():
    cor = pd.read_parquet(cfg.CORRELATIONS)
    hg, loc = load_locations(cfg.HGNC)
    canon = canonical_symbols(hg, set(cor.gene.unique()))
    cyto, arm, klass = make_cyto(loc), make_arm(loc), make_klass(loc)

    ncoh = cor.groupby("cohort").n.first()
    allg = pd.Index(cor.gene.unique())
    kl = pd.Series({g: klass(g) for g in allg})
    print(f"gene universe: {len(allg):,} tested · {int((kl == 'trans').sum()):,} trans · "
          f"{int((kl == 'cis').sum()):,} cis · {int((kl == 'unknown').sum()):,} unresolved")

    naive = set(hg.symbol.dropna())
    rescued = [g for g in allg if g not in naive and loc.get(g, "").startswith("8q")]
    print(f"  alias resolution rescued {len(rescued)} chr8q genes")

    definers = sorted(ncoh[ncoh >= cfg.MIN_COHORT_N].index)
    k_def = len(definers)
    cap, rc = recurrence(cor, kl, definers)
    floor = permutation_floor(cap, cor.gene.unique())
    cut = cfg.CUT_OVERRIDE or max(floor, int(np.ceil(cfg.REC_RULE * k_def)))
    print(f"{k_def} defining cohorts (excluded: "
          f"{sorted(set(ncoh.index) - set(definers)) or 'none'})")
    print(f"permutation floor k>={floor} · majority rule "
          f"k>={int(np.ceil(cfg.REC_RULE * k_def))} · using k>={cut}\n")
    print(f"{'k>=':>4s} {'trans':>7s} {'cis':>6s}")
    for k in range(3, k_def + 1):
        t = int(((rc["class"] == "trans") & (rc.k >= k)).sum())
        c = int(((rc["class"] == "cis") & (rc.k >= k)).sum())
        print(f"{k:4d} {t:7d} {c:6d}" + ("   <= USED" if k == cut else ""))
        if t == 0 and c == 0:
            break

    trans = sorted(rc[(rc["class"] == "trans") & (rc.k >= cut)].gene)
    cis = sorted(rc[(rc["class"] == "cis") & (rc.k >= cut)].gene)
    print(f"\nfrozen: {len(trans)} trans · {len(cis)} cis")

    wide = cor.pivot_table(index="cohort", columns="gene", values="r")
    sc = cohort_scores(cor, wide, ncoh, definers, trans, cis)
    print("\n" + sc.round(3).to_string(index=False))

    rho_all, p_all = stats.spearmanr(sc.mean_r_cis, sc.mean_r_trans)
    sol = sc[~sc.cohort.isin(["DLBC", "LAML"])]
    rho_sol, p_sol = stats.spearmanr(sol.mean_r_cis, sol.mean_r_trans)
    print(f"\ncis vs trans across cohorts: rho={rho_all:+.3f} (p={p_all:.3f}) all · "
          f"rho={rho_sol:+.3f} (p={p_sol:.3f}) solid only")
    print(f"  cohorts where cis exceeds trans: "
          f"{int((sc.mean_r_cis > sc.mean_r_trans).sum())} of {len(sc)}")

    order = sc.cohort.tolist()

    def order_genes(gl):
        sub = wide.loc[order, [g for g in gl if g in wide.columns]]
        return sub[sub.mean(axis=0).sort_values(ascending=False).index]

    order_genes(cis).round(4).to_csv(cfg.out("fig6A_cis_matrix.csv"))
    order_genes(trans).round(4).to_csv(cfg.out("fig6B_trans_matrix.csv"))
    sc.round(4).to_csv(cfg.out("fig6C_scores.csv"), index=False)

    d, long = panel_d(cor, wide, sc, kl, set(trans) | set(cis), rc, cyto)
    d.round(4).to_csv(cfg.out("fig6D_weak_topgenes.csv"))
    long.to_csv(cfg.out("fig6D_picks_long.csv"), index=False)

    seen = cor.groupby("gene").cohort.nunique()
    background = [g for g in seen[seen >= cor.cohort.nunique() // 2].index if cyto(g)]
    t_in_bg = [g for g in trans if g in set(background)]
    bands = enrich(t_in_bg, cyto, "cytoband", background)
    arms = enrich(t_in_bg, arm, "arm", background)
    if len(bands):
        print(bands.head(15).to_string(index=False))
    if len(arms):
        print()
        print(arms.head(8).to_string(index=False))
    bands.to_csv(cfg.out("fig7_cytoband_enrichment.csv"), index=False)
    arms.to_csv(cfg.out("fig7_arm_enrichment.csv"), index=False)

    tab = bands.set_index("key") if len(bands) else pd.DataFrame()
    print("\nthe ten published cytobands, re-tested")
    for b in cfg.PUBLISHED_CYTOBANDS:
        if b in tab.index:
            r = tab.loc[b]
            print(f"  {b:10s} obs {int(r.observed):2d} exp {r.expected:5.2f} "
                  f"fold {r.fold:5.2f} FDR {r.fdr:.3f}"
                  f"{'  ENRICHED' if r.fdr < 0.05 else ''}")
        else:
            print(f"  {b:10s} {sum(cyto(g) == b for g in t_in_bg)} genes - below floor")

    gs = pd.DataFrame({"gene": cis + trans,
                       "class": ["cis"] * len(cis) + ["trans"] * len(trans)})
    gs["cytoband"] = gs.gene.map(cyto)
    gs["arm"] = gs.gene.map(arm)
    gs = gs.merge(rc[["gene", "k"]].rename(columns={"k": "n_cohorts"}),
                  on="gene", how="left")
    gs["mean_r"] = gs.gene.map(cor.groupby("gene").r.mean()).round(4)
    gs["symbol_current"] = gs.gene.map(lambda g: canon.get(g, g))
    gs.sort_values(["class", "n_cohorts"], ascending=[True, False]).to_csv(
        cfg.out("GENESET_FROZEN.csv"), index=False)
    sc.round(4).to_csv(cfg.out("cohort_scores_frozen.csv"), index=False)

    json.dump(dict(r_floor=cfg.R_FLOOR, fdr_max=cfg.FDR_MAX, top_n=cfg.TOP_N,
                   min_cohort_n=cfg.MIN_COHORT_N, rec_rule=cfg.REC_RULE,
                   perm_floor=floor, recurrence_cut=cut, n_definers=k_def,
                   definers=definers, n_cis=len(cis), n_trans=len(trans)),
              open(cfg.out("geneset_frozen.json"), "w"), indent=2)

    for cls in ("cis", "trans"):
        open(cfg.out(f"geneset_{cls}.txt"), "w").write(
            "\n".join(gs.loc[gs["class"] == cls, "gene"]))
    bgw = cor.groupby("gene").cohort.nunique()
    open(cfg.out("geneset_background.txt"), "w").write(
        "\n".join(sorted(bgw[bgw >= len(ncoh) // 2].index)))

    symmap = pd.DataFrame(sorted(canon.items()),
                          columns=["symbol_in_data", "symbol_current"])
    symmap["in_frozen_set"] = symmap.symbol_in_data.isin(set(trans) | set(cis))
    symmap["cytoband"] = symmap.symbol_in_data.map(cyto)
    symmap.to_csv(cfg.out("symbol_map.csv"), index=False)

    for name, lst in (("trans", trans), ("cis", cis)):
        open(cfg.out(f"geneset_{name}_current.txt"), "w").write(
            "\n".join(sorted({canon.get(g, g) for g in lst})))
    bgl = sorted({canon.get(g, g) for g in bgw[bgw >= len(ncoh) // 2].index})
    open(cfg.out("geneset_background_current.txt"), "w").write("\n".join(bgl))
    print(f"\nwritten: GENESET_FROZEN.csv, cohort_scores_frozen.csv, "
          f"fig6A/B/C/D CSVs, enrichment CSVs, geneset_*.txt "
          f"({len(bgl):,} background genes)")


if __name__ == "__main__":
    main()
