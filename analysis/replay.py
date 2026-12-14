import metric_core as M4, numpy as np, pandas as pd
from pathlib import Path


def save(df, name):
    f = Path(name).name
    if f.endswith("parquet"):
        df.to_parquet("audit/" + f, index=False)
        return
    old = pd.read_csv("results/" + f, sep="\t")
    pd.testing.assert_frame_equal(old, df, check_dtype=False, atol=1e-10, rtol=1e-10)
    print("PASS", f, len(df), flush=True)


def main():
    d = pd.read_parquet("results/candidates.parquet")
    a = pd.read_parquet("results/K562.parquet")
    assert (
        d.candidate_id.is_unique
        and d.candidate_id.equals(a.candidate_id)
        and np.array_equal(d.ix, np.arange(len(d)))
    )
    assert (
        d.groupby("cluster").fold.nunique().max() == 1
        and d.groupby("gene").cluster.nunique().max() == 1
    )
    z = {}
    for c in list(a)[1:]:
        m, s = c.split("|")
        z.setdefault(m, {})[int(s)] = a[c].values
    cid0 = pd.factorize(d.candidate_id, sort=True)[0]
    pairs = d.gene.isin(d[d.y == 0].gene)
    per, cov, summ, con, gene = [], [], [], [], []
    metrics, ks = M4.metrics, M4.ks
    for pop, mask in [("A", pairs & (d.y >= 0)), ("B", pairs), ("C", d.y >= -1)]:
        t = d[mask]
        ids = t.ix.values
        y = t.y.to_numpy()
        g, genes = pd.factorize(t.gene, sort=True)
        cid = cid0[ids]
        n = np.bincount(g)
        pos = np.bincount(g[y == 1])
        cl = t.drop_duplicates("gene").set_index("gene").cluster.loc[genes].to_numpy()
        W, K = M4.draws(cl)
        if pop != "C":
            assert K == 1089
        results = {}
        for m, fits in {**z, "random": {0: None}}.items():
            vals, meds = [], []
            for s, x in fits.items():
                if x is None:
                    val = np.array(
                        [M4.chance(int(nn), int(pp)) for nn, pp in zip(n, pos)]
                    )
                    if pop != "A":
                        val[:, -1] = np.nan
                    med = tie = np.nan
                else:
                    val, med, tie = M4.calc(g, y, cid, x[ids], pop == "A")
                vals.append(val)
                meds.append(med)
                per.append([pop, m, s, med, tie, *val.mean(0)])
                gene.append(
                    pd.DataFrame(val, columns=metrics).assign(
                        gene=genes, cluster=cl, model=m, seed=s, population=pop
                    )
                )
            v = np.mean(vals, 0)
            results[m] = v
            cov.append(
                [
                    pop,
                    m,
                    len(fits),
                    len(genes),
                    K,
                    len(t),
                    sum(y == 1),
                    sum(y == 0),
                    sum(y < 0),
                    0,
                    *[(n < k).mean() for k in ks],
                ]
            )
            summ.append(
                [
                    pop,
                    m,
                    len(fits),
                    *v.mean(0),
                    np.mean(meds),
                    *(
                        np.std(np.mean(vals, 1), axis=0, ddof=1)
                        if len(fits) > 1
                        else [np.nan] * len(metrics)
                    ),
                ]
            )
        contrasts = {
            m: results["circPRIO"] - v for m, v in results.items() if m != "circPRIO"
        }
        if all(
            len(z.get(name, {})) == 3 for name in ["circPRIO-point", "head_B", "head_C"]
        ):
            a, b, h, q = [
                results[m] for m in ["circPRIO-point", "head_B", "head_C", "circPRIO"]
            ]
            contrasts.update(
                {
                    "B-A": b - a,
                    "C-A": h - a,
                    "D-B": q - b,
                    "D-C": q - h,
                    "interaction": (q - h) - (b - a),
                }
            )
        for m, v in contrasts.items():
            lo, hi = M4.ci(v, W)
            for j, key in enumerate(metrics):
                if key == "WG_AUROC" and pop != "A":
                    continue
                con.append(
                    [
                        pop,
                        m,
                        "as_named" if m not in results else "circPRIO-minus-control",
                        key,
                        v[:, j].mean(),
                        lo[j],
                        hi[j],
                        K,
                        2000,
                        20261212,
                    ]
                )
        print(pop, len(genes), len(t), K, flush=True)
    cols = [
        "population",
        "model",
        "seeds",
        *metrics,
        "mean_median_rank",
        *[k + "_SD" for k in metrics],
    ]
    a = pd.DataFrame(summ, columns=cols)
    b = pd.DataFrame(
        con,
        columns=[
            "population",
            "comparator",
            "direction",
            "metric",
            "delta",
            "low",
            "high",
            "clusters",
            "replicates",
            "bootstrap_seed",
        ],
    )
    save(
        pd.DataFrame(
            cov,
            columns=[
                "population",
                "model",
                "seeds",
                "genes",
                "clusters",
                "candidates",
                "positive",
                "negative",
                "unlabeled",
                "missing",
                *[f"short{k}" for k in ks],
            ],
        ),
        "metrics/coverage.tsv",
    )
    save(a, "metrics/means.tsv")
    save(b, "metrics/contrasts.tsv")
    save(
        pd.DataFrame(
            per,
            columns=[
                "population",
                "model",
                "seed",
                "median_positive_rank",
                "adjacent_ties",
                *metrics,
            ],
        ),
        "metrics/per_seed.tsv",
    )
    save(pd.concat(gene), "metrics/gene_metrics.parquet")
    pd.set_option("display.width", 200)
    print(a[a.population == "B"][["model", "seeds", "MRR", "Hit1", "Hit3"]].to_string())


if __name__ == "__main__":
    main()
