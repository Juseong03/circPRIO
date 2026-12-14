from metric_core import *
from pathlib import Path


def save(t, name):
    s = pd.read_csv("results/" + Path(name).name, sep="\t")
    pd.testing.assert_frame_equal(s, t, atol=1e-10, rtol=1e-10, check_dtype=False)
    print("PASS", name, len(t), flush=True)


def aggregate(u):
    rows = []
    cons = []
    for k in ["lock1", "lock2", "ENCODE", "GM12878", "HepG2", "cells", "tissues"]:
        sub = (
            u[u.cohort.isin(["lock1", "lock2"])]
            if k == "ENCODE"
            else u[(u.cohort == k) | (u["sample"] == k)]
        )
        for pop, v in sub.groupby("population"):
            cnt = v[v.model == "random"]["sample"].value_counts()
            for name, q in [
                ("units", v),
                ("sample_macro", v),
                ("gene_macro", v),
                ("strict", v[v.strict]),
                ("min30", v[v["sample"].isin(cnt[cnt >= 30].index)]),
            ] + [("omit_" + s, v[v["sample"] != s]) for s in cnt.index]:
                if q.empty:
                    continue
                base = q[q.model == "random"].sort_values(["sample", "gene"])
                c = base.cluster
                w = np.ones(len(c))
                key = {"sample_macro": "sample", "gene_macro": "gene"}.get(name)
                if key:
                    w = 1 / base.groupby(key).gene.transform("size").values
                W, K = draws(c)
                W *= w
                W /= W.sum(1)[:, None]
                if key == "sample":
                    W, K = draws(c)
                    W0 = np.zeros_like(W)
                    nonzero = np.zeros(len(W))
                    for idx in base.groupby("sample").indices.values():
                        den = W[:, idx].sum(1)
                        nonzero += den > 0
                        W0[:, idx] = W[:, idx] / np.maximum(den, 1)[:, None]
                    W = W0 / nonzero[:, None]
                vals = {}
                for m, t in q.groupby("model"):
                    t = t.sort_values(["sample", "gene"])
                    if len(t) != len(base):
                        continue
                    assert (
                        t[["sample", "gene"]].values == base[["sample", "gene"]].values
                    ).all()
                    x = t[metrics].values
                    vals[m] = x
                    rows.append(
                        [
                            k,
                            pop,
                            name,
                            m,
                            len(t),
                            t.gene.nunique(),
                            K,
                            t["sample"].nunique(),
                            *np.average(x, 0, weights=w),
                        ]
                    )
                for ref in [
                    "circPRIO",
                    "circPRIO-point",
                ]:  # rev8: point reference for Point - RCM
                    if ref not in vals:
                        continue
                    for m, x in vals.items():
                        if m == ref:
                            continue
                        delta = (vals[ref] - x)[:, [0, 3, 7]]
                        lo, hi = np.quantile(W @ delta, [0.025, 0.975], axis=0)
                        for j, met in enumerate(["MRR", "Hit3", "Recall3"]):
                            cons.append(
                                [
                                    k,
                                    pop,
                                    name,
                                    ref,
                                    m,
                                    met,
                                    len(c),
                                    K,
                                    np.average(delta[:, j], weights=w),
                                    lo[j],
                                    hi[j],
                                ]
                            )
    a = pd.DataFrame(
        rows,
        columns=[
            "cohort",
            "population",
            "weighting",
            "model",
            "units",
            "genes",
            "clusters",
            "samples",
            *metrics,
        ],
    )
    save(a, "metrics/R05_external_macro.tsv")
    save(
        pd.DataFrame(
            cons,
            columns=[
                "cohort",
                "population",
                "weighting",
                "reference",
                "comparator",
                "metric",
                "units",
                "clusters",
                "delta",
                "lo",
                "hi",
            ],
        ),
        "metrics/R05_external_contrasts.tsv",
    )
    print(
        a[(a.population == "B") & (a.weighting == "units")].pivot(
            index="cohort", columns="model", values="MRR"
        )
    )


u = pd.read_parquet("results/R05_units.parquet")
assert u.groupby("gene").cluster.nunique().max() == 1
aggregate(u)
