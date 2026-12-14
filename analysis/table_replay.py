import pandas as pd, numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from pathlib import Path

r = Path("results")
main = pd.read_csv(r / "legacy_reference.tsv", sep="\t", index_col=0)
rename = {
    "CircCNNs-style baseline": "RCM + SpliceBERT",
    "JEDI": "JEDI-pair",
    "CircDC": "CircDC (adapted)",
    "CircNet": "CircNet (adapted)",
}


def metrics(y):
    a = y.groupby("gene").y.agg(["size", "sum"])
    a = a[(a["sum"] > 0) & (a["sum"] < a["size"])]
    pos = (y.y == 1) & y.gene.isin(a.index)

    def evalscore(z):
        assert np.isfinite(z).all()
        ranks = z.groupby(y.gene).rank(ascending=False, method="first")
        return [
            average_precision_score(y.y, z),
            roc_auc_score(y.y, z),
            (1 / ranks[pos].groupby(y.gene).min()).mean(),
        ]

    n, p = len(y), y.y.sum()
    # expected AP as sum of conditional precisions and MRR via survival recursion
    i = np.arange(n)
    rr = []
    for N, P in a.values:
        surv = 1.0
        mr = 0.0
        for j in range(N - P + 1):
            prob = surv * P / (N - j)
            mr += prob / (j + 1)
            surv -= prob
        rr.append(mr)
    return evalscore, [np.mean((1 + i * (p - 1) / (n - 1)) / (1 + i)), 0.5, np.mean(rr)]


def load(f):
    return (
        pd.read_parquet(r / f)
        .set_index("candidate_id", verify_integrity=True)
        .sort_index()
    )


rev = pd.read_csv(r / "main_comparison.tsv", sep="\t", index_col=0).rename(index=rename)
c = load("candidates.parquet")
p = load("K562.parquet")
fits = []
common = pd.read_csv(r / "common_ids.tsv", sep="\t")
for tag in ["circcnns", "circ2lo", "k562"]:
    x = load("k562_labeled.parquet" if tag == "k562" else f"benchmarks/{tag}.parquet")
    if tag == "k562":
        assert c[c.y >= 0].index.equals(x.index)
        assert (
            (x[["fold", "gene", "y"]] == c.loc[x.index, ["fold", "gene", "y"]])
            .all()
            .all()
        )
        for m in ["circPRIO", "circPRIO-point"]:
            for i in range(3):
                x[m + "|" + str(i)] = p.loc[x.index, m + "|" + str(20260910 + i)]
    else:
        b = load(tag + "_aligned.parquet")
        assert (x[["fold", "gene", "y"]] == b[["fold", "gene", "y"]]).all().all()
        x["circPRIO-point|0"] = pd.read_parquet(r / (tag + "_point.parquet")).score
        x["CircDC|0"] = b.dc_20260913
        x["circPRIO (sites only)|0"] = b.sites_20260910
        if tag == "circcnns":
            x["circ2LO|0"] = b.c2_20260910
    calc, random = metrics(x)
    result = {"Random order": random}
    for m in sorted(
        set(c.split("|")[0] for c in x.columns if "|" in c)
        - {"circPRIO + duplex reader"}
    ):
        name = rename.get(m, m)
        runs = [calc(x[col]) for col in x if col.startswith(m + "|")]
        result[name] = np.mean(runs, axis=0)
        for i, vals in enumerate(runs):
            seed = (
                common[m][i]
                if tag == "k562" and m in common
                else 20260910 + i
                if tag == "k562" and m in ["circPRIO", "circPRIO-point"]
                else None
            )
            fits.append([tag, name, i, seed, *vals])
    assert set(result) == set(main.index)
    for m, v in result.items():
        cols = [tag + "_" + s for s in ["AP", "AUROC", "MRR"]]
        if m in ("circPRIO", "circPRIO-point"):
            main.loc[m, cols] = rev.loc[m, cols].values
        np.testing.assert_allclose(main.loc[m, cols], v, atol=1e-9, rtol=0, err_msg=m)
        main.loc[m, cols] = v
    print("PASS", tag, len(x), flush=True)
main.to_csv("results/table1_verified.tsv", sep="\t")
df = pd.DataFrame(
    fits, columns=["dataset", "model", "index", "verified_seed", "AP", "AUROC", "MRR"]
)
df.to_csv("audit/table1_runs.tsv", sep="\t", index=False)
df[df.verified_seed.between(20260910, 20260912)].groupby("model")[
    ["AP", "AUROC", "MRR"]
].mean().to_csv("audit/common3.tsv", sep="\t")
