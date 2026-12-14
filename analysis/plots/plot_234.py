from pathlib import Path
import sys
import numpy as np

RULES = ["span_nt", "min_intron", "circPRIO"]


def population(key, composition, ranking):
    d = rd("plots/span_counts.tsv.gz").query("dataset==@key")
    for label, sub in d.groupby("y"):
        ref = composition.loc[(key, "all_labeled", label)]
        assert ref.rows == sub["count"].sum() and ref.median_span_nt == np.median(
            np.repeat(sub.span.values, sub["count"].values)
        )
    scores = ranking.loc[[(key, "both_labels", rule) for rule in RULES]]
    assert scores.genes.nunique() == 1
    return d, scores.genes.iloc[0], scores.MRR.to_numpy()


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figure_style import *

ROOT = P / "plots"
comp = rd("plots/design_composition.tsv").set_index(["dataset", "group", "label"])
rank = rd("plots/design_ranking.tsv").set_index(["dataset", "group", "score"])
sets = ["CircCNNs-Bench", "circ2LO-Bench", "K562"]
e = rd("plots/eligibility.tsv")
f = plt.figure(figsize=(7.45, 6.55))
title(f, 0.012, 0.99, "A    Gene composition")
a = f.add_axes([0.22, 0.77, 0.55, 0.145])
left = np.zeros(3)
for k, name, c in zip(
    ["both", "positive_only", "negative_only"],
    ["Both labels", "Positive only", "Negative only"],
    [teal, "#83b6d6", "#d6dce2"],
):
    v = e[k] / e.genes * 100
    a.barh([2, 1, 0], v, left=left, color=c, label=name, height=0.65)
    left += v
for i, x in e.iterrows():
    a.text(
        103, 2 - i, f"{x.both:,} ({x.both / x.genes:.1%})", va="center", weight="bold"
    )
a.text(103, 2.62, "Both labels", fontsize=7)
a.set_yticks([2, 1, 0], [f"{t}  ({n:,})" for t, n in zip(sets, e.genes)])
a.set_xlim(0, 100)
a.set_xticks(range(0, 101, 25), [str(j) + "%" for j in range(0, 101, 25)])
a.legend(loc="lower center", bbox_to_anchor=(0.57, 1.12), ncol=3, fontsize=7.4)
title(f, 0.012, 0.685, "B    Genomic span")
title(f, 0.012, 0.333, "C    Within-gene ranking")
for i, t in enumerate(sets):
    key = e.dataset[i]
    d, n, z = population(key, comp, rank)
    assert n == e.both[i] and d["count"].sum() == e.labeled[i]
    a = f.add_axes([0.095 + 0.312 * i, 0.443, 0.26, 0.156])
    for lab, c, l in [(1, blue, "-"), (0, orange, "--")]:
        x, v = d.loc[d.y == lab, ["span", "count"]].values.T
        a.step(
            np.r_[90, x, 2e6],
            np.r_[0, v.cumsum() / v.sum(), 1],
            where="post",
            color=c,
            ls=l,
            lw=1.4,
        )
    a.set(
        xscale="log",
        xlim=(90, 2e6),
        ylim=(0, 1),
        xticks=[100, 10000, 1000000],
        yticks=[0, 0.5, 1],
    )
    a.set_title(t, fontsize=8)
    a.grid()
    if i == 0:
        a.set_ylabel("Cumulative fraction")
    if i == 1:
        a.set_xlabel("Genomic span (nt, log scale)", labelpad=1)
    a = f.add_axes([0.265 + 0.253 * i, 0.084, 0.206, 0.16])
    a.set_title(f"{t}\n{n:,} genes", fontsize=8)
    for j, (v, c, m) in enumerate(
        zip([e.MRR[i], *z], [gray, blue, orange, teal], ["D", "s", "^", "o"])
    ):
        a.plot(v, 3 - j, m, color=c, ms=5)
        a.text(
            v + (0.06 if v < 0.72 else -0.06),
            3 - j,
            f"{v:.3f}",
            ha="left" if v < 0.72 else "right",
            va="center",
            fontsize=7,
            weight="bold" if v == max(*z, e.MRR[i]) else "normal",
        )
    a.set(xlim=(-0.025, 1.04), ylim=(-0.5, 3.5), xticks=[0, 0.5, 1])
    a.grid(axis="x")
    a.set_yticks(
        [3, 2, 1, 0],
        ["Random order", "Genomic span", "Minimum flanking intron length", "circPRIO"]
        if not i
        else [""] * 4,
    )
    if i == 1:
        a.set_xlabel("Mean reciprocal rank")
f.legend(
    [Line2D([], [], color=blue), Line2D([], [], color=orange, ls="--")],
    ["Positive", "Negative (K562: putative)"],
    loc="upper right",
    bbox_to_anchor=(0.99, 0.699),
    ncol=2,
)
export(f, 2)
h = rd("plots/Fig3_MRR.tsv").set_index("model").loc[order]
np.testing.assert_allclose(
    h.k562, rd("results/table1_verified.tsv").set_index("model").loc[order, "k562_MRR"]
)
h = h.drop(columns="k562")
cnt = rd("results/R05_external_counts.tsv")
assert len(cnt) == 32
ns = [
    cnt.loc[cnt["set"].eq(k) | cnt["sample"].eq(k), "genes"].sum()
    for k in ["lock1", "lock2", "GM12878", "HepG2", "cells", "tissues"]
]
assert ns == [1414, 1078, 131, 15, 2987, 4084], ns
f = plt.figure(figsize=(7.45, 4.8))
a = f.add_axes([0.244, 0.18, 0.742, 0.65])
im = a.imshow(h.values, aspect="auto", vmin=0, vmax=1, cmap="PuBuGn")
for (i, j), v in np.ndenumerate(h.values):
    a.text(
        j,
        i,
        f"{v:.3f}",
        ha="center",
        va="center",
        color="white" if v > 0.51 else ink,
        weight="bold" if v == h.iloc[:, j].max() else "normal",
    )
a.set_yticks(range(len(h)), [display.get(k, k) for k in order])
a.get_yticklabels()[-1].set_color(teal)
a.axhline(0.5, color="white", lw=2)
a.axhline(8.5, color="white", lw=2)
a.xaxis.tick_top()
a.tick_params(length=0, pad=6)
a.set_xticks(
    range(6),
    [
        f"{t}\n{n:,} " + ("genes" if j in [2, 3] else "units")
        for j, (t, n) in enumerate(
            zip(
                ["ENCODE 1", "ENCODE 2", "GM12878", "HepG2", "Cell lines", "Tissues"],
                ns,
            )
        )
    ],
)
a.axvline(3.5, color="white", lw=2.5)
for x, t in [(0.49, "Short-read cohorts"), (0.86, "Long-read cohorts")]:
    f.text(x, 0.95, t, ha="center", weight="bold", fontsize=9)
f.colorbar(
    im,
    cax=f.add_axes([0.365, 0.1, 0.5, 0.025]),
    orientation="horizontal",
    label="Mean reciprocal rank",
)
export(f, 3)
names = display | {
    "CircCNNs-style baseline": "RCM + SpliceBERT",
    "CircNet": "CircNet (adapted)",
    "JEDI": "JEDI (pairwise)",
    "random": "Random order",
}
src = ROOT
fig = plt.figure()
ma = rd(src / "d2_concordance.tsv")
mb = (
    rd(src / "d3_circbase.tsv")
    .query("target=='circbase_other_only' and top_fraction==0.01")
    .set_index("model")
)
fig = plt.figure(figsize=(7.16, 4.04))
a = fig.add_axes([0.149, 0.225, 0.262, 0.63])
e = fig.add_axes([0.733, 0.225, 0.246, 0.63])
fig.text(0.012, 0.938, "A    Matched pairs within genes", fontsize=9.6, weight="bold")
fig.text(
    0.456, 0.938, "B    Junctions reported in other cells", fontsize=9.6, weight="bold"
)
models = ["circPRIO", "CircCNNs-style baseline", "CircCNNs RCM"]
cs = [teal, orange, blue]
symbols = ["o", "s", "^"]
for i, key in enumerate(
    ["intronic (CircCNNs RCM) score", "flank length + repeat", "both"]
):
    for j, m in enumerate(models):
        row = ma[(ma.design == key) & (ma.model == m)].iloc[0]
        a.errorbar(
            row.pair_weighted,
            2 - i + (1 - j) * 0.22,
            xerr=[[row.pair_weighted - row.pw_low], [row.pw_high - row.pair_weighted]],
            fmt=symbols[j],
            ms=5,
            color=cs[j],
            lw=1.4,
            capsize=2.5,
        )
a.set_yticks([2, 1, 0], ["RCM score", "Flank length\n& repeats", "Both"])
a.set_ylim(-0.5, 2.5)
a.set_xlim(0.42, 0.97)
a.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
a.grid(axis="x")
a.axvline(0.5, ls=":", lw=1, color=ink)
a.set_xlabel("Pair concordance")
bars = [
    "random",
    "DeepCirCode",
    "CircCNN",
    "CircCNNs single",
    "CircCNNs double",
    "CircCNNs RCM",
    "CircCNNs combined",
    "JEDI",
    "CircNet",
    "CircCNNs-style baseline",
    "circPRIO",
]
for i, m in enumerate(bars):
    r = mb.loc[m]
    x = 100 * r.rate
    e.errorbar(
        x,
        -i,
        xerr=[[x - r.ci_low * 100], [r.ci_high * 100 - x]],
        color=cs[models.index(m)] if m in models else gray,
        fmt=symbols[models.index(m)] if m in models else "o",
        ms=5 if m in models else 3.3,
        capsize=1.6,
        lw=1,
    )
e.set_yticks(-np.arange(len(bars)), [names.get(m, m) for m in bars], fontsize=7.7)
e.set_xlim(0, 15.6)
e.set_xticks([0, 5, 10, 15])
e.set_xlabel("circBase overlap (%)")
e.grid(axis="x")
e.axvline(100 * mb.loc["circPRIO"].base_rate, ls=":", lw=1, color=ink)
fig.legend(
    [Line2D([], [], color=c, marker=m, ls="") for c, m in zip(cs, symbols)],
    [names.get(m, m) for m in models],
    loc="lower center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, 0.013),
    handletextpad=0.3,
)
fig.savefig(P / "figures_s1/matches.pdf")
