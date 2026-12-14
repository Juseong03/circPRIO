from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figure_style import *

v = rd("results/means.tsv").set_index(["population", "model"])
d = rd("results/coverage.tsv").query("model=='circPRIO'").reset_index(drop=True)
f = plt.figure(figsize=(7.45, 5.65))
title(f, 0.015, 0.989, "A    Evaluation lists")
a = f.add_axes([0.27, 0.68, 0.70, 0.204])
l = np.zeros(3)
for k, c, t in zip(
    ["positive", "negative", "unlabeled"],
    [teal, "#8cacc8", "#d8dfe6"],
    ["Observed", "Putative negative", "Unlabeled"],
):
    a.barh([2, 1, 0], d[k], left=l, color=c, height=0.62, label=t)
    for i, x in enumerate(d[k]):
        if k == "positive":
            a.text(
                -4000,
                2 - i,
                f"{x:,}",
                ha="right",
                va="center",
                weight="bold",
                color=teal,
            )
        elif x:
            a.text(
                l[i] + x / 2, 2 - i, f"{x:,}", va="center", ha="center", fontsize=7.6
            )
    l += d[k]
assert (l == d.candidates).all()
a.set_yticks(
    [2, 1, 0],
    [
        f"{t}\n{x:,} genes"
        for t, x in zip(["A   Labeled", "B   Complete", "C   Expanded"], d.genes)
    ],
)
a.tick_params(axis="y", pad=37, length=0)
a.set_xticks([0, 100000, 200000, 300000], ["0", "100,000", "200,000", "300,000"])
a.set_xlabel("Candidates")
a.legend(loc="lower center", bbox_to_anchor=(0.49, 1.03), ncol=3)
title(f, 0.015, 0.539, "B    First observed junction")
title(f, 0.48, 0.539, "C    Shortlist recovery in list B")
a = f.add_axes([0.09, 0.213, 0.30, 0.257])
b = f.add_axes([0.588, 0.213, 0.38, 0.257])
for j, (k, t, c, m, ls) in enumerate(
    zip(
        ["random", "min_intron", "RCM", "circPRIO"],
        ["Random order", "Minimum flanking intron length", "CircCNNs RCM", "circPRIO"],
        [gray, orange, blue, teal],
        ["D", "^", "s", "o"],
        [":", "-.", "--", "-"],
    )
):
    a.plot(
        np.arange(3) + (j - 1.5) * 0.11,
        [v.loc[(i, k), "MRR"] for i in "ABC"],
        m,
        color=c,
    )
    xs = [1, 3, 5, 10]
    b.plot(
        xs,
        [100 * v.loc[("B", k), f"Hit{x}"] for x in xs],
        color=c,
        ls=ls,
        marker=m,
        label=t,
        ms=4.5,
    )
a.set(
    ylim=(0, 0.81),
    xlim=(-0.42, 2.42),
    ylabel="Mean reciprocal rank",
    xlabel="Evaluation list",
)
a.set_xticks([0, 1, 2], list("ABC"))
b.set(
    xticks=xs,
    ylim=(0, 100),
    xlabel="Shortlist size (K)",
    ylabel="Genes with an observed\njunction in the top K (%)",
)
for ax in (a, b):
    ax.grid(axis="y")
f.legend(
    *b.get_legend_handles_labels(),
    loc="lower center",
    bbox_to_anchor=(0.5, 0.018),
    ncol=4,
    columnspacing=1.2,
)
export(f, 4)
