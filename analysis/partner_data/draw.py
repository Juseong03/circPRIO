from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figure_style import *
from matplotlib.patches import Rectangle, FancyArrowPatch

data = rd("partner_data/published_ranking.tsv").query(
    "mode=='eligible' & seed_set=='all' & metric=='Hit1'"
)
assert len(data) == 14
for ko in [False]:
    if ko:
        korean()
    f = plt.figure(figsize=(7.45, 4.9))
    title(
        f,
        0.012,
        0.988,
        "A    공유 스플라이싱 부위 후보"
        if ko
        else "A    Shared splice-site candidates",
    )
    for i, site in enumerate(["donor", "acceptor"]):
        a = f.add_axes([0.02 + 0.49 * i, 0.65, 0.47, 0.265])
        a.axis("off")
        a.set(xlim=(-0.1, 6.1), ylim=(-0.8, 2.1))
        a.plot([0.23, 5.77], [0, 0], lw=1, color=ink, zorder=0)
        for j in range(3):
            a.add_patch(Rectangle((0.55 + j * 2, -0.27), 0.9, 0.54, fc=pale, ec=gray))
            a.text(1 + j * 2, 0, "E" + str(j + 1), ha="center", va="center")
        for j in range(2):
            x, y = (
                [(5.45, 0.55), (5.45, 2.55)][j]
                if not i
                else [(5.45, 0.55), (3.45, 0.55)][j]
            )
            a.add_patch(
                FancyArrowPatch(
                    (x, 0.32),
                    (y, 0.32),
                    arrowstyle="-|>",
                    color=blue,
                    mutation_scale=9,
                    connectionstyle="arc3,rad=.43",
                    lw=1.25,
                    ls=["-", "--"][j],
                )
            )
        for j, x in enumerate([0.55, 2.55, 5.45] if not i else [0.55, 3.45, 5.45]):
            fixed = j == (0 if i else 2)
            a.text(
                x,
                -0.43,
                ("AG" if x < 3 else "GU")
                + ((" 고정" if ko else " fixed") if fixed else ""),
                ha="center",
                va="top",
                weight="bold" if fixed else "normal",
                fontsize=7.5,
            )
        a.text(0.03, 0, "5′", ha="center", va="center")
        a.text(5.95, 0, "3′", ha="center", va="center")
        title(
            f,
            0.018 + 0.49 * i,
            0.625,
            "BC"[i]
            + "    "
            + (["공유 공여부", "공유 수용부"][i] if ko else "Shared " + site),
        )
        q = data[data.shared == site].set_index("model")
        rows = [m for m in order if m in q.index]
        top = q.iloc[0]
        f.text(
            0.24 + 0.49 * i,
            0.564,
            (
                f"{top.sites:,}개 부위 / {top.genes:,}개 유전자"
                if ko
                else f"{top.sites:,} sites / {top.genes:,} genes"
            ),
            ha="center",
        )
        a = f.add_axes([0.226 + 0.395 * i, 0.12, 0.34, 0.408])
        for j, k in enumerate(rows):
            r = q.loc[k]
            c, m = (
                (teal, "o")
                if k == "circPRIO"
                else (gray, "D")
                if k == "Random order"
                else (blue, "s")
            )
            a.errorbar(
                100 * r["mean"],
                6 - j,
                xerr=[[100 * (r["mean"] - r.lo)], [100 * (r.hi - r["mean"])]],
                color=c,
                fmt=m,
                capsize=3,
                ms=4,
                lw=1.3,
            )
            a.text(
                100 * r.hi + 3,
                6 - j,
                f"{100 * r['mean']:.1f}",
                va="center",
                color=c,
                fontsize=7.6,
                weight="bold" if r["mean"] == q["mean"].max() else "normal",
            )
        a.set(xlim=(0, 100), ylim=(-0.6, 6.6), xlabel="Hit@1 (%)")
        a.grid(axis="x")
        a.set_yticks(
            range(6, -1, -1), [display.get(m, m) if not i else "" for m in rows]
        )
        a.tick_params(axis="y", length=0)
    export(f, 5, ko)
