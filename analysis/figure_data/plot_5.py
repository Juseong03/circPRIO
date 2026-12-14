"""Rev9 Fig 6. Historical script and input names retained."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figure_style import *

r = rd("figure_data/R10_clustered_attribution.tsv").iloc[:3]
assert r.region.astype(int).tolist() == [0, 1, 2]
summary = rd("figure_data/fig6_rank.tsv")
assert summary.variant.tolist() == [
    "reference (recomputed)",
    "IPE: across only",
    "IPE: within only",
    "IPE: no duplexes",
]
assert (summary.lo < summary.MRR).all() and (summary.MRR < summary.hi).all()
for ko in [False]:
    if ko:
        korean()
    f = plt.figure(figsize=(7.45, 7.45))
    title(
        f,
        0.014,
        0.99,
        "A    개별 이중가닥 가림" if ko else "A    Single-duplex masking",
    )
    from matplotlib.patches import Rectangle, Arc

    a = f.add_axes([0.485, 0.758, 0.484, 0.19])
    a.axvline(0, color=gray, ls="--", lw=1)
    diagram = f.add_axes([0.012, 0.758, 0.46, 0.19], ylim=(-0.6, 2.75), xlim=(0, 1))
    diagram.axis("off")
    diagram.add_patch(Rectangle((0.115, 2.51), 0.063, 0.17, color=teal, lw=0))
    diagram.text(
        0.194, 2.595, "BSJ 구간" if ko else "BSJ span", va="center", fontsize=8
    )
    labs = (
        ["인트론 사이", "상류 인트론 내부", "하류 인트론 내부"]
        if ko
        else ["Across introns", "Within upstream intron", "Within downstream intron"]
    )
    for j, v in r.iterrows():
        y = 2 - j
        col = [blue, orange, orange][j]
        left, right = [(0.085, 0.365), (0.055, 0.142), (0.305, 0.392)][j]
        diagram.plot([0.032, 0.418], [y, y], lw=1.1, color=gray, zorder=0)
        diagram.add_patch(Rectangle((0.17, y - 0.132), 0.11, 0.264, fc=teal))
        diagram.add_patch(
            Arc(
                ((left + right) / 2, y),
                right - left,
                0.75,
                theta1=0,
                theta2=180,
                color=col,
                lw=1.7,
            )
        )
        for x in [left, right]:
            diagram.add_patch(Rectangle((x - 0.016, y - 0.088), 0.032, 0.176, fc=col))
        if j == 0:
            for x, label in [(0.009, "5′"), (0.441, "3′")]:
                diagram.text(x, y, label, fontsize=7, ha="center", va="center")
        diagram.text(0.48, y + 0.095, labs[j], va="center", fontsize=8.2, weight="bold")
        diagram.text(
            0.48,
            y - 0.21,
            f"유전자 {int(v.genes):,}개" if ko else f"{int(v.genes):,} genes",
            va="center",
            fontsize=7.8,
            color=gray,
        )
        a.errorbar(
            v.gene_mean,
            y,
            xerr=[[v.gene_mean - v.low], [v.high - v.gene_mean]],
            fmt="o",
            capsize=3,
            color=col,
            lw=1.6,
            ms=5,
        )
        a.text(
            v.low - 0.009 if j == 0 else 0.009,
            y,
            f"{v.gene_mean:+.3f}",
            va="center",
            ha="right" if j == 0 else "left",
            color=col,
            weight="bold",
            fontsize=8,
            bbox=dict(fc="white", ec="none", pad=0.7),
        )
    a.set(
        ylim=diagram.get_ylim(),
        xlim=(-0.06, 0.165),
        xticks=[-0.05, 0, 0.05, 0.10, 0.15],
        yticks=[0, 1, 2],
        yticklabels=[],
        xlabel="로짓 차이 (원본 - 가림)" if ko else "Δ logit (original − masked)",
    )
    a.tick_params(axis="y", length=0)
    a.grid(axis="y")
    title(
        f,
        0.014,
        0.672,
        "B    유지한 이중가닥 토큰에 따른 순위 성능"
        if ko
        else "B    Within-gene ranking by retained duplex tokens",
    )
    f.text(
        0.968,
        0.66,
        "K562 목록 A · 유전자 1,100개" if ko else "K562 list A · 1,100 genes",
        ha="right",
        va="center",
        fontsize=8,
    )
    b = f.add_axes([0.315, 0.466, 0.57, 0.145])
    labels = (
        ["인트론 간 + 내부", "인트론 간만", "인트론 내부만", "개별 토큰 없음"]
        if ko
        else ["Across + within", "Across only", "Within only", "No individual tokens"]
    )
    b.set(
        xlim=(0.60, 0.80),
        xticks=[0.60, 0.65, 0.70, 0.75, 0.80],
        ylim=(-0.5, 3.5),
        yticks=[3, 2, 1, 0],
        yticklabels=labels,
        xlabel="평균 역순위 (MRR)" if ko else "Mean reciprocal rank",
    )
    b.grid(axis="x")
    b.tick_params(axis="y", length=0, pad=8)
    for j, v in summary.iterrows():
        col = [teal, blue, orange, gray][j]
        b.errorbar(
            v.MRR,
            3 - j,
            xerr=[[v.MRR - v.lo], [v.hi - v.MRR]],
            fmt="os^D"[j],
            capsize=3,
            color=col,
            ms=5,
            lw=1.5,
        )
        b.text(
            1.14,
            3 - j,
            f"{v.MRR:.4f}",
            transform=b.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=8,
            weight="bold" if v.MRR == summary.MRR.max() else "normal",
            color=col,
        )
    title(
        f,
        0.014,
        0.365,
        "C    두 유형을 모두 유지한 조건 대비 첫 관측 접합부의 순위 변화"
        if ko
        else "C    First observed rank relative to across + within",
    )
    change = rd("figure_data/fig6_changes.tsv")
    assert list(change.variant) == list(summary.variant[1:])
    c = f.add_axes([0.315, 0.088, 0.651, 0.19])
    left = np.zeros(3)
    for k, col, txt, fg in zip(
        ["later", "unchanged", "earlier"],
        ["#a34a1c", "#e0e7ef", "#17618b"],
        ["순위 하락", "동일", "순위 상승"] if ko else ["Later", "Unchanged", "Earlier"],
        ["white", ink, "white"],
    ):
        vals = change[k].values
        c.barh([2, 1, 0], vals, left=left, color=col, label=txt, height=0.70)
        for j, v in enumerate(vals):
            c.text(
                left[j] + v / 2,
                2 - j,
                f"{v:,}",
                ha="center",
                va="center",
                color=fg,
                fontsize=8,
            )
        left += vals
    assert (left == 1100).all()
    c.set(
        xlim=(0, 1100),
        ylim=(-0.5, 2.5),
        xticks=[0, 250, 500, 750, 1000, 1100],
        xticklabels=["0", "250", "500", "750", "1,000", "1,100"],
        yticks=[2, 1, 0],
        yticklabels=labels[1:],
        xlabel="유전자 수" if ko else "Number of genes",
    )
    c.tick_params(axis="y", length=0, pad=8)
    c.legend(
        loc="lower right",
        bbox_to_anchor=(1.02, 1.01),
        ncol=3,
        fontsize=8,
        handlelength=1.2,
        columnspacing=1.6,
    )
    if ko:
        f.savefig(P / "plots/Fig6_KO.pdf")
    export(f, 6, ko)
