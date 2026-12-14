"""Fig 1 (rev9): circPRIO in the style of the rev6 figure (sequence letters, token grids, rounded module boxes, grey container
with a frozen encoder, colour-coded lanes), split into one panel per module:
A splice-site branch (J), B intron pairing embedding (IPE), C gene-architecture branch (G), D attention over the candidates of a gene.
Inputs are spelled out (window sizes, duplex search and token quota, the ten G features); attention is drawn as a Transformer
layer (LayerNorm, multi-head attention with Q/K/V, residual additions, feed-forward). Computes nothing.
Writes figures/Fig1.tif (600 dpi, LZW), preview_figs/fig1.png (300 dpi) and plots/Fig1.pdf.

  python plots/plot_fig1.py      # from the package root
"""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
W, H = 7.5, 7.52
INK, GREY = "#1F2A44", "#8A8A8A"
ACC, ACC_L = "#2E7FB8", "#D6E6F3"
DON, DON_L = "#7B5BA6", "#E7DDF0"
ALU, ALU_L = "#2A8C6E", "#DDF0E8"
WIN = "#E07A33"
GEN, GEN_L = "#D9792B", "#FBE6D4"
SET, SET_L = "#C0504D", "#F6DEDD"
rng = np.random.default_rng(7)
ax = None


def T(x, y, s, **k):
    return ax.text(x, y, s, **{"fontsize": 7.5, "color": INK, **k})


def box(
    x, y, w, h, fc, ec, text="", size=7.5, bold=True, rot=0, color=INK, lw=1.0, r=0.06
):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw
        )
    )
    if text:
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=size,
            color=color,
            rotation=rot,
            fontweight="bold" if bold else "normal",
            linespacing=1.15,
        )


def arrow(a, b, color=INK, lw=0.9, ms=7, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="-|>",
            mutation_scale=ms,
            lw=lw,
            color=color,
            shrinkA=0,
            shrinkB=0,
            connectionstyle=f"arc3,rad={rad}",
        )
    )


def line(pts, color=INK, lw=0.9):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="butt")


def cells(x, y, nx, ny, cw, ch, base, ec=None, light=0.25):
    c = np.array(matplotlib.colors.to_rgb(base))
    for i in range(nx):
        for j in range(ny):
            t = light + (1 - light) * rng.random()
            ax.add_patch(
                Rectangle(
                    (x + i * cw, y + j * ch),
                    cw,
                    ch,
                    fc=1 - t * (1 - c),
                    ec=ec or base,
                    lw=0.35,
                )
            )


def lock(x, y, s=0.035, color=INK):
    ax.add_patch(
        Rectangle((x - s, y - s * 0.9), 2 * s, 1.5 * s, fc="white", ec=color, lw=0.8)
    )
    ax.add_patch(
        Arc(
            (x, y + s * 0.6),
            1.3 * s,
            1.6 * s,
            theta1=0,
            theta2=180,
            color=color,
            lw=0.8,
        )
    )


def seqblock(x, y, labels, fcs, ec, w=0.52, h=0.17, size=6.5):
    for k, (lab, fc) in enumerate(zip(labels, fcs)):
        ax.add_patch(Rectangle((x + k * w, y), w, h, fc=fc, ec=ec, lw=0.8))
        ax.text(
            x + k * w + w / 2,
            y + h / 2,
            lab,
            ha="center",
            va="center",
            fontsize=size,
            color=ec,
            fontweight="bold",
        )
    ax.plot([x + w, x + w], [y - 0.04, y + h + 0.04], color=INK, lw=1.3)


def alu(x, y, forward, color, length=0.24, width=0.055):
    x0, x1 = (
        (x - length / 2, x + length / 2)
        if forward
        else (x + length / 2, x - length / 2)
    )
    ax.add_patch(
        FancyArrowPatch(
            (x0, y),
            (x1, y),
            arrowstyle=f"simple,head_width={width * 110},head_length={width * 80},tail_width={width * 50}",
            color=color,
            lw=0,
            shrinkA=0,
            shrinkB=0,
        )
    )


def title(y, letter, text, color):
    T(0.02, y, letter, fontsize=13, fontweight="bold", va="top")
    T(0.30, y - 0.03, text, fontsize=9.5, fontweight="bold", va="top", color=color)


def plus(x, y, color=INK, r=0.06):
    ax.add_patch(Circle((x, y), r, fc="white", ec=color, lw=0.9, zorder=4))
    T(
        x,
        y - 0.005,
        "+",
        fontsize=8,
        ha="center",
        va="center",
        fontweight="bold",
        color=color,
        zorder=5,
    )


def attention_layer(x, y, w, h, color, light, heads, ff, bias=None):
    """Pre-normalization Transformer layer drawn left to right: LN -> multi-head attention (Q, K, V) -> + -> LN -> feed-forward -> +,
    with residual paths over the top. Returns the x of the output."""
    yc = y + h / 2
    xs = x
    # residual 1
    xr0, xr1 = xs + 0.05, xs + 0.50 + w * 0.42 + 0.14
    line([(xr0, yc), (xr0, y + h - 0.05), (xr1, y + h - 0.05)], color=color, lw=0.8)
    arrow((xr1, y + h - 0.05), (xr1, yc + 0.065), color=color, ms=5, lw=0.8)
    arrow((xs, yc), (xs + 0.10, yc), color=color, ms=5)
    box(xs + 0.10, yc - 0.17, 0.22, 0.34, "white", color, "LN", size=6, rot=90)
    # Q, K, V into multi-head attention
    mx, mw = xs + 0.50, w * 0.42
    for k, lab in enumerate(("Q", "K", "V")):
        yy = yc + 0.11 - k * 0.11
        line(
            [(xs + 0.32, yc), (xs + 0.36, yc), (xs + 0.36, yy), (mx - 0.005, yy)],
            color=color,
            lw=0.7,
        )
        T(
            xs + 0.43,
            yy + 0.04,
            lab,
            fontsize=5.2,
            color=color,
            ha="center",
            va="center",
            fontweight="bold",
        )
    box(
        mx,
        yc - 0.22,
        mw,
        0.44,
        "white",
        color,
        f"Multi-head\nattention\n({heads} heads)",
        size=5.8,
    )
    if bias:
        for k, b in enumerate(bias):
            T(
                mx + mw / 2,
                yc - 0.30 - k * 0.11,
                b,
                fontsize=5.3,
                color=WIN,
                ha="center",
                va="center",
                fontweight="bold",
            )
            arrow(
                (mx + mw / 2, yc - 0.25 - k * 0.0),
                (mx + mw / 2, yc - 0.225),
                color=WIN,
                ms=3,
                lw=0.6,
            ) if k == 0 else None
    arrow((mx + mw, yc), (xr1 - 0.065, yc), color=color, ms=5)
    plus(xr1, yc, color)
    # residual 2
    xs2 = xr1 + 0.06
    xr2 = xs2 + 0.10 + 0.22 + 0.10 + w * 0.26 + 0.10
    line(
        [(xs2 + 0.04, yc), (xs2 + 0.04, y + h - 0.05), (xr2, y + h - 0.05)],
        color=color,
        lw=0.8,
    )
    arrow((xr2, y + h - 0.05), (xr2, yc + 0.065), color=color, ms=5, lw=0.8)
    arrow((xs2, yc), (xs2 + 0.10, yc), color=color, ms=5)
    box(xs2 + 0.10, yc - 0.17, 0.22, 0.34, "white", color, "LN", size=6, rot=90)
    arrow((xs2 + 0.32, yc), (xs2 + 0.42, yc), color=color, ms=5)
    box(
        xs2 + 0.42,
        yc - 0.17,
        w * 0.26,
        0.34,
        "white",
        color,
        "Feed-\nforward",
        size=5.8,
    )
    arrow((xs2 + 0.42 + w * 0.26, yc), (xr2 - 0.065, yc), color=color, ms=5)
    plus(xr2, yc, color)
    return xr2 + 0.06


def main():
    global ax
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # =========================================================================== A: splice-site branch (J)
    title(
        H - 0.06,
        "A",
        "Splice-site branch (J): two 400-nt windows read jointly by SpliceBERT",
        ACC,
    )
    yJ = H - 1.02
    T(0.08, yJ + 0.47, "Acceptor", color=ACC, fontweight="bold", fontsize=8)
    seqblock(
        0.08,
        yJ + 0.12,
        ["intron\n200 nt", "span\n200 nt"],
        [ACC_L, "#B7D3EA"],
        ACC,
        h=0.26,
        size=5.8,
    )
    T(0.12, yJ - 0.03, "… CAG | GCA …", color=ACC, fontweight="bold", fontsize=7.5)
    T(0.08, yJ - 0.25, "Donor", color=DON, fontweight="bold", fontsize=8)
    seqblock(
        0.08,
        yJ - 0.58,
        ["span\n200 nt", "intron\n200 nt"],
        ["#D2C2E5", DON_L],
        DON,
        h=0.26,
        size=5.8,
    )
    T(0.12, yJ - 0.73, "… GCA | GUA …", color=DON, fontweight="bold", fontsize=7.5)
    ax.add_patch(Rectangle((1.32, yJ - 0.62), 0.16, 1.02, fc="white", ec=INK, lw=0.9))
    ax.add_patch(Rectangle((1.345, yJ - 0.10), 0.11, 0.47, fc=ACC_L, ec=ACC, lw=0.7))
    ax.add_patch(Rectangle((1.345, yJ - 0.59), 0.11, 0.47, fc=DON_L, ec=DON, lw=0.7))
    T(
        1.40,
        yJ + 0.14,
        "Acceptor",
        rotation=270,
        fontsize=5.5,
        color=ACC,
        ha="center",
        va="center",
        fontweight="bold",
    )
    T(
        1.40,
        yJ - 0.35,
        "Donor",
        rotation=270,
        fontsize=5.5,
        color=DON,
        ha="center",
        va="center",
        fontweight="bold",
    )
    T(
        1.40,
        yJ - 0.70,
        "802-token\ninput",
        fontsize=6,
        ha="center",
        va="top",
        fontweight="bold",
    )
    line([(1.12, yJ + 0.25), (1.22, yJ + 0.25), (1.22, yJ + 0.12)], color=ACC)
    arrow((1.22, yJ + 0.12), (1.33, yJ + 0.12), color=ACC, ms=5)
    line([(1.12, yJ - 0.47), (1.22, yJ - 0.47), (1.22, yJ - 0.36)], color=DON)
    arrow((1.22, yJ - 0.36), (1.33, yJ - 0.36), color=DON, ms=5)
    box(1.62, yJ - 0.78, 5.12, 1.36, "#ECECEC", "#222222", lw=1.1, r=0.18)
    box(
        1.74,
        yJ - 0.42,
        0.78,
        0.72,
        "#EEF2F6",
        "#5A6B7B",
        "SpliceBERT\n6 layers\n(frozen)",
        size=6.4,
    )
    lock(2.45, yJ + 0.19)
    box(1.82, yJ - 0.62, 0.62, 0.15, "#FBE6D4", WIN, "LoRA r = 8", size=5.4)
    line([(2.13, yJ - 0.47), (2.13, yJ - 0.42)], color=WIN, lw=0.8)
    arrow((1.48, yJ - 0.06), (1.74, yJ - 0.06), ms=6)
    box(2.62, yJ - 0.40, 0.16, 0.66, "#EEF2F6", ACC, "Split", size=6, rot=270)
    arrow((2.52, yJ - 0.06), (2.62, yJ - 0.06), ms=5)
    for yy, c, cl in ((yJ + 0.22, ACC, ACC_L), (yJ - 0.52, DON, DON_L)):
        line([(2.78, yJ - 0.06), (2.86, yJ - 0.06), (2.86, yy + 0.12)], color=c)
        arrow((2.86, yy + 0.12), (2.92, yy + 0.12), color=c, ms=5)
        cells(2.93, yy - 0.02, 5, 5, 0.056, 0.056, c)
        xx = 3.30
        for lab in ("Projection", "Conv1d\nk = 9", "Conv1d\nk = 9", "Mean\npooling"):
            arrow((xx - 0.07, yy + 0.12), (xx, yy + 0.12), color=c, ms=4)
            box(xx, yy - 0.01, 0.58, 0.27, cl, c, lab, size=5.6)
            xx += 0.66
        arrow((xx - 0.07, yy + 0.12), (xx, yy + 0.12), color=c, ms=4)
        cells(xx, yy + 0.04, 6, 1, 0.055, 0.17, c)
    line([(6.27, yJ + 0.34), (6.36, yJ + 0.34), (6.36, yJ - 0.02)])
    line([(6.27, yJ - 0.40), (6.36, yJ - 0.40), (6.36, yJ - 0.10)])
    box(6.38, yJ - 0.19, 0.32, 0.26, "white", INK, "Linear", size=5.0)
    T(2.93, yJ - 0.02, "acceptor", fontsize=5.4, color=ACC, va="center")
    T(2.93, yJ - 0.12, "donor", fontsize=5.4, color=DON, va="center")

    # =========================================================================== B: intron pairing embedding (IPE)
    yA = yJ - 2.02
    title(
        yA + 0.98,
        "B",
        "Intron pairing embedding (IPE): duplexes found in the flanking-intron sequence",
        ALU,
    )
    ax.plot([0.10, 2.35], [yA, yA], color=GREY, lw=1.3)
    ax.add_patch(Rectangle((1.05, yA - 0.07), 0.30, 0.14, fc=ACC_L, ec=ACC, lw=0.7))
    ax.add_patch(Rectangle((1.42, yA - 0.07), 0.30, 0.14, fc=DON_L, ec=DON, lw=0.7))
    for x0 in (0.10, 2.15):
        ax.add_patch(Rectangle((x0, yA - 0.07), 0.20, 0.14, fc="#BDBDBD", ec="none"))
    for x0, fw, c, ln in (
        (0.40, True, WIN, 0.18),
        (0.68, False, WIN, 0.18),
        (0.90, True, ALU, 0.14),
        (1.88, False, ALU, 0.14),
    ):
        alu(x0, yA, fw, c, length=ln)
    ax.add_patch(
        Arc(
            ((0.90 + 1.88) / 2, yA + 0.05),
            0.98,
            0.62,
            theta1=0,
            theta2=180,
            color=ALU,
            lw=1.4,
        )
    )
    ax.add_patch(
        Arc(
            ((0.40 + 0.68) / 2, yA - 0.05),
            0.28,
            0.30,
            theta1=180,
            theta2=360,
            color=WIN,
            lw=1.2,
        )
    )
    T(
        1.39,
        yA + 0.38,
        "across introns",
        color=ALU,
        fontsize=6.5,
        ha="center",
        fontweight="bold",
    )
    T(
        0.54,
        yA - 0.33,
        "within an intron",
        color=WIN,
        fontsize=6.5,
        ha="center",
        fontweight="bold",
    )
    T(1.22, yA - 0.20, "circRNA exons", color=INK, fontsize=6, ha="center")
    T(
        1.22,
        yA - 0.50,
        "seed-and-extend search, ≤100 kb from the sites\n11-nt seeds · X-drop · score ≥ 30 · no repeat annotation",
        color=ALU,
        fontsize=5.6,
        ha="center",
        va="top",
    )
    arrow((2.42, yA), (2.58, yA), color=ALU, ms=6)
    # one row per duplex: region, arm distances d1 and d2, length and alignment score (green: across, orange: within)
    tx, cw, pitch, rh = 2.62, 0.092, 0.095, 0.075
    rows = [ALU] * 4 + [WIN] * 2
    ytop = yA + 0.12  # top of the first duplex row
    rowy = [ytop - k * pitch for k in range(len(rows))]
    for yy, c in zip(rowy, rows):
        ax.add_patch(Rectangle((tx, yy - rh), cw, rh, fc=c, ec=c, lw=0.35))
        cells(tx + cw, yy - rh, 5, 1, cw, rh, c, light=0.15)
    gx1 = tx + 6 * cw
    for k, lab in enumerate(("r", "d₁", "d₂", "ℓ", "s", "p")):
        T(
            tx + (k + 0.5) * cw,
            ytop + 0.045,
            lab,
            fontsize=5.4,
            color=INK,
            ha="center",
            va="center",
        )
    T(
        (tx + gx1) / 2,
        rowy[-1] - rh - 0.07,
        "duplex tokens (≤32)",
        color=ALU,
        fontsize=6.2,
        ha="center",
        va="top",
        fontweight="bold",
    )
    T(
        (tx + gx1) / 2,
        rowy[-1] - rh - 0.21,
        "across ≤16 · within ≤8 + 8",
        color=INK,
        fontsize=5.3,
        ha="center",
        va="top",
    )
    for dy, txt, c in (
        (0.42, "AGGCUGG", ALU),
        (0.33, "|||·|||", GREY),
        (0.24, "UCCAACC", ALU),
    ):
        T(
            (tx + gx1) / 2,
            ytop + dy,
            txt,
            fontsize=5.2,
            family="DejaVu Sans Mono",
            color=c,
            ha="center",
            va="center",
            fontweight="bold",
        )
    line(
        [((tx + gx1) / 2, ytop + 0.18), ((tx + gx1) / 2, ytop + 0.09)],
        color=ALU,
        lw=0.6,
    )
    # token embedding: the same MLP for every duplex, plus a region embedding (no base-pair reader)
    rx0, rx1 = gx1 + 0.08, gx1 + 0.62
    box(
        rx0,
        rowy[-1] - rh - 0.03,
        rx1 - rx0,
        ytop - rowy[-1] + rh + 0.06,
        ALU_L,
        ALU,
        r=0.06,
    )
    T(
        (rx0 + rx1) / 2,
        ytop - 0.10,
        "Token\nembedding",
        color=ALU,
        fontsize=5.6,
        ha="center",
        va="center",
        fontweight="bold",
        linespacing=1.0,
    )
    arrow(
        (rx0 + 0.08, rowy[3] - rh / 2),
        (rx1 - 0.08, rowy[3] - rh / 2),
        color=ALU,
        lw=1.4,
        ms=8,
    )
    T(
        (rx0 + rx1) / 2,
        rowy[4] - rh / 2 - 0.03,
        "MLP + region\nper duplex",
        color=ALU,
        fontsize=4.8,
        ha="center",
        va="center",
    )
    for yy, c in zip(rowy, rows):
        line([(gx1, yy - rh / 2), (rx0, yy - rh / 2)], color=c, lw=0.6)
    # token column: CLS and three region summaries on top, one vector per duplex below (aligned with the rows)
    cx0 = rx1 + 0.10
    for yy, c in zip(rowy, rows):
        arrow((rx1, yy - rh / 2), (cx0 - 0.005, yy - rh / 2), color=c, ms=3.5, lw=0.6)
        cells(cx0, yy - rh, 1, 1, 0.10, rh, c)
    ext = [
        (ytop + 4 * pitch, "#5A6B7B"),
        (ytop + 3 * pitch, ALU),
        (ytop + 2 * pitch, ALU),
        (ytop + pitch, ALU),
    ]
    for yy, c in ext:
        ax.add_patch(
            Rectangle(
                (cx0, yy - rh),
                0.10,
                rh,
                fc="#5A6B7B" if c == "#5A6B7B" else "#CFE3DA",
                ec=c,
                lw=0.35,
            )
        )
    T(
        cx0 - 0.03,
        ytop + 4 * pitch - rh / 2,
        "CLS",
        fontsize=4.8,
        color="#5A6B7B",
        ha="right",
        va="center",
    )
    T(
        cx0 - 0.03,
        ytop + 2 * pitch - rh / 2,
        "region\nsummaries",
        fontsize=4.8,
        color=ALU,
        ha="right",
        va="center",
        linespacing=0.95,
    )
    # attention ACROSS tokens (vertical): arcs between the token vectors
    ccx = cx0 + 0.10
    centers = [y - rh / 2 for y, _ in ext] + [y - rh / 2 for y in rowy]
    for i, j in ((0, 4), (0, 7), (4, 6), (5, 8), (6, 9), (2, 5)):
        y1, y2 = centers[i], centers[j]
        ax.add_patch(
            Arc(
                (ccx, (y1 + y2) / 2),
                0.10 + 0.05 * abs(i - j) ** 0.5,
                abs(y1 - y2),
                theta1=270,
                theta2=90,
                color=ALU,
                lw=0.6,
                alpha=0.8,
            )
        )
    ax0 = ccx + 0.20
    box(ax0, yA - 0.42, 0.98, 0.94, ALU_L, ALU, r=0.08)
    T(
        ax0 + 0.49,
        yA + 0.42,
        "Attention × 2",
        color=ALU,
        fontsize=6.3,
        ha="center",
        fontweight="bold",
    )
    T(ax0 + 0.49, yA + 0.29, "across tokens", color=ALU, fontsize=5.2, ha="center")
    box(
        ax0 + 0.06,
        yA - 0.04,
        0.86,
        0.25,
        "white",
        ALU,
        "Multi-head\nattention (Q, K, V)",
        size=5.0,
    )
    T(
        ax0 + 0.49,
        yA - 0.11,
        "+ token-type bias",
        fontsize=5.2,
        color=WIN,
        ha="center",
        va="center",
        fontweight="bold",
    )
    T(
        ax0 + 0.49,
        yA - 0.20,
        "+ overlap bias",
        fontsize=5.2,
        color=WIN,
        ha="center",
        va="center",
        fontweight="bold",
    )
    box(ax0 + 0.06, yA - 0.37, 0.86, 0.12, "white", ALU, "Feed-forward", size=5.0)
    arrow((ccx + 0.14, yA + 0.05), (ax0, yA + 0.05), color=ALU, ms=5)
    # read-out: CLS output and the mean of the duplex outputs -> MLP -> IPE vector
    ox = ax0 + 1.03
    arrow((ax0 + 0.98, yA), (ox, yA), color=ALU, ms=5)
    box(
        ox,
        yA - 0.25,
        0.50,
        0.50,
        "white",
        ALU,
        "[CLS;\nmean]\n→ MLP",
        size=5.4,
        color=ALU,
    )
    globals()["ox_end"] = ox + 0.50

    # =========================================================================== C: gene-architecture branch (G)
    yG = yA - 1.72
    title(
        yG + 0.80,
        "C",
        "Gene-architecture branch (G): ten features from the annotation and sequence",
        GEN,
    )
    ax.plot([0.10, 2.35], [yG, yG], color=GREY, lw=1.3)
    for x0, c, ec in (
        (0.10, "#BDBDBD", "none"),
        (1.05, ACC_L, ACC),
        (1.42, DON_L, DON),
        (2.15, "#BDBDBD", "none"),
    ):
        ax.add_patch(
            Rectangle(
                (x0, yG - 0.07),
                0.20 if c == "#BDBDBD" else 0.30,
                0.14,
                fc=c,
                ec=ec,
                lw=0.7,
            )
        )
    for a, b, lab in ((0.30, 1.05, "upstream intron"), (1.72, 2.15, "downstream")):
        ax.annotate(
            "",
            (a, yG - 0.17),
            (b, yG - 0.17),
            arrowprops=dict(arrowstyle="<->", color=GEN, lw=0.8),
        )
        T((a + b) / 2, yG - 0.30, lab, fontsize=5.8, color=GEN, ha="center")
    for a, b in ((0.80, 1.05), (1.72, 1.97)):
        ax.add_patch(Rectangle((a, yG + 0.09), b - a, 0.05, fc=GEN, ec="none"))
    T(0.78, yG + 0.21, "3-kb flank", fontsize=5.4, color=GEN, ha="center")
    T(1.99, yG + 0.21, "3-kb flank", fontsize=5.4, color=GEN, ha="center")
    line(
        [(1.06, yG + 0.12), (1.06, yG + 0.36), (1.71, yG + 0.36), (1.71, yG + 0.12)],
        color=GEN,
        lw=0.8,
    )
    T(1.385, yG + 0.45, "exons spanned", fontsize=5.4, color=GEN, ha="center")
    for x0, c in ((1.10, ACC), (1.67, DON)):
        ax.add_patch(
            Rectangle(
                (x0 - 0.08, yG - 0.10),
                0.16,
                0.20,
                fc="none",
                ec=c,
                lw=0.7,
                ls=(0, (2, 1)),
            )
        )
    T(
        1.385,
        yG - 0.47,
        "dashed: junction windows",
        fontsize=5.4,
        color=GREY,
        ha="center",
    )
    arrow((2.42, yG), (2.58, yG), color=GEN, ms=6)
    # ten features, grouped
    fx, cw = 2.62, 0.15
    groups = (
        ("intron\nlength", 2),
        ("flank\nlength", 2),
        ("exons", 1),
        ("repeat\nfraction", 3),
        ("GC", 2),
    )
    k0 = 0
    for g, (lab, n) in enumerate(groups):
        cells(fx + k0 * cw, yG - 0.09, n, 1, cw, 0.18, GEN)
        ax.add_patch(
            Rectangle(
                (fx + k0 * cw, yG - 0.09), n * cw, 0.18, fc="none", ec=INK, lw=0.8
            )
        )
        T(
            fx + (k0 + n / 2) * cw,
            yG - 0.17,
            lab,
            fontsize=5.2,
            color=GEN,
            ha="center",
            va="top",
            linespacing=1.0,
        )
        k0 += n
    T(
        fx + 5 * cw,
        yG + 0.20,
        "10 features",
        color=GEN,
        fontsize=6.5,
        ha="center",
        fontweight="bold",
    )
    T(
        fx + 5 * cw,
        yG - 0.47,
        "log lengths · flanks, acceptor, donor",
        fontsize=5.0,
        color=GREY,
        ha="center",
    )
    arrow((fx + 10 * cw + 0.04, yG), (4.30, yG), color=GEN, ms=6)
    box(4.32, yG - 0.24, 0.98, 0.48, GEN_L, GEN, "MLP\n2 layers, GELU", size=6.0)

    # ---- 128-d branch vectors and candidate vector
    vx = 6.05
    arrow((ox_end, yA), (vx - 0.02, yA), color=ALU, ms=5)
    cells(vx, yA - 0.09, 6, 1, 0.07, 0.18, ALU)
    arrow((5.30, yG), (vx - 0.02, yG), color=GEN, ms=5)
    cells(vx, yG - 0.09, 6, 1, 0.07, 0.18, GEN)
    for yy, lab, c in (
        (yJ - 0.62, "J vector", ACC),
        (yA - 0.20, "IPE vector", ALU),
        (yG - 0.20, "G vector", GEN),
    ):
        T(
            vx + 0.21,
            yy,
            lab,
            fontsize=6.2,
            color=c,
            ha="center",
            va="center",
            fontweight="bold",
        )
    cx = 7.05
    top, bot = yJ + 0.30, yG - 0.18
    ch = (top - bot) / 18
    ax.add_patch(
        Rectangle(
            (cx - 0.02, bot - 0.02), 0.22, top - bot + 0.04, fc="white", ec=INK, lw=0.9
        )
    )
    for k, (c, n) in enumerate(((GEN, 6), (ALU, 6), (DON, 3), (ACC, 3))):
        cells(cx, bot + sum((6, 6, 3, 3)[:k]) * ch, 1, n, 0.18, ch, c)
    T(
        cx + 0.09,
        bot - 0.08,
        "384 dimensions\n[G; IPE; J]\nbottom to top",
        fontsize=6.2,
        ha="center",
        va="top",
        fontweight="bold",
    )
    arrow((6.70, yJ - 0.06), (cx - 0.03, yJ - 0.06), ms=5)
    arrow((vx + 0.43, yA), (cx - 0.03, yA), color=ALU, ms=5)
    arrow((vx + 0.43, yG), (cx - 0.03, yG), color=GEN, ms=5)

    # =========================================================================== D: attention over the candidates of a gene
    yD = yG - 1.02
    title(
        yD + 0.32,
        "D",
        "Within-gene joint scoring of all eligible candidates, including unlabeled candidates",
        SET,
    )
    yg = yD - 1.05
    ax.plot([0.10, 2.05], [yg, yg], color=GREY, lw=1.3)
    xs = [0.20, 0.56, 0.90, 1.25, 1.60, 1.95]
    for x0 in xs:
        ax.add_patch(
            Rectangle((x0 - 0.06, yg - 0.07), 0.12, 0.14, fc="#BDBDBD", ec="none")
        )
    for i, j, c, lw in (
        (1, 3, SET, 1.8),
        (0, 2, GREY, 1.0),
        (2, 4, GREY, 1.0),
        (1, 4, GREY, 1.0),
        (3, 5, GREY, 1.0),
    ):
        ax.add_patch(
            Arc(
                ((xs[i] + xs[j]) / 2, yg + 0.07),
                xs[j] - xs[i],
                0.25 + 0.35 * (xs[j] - xs[i]),
                theta1=0,
                theta2=180,
                color=c,
                lw=lw,
            )
        )
    T(
        1.08,
        yg - 0.20,
        "all back-splice candidates of a gene\nfrom the annotation (median 90)",
        fontsize=5.8,
        ha="center",
        va="top",
    )
    arrow((2.12, yg + 0.25), (2.30, yg + 0.25), ms=6)
    mx, my = 2.48, yg - 0.32
    for r in range(7):
        hl = r == 2
        cells(
            mx, my + r * 0.16, 12, 1, 0.04, 0.13, SET if hl else "#5A6B7B", light=0.15
        )
        T(
            mx - 0.05,
            my + r * 0.16 + 0.065,
            f"c{7 - r}",
            fontsize=5.5,
            ha="right",
            va="center",
            color=SET if hl else INK,
        )
    T(
        mx + 0.24,
        my + 1.22,
        "candidate\nvectors",
        fontsize=6,
        ha="center",
        fontweight="bold",
    )
    arrow((mx + 0.50, yg + 0.25), (mx + 0.60, yg + 0.25), ms=6)
    box(mx + 0.62, yg - 0.05, 0.20, 0.60, "white", SET, "LN · Linear", size=5.0, rot=90)
    # Transformer layer
    sx = mx + 0.92
    box(sx, yg - 0.38, 2.50, 1.30, SET_L, SET, r=0.12)
    T(
        sx + 1.25,
        yg + 0.80,
        "Attention layer × 2",
        fontsize=7.2,
        ha="center",
        fontweight="bold",
        color=SET,
    )
    T(
        sx + 1.25,
        yg + 0.67,
        "label-blind chunks above 512 candidates",
        fontsize=5.2,
        ha="center",
        color=SET,
    )
    arrow((mx + 0.82, yg + 0.25), (sx + 0.03, yg + 0.25), ms=5)
    xo = attention_layer(sx + 0.04, yg - 0.17, 1.7, 0.84, SET, SET_L, 4, 256)
    # head and ranking
    hx = sx + 2.60
    line([(xo, yg + 0.25), (sx + 2.50, yg + 0.25)], color=SET)
    arrow((sx + 2.50, yg + 0.25), (hx, yg + 0.25), ms=6)
    box(hx, yg - 0.05, 0.26, 0.60, "#F7EFE7", GEN, "MLP head", size=6, rot=90)
    arrow((hx + 0.26, yg + 0.25), (hx + 0.40, yg + 0.25), color=GEN, ms=6)
    rx = hx + 0.46
    T(
        rx + 0.38,
        yg + 0.84,
        "score → rank\nwithin the gene",
        fontsize=6.2,
        ha="center",
        fontweight="bold",
        color=GEN,
    )
    for k, (lab, w, c) in enumerate(
        (
            ("c5", 0.50, SET),
            ("c2", 0.36, "#D9A07A"),
            ("c4", 0.24, "#E8C2A8"),
            ("…", 0.12, "#F0DCCD"),
        )
    ):
        T(
            rx,
            yg + 0.48 - k * 0.20,
            f"{k + 1}" if k < 3 else "",
            fontsize=6.5,
            va="center",
        )
        ax.add_patch(
            Rectangle((rx + 0.10, yg + 0.42 - k * 0.20), w, 0.13, fc=c, ec="none")
        )
        T(rx + 0.14 + w, yg + 0.48 - k * 0.20, lab, fontsize=6, va="center")
    T(
        sx + 1.25,
        yg - 0.52,
        "Listwise ranking loss + λ × weighted BCE",
        fontsize=6.2,
        ha="center",
        color=SET,
        fontweight="bold",
    )

    fig.savefig(ROOT / "plots" / "Fig1.pdf")
    fig.savefig(ROOT / "preview_figs" / "fig1.png", dpi=300)
    tmp = ROOT / "plots" / "Fig1_600.png"
    fig.savefig(tmp, dpi=600)
    Image.open(tmp).convert("RGB").save(
        ROOT / "figures" / "Fig1.tif", compression="tiff_lzw", dpi=(600, 600)
    )
    tmp.unlink()
    print(Image.open(ROOT / "figures" / "Fig1.tif").size)


if __name__ == "__main__":
    main()
