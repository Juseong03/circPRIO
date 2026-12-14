from pathlib import Path
import pandas as pd, matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image
from io import BytesIO

P = Path(__file__).resolve().parent


def rd(f):
    return pd.read_csv(P / f, sep="\t")


ink = "#17324a"
teal = "#00796b"
blue = "#326797"
gray = "#657281"
orange = "#b65721"
pale = "#e2e9ef"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": gray,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.axisbelow": True,
        "grid.color": pale,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)
order = [
    "Random order",
    "DeepCirCode",
    "CircCNN",
    "CircCNNs RCM",
    "CircCNNs combined",
    "circ2LO",
    "JEDI-pair",
    "CircNet (adapted)",
    "CircDC (adapted)",
    "circPRIO",
]
display = {
    "JEDI-pair": "JEDI (pairwise)",
    "CircDC (adapted)": "CircDC-inspired",
    "circ2LO": "circ2LO (adapted)",
}


def title(f, x, y, t):
    f.text(x, y, t, fontsize=10, weight="bold", va="top")


def export(f, n, ko=False):
    if ko:
        f.savefig(P / f"preview_figs/fig{n}_ko.png", dpi=300)
        plt.close(f)
        return
    f.savefig(P / f"plots/Fig{n}.pdf")
    f.savefig(P / f"preview_figs/fig{n}.png", dpi=300)
    b = BytesIO()
    f.savefig(b, format="png", dpi=600)
    b.seek(0)
    Image.open(b).convert("RGB").save(
        P / f"figures/Fig{n}.tif", compression="tiff_lzw", dpi=(600, 600)
    )
    plt.close(f)


def korean():
    font = Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
    if font.exists():
        mpl.font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"] = (
        mpl.font_manager.FontProperties(fname=str(font)).get_name()
        if font.exists()
        else "NanumGothic"
    )
    plt.rcParams["axes.unicode_minus"] = False
