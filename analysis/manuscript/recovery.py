"""Recreate the S1 recovery plot from the adjacent frozen TSV extracts."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'outputs' / 'manuscript' / 'figures_s1'
FULL, SUMMARY, NO_J = 'circPRIO', 'circPRIO (summary only)', 'circPRIO (w/o J)'
NAVY, TEAL, AMBER, GRAY = '#16334b', '#007f79', '#b04d1d', '#526980'
plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans',
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#ABBBC4', 'text.color': NAVY,
                     'axes.labelcolor': NAVY, 'axes.titleweight': 'bold',
                     'axes.titlecolor': NAVY, 'xtick.color': NAVY,
                     'ytick.color': NAVY, 'pdf.fonttype': 42})


def data(name):
    return pd.read_csv(HERE / (name + '.tsv'), sep='\t', index_col=0)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / (name + '.pdf'), bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)


def forest(ax, table):
    ax.axvline(0, color=GRAY, ls=':', lw=1.4)
    for j, (label, r) in enumerate(table.iterrows()):
        x, lo, hi = r['delta'], r['low'], r['high']
        assert lo <= x <= hi
        ax.errorbar(x, j, xerr=[[x-lo], [hi-x]], fmt='o', color=AMBER if x < 0 else TEAL,
                    capsize=3, ms=5, lw=1.6)
    ax.set_yticks(range(len(table)), list(table.index))
    ax.set_ylim(len(table)-.4, -.6)
    ax.grid(axis='x', alpha=.18)


def recovery():
    hit, mrr = data('recovery_hit'), data('recovery_mrr')
    assert list(mrr.index) == [NO_J, SUMMARY, 'G only', 'G + J', 'Independent', 'CircCNNs RCM']
    styles = {FULL: (TEAL, 'o-'), SUMMARY: (AMBER, 's--'),
              'CircCNNs RCM': (GRAY, 'D-'), 'Random': ('#737373', 'x:')}
    assert list(hit.index) == list(styles)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.5), gridspec_kw={'wspace': .83})
    a.set_title('A   Observed BSJ recovery', loc='left', pad=14)
    for label, (color, marker) in styles.items():
        a.plot([1, 3, 5, 10], hit.loc[label, ['Hit1', 'Hit3', 'Hit5', 'Hit10']], marker,
               color=color, label=label, lw=2, ms=5)
    a.set_xticks([1, 3, 5, 10])
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.set_ylim(0, 1)
    a.set_xlabel('Candidates examined per gene')
    a.set_ylabel('Genes with an observed junction')
    a.grid(axis='y', alpha=.18)
    fig.legend(*a.get_legend_handles_labels(), frameon=False, fontsize=10, ncol=4,
               loc='upper center', bbox_to_anchor=(.5, -.035))
    b.set_title('B   Paired differences in MRR', loc='left', pad=14)
    forest(b, mrr)
    b.set_xlabel('circPRIO − comparator')
    save(fig, 'recovery')

if __name__ == "__main__":
    recovery()
