# Reproducing the analyses

From the repository root, run

```bash
python -m pip install -e '.[paper]'
python analysis/reproduce.py
```

The original plotting workflow uses the earlier figure numbering. See [Manuscript panels](#manuscript-panels) for the current mapping. The included summary tables and compressed genomic-span histograms are sufficient. Outputs are written under this directory in results/Table1.tsv, results/Table2.tsv, plots/Fig1–6.pdf, figures/Fig1–6.tif and preview_figs/fig1–6.png. The additional matched-candidate and circBase panels are in figures_s1/matches.pdf.

| Panel | Implementation | Data |
|---|---|---|
| Architecture | plots/plot_fig1.py | Model schematic |
| Candidate composition and external transfer | plots/plot_234.py | Histogram counts, eligibility, structural rules and cohort aggregates |
| Complete-list recovery | controls_figures/draw.py | K562 coverage and means |
| Shared sites | partner_data/draw.py | Eligible lists, all available seeds, gene-macro Hit@1 |
| Duplex masking | figure_data/plot_5.py | Region means, ranking and counts of genes moving later, remaining unchanged or moving earlier |

Masking leaves regional summaries fixed. The one-seed sensitivity analysis describes the fitted model. It cannot establish an optimal retrained model or causal RNA pairing.

## Optional score checks

```bash
OPENBLAS_NUM_THREADS=2 python analysis/reproduce.py --evaluation assets/evaluation
```

Run on Linux with symbolic link support and Python assertions enabled. The script uses a temporary directory to compare recalculated results with the committed reference tables. No fitting occurs.

* table_replay.py checks three datasets. Pooled classification and within-gene ranking use different denominators. Original curated splits and training pools differ across predictors. JEDI pairwise omits the original gene-level interaction. The CircNet and CircDC rows are adaptations.
* replay.py checks A/B/C coverage, per-seed metrics, means and paired contrasts. Within each gene the first observed rank determines reciprocal rank and Hit@K. Recall@K uses every observed junction. Exact random expectations depend on list size and observed count. Ranking uses score descending then candidate ID ascending. Per-seed metrics are averaged after scoring.
* external_replay.py aggregates stored sample–gene outcomes and checks macro summaries and contrasts. These are retrospective transfer estimates. Uncertainty uses 2,000 paired component draws conditional on the fits.
* tables.py formats the two main comparison tables. The reference for B differences is the full model minus the variant. DISPLAY_NAMES.tsv maps internal identifiers to presentation names.

This workflow does not rerun raw sequencing, historical model selection, masking or comparator training. Historical reference TSVs are retained for the table comparison checks. Use Table1.tsv and Table2.tsv for final rounded results.

## Manuscript panels

The original output Fig 4 shows K562 recovery (manuscript Fig 3). Original Fig 3 shows labeled external ranking (now Fig 4A). Original Fig 6 contains the masking panels (now Fig 6B–C) and the rank-change panel moved to S1. Figures 1, 2 and 5 retain their subject and number.

Run the following commands from the repository root with Poppler's pdftotext installed.

~~~bash
python -m pip install -e '.[paper]' 'PyMuPDF>=1.24.3'
python analysis/manuscript/assemble.py
python analysis/manuscript/recovery.py
~~~

The scripts write revised Figures 4 and 6, S1 recovery, component and rank-change panels, and source tables for Figures 4B and 6A under outputs/manuscript. They use stored results and earlier vector panels in legacy_inputs. The assembly checks labeled MRR against Fig3_MRR.tsv and complete-list Hit@3 against the excerpt from S1 Table Q. The feature permutation panel uses modules.tsv. The recovery script uses recovery_hit.tsv and recovery_mrr.tsv. These commands do not fit models or recompute permutation effects.
