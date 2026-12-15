# circPRIO

**Rank candidate circular RNA back-splice junctions within a gene.** circPRIO scores eligible pairs of annotated exon boundaries jointly so researchers can choose a short list for experimental follow-up. A higher score gives a candidate higher priority within its gene. Scores have no calibrated interpretation as abundance, circularization probability or experimental success.

[Run the example](docs/inference.md) · [Reproduce plots and tables](analysis/README.md) · [Model comparisons](analysis/results/Table1.tsv) · [Ablations](analysis/results/Table2.tsv)

## Quick start

Use a fresh Python 3.10 environment. The installation check runs on CPU with synthetic inputs and random weights.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
circprio demo
python -m unittest discover -s tests -v
```

| Goal | Command | Additional inputs |
|---|---|---|
| Regenerate the original analysis plots and tables | `python analysis/reproduce.py` | Install `.[paper]`. Aggregate data are included. |
| Rank a supplied candidate set | `circprio-genome --help` | Install `.[genome]`. Supply model weights, a soft-masked FASTA, SpliceBERT and complete candidate coordinates. |
| Replay K562 out-of-fold predictions | `circprio rank --help` | Frozen heads and row-aligned embeddings |
| Recompute evaluation metrics | `python analysis/reproduce.py --evaluation assets/evaluation` | Stored predictions and evaluation metadata |

**Artifact availability.** The trained models, candidate representations, reference predictions, and evaluation data are archived on [Zenodo](https://doi.org/10.5281/zenodo.25215779). The demo, tests and aggregate figure/table workflows run without those archives. See the [archive inventory](docs/inference.md) and [checksums](docs/SHA256SUMS).

The [manuscript figure guide](analysis/README.md#manuscript-panels) explains the current figure numbering and how to rebuild the revised panels from the stored results.

## Model

![Splice-site, intron-pairing and gene-architecture encoders feeding within-gene scoring](docs/architecture.png)

Each candidate has three 128-dimensional representations. The scoring head concatenates them in the order G, M, J. The checkpoint key **M** denotes the **intron pairing embedding (IPE)** in the manuscript. In [genome.py](src/circprio/genome.py), the model loads these weights into [IPETrunk](src/circprio/encoders.py).

* **G** encodes flanking intron lengths, capped flank lengths, the number of spanned exons, soft-masked sequence fractions and GC content.
* **M** encodes predicted intronic duplexes using location, alignment statistics, region and overlap, together with three regional summaries. The current model omits the base-pair sequence reader.
* **J** encodes two genomic splice-site windows with SpliceBERT and low-rank adapters.

The joint head uses the full eligible annotation context, including unlabeled alternatives. Labels and read counts are excluded from the scoring inputs. For genes with more than 512 candidates, scores are averaged over four seeded partitions. Exact score ties are resolved by ascending candidate ID.

## What the evaluation measures

K562 list A ranks labeled candidates in genes with both observed junctions and putative negatives. List B retains those genes and adds eligible unlabeled alternatives to the evaluation. List C also includes genes with observed junctions and no putative negatives. A is the primary analysis. B and C are retrospective. The scoring context is fixed throughout.

An observed hit measures recovery of a previously observed junction. Unlabeled alternatives occupy ranks and may themselves circularize. Some held-out and external results informed model selection, which limits claims about independent validation. See [evaluation details](analysis/README.md).

## Version and scope

This revision replaces the earlier circPRIO-RCM interface. Previous CLI commands, cached arrays and checkpoints are incompatible. The [previous implementation](https://github.com/Juseong03/circPRIO/tree/bcd116229fac3ec14103888b888902ed124b4e9a) remains available in Git history.

The source includes inference, the branch architectures, the joint training objective and evaluation code. Raw read processing, transcript enumeration, full cross-validation training orchestration and historical comparator training are outside this distribution.

Project manuscript — *circPRIO ranks candidate circular RNA back-splice junctions within genes*. Juseong Kim, Sanghun Sel and Giltae Song.

[MIT license](LICENSE) · [External resources](THIRD_PARTY_NOTICES.md)
