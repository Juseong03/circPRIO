# Inference and frozen-model replay

Download the archives needed for your task from [Zenodo](https://doi.org/10.5281/zenodo.25215779). Run commands from the repository root after installation. Use only trusted artifacts. Check each archive against [SHA256SUMS](SHA256SUMS) before extraction and run `sha256sum -c SHA256SUMS` inside its extracted directory. Do not mix releases.

| Archive | Extract to | Purpose |
|---|---|---|
| circPRIO-models.zip | assets/models | 15 outer fits, normalization, adapters and a 19-candidate example |
| circPRIO-heads.zip | assets/heads | Three fixed K562 embedding matrices, context, scoring heads and reference scores |
| circPRIO-evaluation.zip | assets/evaluation | Stored scores, benchmark mappings, K562 evaluation labels and external unit metrics |

## CPU inference from candidate coordinates

Supply the soft-masked GRCh38 genome and the [multimolecule SpliceBERT snapshot](https://huggingface.co/multimolecule/splicebert/tree/8e3f4e5088b3bbf76876d8b931078d9f03caffdd). Preserve FASTA case and chromosome names. The program checks the SHA256 of model.safetensors. The reference FASTA must have a compatible index or be writable for index creation.

```bash
python -m pip install -e '.[genome]'
circprio-genome --context assets/models/example.tsv \
  --models assets/models --fasta reference/hg38.fa \
  --backbone reference/model.safetensors --output outputs/ranks.tsv
```

The example contains one complete gene context. For seed 20260910 the first candidate in the CPU check was `hg38:chr17:48113401:48112030:+`. All 19 ranks matched the earlier five-fit GPU example. The maximum absolute logit difference was 0.01951. This port uses a Transformers BERT module with mapped SpliceBERT weights and CPU float32 operations. Validation of this path covers that single positive-strand gene. Check other contexts before scientific use.

Input is tab-separated, one row per candidate. Use the following columns.

* `candidate_id` is unique across the file. `gene` is the annotation gene identifier.
* `chromosome`, `strand`, `bsj_start0`, `bsj_end0` define the genomic interval in ascending, zero-based half-open coordinates. Strand is + or -.
* `upstream_intron_start0`, `upstream_intron_end0`, `downstream_intron_start0`, `downstream_intron_end0` use ascending genomic coordinates. Upstream and downstream refer to transcript orientation.
* `candidate_exon_span` counts spanned exons.

Prepare complete, deduplicated, single-gene candidate lists from GENCODE v44. The study used 1–12 exons, spans of at least 100 nt and flanking introns of 100–1,000,000 nt. The CLI checks basic boundaries and requires unambiguous 400-nt windows. It cannot infer whether the supplied lists are exhaustive or reproduce transcript selection. Incomplete lists change joint scores. For large genes preserve context membership and ordering because partition seeds depend on the gene index.

The CLI averages logits over five folds for one seed and then ranks candidates. Use this for deployment on new contexts. This ensemble can include training fits for K562 genes. Published out-of-fold metrics use the separate replay workflow below.

## K562 head replay

```bash
for seed in 20260910 20260911 20260912; do
  circprio rank assets/heads --seed "$seed" --verify --output "outputs/$seed.parquet"
done
```

Each row of X{seed}.npy corresponds to the same row of context.parquet. Preserve all rows and the original order. Fold assignment routes each gene to its held-out fit. The verifier reads reference scores after inference and checks candidate IDs and absolute error up to 0.00001. Near ties can change ranks across hardware. The bundled terminal heads cannot score raw sequences on their own.

## Maintainer tools

`scripts/prepare_assets.py` assembles evaluation and head replay archives from the source results and frozen directory. `scripts/export_models.py` converts the original trusted training files to tensor-only outer checkpoints. The exporter requires trusted local training files because it reads Python pickle objects. The public inference code loads only tensor weights. Use an empty destination for new builds and regenerate checksums. Archive timestamps can change the ZIP digest.
