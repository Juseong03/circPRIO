# External resources

The project code retains the original MIT license. Users should check applicable terms for external data, weights and software separately.

* The sequence branch expects [SpliceBERT](https://huggingface.co/multimolecule/splicebert) with the exact snapshot in the [inference guide](docs/inference.md). The external backbone is omitted.
* The human candidate definitions use [GENCODE v44](https://www.gencodegenes.org/human/release_44.html) and soft-masked GRCh38. Genome sequences and annotation archives are omitted.
* Benchmark names in the results identify the methods or source datasets used for evaluation. Comparator implementations and their pretrained weights are omitted. The earlier repository's legacy distribution and its notices remain in Git history.
* Reuse of evaluation data and trained artifacts is subject to separate provenance and redistribution review. The source-code license does not grant rights to third-party materials.
