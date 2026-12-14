"""CPU scoring of complete, pre-enumerated gene contexts against soft-masked GRCh38."""

import argparse, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from . import duplex
from .encoders import GTrunk, IPETrunk, LoraJunctionTrunk, tokens
from .model import SetHead, predict, ranked


def backbone(path):
    from transformers import BertModel, BertConfig
    from safetensors.torch import load_file

    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "1cadcee11fbb213e507f6c9a8241edbd7128f0f9ac76d6ab35dc5a80579fc898"
    ):
        raise ValueError("Expected the documented SpliceBERT snapshot")
    cfg = BertConfig(
        vocab_size=28,
        hidden_size=512,
        num_hidden_layers=6,
        num_attention_heads=16,
        intermediate_size=2048,
        max_position_embeddings=1026,
    )
    net = BertModel(cfg, add_pooling_layer=False)
    net.load_state_dict(
        {
            k.removeprefix("model.").replace("layer_norm", "LayerNorm"): v
            for k, v in load_file(str(path)).items()
            if k.startswith("model.")
        }
    )
    return LoraJunctionTrunk(net).eval()


def prepare(df, fasta):
    from pyfaidx import Fasta

    genome = Fasta(str(fasta), as_raw=True)
    cov = []
    windows = []
    features = []
    summaries = []
    for r in df.itertuples():
        chrom = genome[r.chromosome]
        a, b = r.bsj_start0, r.bsj_end0
        rev = r.strand == "-"
        if (
            r.strand not in ["+", "-"]
            or a < 200
            or b + 200 > len(chrom)
            or b - a < 100
            or not 1 <= r.candidate_exon_span <= 12
        ):
            raise ValueError(f"Invalid candidate {r.candidate_id}")
        sites = [b, a] if rev else [a, b]
        w = [chrom[s - 200 : s + 200] for s in sites]
        codes = np.stack([duplex.encode(x) for x in w])
        if (codes > 3).any():
            raise ValueError(f"Ambiguous site window {r.candidate_id}")
        if rev:
            codes = 3 - codes[:, ::-1]
        windows.append(codes)
        arms = []
        for side, site in zip(["upstream", "downstream"], sites):
            start = getattr(r, side + "_intron_start0")
            end = getattr(r, side + "_intron_end0")
            if (
                not 0 <= start < end <= len(chrom)
                or not 100 <= end - start <= 1000000
                or site != (end if (side == "upstream") != rev else start)
            ):
                raise ValueError(f"Check intron boundaries {r.candidate_id}")
            arms.append(chrom[start:end])
        flank = "".join(
            x[-3000:] if (i == 0) != rev else x[:3000] for i, x in enumerate(arms)
        )
        soft = lambda x: sum(c.islower() for c in x) / len(x)
        cov.append(
            [
                *map(len, arms),
                *[min(len(x), 3000) for x in arms],
                r.candidate_exon_span,
                soft(flank),
                *map(soft, w),
                *np.isin(codes, [1, 2]).mean(1),
            ]
        )
        u, d = [duplex.encode(x) for x in arms]
        if rev:
            u, d = duplex.rc_codes(u), duplex.rc_codes(d)
        f, s = duplex.duplexes(u, d)
        features.append(f)
        summaries.append(s)
    genome.close()
    x = np.array(cov, dtype=float)
    x[:, :5] = np.log1p(x[:, :5])
    return (
        torch.tensor(x, dtype=torch.float32),
        torch.from_numpy(tokens(np.stack(windows))),
        features,
        torch.tensor(np.stack(summaries)),
    )


@torch.inference_mode()
def score(df, inputs, bert, path):
    weights = torch.load(path, weights_only=True, map_location="cpu")
    g = GTrunk().eval()
    m = IPETrunk().eval()
    head = SetHead(384).eval()
    for name, net in [("G", g), ("M", m), ("head", head)]:
        net.load_state_dict(weights[name])
    if set(weights["J"]) != {k for k, v in bert.named_parameters() if v.requires_grad}:
        raise ValueError("Wrong adapter layout")
    bert.load_state_dict(weights["J"], strict=False)
    x, ids, feat, summary = inputs
    mu, sd = weights["scaler"]
    gv = g((x - mu) / sd)
    parts = []
    for i in range(0, len(df), 128):
        fs = feat[i : i + 128]
        mask = torch.arange(32)[None, :] < torch.tensor(list(map(len, fs)))[:, None]
        parts.append(
            m(
                torch.tensor(np.concatenate(fs), dtype=torch.float32),
                mask.long() - 1,
                summary[i : i + 128],
            )
        )
    j = torch.cat([bert(batch) for batch in ids.split(4)])
    emb = torch.cat([gv, torch.cat(parts), j], 1)
    return predict(df, emb.numpy(), {0: head})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["context", "fasta", "backbone", "models", "output"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--seed", type=int, choices=range(20260910, 20260913), default=20260910
    )
    args = p.parse_args()
    torch.set_num_threads(4)
    cols = [
        "candidate_id",
        "gene",
        "strand",
        "chromosome",
        "bsj_start0",
        "bsj_end0",
        "candidate_exon_span",
    ] + [
        s + "_intron_" + e + "0"
        for s in ("upstream", "downstream")
        for e in ("start", "end")
    ]
    df = pd.read_csv(args.context, sep="\t", usecols=cols)
    if df.empty or df.isna().any().any() or not df.candidate_id.is_unique:
        raise ValueError("Invalid context")
    df = (
        df.sort_values(["gene", "bsj_start0", "bsj_end0", "candidate_id"])
        .reset_index(drop=True)
        .assign(fold=0)
    )
    inputs = prepare(df, args.fasta)
    bert = backbone(args.backbone)
    scores = [
        score(df, inputs, bert, args.models / str(args.seed) / f"fold{f}.pt")
        for f in range(5)
    ]
    out = ranked(df, np.mean(scores, axis=0)).drop(columns="fold")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    out.assign(seed=args.seed, fits=5).to_csv(args.output, sep="\t", index=False)


if __name__ == "__main__":
    main()
