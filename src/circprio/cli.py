import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .model import SetHead, predict, ranked


def main():
    parser = argparse.ArgumentParser(
        description="CPU inference from complete cached gene contexts"
    )
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser(
        "demo", help="Synthetic inputs and random weights for installation testing"
    )
    run = sub.add_parser("rank", help="Use frozen heads and aligned branch embeddings")
    run.add_argument("assets", type=Path)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--seed", type=int, default=20260910)
    run.add_argument(
        "--verify", action="store_true", help="Check reference scores after inference"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.action == "demo":
        torch.manual_seed(42)
        d = pd.DataFrame(
            {
                "gene": ["toy_A"] * 3 + ["toy_B"] * 2,
                "candidate_id": list("abcde"),
                "fold": 0,
            }
        )
        x = np.random.default_rng(42).normal(size=(len(d), 384)).astype("f")
        print("Synthetic example with random weights")
        print(ranked(d, predict(d, x, {0: SetHead(384)})).to_string(index=False))
        return
    root, s = args.assets, args.seed
    d = pd.read_parquet(
        root / "context.parquet", columns=["candidate_id", "gene", "fold"]
    )
    x = np.load(root / f"X{s}.npy", mmap_mode="r", allow_pickle=False)
    heads = {}
    for f in sorted(d.fold.unique()):
        path = root / f"weights/{s}/fold{int(f)}/head_outer_head.pt"
        h = SetHead(384)
        h.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        heads[f] = h
    scores = predict(d, x, heads)
    if args.verify:
        ref = pd.read_parquet(
            root / "reference.parquet", columns=["candidate_id", f"circPRIO|{s}"]
        )
        if not d.candidate_id.equals(ref.candidate_id):
            raise ValueError("Reference IDs do not match")
        target = ref[f"circPRIO|{s}"].to_numpy()
        np.testing.assert_allclose(scores, target, atol=1e-5, rtol=0, equal_nan=False)
        print(
            s,
            len(d),
            "maximum absolute error",
            np.max(np.abs(scores - target)),
            flush=True,
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    ranked(d, scores).to_parquet(args.output, index=False)
