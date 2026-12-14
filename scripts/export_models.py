"""Convert trusted author checkpoints to tensor-only CPU archives. Never use untrusted sources."""

from pathlib import Path
import argparse, torch, tempfile
from prepare_assets import bundle


def export(path, out):
    def read(name):
        return torch.load(path / name, map_location="cpu", weights_only=False)

    g = read("G_trunks.pt")
    data = {
        "G": g["outer"],
        "M": read("M_trunks.pt")["trunks"][1],
        "J": read("J_trunks.pt")["outer"],
        "head": read("head_outer_head.pt"),
        "scaler": [torch.as_tensor(x) for x in g["outer_scaler"]],
    }
    torch.save(data, out)
    torch.load(out, map_location="cpu", weights_only=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--example", type=Path, help="Complete context.parquet for one gene")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        files = []
        for seed in range(20260910, 20260913):
            for fold in range(5):
                name = f"{seed}/fold{fold}.pt"
                (root / name).parent.mkdir(exist_ok=True)
                export(args.weights / str(seed) / f"fold{fold}", root / name)
                files.append(name)
        if args.example:
            import pandas as pd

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
            df = pd.read_parquet(args.example, columns=cols)
            if df.gene.nunique() != 1 or not df.candidate_id.is_unique:
                raise ValueError("Expected one gene and unique IDs")
            df.to_csv(root / "example.tsv", sep="\t", index=False)
            files.append("example.tsv")
        bundle(root, files, args.out)
