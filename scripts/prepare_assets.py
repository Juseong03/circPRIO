"""Stage two separate local archives from approved inputs. Does not upload."""

from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
import argparse, hashlib


def bundle(root, names, output):
    with ZipFile(output, "x", compression=ZIP_STORED, allowZip64=True) as z:
        sums = []
        for name in names:
            h = hashlib.sha256()
            with (
                (root / name).open("rb") as src,
                z.open(name, "w", force_zip64=True) as dst,
            ):
                for b in iter(lambda: src.read(1024**2), b""):
                    h.update(b)
                    dst.write(b)
            sums.append(f"{h.hexdigest()}  {name}\n")
        z.writestr("SHA256SUMS", "".join(sums))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["frozen", "results", "out"]:
        p.add_argument("--" + arg, required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    names = [
        "candidates",
        "benchmarks/circ2lo",
        "benchmarks/circcnns",
        "K562",
        "k562_labeled",
        "R05_units",
        "circ2lo_aligned",
        "circ2lo_point",
        "circcnns_aligned",
        "circcnns_point",
    ]
    bundle(
        a.results, [n + ".parquet" for n in names], a.out / "circPRIO-evaluation.zip"
    )
    seeds = range(20260910, 20260913)
    bundle(
        a.frozen,
        ["context.parquet", "reference.parquet"]
        + [f"X{s}.npy" for s in seeds]
        + [f"weights/{s}/fold{f}/head_outer_head.pt" for s in seeds for f in range(5)],
        a.out / "circPRIO-heads.zip",
    )
