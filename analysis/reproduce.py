"""Regenerate figures and tables, optionally checking against stored evaluation outputs."""

from pathlib import Path
import argparse, subprocess, sys, tempfile, shutil

root = Path(__file__).resolve().parent


def run(name, cwd=root):
    subprocess.run([sys.executable, str(root / name)], cwd=cwd, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    if args.evaluation:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            shutil.copytree(root / "results", t / "results")
            (t / "audit").mkdir()
            for src in args.evaluation.rglob("*.parquet"):
                dest = t / "results" / src.relative_to(args.evaluation)
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.symlink_to(src.resolve())
            for script in ["table_replay.py", "replay.py", "external_replay.py"]:
                run(script, t)
            import pandas as pd

            file = "results/table1_verified.tsv"
            pd.testing.assert_frame_equal(
                pd.read_csv(root / file, sep="\t"),
                pd.read_csv(t / file, sep="\t"),
                atol=1e-10,
                rtol=1e-10,
            )
    for directory in ["figures", "figures_s1", "preview_figs", "audit"]:
        (root / directory).mkdir(exist_ok=True)
    for script in [
        "tables.py",
        "plots/plot_fig1.py",
        "plots/plot_234.py",
        "controls_figures/draw.py",
        "partner_data/draw.py",
        "figure_data/plot_5.py",
    ]:
        run(script)
    print("Tables and plots generated under", root)
