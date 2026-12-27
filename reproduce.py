"""Evaluate the six saved runs and regenerate all shift tables and the figure."""
import argparse
import subprocess
import sys
from pathlib import Path

from analyze import analyze, plot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("outputs"))
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", type=Path, default=Path("outputs/replay"))
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    runs = sorted(p.parent.name for p in Path("results/training").glob("*/config.json"))
    checkpoints = [args.runs / run / "best.pt" for run in runs]
    for path in checkpoints:
        if not path.is_file():
            parser.error(f"Missing {path}")
    for mode in ("reflect", "circular"):
        subprocess.run([
            sys.executable, "evaluate.py", "--data-dir", args.data_dir, "--no-download",
            "--output", args.out / mode, "--padding", mode, "--radius", "8",
            "--checkpoint", *checkpoints,
        ], check=True)
    subprocess.run([
        sys.executable, "position_control.py", "--data-dir", args.data_dir,
        "--out", args.out / "position.csv", "--checkpoint",
        *(p for p in checkpoints if p.parent.name.startswith("vit_")),
    ], check=True)
    analyze(args.out, args.out)
    if not args.tables_only:
        plot(args.out)


if __name__ == "__main__":
    main()
