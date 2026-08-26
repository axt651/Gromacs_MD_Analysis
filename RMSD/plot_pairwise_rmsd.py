#!/usr/bin/env python3
# Purpose: Plot a heatmap from a within-system or cross-system pairwise RMSD matrix.
# Usage: Run `python plot_pairwise_rmsd.py pairwise_rmsd.csv --output pairwise_rmsd.png`.

import argparse
import csv
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Plot a pairwise RMSD heatmap.")
    parser.add_argument("input")
    parser.add_argument("--title")
    parser.add_argument("--cmap", default="viridis")
    parser.add_argument("--minimum", type=float)
    parser.add_argument("--maximum", type=float)
    parser.add_argument("--output", default="pairwise_rmsd.png")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_matrix(path):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 2 or len(rows[0]) < 2:
        raise ValueError(f"{path}: pairwise matrix is empty")
    matrix = [[float(value) for value in row[1:]] for row in rows[1:]]
    width = len(rows[0]) - 1
    if any(len(row) != width for row in matrix):
        raise ValueError(f"{path}: inconsistent matrix dimensions")
    return matrix


def main():
    args = parse_args()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as error:
        raise SystemExit("Matplotlib and NumPy are required; install requirements.txt") from error

    matrix = np.asarray(read_matrix(args.input), dtype=float)
    figure, axis = plt.subplots(figsize=(6.0, 5.2))
    image = axis.imshow(
        matrix,
        origin="lower",
        aspect="auto",
        cmap=args.cmap,
        vmin=args.minimum,
        vmax=args.maximum,
        interpolation="nearest",
    )
    axis.set_xlabel("Column frame index")
    axis.set_ylabel("Row frame index")
    if args.title:
        axis.set_title(args.title)
    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label("RMSD (Å)")
    figure.tight_layout()
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=args.dpi)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
