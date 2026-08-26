#!/usr/bin/env python3
# Purpose: Plot standard or bootstrap RMSF CSV files produced by the RMSF calculation scripts.
# Usage: Run `python plot_rmsf.py rmsf.csv --output rmsf.png`.

import argparse
import csv
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Plot RMSF profiles.")
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--x-column", default="resid")
    parser.add_argument("--value-column", default="rmsf_A")
    parser.add_argument("--confidence-band", action="store_true")
    parser.add_argument("--title")
    parser.add_argument("--output", default="rmsf.png")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_profile(path, x_column, value_column):
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {x_column, value_column}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path}: missing required columns")
        rows = list(reader)
        has_interval = {"ci_lower_A", "ci_upper_A"}.issubset(reader.fieldnames)
    x_values = [float(row[x_column]) for row in rows]
    values = [float(row[value_column]) for row in rows]
    lower = [float(row["ci_lower_A"]) for row in rows] if has_interval else None
    upper = [float(row["ci_upper_A"]) for row in rows] if has_interval else None
    return x_values, values, lower, upper


def main():
    args = parse_args()
    if args.labels and len(args.labels) != len(args.inputs):
        raise SystemExit("--labels must match the number of input files")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise SystemExit("Matplotlib is required; install the packages in requirements.txt") from error

    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    for index, input_name in enumerate(args.inputs):
        x_values, values, lower, upper = read_profile(
            input_name, args.x_column, args.value_column
        )
        label = args.labels[index] if args.labels else Path(input_name).stem
        line = axis.plot(x_values, values, linewidth=1.3, label=label)[0]
        if args.confidence_band and lower is not None:
            axis.fill_between(x_values, lower, upper, color=line.get_color(), alpha=0.2)
    axis.set_xlabel(args.x_column.replace("_", " "))
    axis.set_ylabel("RMSF (Å)")
    if args.title:
        axis.set_title(args.title)
    if len(args.inputs) > 1 or args.labels:
        axis.legend(frameon=False)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=args.dpi)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
