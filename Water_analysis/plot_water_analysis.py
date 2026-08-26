#!/usr/bin/env python3
# Purpose: Plot pocket-water occupancy CSV files produced by analyze_pocket_water.py.
# Usage: Run `python plot_water_analysis.py pocket_water_occupancy.csv --output water.png`.

import argparse
import csv
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Plot pocket-water occupancy.")
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--x-column", help="Default: time_ns, time_ps, or frame")
    parser.add_argument("--show-bridges", action="store_true")
    parser.add_argument("--title")
    parser.add_argument("--output", default="pocket_water.png")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_occupancy(path, x_column):
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "pocket_water_count" not in reader.fieldnames:
            raise ValueError(f"{path}: missing pocket_water_count")
        selected_x = x_column or next(
            (name for name in ("time_ns", "time_ps", "frame") if name in reader.fieldnames),
            None,
        )
        if selected_x is None or selected_x not in reader.fieldnames:
            raise ValueError(f"{path}: cannot determine x-axis column")
        has_bridges = "bridging_water_count" in reader.fieldnames
        rows = list(reader)
    x_values = [float(row[selected_x]) for row in rows]
    counts = [float(row["pocket_water_count"]) for row in rows]
    bridges = [float(row["bridging_water_count"]) for row in rows] if has_bridges else None
    return selected_x, x_values, counts, bridges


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
    x_name = None
    for index, input_name in enumerate(args.inputs):
        x_name, x_values, counts, bridges = read_occupancy(input_name, args.x_column)
        label = args.labels[index] if args.labels else Path(input_name).stem
        axis.plot(x_values, counts, linewidth=1.1, label=label)
        if args.show_bridges and bridges is not None:
            axis.plot(x_values, bridges, linewidth=1.0, linestyle="--", label=f"{label} bridges")
    axis.set_xlabel(x_name.replace("_", " "))
    axis.set_ylabel("Water count")
    if args.title:
        axis.set_title(args.title)
    if len(args.inputs) > 1 or args.labels or args.show_bridges:
        axis.legend(frameon=False)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=args.dpi)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
