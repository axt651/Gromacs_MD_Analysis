#!/usr/bin/env python3
# Purpose: Plot residue contact frequencies produced by calculate_contact_frequency.py.
# Usage: Run `python plot_contact_frequency.py contact_frequency.csv --output contacts.png`.

import argparse
import csv
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Plot residue contact frequencies.")
    parser.add_argument("input")
    parser.add_argument("--minimum-frequency", type=float, default=0.0)
    parser.add_argument("--top", type=int, help="Show only the highest-frequency residues")
    parser.add_argument("--title")
    parser.add_argument("--output", default="contact_frequency.png")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_contacts(path, minimum_frequency, top):
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"resid", "resname", "contact_frequency"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path}: missing required columns")
        rows = [
            row
            for row in reader
            if float(row["contact_frequency"]) >= minimum_frequency
        ]
    if top is not None:
        rows = sorted(rows, key=lambda row: float(row["contact_frequency"]), reverse=True)[:top]
    return [f"{row['resname']}{row['resid']}" for row in rows], [
        float(row["contact_frequency"]) for row in rows
    ]


def main():
    args = parse_args()
    if not 0 <= args.minimum_frequency <= 1:
        raise SystemExit("--minimum-frequency must be between 0 and 1")
    if args.top is not None and args.top < 1:
        raise SystemExit("--top must be at least 1")
    labels, frequencies = read_contacts(args.input, args.minimum_frequency, args.top)
    if not labels:
        raise SystemExit("No residues passed the selected filters")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise SystemExit("Matplotlib is required; install the packages in requirements.txt") from error

    width = max(7.0, min(18.0, len(labels) * 0.32))
    figure, axis = plt.subplots(figsize=(width, 4.8))
    axis.bar(range(len(labels)), frequencies, color="#3b6ea8")
    axis.set_xticks(range(len(labels)), labels, rotation=90)
    axis.set_ylabel("Contact frequency")
    axis.set_ylim(0, 1)
    if args.title:
        axis.set_title(args.title)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=args.dpi)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
