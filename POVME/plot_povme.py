#!/usr/bin/env python3
# Purpose: Plot volume or surface-area time series from POVME output files.
# Usage: Run `python plot_povme.py povme_output.txt --output povme_volume.png`.

import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Plot POVME output.")
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--metric", choices=("volume", "surface-area"), default="volume")
    parser.add_argument("--title")
    parser.add_argument("--output", default="povme_volume.png")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_povme(path):
    frames = []
    volumes = []
    surfaces = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.upper().startswith("FRAME"):
                continue
            parts = [part.strip() for part in stripped.split("|")]
            if len(parts) < 3:
                continue
            try:
                frames.append(float(parts[0]))
                volumes.append(float(parts[1]))
                surfaces.append(float(parts[2]))
            except ValueError:
                continue
    if not frames:
        raise ValueError(f"{path}: no POVME data rows found")
    return frames, volumes, surfaces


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
        frames, volumes, surfaces = read_povme(input_name)
        values = volumes if args.metric == "volume" else surfaces
        label = args.labels[index] if args.labels else Path(input_name).stem
        axis.plot(frames, values, linewidth=1.2, label=label)
    axis.set_xlabel("Frame")
    axis.set_ylabel("Volume (Å³)" if args.metric == "volume" else "Surface area (Å²)")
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
