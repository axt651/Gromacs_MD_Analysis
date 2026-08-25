#!/usr/bin/env python3
# Purpose: Calculate per-atom RMSF with bootstrap uncertainty and confidence intervals.
# Usage: Run `python calculate_rmsf_bootstrap.py TOPOLOGY TRAJECTORY... --replicates 1000 --output rmsf_bootstrap.csv`.

import argparse
import csv
import os
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Calculate RMSF and bootstrap confidence intervals."
    )
    parser.add_argument("topology")
    parser.add_argument("trajectories", nargs="+")
    parser.add_argument("--reference", help="Reference structure (default: topology)")
    parser.add_argument(
        "--selection",
        default="protein and name CA",
        help="Atoms used for RMSF (default: protein and name CA)",
    )
    parser.add_argument(
        "--align-selection",
        help="Atoms used for alignment (default: RMSF selection)",
    )
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument(
        "--block-size",
        type=int,
        default=1,
        help="Frames per circular bootstrap block (default: 1)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=95.0,
        help="Percentile confidence interval (default: 95)",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", default="rmsf_bootstrap.csv")
    return parser.parse_args()


def load_libraries():
    try:
        import MDAnalysis as mda
        from MDAnalysis.analysis import align
    except ImportError as error:
        raise SystemExit(
            "MDAnalysis is required; install the packages in requirements.txt"
        ) from error
    return mda, align


def validate_pair(mobile, reference, label):
    if mobile.n_atoms == 0:
        raise ValueError(f"{label} matched no atoms")
    if mobile.n_atoms != reference.n_atoms:
        raise ValueError(
            f"{label} atom counts differ: trajectory={mobile.n_atoms}, "
            f"reference={reference.n_atoms}"
        )


def atom_value(atom, attribute):
    try:
        return getattr(atom, attribute)
    except Exception:
        return ""


def rmsf_from_coordinates(coordinates):
    coordinates = coordinates.astype(np.float64, copy=False)
    mean = coordinates.mean(axis=0)
    mean_square = np.square(coordinates).mean(axis=0)
    variance = np.maximum(mean_square - np.square(mean), 0.0)
    return np.sqrt(variance.sum(axis=1))


def bootstrap_indices(rng, frame_count, block_size):
    block_count = int(np.ceil(frame_count / block_size))
    starts = rng.integers(0, frame_count, size=block_count)
    offsets = np.arange(block_size)
    return ((starts[:, None] + offsets) % frame_count).ravel()[:frame_count]


def main():
    args = parse_args()
    if args.step < 1:
        raise SystemExit("--step must be at least 1")
    if args.replicates < 2:
        raise SystemExit("--replicates must be at least 2")
    if args.block_size < 1:
        raise SystemExit("--block-size must be at least 1")
    if not 0 < args.confidence < 100:
        raise SystemExit("--confidence must be between 0 and 100")

    mda, align = load_libraries()
    universe = mda.Universe(args.topology, args.trajectories)
    reference = mda.Universe(args.reference or args.topology)
    align_selection = args.align_selection or args.selection
    atoms = universe.select_atoms(args.selection)
    reference_atoms = reference.select_atoms(args.selection)
    mobile_align = universe.select_atoms(align_selection)
    reference_align = reference.select_atoms(align_selection)
    validate_pair(atoms, reference_atoms, "RMSF selection")
    validate_pair(mobile_align, reference_align, "alignment selection")

    coordinate_frames = []
    frames = universe.trajectory[args.start : args.stop : args.step]
    for _ in frames:
        align.alignto(universe, reference, select=align_selection)
        coordinate_frames.append(atoms.positions.astype(np.float32, copy=True))
    if not coordinate_frames:
        raise SystemExit("No trajectory frames were selected")

    coordinates = np.stack(coordinate_frames)
    frame_count = coordinates.shape[0]
    if args.block_size > frame_count:
        raise SystemExit(
            f"--block-size ({args.block_size}) exceeds selected frames ({frame_count})"
        )

    rmsf = rmsf_from_coordinates(coordinates)
    rng = np.random.default_rng(args.seed)
    bootstrap = np.empty((args.replicates, atoms.n_atoms), dtype=float)
    for replicate in range(args.replicates):
        indices = bootstrap_indices(rng, frame_count, args.block_size)
        bootstrap[replicate] = rmsf_from_coordinates(coordinates[indices])

    tail = (100.0 - args.confidence) / 2.0
    lower, upper = np.percentile(bootstrap, (tail, 100.0 - tail), axis=0)
    bootstrap_mean = bootstrap.mean(axis=0)
    bootstrap_sd = bootstrap.std(axis=0, ddof=1)

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "atom_index",
                "resid",
                "resname",
                "atom",
                "segid",
                "chainID",
                "rmsf_A",
                "bootstrap_mean_A",
                "bootstrap_sd_A",
                "ci_lower_A",
                "ci_upper_A",
            )
        )
        for atom, values in zip(
            atoms,
            zip(rmsf, bootstrap_mean, bootstrap_sd, lower, upper),
        ):
            writer.writerow(
                (
                    atom.index,
                    atom.resid,
                    atom.resname,
                    atom.name,
                    atom_value(atom, "segid"),
                    atom_value(atom, "chainID"),
                    *(f"{value:.6f}" for value in values),
                )
            )
    os.replace(temporary, output)
    memory_mb = coordinates.nbytes / 1024**2
    print(
        f"Wrote {atoms.n_atoms} atoms, {frame_count} frames, and "
        f"{args.replicates} bootstrap replicates to {output}"
    )
    print(f"Coordinate memory: {memory_mb:.1f} MiB; block size: {args.block_size}")


if __name__ == "__main__":
    main()
