#!/usr/bin/env python3
# Purpose: Calculate per-atom RMSF after aligning a trajectory to a reference structure.
# Usage: Run `python calculate_rmsf.py TOPOLOGY TRAJECTORY... --selection SELECTION --output rmsf.csv`.

import argparse
import csv
import os
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Calculate trajectory RMSF.")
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
    parser.add_argument("--output", default="rmsf.csv")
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


def main():
    args = parse_args()
    if args.step < 1:
        raise SystemExit("--step must be at least 1")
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

    mean = np.zeros((atoms.n_atoms, 3), dtype=float)
    sum_squares = np.zeros((atoms.n_atoms, 3), dtype=float)
    count = 0
    frames = universe.trajectory[args.start : args.stop : args.step]
    for _ in frames:
        align.alignto(universe, reference, select=align_selection)
        positions = atoms.positions.astype(float, copy=True)
        count += 1
        delta = positions - mean
        mean += delta / count
        sum_squares += delta * (positions - mean)

    if count == 0:
        raise SystemExit("No trajectory frames were selected")
    rmsf = np.sqrt(sum_squares.sum(axis=1) / count)

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ("atom_index", "resid", "resname", "atom", "segid", "chainID", "rmsf_A")
        )
        for atom, value in zip(atoms, rmsf):
            writer.writerow(
                (
                    atom.index,
                    atom.resid,
                    atom.resname,
                    atom.name,
                    atom_value(atom, "segid"),
                    atom_value(atom, "chainID"),
                    f"{value:.6f}",
                )
            )
    os.replace(temporary, output)
    print(f"Wrote RMSF for {atoms.n_atoms} atoms over {count} frames to {output}")


if __name__ == "__main__":
    main()
