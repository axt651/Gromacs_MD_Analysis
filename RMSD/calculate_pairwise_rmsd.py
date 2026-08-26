#!/usr/bin/env python3
# Purpose: Calculate a fitted pairwise RMSD matrix among frames of one trajectory set.
# Usage: Run `python calculate_pairwise_rmsd.py TOPOLOGY TRAJECTORY... --selection SELECTION --output pairwise_rmsd.csv`.

import argparse
import csv
import os
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Calculate within-trajectory pairwise RMSD."
    )
    parser.add_argument("topology")
    parser.add_argument("trajectories", nargs="+")
    parser.add_argument(
        "--selection",
        default="protein and name CA",
        help="Atoms used for fitting and RMSD (default: protein and name CA)",
    )
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--output", default="pairwise_rmsd.csv")
    return parser.parse_args()


def load_mdanalysis():
    try:
        import MDAnalysis as mda
    except ImportError as error:
        raise SystemExit(
            "MDAnalysis is required; install the packages in requirements.txt"
        ) from error
    return mda


def fitted_rmsd(reference, mobile):
    if reference.shape != mobile.shape or reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError("coordinate arrays must have the same (atoms, 3) shape")
    if reference.shape[0] == 0:
        raise ValueError("at least one atom is required")

    reference_centered = reference.astype(np.float64) - reference.mean(axis=0)
    mobile_centered = mobile.astype(np.float64) - mobile.mean(axis=0)
    covariance = mobile_centered.T @ reference_centered
    left, _, right_t = np.linalg.svd(covariance)
    rotation = right_t.T @ left.T
    if np.linalg.det(rotation) < 0:
        right_t[-1] *= -1
        rotation = right_t.T @ left.T
    difference = mobile_centered @ rotation.T - reference_centered
    return float(np.sqrt(np.square(difference).sum(axis=1).mean()))


def pairwise_matrix(coordinates):
    frame_count = coordinates.shape[0]
    matrix = np.zeros((frame_count, frame_count), dtype=np.float32)
    for row in range(frame_count):
        if row % 25 == 0 or row + 1 == frame_count:
            print(f"Calculating row {row + 1}/{frame_count}")
        for column in range(row + 1, frame_count):
            value = fitted_rmsd(coordinates[row], coordinates[column])
            matrix[row, column] = value
            matrix[column, row] = value
    return matrix


def write_matrix(output, frames, matrix):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("frame", *(f"frame_{frame}" for frame in frames)))
        for frame, values in zip(frames, matrix):
            writer.writerow((frame, *(f"{value:.6f}" for value in values)))
    os.replace(temporary, output)
    return output


def main():
    args = parse_args()
    if args.step < 1:
        raise SystemExit("--step must be at least 1")

    mda = load_mdanalysis()
    universe = mda.Universe(args.topology, args.trajectories)
    atoms = universe.select_atoms(args.selection)
    if atoms.n_atoms == 0:
        raise SystemExit("--selection matched no atoms")

    coordinate_frames = []
    frame_numbers = []
    for timestep in universe.trajectory[args.start : args.stop : args.step]:
        coordinate_frames.append(atoms.positions.astype(np.float32, copy=True))
        frame_numbers.append(timestep.frame)
    if not coordinate_frames:
        raise SystemExit("No trajectory frames were selected")

    coordinates = np.stack(coordinate_frames)
    matrix = pairwise_matrix(coordinates)
    output = write_matrix(args.output, frame_numbers, matrix)
    print(
        f"Wrote a {matrix.shape[0]} x {matrix.shape[1]} matrix for "
        f"{atoms.n_atoms} atoms to {output}"
    )


if __name__ == "__main__":
    main()
