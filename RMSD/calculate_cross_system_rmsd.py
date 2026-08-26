#!/usr/bin/env python3
# Purpose: Calculate a fitted pairwise RMSD matrix between frames of two trajectory sets.
# Usage: Run `python calculate_cross_system_rmsd.py --topology-a A.tpr --trajectories-a A.xtc --topology-b B.tpr --trajectories-b B.xtc`.

import argparse
import csv
import os
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Calculate cross-system pairwise RMSD."
    )
    parser.add_argument("--topology-a", required=True)
    parser.add_argument("--trajectories-a", nargs="+", required=True)
    parser.add_argument("--topology-b", required=True)
    parser.add_argument("--trajectories-b", nargs="+", required=True)
    parser.add_argument(
        "--selection-a",
        default="protein and name CA",
        help="System A atoms used for fitting and RMSD",
    )
    parser.add_argument(
        "--selection-b",
        help="Corresponding system B atoms (default: selection A)",
    )
    parser.add_argument("--start-a", type=int)
    parser.add_argument("--stop-a", type=int)
    parser.add_argument("--step-a", type=int, default=1)
    parser.add_argument("--start-b", type=int)
    parser.add_argument("--stop-b", type=int)
    parser.add_argument("--step-b", type=int, default=1)
    parser.add_argument("--output", default="cross_system_rmsd.csv")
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


def collect_coordinates(universe, atoms, start, stop, step):
    coordinates = []
    frames = []
    for timestep in universe.trajectory[start:stop:step]:
        coordinates.append(atoms.positions.astype(np.float32, copy=True))
        frames.append(timestep.frame)
    if not coordinates:
        raise SystemExit("No trajectory frames were selected")
    return np.stack(coordinates), frames


def cross_system_matrix(coordinates_a, coordinates_b):
    matrix = np.empty(
        (coordinates_a.shape[0], coordinates_b.shape[0]), dtype=np.float32
    )
    for row, reference in enumerate(coordinates_a):
        if row % 25 == 0 or row + 1 == coordinates_a.shape[0]:
            print(f"Calculating row {row + 1}/{coordinates_a.shape[0]}")
        for column, mobile in enumerate(coordinates_b):
            matrix[row, column] = fitted_rmsd(reference, mobile)
    return matrix


def write_matrix(output, frames_a, frames_b, matrix):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ("system_a_frame", *(f"system_b_frame_{frame}" for frame in frames_b))
        )
        for frame, values in zip(frames_a, matrix):
            writer.writerow((frame, *(f"{value:.6f}" for value in values)))
    os.replace(temporary, output)
    return output


def main():
    args = parse_args()
    if args.step_a < 1 or args.step_b < 1:
        raise SystemExit("--step-a and --step-b must be at least 1")

    mda = load_mdanalysis()
    universe_a = mda.Universe(args.topology_a, args.trajectories_a)
    universe_b = mda.Universe(args.topology_b, args.trajectories_b)
    selection_b = args.selection_b or args.selection_a
    atoms_a = universe_a.select_atoms(args.selection_a)
    atoms_b = universe_b.select_atoms(selection_b)
    if atoms_a.n_atoms == 0 or atoms_b.n_atoms == 0:
        raise SystemExit("Each atom selection must match at least one atom")
    if atoms_a.n_atoms != atoms_b.n_atoms:
        raise SystemExit(
            "Selected atom counts differ: "
            f"system A={atoms_a.n_atoms}, system B={atoms_b.n_atoms}"
        )

    coordinates_a, frames_a = collect_coordinates(
        universe_a, atoms_a, args.start_a, args.stop_a, args.step_a
    )
    coordinates_b, frames_b = collect_coordinates(
        universe_b, atoms_b, args.start_b, args.stop_b, args.step_b
    )
    matrix = cross_system_matrix(coordinates_a, coordinates_b)
    output = write_matrix(args.output, frames_a, frames_b, matrix)
    print(
        f"Wrote a {matrix.shape[0]} x {matrix.shape[1]} matrix for "
        f"{atoms_a.n_atoms} corresponding atoms to {output}"
    )


if __name__ == "__main__":
    main()
