#!/usr/bin/env python3
# Purpose: Calculate a distance between two atom selections throughout a trajectory.
# Usage: Run `python calculate_distance.py TOPOLOGY TRAJECTORY... --selection-a A --selection-b B --output distance.csv`.

import argparse
import csv
import os
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Calculate trajectory distances.")
    parser.add_argument("topology")
    parser.add_argument("trajectories", nargs="+")
    parser.add_argument("--selection-a", required=True)
    parser.add_argument("--selection-b", required=True)
    parser.add_argument(
        "--method",
        choices=("cog", "com", "minimum"),
        default="cog",
        help="Center of geometry, center of mass, or minimum atom distance",
    )
    parser.add_argument("--pbc", action="store_true", help="Apply periodic boundaries")
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--time-unit", choices=("ps", "ns"), default="ns")
    parser.add_argument("--output", default="distance.csv")
    return parser.parse_args()


def load_libraries():
    try:
        import MDAnalysis as mda
        from MDAnalysis.lib.distances import calc_bonds, distance_array
    except ImportError as error:
        raise SystemExit(
            "MDAnalysis is required; install the packages in requirements.txt"
        ) from error
    return mda, calc_bonds, distance_array


def center(group, method):
    if method == "com":
        return group.center_of_mass()
    return group.center_of_geometry()


def main():
    args = parse_args()
    if args.step < 1:
        raise SystemExit("--step must be at least 1")
    mda, calc_bonds, distance_array = load_libraries()
    universe = mda.Universe(args.topology, args.trajectories)
    first = universe.select_atoms(args.selection_a)
    second = universe.select_atoms(args.selection_b)
    if first.n_atoms == 0 or second.n_atoms == 0:
        raise SystemExit(
            f"Selections must match atoms; A={first.n_atoms}, B={second.n_atoms}"
        )

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    scale = 0.001 if args.time_unit == "ns" else 1.0
    count = 0
    with open(temporary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("frame", f"time_{args.time_unit}", "distance_A"))
        frames = universe.trajectory[args.start : args.stop : args.step]
        for timestep in frames:
            box = timestep.dimensions if args.pbc else None
            if args.method == "minimum":
                value = float(
                    distance_array(first.positions, second.positions, box=box).min()
                )
            else:
                point_a = center(first, args.method)
                point_b = center(second, args.method)
                if args.pbc:
                    value = float(calc_bonds(point_a, point_b, box=box))
                else:
                    value = float(np.linalg.norm(point_a - point_b))
            writer.writerow(
                (timestep.frame, f"{timestep.time * scale:.6f}", f"{value:.6f}")
            )
            count += 1

    if count == 0:
        temporary.unlink(missing_ok=True)
        raise SystemExit("No trajectory frames were selected")
    os.replace(temporary, output)
    print(f"Wrote {count} frames to {output}")


if __name__ == "__main__":
    main()
