#!/usr/bin/env python3
# Purpose: Calculate a four-atom dihedral angle throughout a trajectory.
# Usage: Run `python calculate_dihedral.py TOPOLOGY TRAJECTORY... --atoms A B C D --output dihedral.csv`.

import argparse
import csv
import math
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Calculate a trajectory dihedral.")
    parser.add_argument("topology")
    parser.add_argument("trajectories", nargs="+")
    parser.add_argument(
        "--atoms",
        nargs=4,
        metavar=("A", "B", "C", "D"),
        required=True,
        help="Four MDAnalysis selections, each matching exactly one atom",
    )
    parser.add_argument("--pbc", action="store_true", help="Apply periodic boundaries")
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--time-unit", choices=("ps", "ns"), default="ns")
    parser.add_argument("--output", default="dihedral.csv")
    return parser.parse_args()


def load_libraries():
    try:
        import MDAnalysis as mda
        from MDAnalysis.lib.distances import calc_dihedrals
    except ImportError as error:
        raise SystemExit(
            "MDAnalysis is required; install the packages in requirements.txt"
        ) from error
    return mda, calc_dihedrals


def main():
    args = parse_args()
    if args.step < 1:
        raise SystemExit("--step must be at least 1")
    mda, calc_dihedrals = load_libraries()
    universe = mda.Universe(args.topology, args.trajectories)
    atoms = [universe.select_atoms(selection) for selection in args.atoms]
    counts = [group.n_atoms for group in atoms]
    if counts != [1, 1, 1, 1]:
        raise SystemExit(f"Each atom selection must match once; counts={counts}")

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    scale = 0.001 if args.time_unit == "ns" else 1.0
    count = 0
    with open(temporary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("frame", f"time_{args.time_unit}", "dihedral_deg"))
        frames = universe.trajectory[args.start : args.stop : args.step]
        for timestep in frames:
            box = timestep.dimensions if args.pbc else None
            radians = calc_dihedrals(
                atoms[0].positions,
                atoms[1].positions,
                atoms[2].positions,
                atoms[3].positions,
                box=box,
            )[0]
            writer.writerow(
                (
                    timestep.frame,
                    f"{timestep.time * scale:.6f}",
                    f"{math.degrees(float(radians)):.6f}",
                )
            )
            count += 1

    if count == 0:
        temporary.unlink(missing_ok=True)
        raise SystemExit("No trajectory frames were selected")
    os.replace(temporary, output)
    print(f"Wrote {count} frames to {output}")


if __name__ == "__main__":
    main()
