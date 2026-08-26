#!/usr/bin/env python3
# Purpose: Calculate selection RMSD after least-squares alignment to a reference structure.
# Usage: Run `python calculate_rmsd.py TOPOLOGY TRAJECTORY... --selection SELECTION --output rmsd.csv`.

import argparse
import csv
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Calculate trajectory RMSD.")
    parser.add_argument("topology")
    parser.add_argument("trajectories", nargs="+")
    parser.add_argument("--reference", help="Reference structure (default: topology)")
    parser.add_argument(
        "--selection",
        default="protein and name CA",
        help="Atoms used for RMSD (default: protein and name CA)",
    )
    parser.add_argument(
        "--align-selection",
        help="Atoms used for alignment (default: RMSD selection)",
    )
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--time-unit", choices=("ps", "ns"), default="ns")
    parser.add_argument("--output", default="rmsd.csv")
    return parser.parse_args()


def load_libraries():
    try:
        import MDAnalysis as mda
        from MDAnalysis.analysis import align, rms
    except ImportError as error:
        raise SystemExit(
            "MDAnalysis is required; install the packages in requirements.txt"
        ) from error
    return mda, align, rms


def validate_pair(mobile, reference, label):
    if mobile.n_atoms == 0:
        raise ValueError(f"{label} matched no atoms")
    if mobile.n_atoms != reference.n_atoms:
        raise ValueError(
            f"{label} atom counts differ: trajectory={mobile.n_atoms}, "
            f"reference={reference.n_atoms}"
        )


def main():
    args = parse_args()
    if args.step < 1:
        raise SystemExit("--step must be at least 1")
    mda, align, rms = load_libraries()

    universe = mda.Universe(args.topology, args.trajectories)
    reference = mda.Universe(args.reference or args.topology)
    align_selection = args.align_selection or args.selection
    mobile_atoms = universe.select_atoms(args.selection)
    reference_atoms = reference.select_atoms(args.selection)
    mobile_align = universe.select_atoms(align_selection)
    reference_align = reference.select_atoms(align_selection)
    validate_pair(mobile_atoms, reference_atoms, "RMSD selection")
    validate_pair(mobile_align, reference_align, "alignment selection")

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    scale = 0.001 if args.time_unit == "ns" else 1.0
    count = 0
    with open(temporary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("frame", f"time_{args.time_unit}", "rmsd_A"))
        frames = universe.trajectory[args.start : args.stop : args.step]
        for timestep in frames:
            align.alignto(universe, reference, select=align_selection)
            value = rms.rmsd(
                mobile_atoms.positions,
                reference_atoms.positions,
                center=False,
                superposition=False,
            )
            writer.writerow((timestep.frame, f"{timestep.time * scale:.6f}", f"{value:.6f}"))
            count += 1

    if count == 0:
        temporary.unlink(missing_ok=True)
        raise SystemExit("No trajectory frames were selected")
    os.replace(temporary, output)
    print(f"Wrote {count} frames to {output}")


if __name__ == "__main__":
    main()
