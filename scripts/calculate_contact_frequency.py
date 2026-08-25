#!/usr/bin/env python3
# Purpose: Calculate residue contact frequencies between two atom selections, with optional bootstrap uncertainty.
# Usage: Run `python calculate_contact_frequency.py TOPOLOGY TRAJECTORY... --selection-a LIGAND --selection-b PROTEIN`.

import argparse
import csv
import os
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Calculate residue contact frequencies.")
    parser.add_argument("topology")
    parser.add_argument("trajectories", nargs="+")
    parser.add_argument("--selection-a", required=True, help="Reference atom selection")
    parser.add_argument("--selection-b", required=True, help="Residues to score")
    parser.add_argument("--cutoff", type=float, default=4.5, help="Contact cutoff in Å")
    parser.add_argument("--minimum-frequency", type=float, default=0.0)
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--pbc", action="store_true", help="Use periodic distances")
    parser.add_argument("--bootstrap-replicates", type=int, default=0)
    parser.add_argument("--block-size", type=int, default=1)
    parser.add_argument("--confidence", type=float, default=95.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", default="contact_frequency.csv")
    return parser.parse_args()


def load_libraries():
    try:
        import MDAnalysis as mda
        from MDAnalysis.lib.distances import capped_distance
    except ImportError as error:
        raise SystemExit(
            "MDAnalysis is required; install the packages in requirements.txt"
        ) from error
    return mda, capped_distance


def bootstrap_indices(rng, frame_count, block_size):
    block_count = int(np.ceil(frame_count / block_size))
    starts = rng.integers(0, frame_count, size=block_count)
    offsets = np.arange(block_size)
    return ((starts[:, None] + offsets) % frame_count).ravel()[:frame_count]


def bootstrap_contact_frequency(occupancy, replicates, block_size, confidence, seed):
    rng = np.random.default_rng(seed)
    values = np.empty((replicates, occupancy.shape[1]), dtype=np.float32)
    for replicate in range(replicates):
        indices = bootstrap_indices(rng, occupancy.shape[0], block_size)
        values[replicate] = occupancy[indices].mean(axis=0)
    tail = (100.0 - confidence) / 2.0
    lower, upper = np.percentile(values, (tail, 100.0 - tail), axis=0)
    return values.std(axis=0, ddof=1), lower, upper


def atom_value(residue, attribute):
    try:
        return getattr(residue, attribute)
    except Exception:
        return ""


def write_results(output, residues, frequency, uncertainty, minimum_frequency, frames):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "residue_index",
                "resid",
                "resname",
                "segid",
                "contact_frames",
                "total_frames",
                "contact_frequency",
                "bootstrap_sd",
                "ci_lower",
                "ci_upper",
            )
        )
        for column, residue in enumerate(residues):
            if frequency[column] < minimum_frequency:
                continue
            extra = ("", "", "") if uncertainty is None else (
                f"{uncertainty[0][column]:.6f}",
                f"{uncertainty[1][column]:.6f}",
                f"{uncertainty[2][column]:.6f}",
            )
            writer.writerow(
                (
                    residue.ix,
                    residue.resid,
                    residue.resname,
                    atom_value(residue, "segid"),
                    int(round(frequency[column] * frames)),
                    frames,
                    f"{frequency[column]:.6f}",
                    *extra,
                )
            )
    os.replace(temporary, output)
    return output


def main():
    args = parse_args()
    if args.cutoff <= 0:
        raise SystemExit("--cutoff must be positive")
    if args.step < 1 or args.block_size < 1:
        raise SystemExit("--step and --block-size must be at least 1")
    if not 0.0 <= args.minimum_frequency <= 1.0:
        raise SystemExit("--minimum-frequency must be between 0 and 1")
    if args.bootstrap_replicates != 0 and args.bootstrap_replicates < 2:
        raise SystemExit("--bootstrap-replicates must be 0 or at least 2")
    if not 0 < args.confidence < 100:
        raise SystemExit("--confidence must be between 0 and 100")

    mda, capped_distance = load_libraries()
    universe = mda.Universe(args.topology, args.trajectories)
    atoms_a = universe.select_atoms(args.selection_a)
    atoms_b = universe.select_atoms(args.selection_b)
    if atoms_a.n_atoms == 0 or atoms_b.n_atoms == 0:
        raise SystemExit("Each atom selection must match at least one atom")

    residue_indices = np.unique(atoms_b.resindices)
    residues = [universe.residues[index] for index in residue_indices]
    residue_columns = {index: column for column, index in enumerate(residue_indices)}
    occupancy_rows = []
    for timestep in universe.trajectory[args.start : args.stop : args.step]:
        box = timestep.dimensions if args.pbc else None
        pairs = capped_distance(
            atoms_a.positions,
            atoms_b.positions,
            max_cutoff=args.cutoff,
            box=box,
            return_distances=False,
        )
        row = np.zeros(len(residue_indices), dtype=bool)
        if pairs.size:
            contacted = np.unique(atoms_b.resindices[pairs[:, 1]])
            for residue_index in contacted:
                row[residue_columns[residue_index]] = True
        occupancy_rows.append(row)

    if not occupancy_rows:
        raise SystemExit("No trajectory frames were selected")
    occupancy = np.stack(occupancy_rows)
    frequency = occupancy.mean(axis=0)
    uncertainty = None
    if args.bootstrap_replicates:
        if args.block_size > occupancy.shape[0]:
            raise SystemExit("--block-size exceeds the number of selected frames")
        uncertainty = bootstrap_contact_frequency(
            occupancy,
            args.bootstrap_replicates,
            args.block_size,
            args.confidence,
            args.seed,
        )

    output = write_results(
        args.output,
        residues,
        frequency,
        uncertainty,
        args.minimum_frequency,
        occupancy.shape[0],
    )
    print(
        f"Analyzed {occupancy.shape[0]} frames and {len(residues)} residues; "
        f"wrote {output}"
    )


if __name__ == "__main__":
    main()
