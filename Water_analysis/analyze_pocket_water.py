#!/usr/bin/env python3
# Purpose: Calculate pocket-water occupancy, residence events, and optional bridging-water counts.
# Usage: Run `python analyze_pocket_water.py TOPOLOGY TRAJECTORY... --pocket-selection SELECTION`.

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze water molecules near a pocket.")
    parser.add_argument("topology")
    parser.add_argument("trajectories", nargs="+")
    parser.add_argument("--pocket-selection", required=True)
    parser.add_argument(
        "--water-selection",
        default="(resname SOL HOH WAT TIP3 TP3) and (name O OW OH2)",
        help="Water oxygen selection",
    )
    parser.add_argument("--cutoff", type=float, default=5.0, help="Pocket cutoff in Å")
    parser.add_argument(
        "--bridge-selection",
        help="Optional second selection used to count bridging waters",
    )
    parser.add_argument("--bridge-cutoff", type=float, default=3.5)
    parser.add_argument("--intermittent-tolerance", type=int, default=0)
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--time-unit", choices=("ps", "ns"), default="ns")
    parser.add_argument("--pbc", action="store_true", help="Use periodic distances")
    parser.add_argument("--occupancy-output", default="pocket_water_occupancy.csv")
    parser.add_argument("--residence-output", default="pocket_water_residence.csv")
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


def nearby_residues(capped_distance, waters, target, cutoff, box):
    pairs = capped_distance(
        waters.positions,
        target.positions,
        max_cutoff=cutoff,
        box=box,
        return_distances=False,
    )
    if not pairs.size:
        return set()
    return set(waters.resindices[pairs[:, 0]])


def residence_events(presence, frame_numbers, times, tolerance):
    events = []
    for residue_index, positions in presence.items():
        start = previous = positions[0]
        observed = 1
        for position in positions[1:]:
            gap = position - previous - 1
            if gap <= tolerance:
                previous = position
                observed += 1
                continue
            events.append((residue_index, start, previous, observed))
            start = previous = position
            observed = 1
        events.append((residue_index, start, previous, observed))
    return [
        (
            residue_index,
            frame_numbers[start],
            frame_numbers[end],
            times[start],
            times[end],
            observed,
            end - start + 1,
        )
        for residue_index, start, end, observed in events
    ]

def temporary_path(output):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    return output, output.with_name(output.name + ".tmp")


def write_occupancy(output_name, rows, time_unit, include_bridges):
    output, temporary = temporary_path(output_name)
    with open(temporary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        header = ["frame", f"time_{time_unit}", "pocket_water_count"]
        if include_bridges:
            header.append("bridging_water_count")
        writer.writerow(header)
        writer.writerows(rows)
    os.replace(temporary, output)
    return output


def write_residence(output_name, events, universe, time_unit):
    output, temporary = temporary_path(output_name)
    with open(temporary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "water_residue_index",
                "resid",
                "resname",
                "segid",
                "start_frame",
                "end_frame",
                f"start_time_{time_unit}",
                f"end_time_{time_unit}",
                "observed_frames",
                "span_analyzed_frames",
            )
        )
        for residue_index, start_frame, end_frame, start_time, end_time, observed, span in events:
            residue = universe.residues[residue_index]
            try:
                segid = residue.segid
            except Exception:
                segid = ""
            writer.writerow(
                (
                    residue_index,
                    residue.resid,
                    residue.resname,
                    segid,
                    start_frame,
                    end_frame,
                    f"{start_time:.6f}",
                    f"{end_time:.6f}",
                    observed,
                    span,
                )
            )
    os.replace(temporary, output)
    return output


def main():
    args = parse_args()
    if args.cutoff <= 0 or args.bridge_cutoff <= 0:
        raise SystemExit("Distance cutoffs must be positive")
    if args.step < 1:
        raise SystemExit("--step must be at least 1")
    if args.intermittent_tolerance < 0:
        raise SystemExit("--intermittent-tolerance cannot be negative")

    mda, capped_distance = load_libraries()
    universe = mda.Universe(args.topology, args.trajectories)
    pocket = universe.select_atoms(args.pocket_selection)
    waters = universe.select_atoms(args.water_selection)
    bridge_target = (
        universe.select_atoms(args.bridge_selection) if args.bridge_selection else None
    )
    if pocket.n_atoms == 0 or waters.n_atoms == 0:
        raise SystemExit("Pocket and water selections must each match at least one atom")
    if bridge_target is not None and bridge_target.n_atoms == 0:
        raise SystemExit("--bridge-selection matched no atoms")

    scale = 0.001 if args.time_unit == "ns" else 1.0
    rows = []
    frame_numbers = []
    times = []
    presence = defaultdict(list)
    for position, timestep in enumerate(
        universe.trajectory[args.start : args.stop : args.step]
    ):
        box = timestep.dimensions if args.pbc else None
        pocket_waters = nearby_residues(
            capped_distance, waters, pocket, args.cutoff, box
        )
        for residue_index in pocket_waters:
            presence[residue_index].append(position)
        row = [timestep.frame, f"{timestep.time * scale:.6f}", len(pocket_waters)]
        if bridge_target is not None:
            pocket_bridge_waters = nearby_residues(
                capped_distance, waters, pocket, args.bridge_cutoff, box
            )
            bridge_waters = nearby_residues(
                capped_distance, waters, bridge_target, args.bridge_cutoff, box
            )
            row.append(len(pocket_bridge_waters.intersection(bridge_waters)))
        rows.append(row)
        frame_numbers.append(timestep.frame)
        times.append(timestep.time * scale)

    if not rows:
        raise SystemExit("No trajectory frames were selected")
    events = residence_events(
        presence, frame_numbers, times, args.intermittent_tolerance
    )
    occupancy_output = write_occupancy(
        args.occupancy_output, rows, args.time_unit, bridge_target is not None
    )
    residence_output = write_residence(
        args.residence_output, events, universe, args.time_unit
    )
    counts = np.asarray([row[2] for row in rows], dtype=float)
    print(
        f"Analyzed {len(rows)} frames; pocket waters: "
        f"mean={counts.mean():.2f}, standard deviation={counts.std():.2f}"
    )
    print(f"Wrote {occupancy_output} and {residence_output}")


if __name__ == "__main__":
    main()
