#!/usr/bin/env python3
# Purpose: Convert one or more GROMACS XTC trajectories to DCD with an optional atom selection.
# Usage: Run `python convert_all_xtc_to_dcd.py INPUT... --topology topol.tpr --output-dir dcd`.

import argparse
import glob
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert XTC trajectories to DCD using MDAnalysis."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="XTC files, directories, or glob patterns",
    )
    parser.add_argument(
        "--topology",
        help="Topology used for every trajectory; otherwise searched beside each XTC",
    )
    parser.add_argument(
        "--topology-name",
        default="topol.tpr",
        help="Topology filename to find beside each XTC (default: topol.tpr)",
    )
    parser.add_argument(
        "--selection",
        default="all",
        help="MDAnalysis atom selection written to the DCD (default: all)",
    )
    parser.add_argument(
        "--output-dir",
        help="Output root; directory structure is retained below this path",
    )
    parser.add_argument("--stride", type=int, default=1, help="Write every Nth frame")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_mdanalysis():
    try:
        import MDAnalysis as mda
    except ImportError as error:
        raise SystemExit(
            "MDAnalysis is required; install the packages in requirements.txt"
        ) from error
    return mda


def collect_xtcs(inputs, recursive):
    files = []
    for value in inputs:
        path = Path(value)
        if path.is_dir():
            iterator = path.rglob("*.xtc") if recursive else path.glob("*.xtc")
            files.extend(iterator)
        elif path.is_file() and path.suffix.lower() == ".xtc":
            files.append(path)
        else:
            files.extend(Path(item) for item in glob.glob(value, recursive=recursive))
    return sorted({path.resolve() for path in files if path.suffix.lower() == ".xtc"})


def find_topology(xtc, explicit, topology_name):
    if explicit:
        topology = Path(explicit).resolve()
        if not topology.is_file():
            raise FileNotFoundError(f"topology not found: {topology}")
        return topology

    candidates = (
        xtc.with_suffix(".tpr"),
        xtc.parent / topology_name,
        xtc.parent / "topol.tpr",
        xtc.parent / "confout.gro",
    )
    for topology in candidates:
        if topology.is_file():
            return topology.resolve()
    raise FileNotFoundError(
        f"no topology found beside {xtc}; use --topology or --topology-name"
    )


def output_path(xtc, output_dir, common_root):
    if output_dir is None:
        return xtc.with_suffix(".dcd")
    relative = xtc.relative_to(common_root)
    return Path(output_dir).resolve() / relative.with_suffix(".dcd")


def convert(mda, xtc, topology, dcd, selection, stride, overwrite):
    selection_pdb = dcd.with_name(dcd.stem + "_selection.pdb")
    if dcd.exists() and not overwrite:
        print(f"Skipping existing file: {dcd}")
        return "skipped"

    universe = mda.Universe(str(topology), str(xtc))
    atoms = universe.select_atoms(selection)
    if atoms.n_atoms == 0:
        raise ValueError(f"selection matched no atoms: {selection}")
    if len(universe.trajectory) == 0:
        raise ValueError("trajectory contains no frames")

    dcd.parent.mkdir(parents=True, exist_ok=True)
    temporary_dcd = dcd.with_name(dcd.stem + ".tmp.dcd")
    temporary_pdb = selection_pdb.with_name(selection_pdb.stem + ".tmp.pdb")
    universe.trajectory[0]
    atoms.write(str(temporary_pdb))
    with mda.Writer(str(temporary_dcd), atoms.n_atoms) as writer:
        for _ in universe.trajectory[::stride]:
            writer.write(atoms)
    os.replace(temporary_dcd, dcd)
    os.replace(temporary_pdb, selection_pdb)
    print(
        f"Converted {xtc} -> {dcd} "
        f"({atoms.n_atoms} atoms, stride {stride})"
    )
    return "converted"


def main():
    args = parse_args()
    if args.stride < 1:
        raise SystemExit("--stride must be at least 1")
    xtcs = collect_xtcs(args.inputs, args.recursive)
    if not xtcs:
        raise SystemExit("No XTC files matched the supplied inputs")

    mda = load_mdanalysis()
    common_root = Path(os.path.commonpath([str(path.parent) for path in xtcs]))
    converted = 0
    skipped = 0
    failed = 0
    for xtc in xtcs:
        try:
            topology = find_topology(xtc, args.topology, args.topology_name)
            dcd = output_path(xtc, args.output_dir, common_root)
            result = convert(
                mda,
                xtc,
                topology,
                dcd,
                args.selection,
                args.stride,
                args.overwrite,
            )
            converted += result == "converted"
            skipped += result == "skipped"
        except Exception as error:
            failed += 1
            print(f"Failed {xtc}: {error}")

    print(f"Complete: converted={converted} skipped={skipped} failed={failed}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
