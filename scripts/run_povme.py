#!/usr/bin/env python3
# Purpose: Prepare a selected trajectory as a multi-model PDB and optionally run POVME3 pocket-volume analysis.
# Usage: Run `python run_povme.py TOPOLOGY TRAJECTORY... --ligand-resname LIG --output-dir povme_output`.

import argparse
import os
import shutil
import subprocess
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare and run a POVME3 analysis.")
    parser.add_argument("topology")
    parser.add_argument("trajectories", nargs="+")
    parser.add_argument("--ligand-resname", required=True)
    parser.add_argument(
        "--selection",
        help="Atoms written to the POVME input (default: protein and ligand)",
    )
    parser.add_argument("--reference", help="Optional alignment reference")
    parser.add_argument(
        "--align-selection",
        help="Atoms used to align each frame before writing",
    )
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--grid-spacing", type=float, default=1.0)
    parser.add_argument("--distance-cutoff", type=float, default=1.09)
    parser.add_argument("--contiguous-points", type=int, default=3)
    parser.add_argument("--processors", type=int, default=4)
    parser.add_argument("--output-dir", default="povme_output")
    parser.add_argument("--prefix", default="povme_")
    parser.add_argument("--povme-command", default="POVME3.py")
    parser.add_argument(
        "--config-only",
        action="store_true",
        help="Prepare the PDB and configuration without running POVME3",
    )
    return parser.parse_args()


def load_mdanalysis():
    try:
        import MDAnalysis as mda
        from MDAnalysis.analysis import align
    except ImportError as error:
        raise SystemExit(
            "MDAnalysis is required; install the packages in requirements.txt"
        ) from error
    return mda, align


def write_trajectory(
    mda, align, universe, atoms, output, start, stop, step, reference, align_selection
):
    temporary = output.with_name(output.stem + ".tmp" + output.suffix)
    count = 0
    with mda.Writer(str(temporary), atoms.n_atoms, multiframe=True) as writer:
        for _ in universe.trajectory[start:stop:step]:
            if align_selection:
                align.alignto(universe, reference, select=align_selection)
            writer.write(atoms)
            count += 1
    if count == 0:
        temporary.unlink(missing_ok=True)
        raise SystemExit("No trajectory frames were selected")
    os.replace(temporary, output)
    return count


def write_config(path, pdb_name, prefix, args):
    temporary = path.with_name(path.name + ".tmp")
    content = (
        f"GridSpacing {args.grid_spacing}\n"
        f"DefinePocketByLigand {args.ligand_resname}\n"
        f"PDBFileName {pdb_name}\n"
        f"DistanceCutoff {args.distance_cutoff}\n"
        "ConvexHullExclusion first\n"
        f"ContiguousPointsCriteria {args.contiguous_points}\n"
        f"NumProcessors {args.processors}\n"
        f"OutputFilenamePrefix {prefix}\n"
        "CompressOutput false\n"
    )
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def main():
    args = parse_args()
    if args.step < 1 or args.processors < 1 or args.contiguous_points < 1:
        raise SystemExit("Step, processors, and contiguous points must be at least 1")
    if args.grid_spacing <= 0 or args.distance_cutoff <= 0:
        raise SystemExit("Grid spacing and distance cutoff must be positive")
    if Path(args.prefix).name != args.prefix:
        raise SystemExit("--prefix must be a filename prefix, not a path")

    mda, align = load_mdanalysis()
    universe = mda.Universe(args.topology, args.trajectories)
    selection = args.selection or f"protein or resname {args.ligand_resname}"
    atoms = universe.select_atoms(selection)
    ligand = universe.select_atoms(f"resname {args.ligand_resname}")
    if atoms.n_atoms == 0:
        raise SystemExit("--selection matched no atoms")
    if ligand.n_atoms == 0:
        raise SystemExit("--ligand-resname matched no atoms")

    reference = None
    if args.align_selection:
        reference = mda.Universe(args.reference or args.topology)
        mobile_align = universe.select_atoms(args.align_selection)
        reference_align = reference.select_atoms(args.align_selection)
        if mobile_align.n_atoms == 0:
            raise SystemExit("--align-selection matched no atoms")
        if mobile_align.n_atoms != reference_align.n_atoms:
            raise SystemExit(
                "Alignment atom counts differ: "
                f"trajectory={mobile_align.n_atoms}, reference={reference_align.n_atoms}"
            )

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pdb_path = output_dir / "povme_input.pdb"
    config_path = output_dir / "povme.ini"
    frames = write_trajectory(
        mda,
        align,
        universe,
        atoms,
        pdb_path,
        args.start,
        args.stop,
        args.step,
        reference,
        args.align_selection,
    )
    write_config(config_path, pdb_path.name, args.prefix, args)
    print(f"Prepared {frames} frames in {pdb_path}")
    print(f"Wrote {config_path}")

    if args.config_only:
        return
    command = shutil.which(args.povme_command)
    if command is None:
        raise SystemExit(
            f"POVME3 command not found: {args.povme_command}; "
            "install POVME3 or use --config-only"
        )
    subprocess.run([command, config_path.name], cwd=output_dir, check=True)
    print(f"POVME3 results were written below {output_dir}")


if __name__ == "__main__":
    main()
