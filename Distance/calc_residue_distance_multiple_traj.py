#!/usr/bin/env python3
# Purpose: Discover replica trajectories, align them in VMD, and calculate a selected residue distance.
# Usage: Edit USER CONFIGURATION, then run `python calc_residue_distance_multiple_traj.py`.
"""
Automated distance calculation for example receptor-ligand systems using VMD.
Calculates distance between two residues after TM helix alignment.
Automatically discovers and processes all replicas.
"""

import os
import glob
import numpy as np
import time
import pickle
from vmd import molecule, atomsel
from pathlib import Path

# === USER CONFIGURATION ===
base_dir = "/path/to/simulations"
output_base_dir = "/path/to/analysis/distance"

# Distance selection parameters
res1_id    = "100"
res1_chain = "A"
res1_atom  = "CA"

# For ligands with variable resid across trajectories, set res2_id = None
# and provide res2_resname instead. The script will auto-detect the resid
# from each trajectory's PDB by searching for the residue name in res2_chain.
res2_id      = None          # set to a residue number to use a fixed resid
res2_resname = "LIG"        # used only when res2_id is None
res2_chain   = "L"
res2_atom    = "C1"


# Mapping of 3-letter amino acid codes to 1-letter codes
aa_map = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
    'HSD': 'H', 'HSE': 'H', 'HSP': 'H', 'CYX': 'C', 'GLH': 'E',
    'ASH': 'D', 'LYN': 'K', 'ARGN': 'R',
    # Example ligand
    'LIG': 'LIG',
}

# System configuration
# Replace these three examples with the relative layout and timing of your systems.
system_definitions = {
    "system_1": {
        "folder": "system_1",
        "md_path": "MD/production",
        "dcd_name": "system_1*.dcd",
        "dt_prod": 0.002,
        "dt_prod_r": 0.002,
        "save_freq_prod": 50000,
        "save_freq_prod_r": 500000,
    },
    "system_2": {
        "folder": "system_2",
        "md_path": "MD/production",
        "dcd_name": "system_2*.dcd",
        "dt_prod": 0.002,
        "dt_prod_r": 0.002,
        "save_freq_prod": 50000,
        "save_freq_prod_r": 500000,
    },
    "system_3": {
        "folder": "system_3",
        "md_path": "MD/production",
        "dcd_name": "system_3*.dcd",
        "dt_prod": 0.002,
        "dt_prod_r": 0.002,
        "save_freq_prod": 50000,
        "save_freq_prod_r": 500000,
    },
}

# Analysis parameters
frame_selection = (0, None)  # Process all frames
stride = 1

# Global variables (updated in main)
alignment_sel = "protein and name CA"
residue1_sel = ""
residue2_sel = ""
res1_name = ""
res2_name = ""
job_name = ""
output_dir = ""
log_dir = ""


# === Helper Functions ===
def get_residue_name(pdb_path, res_id, res_chain):
    """Get the 1-letter residue name for a given resid and chain from a PDB file."""
    molid = molecule.load("pdb", pdb_path)
    sel = atomsel(f"resid {res_id} and chain {res_chain}", molid=molid)
    if len(sel.get('index')) == 0:
        molecule.delete(molid)
        return "X"
    resnames = sel.get('resname')
    resname_3 = resnames[0] if resnames else "X"
    molecule.delete(molid)
    return aa_map.get(resname_3, resname_3[0] if resname_3 and resname_3 != "X" else "X")

def get_ligand_resid_by_name(pdb_path, resname, chain):
    """Find the resid of a ligand in a PDB by residue name and chain."""
    molid = molecule.load("pdb", pdb_path)
    sel = atomsel(f"resname {resname} and chain {chain}", molid=molid)
    indices = sel.get('index')
    if len(indices) == 0:
        molecule.delete(molid)
        raise ValueError(f"No residue with resname '{resname}' in chain '{chain}' found in {pdb_path}")
    resid = sel.get('resid')[0]
    molecule.delete(molid)
    return str(resid)

def get_label(res_name, res_id, atom_name):
    """Determine folder name label."""
    return f"{res_name}{res_id}{atom_name.lower()}"


# === Discovery Functions ===
def discover_trajectories(base_dir, system_definitions):
    """Discover all trajectories for defined systems."""
    all_trajectories = []

    print("=" * 60)
    print("DISCOVERING TRAJECTORIES")
    print("=" * 60)

    for system_name, sys_config in system_definitions.items():
        print(f"\n[{system_name}]")

        system_path = os.path.join(base_dir, sys_config["folder"])
        if not os.path.exists(system_path):
            print(f"  ⚠️ System folder not found: {system_path}")
            continue

        md_base = os.path.join(system_path, sys_config["md_path"])
        if not os.path.exists(md_base):
            print(f"  ⚠️ MD directory not found: {md_base}")
            continue

        found_replicas = 0
        for item in sorted(os.listdir(md_base)):
            if not item.startswith("prod"):
                continue

            prod_path = os.path.join(md_base, item)
            if not os.path.isdir(prod_path):
                continue

            # FIX 2: Use glob.glob() instead of os.path.exists() for wildcard patterns
            dcd_matches = glob.glob(os.path.join(prod_path, sys_config["dcd_name"]))
            pdb_path = os.path.join(prod_path, "analysis", "protein_lig", "pdb", "xyz_with_chains.pdb")

            # FIX 3: Corrected indentation and else block to avoid referencing undefined dcd_path
            if dcd_matches and os.path.exists(pdb_path):
                dcd_path = dcd_matches[0]
                replica_name = f"{system_name}_{item}" if item != "prod" else system_name

                if item == "prod":
                    dt = sys_config["dt_prod"]
                    save_freq = sys_config["save_freq_prod"]
                else:
                    dt = sys_config["dt_prod_r"]
                    save_freq = sys_config["save_freq_prod_r"]

                trajectory_info = {
                    "system": system_name,
                    "replica": item,
                    "name": replica_name,
                    "dcd_path": dcd_path,
                    "pdb_path": pdb_path,
                    "dt": dt,
                    "save_freq": save_freq
                }

                all_trajectories.append(trajectory_info)
                found_replicas += 1

                print(f"  ✓ Found {item}:")
                print(f"    - DCD: {os.path.basename(dcd_path)}")
                print(f"    - PDB: xyz_with_chains.pdb")
                print(f"    - dt: {dt} ps, save_freq: {save_freq}")

            else:
                # FIX 3 (cont): Build missing list without referencing potentially undefined dcd_path
                missing = []
                if not dcd_matches:
                    missing.append(sys_config['dcd_name'])
                if not os.path.exists(pdb_path):
                    missing.append("xyz_with_chains.pdb")
                print(f"  ⚠️ {item}: Missing {', '.join(missing)}")

        if found_replicas == 0:
            print(f"  ⚠️ No replicas found for {system_name}")

    return all_trajectories


# === Distance Calculation ===
def calculate_distances(trajectory_info):
    """Calculate distances for a single trajectory."""

    system_name = trajectory_info["name"]
    dcd_file    = trajectory_info["dcd_path"]
    pdb_file    = trajectory_info["pdb_path"]
    dt          = trajectory_info["dt"]
    save_freq   = trajectory_info["save_freq"]

    log_file = os.path.join(log_dir, f"{system_name}.log")

    with open(log_file, "w") as log:
        traj_res2_id  = None  # resolved below after PDB lookup
        traj_res2_sel = None

        # Resolve ligand resid per-trajectory if res2_id is None (name-based lookup)
        if res2_id is None:
            traj_res2_id = get_ligand_resid_by_name(pdb_file, res2_resname, res2_chain)
            traj_res2_sel = f"resid {traj_res2_id} and name {res2_atom} and chain {res2_chain}"
        else:
            traj_res2_id  = res2_id
            traj_res2_sel = residue2_sel

        _res2_label = f"{res2_resname if res2_id is None else res2_name}{traj_res2_id}"
        header = (f"Distance calculation: {res1_name}{res1_id}({res1_atom}, chain {res1_chain}) "
                  f"to {_res2_label}({res2_atom}, chain {res2_chain})\n"
                  f"System: {system_name}\nPDB: {pdb_file}\nDCD: {dcd_file}\n"
                  f"Time step: {dt} ps, Save frequency: {save_freq}\n\n")
        print(f"\n{'='*60}\nProcessing: {system_name}\n{'='*60}")
        print(f"PDB: {pdb_file}\nDCD: {dcd_file}\nTime step: {dt} ps, Save frequency: {save_freq}")
        log.write(header)
        if res2_id is None:
            print(f"Auto-detected {res2_resname} resid: {traj_res2_id} (chain {res2_chain})")
            log.write(f"Auto-detected {res2_resname} resid: {traj_res2_id} (chain {res2_chain})\n")

        # Load trajectory
        print("Loading trajectory...")
        log.write("Loading trajectory...\n")
        molid = molecule.load("pdb", pdb_file)
        time.sleep(1)
        molecule.read(molid, "dcd", dcd_file, waitfor=-1, stride=stride)
        time.sleep(2)
        num_frames = molecule.numframes(molid)
        print(f"Total frames loaded: {num_frames}")
        log.write(f"Total frames loaded: {num_frames}\n")

        # Determine frame range
        start, end = frame_selection
        end = num_frames if end is None else min(end, num_frames)
        frame_indices = range(start, end)
        print(f"Processing frames: {start} to {end-1} (total: {len(frame_indices)})")
        log.write(f"Processing frames: {start} to {end-1} (total: {len(frame_indices)})\n")

        # Create and validate selections
        print("\nCreating atom selections...")
        sel_align = atomsel(alignment_sel, molid=molid)
        ref_align = atomsel(alignment_sel, molid=molid)
        sel_all   = atomsel("all", molid=molid)
        sel_res1  = atomsel(residue1_sel, molid=molid)
        sel_res2  = atomsel(traj_res2_sel, molid=molid)

        for sel, label in [(sel_align, "alignment"), (sel_res1, "residue 1"), (sel_res2, "residue 2")]:
            if len(sel.get('index')) == 0:
                msg = f"[ERROR] No atoms found for {label} selection"
                print(msg); log.write(msg + "\n")
                molecule.delete(molid)
                return None

        print(f"✓ Alignment atoms: {len(sel_align.get('index'))}")
        print(f"✓ Residue 1 atoms: {len(sel_res1.get('index'))}")
        print(f"✓ Residue 2 atoms: {len(sel_res2.get('index'))}")
        log.write(f"Alignment atoms: {len(sel_align.get('index'))}\n"
                  f"Residue 1 atoms: {len(sel_res1.get('index'))} ({residue1_sel})\n"
                  f"Residue 2 atoms: {len(sel_res2.get('index'))} ({traj_res2_sel})\n")

        # Calculate distances
        print("\nCalculating distances...")
        log.write("\nCalculating distances...\n")
        distances = []
        time_per_frame = dt * save_freq

        for i, t in enumerate(frame_indices):
            if i % 500 == 0 or i == len(frame_indices) - 1:
                print(f"  Progress: {i+1}/{len(frame_indices)} frames ({100*(i+1)/len(frame_indices):.1f}%)")

            sel_align.frame = t
            sel_all.frame   = t
            sel_res1.frame  = t
            sel_res2.frame  = t
            ref_align.frame = 0

            sel_align.update(); sel_all.update()
            sel_res1.update(); sel_res2.update()

            mat = sel_align.fit(ref_align)
            sel_all.move(mat)

            r1   = sel_res1.center()
            r2   = sel_res2.center()
            dist = np.linalg.norm(np.array(r1) - np.array(r2))

            time_ns = (t * time_per_frame) / 1000.0
            distances.append((t, time_ns, dist))

        # Save results
        out_pkl = os.path.join(output_dir, f"{system_name}_{job_name}_distances.pkl")
        with open(out_pkl, "wb") as f:
            pickle.dump(distances, f)

        print(f"\n✅ Saved {len(distances)} distances to:\n   {out_pkl}")
        log.write(f"\nSaved {len(distances)} distances to: {out_pkl}\n")

        distances_only = [d[2] for d in distances]
        times = [d[1] for d in distances]
        stats = (f"\nDistance Statistics:\n"
                 f"  Time range: {min(times):.2f} - {max(times):.2f} ns\n"
                 f"  Mean: {np.mean(distances_only):.3f} Å\n"
                 f"  Std:  {np.std(distances_only):.3f} Å\n"
                 f"  Min:  {np.min(distances_only):.3f} Å\n"
                 f"  Max:  {np.max(distances_only):.3f} Å\n")
        print(stats); log.write(stats)

        molecule.delete(molid)
        time.sleep(1)

    return distances


# === Main Execution ===
def main():
    """Main function to discover and process all trajectories."""
    print("\n" + "="*60)
    print("AUTOMATED DISTANCE ANALYSIS")

    trajectories = discover_trajectories(base_dir, system_definitions)

    if not trajectories:
        print("\n❌ No trajectories found!")
        return

    template_pdb = trajectories[0]["pdb_path"]
    print(f"\n🔍 Retrieving residue names from: {template_pdb}")

    global res1_name, res2_name, job_name, output_dir, log_dir, residue1_sel, residue2_sel
    res1_name = get_residue_name(template_pdb, res1_id, res1_chain)

    if res2_id is None:
        # Ligand: use resname for labeling; resid resolved per-trajectory at runtime
        _template_res2_id = get_ligand_resid_by_name(template_pdb, res2_resname, res2_chain)
        res2_name    = res2_resname
        job_name     = f"{get_label(res1_name, res1_id, res1_atom)}-{get_label(res2_resname, _template_res2_id, res2_atom)}"
        residue2_sel = None  # built per-trajectory in calculate_distances
        print(f"Ligand mode: searching for resname '{res2_resname}' in chain '{res2_chain}' (template resid: {_template_res2_id})")
    else:
        res2_name    = get_residue_name(template_pdb, res2_id, res2_chain)
        job_name     = f"{get_label(res1_name, res1_id, res1_atom)}-{get_label(res2_name, res2_id, res2_atom)}"
        residue2_sel = f"resid {res2_id} and name {res2_atom} and chain {res2_chain}"

    output_dir = os.path.join(output_base_dir, job_name)
    log_dir    = os.path.join(output_dir, "logs")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    residue1_sel = f"resid {res1_id} and name {res1_atom} and chain {res1_chain}"

    _res2_display = f"{res2_name}{res2_id if res2_id else '(auto)'}"
    print(f"Distance between {res1_name}{res1_id}({res1_atom}) and {_res2_display}({res2_atom})")
    print(f"Output directory: {output_dir}")
    print(f"Log directory: {log_dir}\n" + "="*60)

    print(f"\n{'='*60}")
    print(f"SUMMARY: Found {len(trajectories)} trajectories to process")
    print(f"{'='*60}")
    for traj in trajectories:
        print(f"  - {traj['name']} ({traj['system']}/{traj['replica']})")

    print(f"\n{'='*60}\nPROCESSING TRAJECTORIES\n{'='*60}")

    results = {}
    success_count = 0

    for traj in trajectories:
        try:
            distances = calculate_distances(traj)
            if distances is not None:
                results[traj['name']] = distances
                success_count += 1
        except Exception as e:
            print(f"\n❌ Error processing {traj['name']}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n{'='*60}\nANALYSIS COMPLETE\n{'='*60}")
    print(f"Successfully processed: {success_count}/{len(trajectories)} trajectories")
    print(f"Results saved to: {output_dir}\n{'='*60}\n")


if __name__ == "__main__":
    main()
