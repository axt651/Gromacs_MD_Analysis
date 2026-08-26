#!/usr/bin/env python3
"""
Purpose: Discover all replicas for one system and calculate TM-aligned RMSF.
Usage: python calc_rmsf_multiple_traj.py -calc_system system_1 -sim_dir /path/to/simulations
"""

import os
import glob
import pickle
import argparse
import numpy as np
import mda_rmsf

# === ARGUMENT PARSING ===
parser = argparse.ArgumentParser()
parser.add_argument('-calc_system', required=True)
parser.add_argument('-sim_dir', default="/path/to/simulations/")
parser.add_argument('-align_type', default='receptor')
args = parser.parse_args()

system_name = args.calc_system
sim_dir     = args.sim_dir
align_type  = args.align_type

analysis_dir = os.path.join(sim_dir, "ANALYSIS", "MD", "RMSF", "RMSF_TM_alinment")

os.makedirs(analysis_dir, exist_ok=True)

# === SYSTEM CONFIGURATION ===
SYSTEM_CONFIG = {
    "system_1": {"folder": "system_1", "md_path": "MD/production", "dcd_name": "system_1*.dcd"},
    "system_2": {"folder": "system_2", "md_path": "MD/production", "dcd_name": "system_2*.dcd"},
    "system_3": {"folder": "system_3", "md_path": "MD/production", "dcd_name": "system_3*.dcd"},
}


# === TRAJECTORY DISCOVERY ===
def discover_trajectories(sim_dir, system_name):
    if system_name not in SYSTEM_CONFIG:
        print(f"ERROR: Unknown system '{system_name}'")
        print(f"       Available systems: {list(SYSTEM_CONFIG.keys())}")
        return []

    config  = SYSTEM_CONFIG[system_name]
    md_base = os.path.join(sim_dir, config["folder"], config["md_path"])

    if not os.path.exists(md_base):
        print(f"ERROR: MD directory not found: {md_base}")
        return []

    trajectories = []

    for item in sorted(os.listdir(md_base)):
        if not item.startswith("prod"):
            continue

        prod_path = os.path.join(md_base, item)
        if not os.path.isdir(prod_path):
            continue

        # ✅ Use glob to expand wildcard DCD pattern
        dcd_matches = sorted(glob.glob(os.path.join(prod_path, config["dcd_name"])))
        pdb_file    = os.path.join(prod_path, "analysis", "protein_lig", "pdb", "xyz_with_chains.pdb")

        if not dcd_matches:
            print(f"  ⚠  No DCD match for pattern '{config['dcd_name']}' in {prod_path}")
            continue

        if not os.path.exists(pdb_file):
            print(f"  ⚠  PDB not found: {pdb_file}")
            continue

        # If multiple DCDs match (e.g. concatenated chunks), take them all;
        # otherwise just the single file.
        dcd_file    = dcd_matches[0] if len(dcd_matches) == 1 else dcd_matches
        replica_name = f"{system_name}_{item}" if item != "prod" else system_name

        trajectories.append({
            'replica_name': replica_name,
            'replica_path': prod_path,
            'dcd_file':     dcd_file,
            'pdb_file':     pdb_file,
        })
        matched = dcd_file if isinstance(dcd_file, str) else f"{len(dcd_file)} DCD files"
        print(f"  ✓ Found {item}: {matched}")

    print(f"\nFound {len(trajectories)} trajectories for {system_name}\n")
    return trajectories


# === RMSF CALCULATION ===
def calculate_rmsf_for_system(trajectories, align_type):
    results = {}

    for i, traj in enumerate(trajectories, 1):
        print(f"[{i}/{len(trajectories)}] Processing: {traj['replica_name']}")

        try:
            resids, resnames, rmsf_values = mda_rmsf.calc_receptor_rmsf_vmd(
                traj['pdb_file'], traj['dcd_file'], align_type
            )

            if resids is None:
                print(f"  ❌ ERROR: calc returned None — check mda_rmsf for details")
                continue

            results[traj['replica_path']] = {
                'resids':   resids,
                'resnames': resnames,
                'rmsf':     rmsf_values,
            }

            print(f"  ✅ Complete!")
            print(f"     Residues : {len(resids)}")
            print(f"     Mean RMSF: {np.mean(rmsf_values):.2f} Å")
            print(f"     Max  RMSF: {np.max(rmsf_values):.2f} Å  (Res {resids[np.argmax(rmsf_values)]})")

        except Exception as e:
            print(f"  ❌ ERROR: {e}")
            continue

    return results


# === MAIN ===
print(f"System  : {system_name}")
print(f"Sim dir : {sim_dir}")
print(f"Align   : {align_type}\n")

trajectories = discover_trajectories(sim_dir, system_name)

if not trajectories:
    print("No trajectories found — check the paths and DCD pattern above.")
    exit(1)

results = calculate_rmsf_for_system(trajectories, align_type)

if not results:
    print("No RMSF results produced — all trajectories failed.")
    exit(1)

output_file = os.path.join(analysis_dir, f"RMSF_{system_name}_aligned_by_{align_type}.pkl")
with open(output_file, 'wb') as fp:
    pickle.dump(results, fp, protocol=pickle.HIGHEST_PROTOCOL)

print(f"\n✅ Saved {len(results)} replica(s) to: {output_file}")
