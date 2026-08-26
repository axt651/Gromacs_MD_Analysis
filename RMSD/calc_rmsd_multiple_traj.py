import os
import glob
import pickle
import argparse
import sys
import re
import vmd_rmsd

parser = argparse.ArgumentParser()
parser.add_argument('-calc_system', required=True)
parser.add_argument('-sim_dir', default="/path/to/simulations")
parser.add_argument('-align_type', default='receptor')
args = parser.parse_args()

system_name = args.calc_system
sim_dir = args.sim_dir
align_type = args.align_type

analysis_dir = os.path.join(sim_dir, "ANALYSIS", "MD", "RMSD_full_system")
os.makedirs(analysis_dir, exist_ok=True)

# System configuration - needed because RECEPTOR has different folder structures
SYSTEM_CONFIG = {
    "system_1": {"folder": "system_1", "md_path": "MD/production", "dcd_name": "system_1*.dcd",
                 "dt_equil_123": 0.001, "dt_equil_4plus": 0.002, "save_freq_equil": 5000,
                 "dt_prod": 0.001, "dt_prod_r": 0.002, "save_freq_prod": 50000, "save_freq_prod_r": 500000},
    "system_2": {"folder": "system_2", "md_path": "MD/production", "dcd_name": "system_2*.dcd",
                 "dt_equil_123": 0.001, "dt_equil_4plus": 0.002, "save_freq_equil": 5000,
                 "dt_prod": 0.002, "dt_prod_r": 0.002, "save_freq_prod": 50000, "save_freq_prod_r": 500000},
    "system_3": {"folder": "system_3", "md_path": "MD/production", "dcd_name": "system_3*.dcd",
                 "dt_equil_123": 0.001, "dt_equil_4plus": 0.002, "save_freq_equil": 5000,
                 "dt_prod": 0.002, "dt_prod_r": 0.002, "save_freq_prod": 50000, "save_freq_prod_r": 500000},
}

def discover_trajectories(sim_dir, system_name):
    print(f"Discovering trajectories for system: {system_name}", flush=True)
    if system_name not in SYSTEM_CONFIG:
        print(f"ERROR: Unknown system '{system_name}'")
        return []

    config = SYSTEM_CONFIG[system_name]
    md_base = os.path.join(sim_dir, config["folder"], config["md_path"])

    if not os.path.exists(md_base):
        print(f"ERROR: MD directory not found: {md_base}")
        return []

    trajectories = []

    # Check for equilibration DCD
    equil_dcd = os.path.join(md_base, "equil", f"{system_name}_equil.dcd")
    if not os.path.exists(equil_dcd):
        # Alternative name check if system_name in config differs
        pattern = os.path.join(md_base, "equil", f"{config['dcd_name'].replace('.dcd', '_equil.dcd')}")
        matches = glob.glob(pattern)
        if matches:
            equil_dcd = matches[0]
        else:
            # No alternate file was found; continue without equilibration data.
            pass

    has_equil = os.path.exists(equil_dcd)
    if has_equil:
        print(f"✓ Found equilibration DCD: {os.path.basename(equil_dcd)}", flush=True)
    else:
        print(f"⚠️ Equilibration DCD not found at {equil_dcd}", flush=True)

    # Identify a consistent "master" PDB for this whole system ---
    # Use one consistent reference PDB for the system:
    # "prod/analysis/protein_lig/pdb/xyz_with_chains.pdb"
    # Fall back only when this preferred file is absent.

    system_ref_pdb = os.path.join(md_base, "prod", "analysis", "protein_lig", "pdb", "xyz_with_chains.pdb")

    if not os.path.exists(system_ref_pdb):
        # Fallback only if the above doesn't exist, to keep script robust
        # Check for any selection PDB in prod folders
        for item in sorted(os.listdir(md_base)):
            if item.startswith("prod"):
                prod_path = os.path.join(md_base, item)
                if os.path.isdir(prod_path):
                    matches = glob.glob(os.path.join(prod_path, "*.pdb"))
                    sel_matches = [m for m in matches if "_sel.pdb" in m]
                    if sel_matches:
                        system_ref_pdb = sorted(sel_matches)[0]
                        break

        # If still not found, check equilibration
        if not os.path.exists(system_ref_pdb):
            if has_equil:
                equil_sel = equil_dcd.replace(".dcd", "_sel.pdb")
                if os.path.exists(equil_sel):
                    system_ref_pdb = equil_sel

    if os.path.exists(system_ref_pdb):
        print(f"✓ Using consistent system reference PDB: {os.path.basename(system_ref_pdb)}", flush=True)
    else:
        print(f"⚠️ No consistent reference PDB found for system {system_name}!", flush=True)
        system_ref_pdb = None

    # Always add equilibration as a standalone trajectory if found
    if has_equil and system_ref_pdb:
        trajectories.append({
            'replica_name': f"{system_name}_equil",
            'replica_path': os.path.join(md_base, "equil"),
            'dcd_file': [equil_dcd],
            'pdb_file': system_ref_pdb
        })
        print(f"✓ Added equilibration as standalone trajectory", flush=True)

    for item in sorted(os.listdir(md_base)):
        if not item.startswith("prod"):
            continue

        prod_path = os.path.join(md_base, item)
        if not os.path.isdir(prod_path):
            continue

        dcd_pattern = os.path.join(prod_path, config["dcd_name"])
        all_dcd_matches = glob.glob(dcd_pattern)

        def extract_time_key(f):
            # Prefer the _eSTART_ pattern for sorting
            match = re.search(r'_e(\d+)_', os.path.basename(f))
            if match:
                return int(match.group(1))
            # Fallback to natural sort for other patterns
            return [int(text) if text.isdigit() else text.lower()
                    for text in re.split('([0-9]+)', f)]

        dcd_matches = sorted(all_dcd_matches, key=extract_time_key)

        for i, dcd_file in enumerate(dcd_matches):
            # Prefer the consistent system reference PDB
            if system_ref_pdb:
                pdb_file = system_ref_pdb
            else:
                # Fallback to local _sel.pdb or default if system_ref_pdb not found
                sel_pdb = dcd_file.replace(".dcd", "_sel.pdb")
                if os.path.exists(sel_pdb):
                    pdb_file = sel_pdb
                else:
                    pdb_file = os.path.join(prod_path, "analysis", "protein_lig", "pdb", "xyz_with_chains.pdb")

            if not os.path.exists(pdb_file):
                print(f"⚠️ PDB file not found: {pdb_file}", flush=True)
                continue

            dcd_base = os.path.basename(dcd_file).replace(".dcd", "")
            replica_name = dcd_base

            # Combine equil and prod DCDs if equil exists AND this is the first production segment in this folder
            is_first_prod = (i == 0)

            dcd_to_load = [equil_dcd, dcd_file] if (has_equil and is_first_prod) else [dcd_file]

            trajectories.append({
                'replica_name': replica_name,
                'replica_path': dcd_base,
                'dcd_file': dcd_to_load,
                'pdb_file': pdb_file
            })
            print(f"✓ Found {item}: {os.path.basename(dcd_file)}", flush=True)

    print(f"Found {len(trajectories)} trajectories for {system_name}\n", flush=True)
    return trajectories


def calculate_rmsds_for_system(trajectories, align_type):
    results = {
        'full_system_RMSD': {},
        'receptor_RMSD': {},
        'ligand_RMSD': {},
        'npxxy_RMSD': {},
        'pif_RMSD': {},
        'dry_RMSD': {},
        'ligand_RMSD_last_frame': {},
        'chainA_RMSD': {},
        'chainB_RMSD': {},
        'chainC_RMSD': {}
    }

    for i, traj in enumerate(trajectories, 1):
        print(f"[{i}/{len(trajectories)}] Processing: {traj['replica_name']}", flush=True)

        try:
            (full_system_RMSD, receptor_RMSD, ligand_RMSD, npxxy_RMSD, pif_RMSD, dry_RMSD,
             chainA_RMSD, chainB_RMSD, chainC_RMSD) = (
                vmd_rmsd.calc_receptor_rmsd_vmd(traj['pdb_file'], traj['dcd_file'], align_type)
            )

            replica_path = traj['replica_name'] # Using replica_name as the unique key
            results['full_system_RMSD'][replica_path] = full_system_RMSD
            results['receptor_RMSD'][replica_path] = receptor_RMSD
            results['ligand_RMSD'][replica_path] = ligand_RMSD
            results['npxxy_RMSD'][replica_path] = npxxy_RMSD
            results['pif_RMSD'][replica_path] = pif_RMSD
            results['dry_RMSD'][replica_path] = dry_RMSD
            results['chainA_RMSD'][replica_path] = chainA_RMSD
            results['chainB_RMSD'][replica_path] = chainB_RMSD
            results['chainC_RMSD'][replica_path] = chainC_RMSD

            full_system_last, receptor_last, ligand_RMSD_last = (
                vmd_rmsd.calc_receptor_rmsd_vmd_last_frame(traj['pdb_file'], traj['dcd_file'], align_type)
            )
            results['ligand_RMSD_last_frame'][replica_path] = ligand_RMSD_last

            print(f"  ✅ Complete! ({len(receptor_RMSD)} frames)", flush=True)

        except Exception as e:
            print(f"  ❌ ERROR: {e}", flush=True)
            continue

    return results


# Main execution
trajectories = discover_trajectories(sim_dir, system_name)

if not trajectories:
    print("No trajectories found!")
    exit(1)

results = calculate_rmsds_for_system(trajectories, align_type)

output_file = os.path.join(analysis_dir, f"RMSDs_{system_name}_aligned_by_{align_type}.pkl")

with open(output_file, 'wb') as fp:
    pickle.dump(results, fp, protocol=pickle.HIGHEST_PROTOCOL)

print(f"\n✅ Saved to: {output_file}", flush=True)
