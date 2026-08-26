#!/usr/bin/env python3
"""
Chi1 and Chi2 calculation for one example residue across configured systems.
"""

import os
import glob
import numpy as np
import time
import pickle
from vmd import molecule, atomsel, measure

# === USER CONFIGURATION ===
base_dir         = "/path/to/simulations"
results_base_dir = "/path/to/analysis/dihedral"

target_resid     = 100
target_chain     = "A"
stride           = 1
frame_selection  = (0, None)  # None = all frames

system_definitions = {
    "system_1": {
        "folder": "system_1", "md_path": "MD/production",
        "dcd_name": "system_1*.dcd", "dt_prod": 0.002, "dt_prod_r": 0.002,
        "save_freq_prod": 50000, "save_freq_prod_r": 500000,
    },
    "system_2": {
        "folder": "system_2", "md_path": "MD/production",
        "dcd_name": "system_2*.dcd", "dt_prod": 0.002, "dt_prod_r": 0.002,
        "save_freq_prod": 50000, "save_freq_prod_r": 500000,
    },
    "system_3": {
        "folder": "system_3", "md_path": "MD/production",
        "dcd_name": "system_3*.dcd", "dt_prod": 0.002, "dt_prod_r": 0.002,
        "save_freq_prod": 50000, "save_freq_prod_r": 500000,
    },
}

chi_angle_definitions = {
    "ALA": {"chi1": None, "chi2": None},
    "ARG": {"chi1": ["N", "CA", "CB", "CG"],   "chi2": ["CA", "CB", "CG", "CD"]},
    "ASN": {"chi1": ["N", "CA", "CB", "CG"],   "chi2": ["CA", "CB", "CG", "OD1"]},
    "ASP": {"chi1": ["N", "CA", "CB", "CG"],   "chi2": ["CA", "CB", "CG", "OD1"]},
    "CYS": {"chi1": ["N", "CA", "CB", "SG"],   "chi2": None},
    "GLN": {"chi1": ["N", "CA", "CB", "CG"],   "chi2": ["CA", "CB", "CG", "CD"]},
    "GLU": {"chi1": ["N", "CA", "CB", "CG"],   "chi2": ["CA", "CB", "CG", "CD"]},
    "GLY": {"chi1": None, "chi2": None},
    "HIS": {"chi1": ["N", "CA", "CB", "CG"],   "chi2": ["CA", "CB", "CG", "ND1"]},
    "ILE": {"chi1": ["N", "CA", "CB", "CG1"],  "chi2": ["CA", "CB", "CG1", "CD1"]},
    "LEU": {"chi1": ["N", "CA", "CB", "CG"],   "chi2": ["CA", "CB", "CG", "CD1"]},
    "LYS": {"chi1": ["N", "CA", "CB", "CG"],   "chi2": ["CA", "CB", "CG", "CD"]},
    "MET": {"chi1": ["N", "CA", "CB", "CG"],   "chi2": ["CA", "CB", "CG", "SD"]},
    "PHE": {"chi1": ["N", "CA", "CB", "CG"],   "chi2": ["CA", "CB", "CG", "CD1"]},
    "PRO": {"chi1": ["N", "CA", "CB", "CG"],   "chi2": ["CA", "CB", "CG", "CD"]},
    "SER": {"chi1": ["N", "CA", "CB", "OG"],   "chi2": None},
    "THR": {"chi1": ["N", "CA", "CB", "OG1"],  "chi2": None},
    "TRP": {"chi1": ["N", "CA", "CB", "CG"],   "chi2": ["CA", "CB", "CG", "CD1"]},
    "TYR": {"chi1": ["N", "CA", "CB", "CG"],   "chi2": ["CA", "CB", "CG", "CD1"]},
    "VAL": {"chi1": ["N", "CA", "CB", "CG1"],  "chi2": None},
}


# === Residue Discovery ===
aa_map = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'
}

def get_residue_name(pdb_path, resid, chain):
    """Finds the 1-letter residue name for a given resid and chain using a template PDB."""
    try:
        molid = molecule.load("pdb", pdb_path)
        sel = atomsel(f"resid {resid} and chain {chain}", molid=molid)
        if len(sel) == 0:
            molecule.delete(molid)
            return "X"
        resname_3 = sel.resname[0]
        molecule.delete(molid)
        return aa_map.get(resname_3, "X")
    except Exception as e:
        print(f"  ⚠️ Error getting residue name: {e}")
        return "X"


# === Discovery ===
def discover_trajectories(base_dir, system_definitions):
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

            # --- glob for wildcard dcd_name ---
            dcd_pattern = os.path.join(prod_path, sys_config["dcd_name"])
            dcd_matches = sorted(glob.glob(dcd_pattern))
            pdb_path    = os.path.join(prod_path, "analysis", "protein_lig", "pdb", "xyz_with_chains.pdb")

            if dcd_matches and os.path.exists(pdb_path):
                dcd_path = dcd_matches[0]   # use the first (and normally only) match
                if len(dcd_matches) > 1:
                    print(f"  ⚠️ {item}: Multiple DCD matches — using {os.path.basename(dcd_path)}")

                replica_name = f"{system_name}_{item}" if item != "prod" else system_name

                if item == "prod":
                    dt         = sys_config["dt_prod"]
                    save_freq  = sys_config["save_freq_prod"]
                else:
                    dt         = sys_config["dt_prod_r"]
                    save_freq  = sys_config["save_freq_prod_r"]

                all_trajectories.append({
                    "system":    system_name,
                    "replica":   item,
                    "name":      replica_name,
                    "dcd_path":  dcd_path,
                    "pdb_path":  pdb_path,
                    "dt":        dt,
                    "save_freq": save_freq
                })
                found_replicas += 1
                print(f"  ✓ Found {item}: {os.path.basename(dcd_path)} (dt: {dt} ps, save_freq: {save_freq})")
            else:
                missing = []
                if not dcd_matches:   missing.append(f"no DCD matching '{sys_config['dcd_name']}'")
                if not os.path.exists(pdb_path): missing.append("xyz_with_chains.pdb")
                print(f"  ⚠️ {item}: Missing {', '.join(missing)}")

        if found_replicas == 0:
            print(f"  ⚠️ No replicas found for {system_name}")

    return all_trajectories


# === Dihedral calculation ===
def calculate_dihedrals(trajectory_info, output_dir, logs_dir):
    system_name = trajectory_info["name"]
    dcd_file    = trajectory_info["dcd_path"]
    pdb_file    = trajectory_info["pdb_path"]
    dt          = trajectory_info.get("dt", 0.002)
    save_freq   = trajectory_info.get("save_freq", 500000)

    log_file = os.path.join(logs_dir, f"{system_name}.log")

    with open(log_file, "w") as log:
        log.write(f"System: {system_name}\n")
        log.write(f"PDB: {pdb_file}\n")
        log.write(f"DCD: {dcd_file}\n")
        log.write(f"Residue: {target_resid}, Chain: {target_chain}\n")
        log.write("-" * 60 + "\n")

        print(f"\n{'='*60}")
        print(f"Processing: {system_name}")
        print(f"{'='*60}")
        print(f"PDB: {pdb_file}")
        print(f"DCD: {dcd_file}")
        print(f"Time step: {dt} ps, Save frequency: {save_freq}")

        try:
            molid = molecule.load("pdb", pdb_file)
            time.sleep(1)
            molecule.read(molid, "dcd", dcd_file, waitfor=-1, stride=stride)
            time.sleep(2)
            num_frames = molecule.numframes(molid)
            log.write(f"Total frames loaded: {num_frames}\n")
            print(f"Total frames loaded: {num_frames}")

            # Validate residue
            sel_res = atomsel(f"resid {target_resid} and chain {target_chain}", molid=molid)
            if len(sel_res) == 0:
                msg = f"[SKIP] Residue {target_resid} chain {target_chain} not found."
                print(msg); log.write(msg + "\n")
                molecule.delete(molid)
                return None

            resname = sel_res.resname[0]
            log.write(f"Residue name (3-letter): {resname}\n")
            chi_def = chi_angle_definitions.get(resname)
            if chi_def is None:
                msg = f"[SKIP] {resname} not in chi definitions."
                print(msg); log.write(msg + "\n")
                molecule.delete(molid)
                return None

            print(f"Residue: {resname}{target_resid} chain {target_chain}")
            log.write(f"Residue identified: {resname}{target_resid} chain {target_chain}\n")

            # Get atom indices for chi1 and chi2
            chi_indices = {}
            for chi_name in ["chi1", "chi2"]:
                atoms = chi_def.get(chi_name)
                if atoms is None:
                    print(f"  {chi_name}: N/A for {resname}")
                    log.write(f"  {chi_name}: N/A for {resname}\n")
                    chi_indices[chi_name] = None
                    continue
                try:
                    indices = []
                    for atom_name in atoms:
                        sel = atomsel(f"resid {target_resid} and name {atom_name} and chain {target_chain}", molid=molid)
                        if len(sel) == 0:
                            raise ValueError(f"Missing atom {atom_name}")
                        indices.append(sel.index[0])
                    chi_indices[chi_name] = indices
                    print(f"  {chi_name}: {atoms} → indices {indices}")
                    log.write(f"  {chi_name}: {atoms} → indices {indices}\n")
                except ValueError as e:
                    print(f"  [WARN] {chi_name}: {e}")
                    log.write(f"  [WARN] {chi_name}: {e}\n")
                    chi_indices[chi_name] = None

            if all(v is None for v in chi_indices.values()):
                print("[SKIP] No valid chi angles.")
                log.write("[SKIP] No valid chi angles.\n")
                molecule.delete(molid)
                return None

            # Frame range
            start, end = frame_selection
            if end is None:
                end = num_frames
            else:
                end = min(end, num_frames)
            print(f"Processing frames {start} to {end-1} (total: {end-start})")
            log.write(f"Processing frames {start} to {end-1} (total: {end-start})\n")

            chi1_data, chi2_data = [], []
            time_per_frame = dt * save_freq

            for t in range(start, end):
                if t % 500 == 0 or t == end - 1:
                    print(f"  Progress: {t+1}/{end} ({100*(t+1)/end:.1f}%)")

                time_ps = t * time_per_frame
                time_ns = time_ps / 1000.0

                if chi_indices["chi1"] is not None:
                    angle = measure.dihedral(*chi_indices["chi1"], molid=molid, frame=t)
                    chi1_data.append((t, time_ns, angle))

                if chi_indices["chi2"] is not None:
                    angle = measure.dihedral(*chi_indices["chi2"], molid=molid, frame=t)
                    chi2_data.append((t, time_ns, angle))

            # Save
            result = {
                "system":     trajectory_info["system"],
                "trajectory": system_name,
                "residue":    target_resid,
                "chain":      target_chain,
                "resname":    resname,
                "chi1_atoms": chi_def.get("chi1"),
                "chi2_atoms": chi_def.get("chi2"),
                "chi1_data":  chi1_data,
                "chi2_data":  chi2_data,
            }

            res_label = f"{aa_map.get(resname, 'X')}{target_resid}"
            out_pkl = os.path.join(output_dir, f"{system_name}_{res_label}_chi1chi2.pkl")
            with open(out_pkl, "wb") as f:
                pickle.dump(result, f)

            print(f"\n✅ Saved: {out_pkl}")
            log.write(f"\n✅ Saved: {out_pkl}\n")
            for chi_label, data in [("Chi1", chi1_data), ("Chi2", chi2_data)]:
                if data:
                    times  = [d[1] for d in data]
                    angles = [d[2] for d in data]
                    stats  = (f"  {chi_label}: time range={min(times):.1f}-{max(times):.1f} ns"
                              f"  mean={np.mean(angles):.1f}°  std={np.std(angles):.1f}°")
                    print(stats)
                    log.write(stats + "\n")

            molecule.delete(molid)
            time.sleep(1)
            return result

        except Exception as e:
            err_msg = f"\n❌ Error processing {system_name}: {e}"
            print(err_msg)
            log.write(err_msg + "\n")
            import traceback
            log.write(traceback.format_exc())
            return None


# === Main ===
def main():
    trajectories = discover_trajectories(base_dir, system_definitions)

    if not trajectories:
        print("\n❌ No trajectories found!")
        return

    print("\n" + "="*60)
    print("DETERMINING OUTPUT DIRECTORY")
    print("="*60)

    template_pdb = trajectories[0]["pdb_path"]
    res_name     = get_residue_name(template_pdb, target_resid, target_chain)
    job_name     = f"{res_name}{target_resid}"
    output_dir   = os.path.join(results_base_dir, job_name)
    logs_dir     = os.path.join(output_dir, "logs")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    print(f"Residue: {res_name}{target_resid} (Chain {target_chain})")
    print(f"Results directory: {output_dir}")
    print(f"Logs directory:    {logs_dir}")

    print("\n" + "="*60)
    print(f"DIHEDRAL ANALYSIS — {job_name} Chain {target_chain}")
    print("="*60)

    print(f"\nFound {len(trajectories)} trajectories:")
    for t in trajectories:
        print(f"  - {t['name']}")

    success_count = 0
    for traj in trajectories:
        result = calculate_dihedrals(traj, output_dir, logs_dir)
        if result is not None:
            success_count += 1

    print(f"\n{'='*60}")
    print(f"DONE: {success_count}/{len(trajectories)} trajectories processed")
    print(f"Results saved to: {output_dir}")
    print("="*60)


if __name__ == "__main__":
    main()
