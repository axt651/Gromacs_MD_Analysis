"""
Automated bootstrap contact frequency analysis for receptor-ligand systems.
Adapted for Gromacs trajectories.
"""

import os
import sys
import glob
import pickle
import logging
import subprocess
import shutil
from pathlib import Path
from datetime import datetime
import numpy as np
from tqdm import tqdm
import MDAnalysis as mda
from natsort import natsorted

BOOTSTRAP_TOOL_DIR = "/path/to/helper/modules"
sys.path.insert(0, BOOTSTRAP_TOOL_DIR)

try:
    from anal_rawdata import gen_random_picks
except ImportError as e:
    print(f"Error: Failed to import gen_random_picks: {e}")
    sys.exit(1)

# ──────────────────────────────────────────────────────────────
# USER SETTINGS
# ──────────────────────────────────────────────────────────────
base_dir   = "/path/to/simulations"
run_name   = "bootstrap-example"
output_dir = f"/path/to/analysis/contact_frequency/{run_name}"
get_ligand_contact_script = "/path/to/get_ligand_contact_AT.py"

# Bootstrap parameters
nrepeat = 10
nsample = 1200
control_seed = 2020

# Group systems that share the same ligand
ligand_system_groups = {
    "system_1": ["system_1"],
    "system_2": ["system_2"],
    "system_3": ["system_3"],
}

# Ligand resnames to search for
ligand_resnames = ["LIG", "LIG2"]
# ──────────────────────────────────────────────────────────────


def setup_logger(log_path):
    """Setup logging to file and console."""
    logger = logging.getLogger(log_path)
    logger.setLevel(logging.INFO)
    if logger.handlers:
        logger.handlers.clear()
    fh = logging.FileHandler(log_path, mode='w')
    fh.setFormatter(logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    logger.addHandler(fh)
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    logger.addHandler(ch)
    return logger


def discover_systems_and_replicas(base_dir, log):
    """Discover all available systems and their replicas."""
    print("Starting system discovery...")
    log.info("Discovering available systems and replicas...")

    if not os.path.exists(base_dir):
        log.error(f"Base directory does not exist: {base_dir}")
        print(f"Error: Base directory does not exist: {base_dir}")
        sys.exit(1)

    systems_found = {}

    for item in os.listdir(base_dir):
        item_path = os.path.join(base_dir, item)
        if not os.path.isdir(item_path):
            continue

        # Normalize to lowercase EXCEPT preserve known mixed-case system names
        item_key = item.lower()
        for known in ligand_system_groups:
            if known.lower() == item_key:
                item_key = known   # use exact case from ligand_system_groups
                break
        log.info(f"  Found directory: {item} (key: {item_key})")
        print(f"  Found directory: {item} (key: {item_key})")

        replicas = discover_replicas(item_path, item_key, log)
        if replicas:
            systems_found[item_key] = replicas
            log.info(f"    -> {len(replicas)} replica(s) found")
            print(f"    -> {len(replicas)} replica(s) found")

    if not systems_found:
        log.error("No systems found in base directory")
        print("Error: No systems found in base directory")
        sys.exit(1)

    return systems_found


def discover_replicas(system_folder, system_name, log):
    """Return a list of dicts with keys pdb, dcd for every replica folder."""
    replicas = []

    md_folder_map = {
        "system_1": ["production"],
        "system_2": ["production"],
        "system_3": ["production"],
    }

    folder_names = md_folder_map.get(system_name, [system_name.upper(), system_name])

    possible_paths = [os.path.join(system_folder, "MD", fn) for fn in folder_names]

    md_path = None
    for path in possible_paths:
        if os.path.exists(path):
            md_path = path
            log.info(f"    Found MD path: {path}")
            print(f"    Found MD path: {path}")
            break

    if md_path is None:
        log.warning(f"    No MD path found for {system_name}")
        log.warning(f"    Tried paths: {possible_paths}")
        print(f"    No MD path found for {system_name}")
        print(f"    Tried paths: {possible_paths}")
        return replicas

    replica_folders = [
        "prod", "prod_r1", "prod_r2", "prod_r3", "prod_r4",
        "prod_r5", "prod_r6", "prod_r7", "prod_r8", "prod_r9",
    ]

    for replica_folder in replica_folders:
        replica_path = os.path.join(md_path, replica_folder)
        if not os.path.exists(replica_path):
            continue

        protein_pdb  = os.path.join(replica_path, "mda_protein.pdb")
        protein_dcds = glob.glob(os.path.join(replica_path, "*.dcd"))

        if os.path.exists(protein_pdb) and protein_dcds:
            protein_dcds.sort()
            dcd_path = protein_dcds[0]
            replicas.append({
                "pdb":    protein_pdb,
                "dcd":    dcd_path,
                "name":   replica_folder,
                "system": system_name,
            })
            log.info(f"      Replica {replica_folder}: PDB=mda_protein.pdb, DCD={os.path.basename(dcd_path)}")
            print(f"      Replica {replica_folder}: PDB=mda_protein.pdb, DCD={os.path.basename(dcd_path)}")
        else:
            missing = []
            if not os.path.exists(protein_pdb):
                missing.append("mda_protein.pdb")
            if not protein_dcds:
                missing.append("*.dcd")
            log.warning(f"      Replica {replica_folder}: Missing files: {', '.join(missing)}")
            print(f"      Replica {replica_folder}: Missing files: {', '.join(missing)}")

    return replicas


def group_systems_by_ligand(systems_found, log):
    """Group discovered systems by their ligand type."""
    print("Grouping systems by ligand type...")
    log.info("Grouping systems by ligand type...")

    ligand_groups = {}

    for ligand_name, system_names in ligand_system_groups.items():
        log.info(f"Processing ligand group: {ligand_name}")
        print(f"Processing ligand group: {ligand_name}")

        all_replicas  = []
        found_systems = []

        for system_name in system_names:
            if system_name in systems_found:
                replicas = systems_found[system_name]
                all_replicas.extend(replicas)
                found_systems.append(system_name)
                log.info(f"  Added {len(replicas)} replica(s) from {system_name}")
                print(f"  Added {len(replicas)} replica(s) from {system_name}")
            else:
                log.warning(f"  System {system_name} not found in discovered systems")
                print(f"  System {system_name} not found in discovered systems")

        if all_replicas:
            ligand_groups[ligand_name] = {
                'replicas': all_replicas,
                'systems':  found_systems,
            }
            log.info(f"  Total replicas for {ligand_name}: {len(all_replicas)} from {len(found_systems)} systems")
            print(f"  Total replicas for {ligand_name}: {len(all_replicas)} from {len(found_systems)} systems")
        else:
            log.warning(f"  No replicas found for ligand group {ligand_name}")
            print(f"  No replicas found for ligand group {ligand_name}")

    if not ligand_groups:
        log.warning("No ligand groups created - continuing with warnings")
        print("Warning: No ligand groups created")
        return {}

    return ligand_groups


def pool_trajectories_for_ligand_group(ligand_group, ligand_name, log):
    """Process each replica independently with its own topology."""
    print(f"Pooling trajectories for ligand group: {ligand_name}")
    log.info(f"Pooling trajectories for ligand group: {ligand_name}")

    replicas = ligand_group['replicas']
    systems  = ligand_group['systems']
    log.info(f"  Systems included: {', '.join(systems)}")
    print(f"  Systems included: {', '.join(systems)}")
    log.info(f"  Total replicas: {len(replicas)}")
    print(f"  Total replicas: {len(replicas)}")

    ligand_output_dir = os.path.join(output_dir, ligand_name)
    os.makedirs(ligand_output_dir, exist_ok=True)

    all_topology_dcds = []

    for i, replica in enumerate(tqdm(replicas, desc=f"Processing {ligand_name} replicas")):
        log.info(f"  Processing replica {i+1}: {replica['system']}/{replica['name']}")
        print(f"  Processing replica {i+1}: {replica['system']}/{replica['name']}")
        try:
            if not os.path.exists(replica["pdb"]):
                log.warning(f"    PDB file missing: {replica['pdb']} - skipping")
                print(f"    Warning: PDB file missing: {replica['pdb']} - skipping")
                continue
            if not os.path.exists(replica["dcd"]):
                log.warning(f"    DCD file missing: {replica['dcd']} - skipping")
                print(f"    Warning: DCD file missing: {replica['dcd']} - skipping")
                continue

            u = mda.Universe(replica["pdb"], replica["dcd"])
            ref_topology_out = os.path.join(ligand_output_dir, f"{ligand_name}_bootstrap_replica_{i}.pdb")
            shutil.copy2(replica["pdb"], ref_topology_out)
            allatom = u.select_atoms("all")
            log.info(f"    Atoms: {allatom.n_atoms}, Frames: {len(u.trajectory)}")
            print(f"    Atoms: {allatom.n_atoms}, Frames: {len(u.trajectory)}")

            # Verify ligand and receptor selections
            ligand_resname = None
            ligand = None
            for resname in ligand_resnames:
                ligand = u.select_atoms(f"resname {resname}")
                if len(ligand) > 0:
                    ligand_resname = resname
                    break

            receptor = u.select_atoms("protein")

            if ligand_resname is None or len(ligand) == 0:
                log.warning(f"    No ligand found for resnames {ligand_resnames} - skipping")
                print(f"    Warning: No ligand found for resnames {ligand_resnames} - skipping")
                all_resnames = set(u.atoms.residues.resnames)
                log.info(f"    Available resnames: {all_resnames}")
                print(f"    Available resnames: {all_resnames}")
                continue

            if len(receptor) == 0:
                log.warning(f"    No receptor (protein) atoms found - skipping")
                print(f"    Warning: No receptor (protein) atoms found - skipping")
                segids = set(u.atoms.segments.segids)
                log.info(f"    Available segids: {segids}")
                print(f"    Available segids: {segids}")
                continue

            log.info(f"    Ligand: {ligand_resname} ({len(ligand)} atoms), Receptor: {len(receptor)} atoms")
            print(f"    Ligand: {ligand_resname} ({len(ligand)} atoms), Receptor: {len(receptor)} atoms")

            # Generate bootstrap samples
            seednums = gen_random_picks(control_seed=control_seed, num_point=nrepeat,
                                        max_value=10000, Verbose=False)
            replica_dcds = []
            for irepeat in tqdm(range(nrepeat), desc=f"Bootstrap DCDs for replica {i+1}"):
                bs = gen_random_picks(control_seed=seednums[irepeat], num_point=nsample,
                                      max_value=len(u.trajectory), Verbose=False)
                temp_dcd = os.path.join(ligand_output_dir, f"_temp_{i}_bs_{irepeat}.dcd")
                with mda.Writer(temp_dcd, allatom.n_atoms) as W:
                    for frame in bs:
                        u.trajectory[frame]
                        W.write(allatom)
                replica_dcds.append(temp_dcd)
                log.info(f"    Bootstrap DCD {irepeat+1}: {temp_dcd} ({len(bs)} frames)")
                print(f"    Bootstrap DCD {irepeat+1}: {temp_dcd} ({len(bs)} frames)")

            all_topology_dcds.append((ref_topology_out, replica_dcds))

        except Exception as e:
            log.warning(f"    Skipping replica {replica['system']}/{replica['name']}: {e}")
            print(f"    Warning: Skipping replica {replica['system']}/{replica['name']}: {e}")
            continue

    if not all_topology_dcds:
        log.warning(f"No compatible replicas found for {ligand_name} - skipping")
        print(f"Warning: No compatible replicas found for {ligand_name} - skipping")
        return []

    log.info(f"Successfully processed {len(all_topology_dcds)} replicas")
    print(f"Successfully processed {len(all_topology_dcds)} replicas")

    # Save bootstrap info
    bootstrap_info_file = os.path.join(ligand_output_dir, f"{ligand_name}_bootstrap.txt")
    with open(bootstrap_info_file, 'w') as f:
        print(f"ligand_group = '{ligand_name}'", file=f)
        print(f"nrepeat = {nrepeat}", file=f)
        print(f"nsample = {nsample}", file=f)
        print("# Replica details:", file=f)
        for i, (pdb, dcds) in enumerate(all_topology_dcds):
            print(f"#   Replica {i+1}: {pdb}", file=f)
            for j, dcd in enumerate(dcds):
                print(f"#     Bootstrap DCD {j+1}: {dcd}", file=f)

    return all_topology_dcds


def run_contact_analysis(all_topology_dcds, ligand_name, log):
    """Run contact analysis for each bootstrap sample using its replica's topology."""
    print(f"Running contact analysis for ligand group: {ligand_name}")
    log.info(f"Running contact analysis for ligand group: {ligand_name}")

    contact_results = {'all': [], 'backbone': [], 'sidechain': []}

    if not all_topology_dcds:
        log.warning(f"No topology-DCD pairs to analyze for {ligand_name}")
        print(f"Warning: No topology-DCD pairs to analyze for {ligand_name}")
        return contact_results

    for i, (pdb_file, bootstrap_dcds) in enumerate(
            tqdm(all_topology_dcds, desc=f"Contact analysis for {ligand_name}")):
        for j, dcd_file in enumerate(bootstrap_dcds):
            log.info(f"Processing bootstrap sample {j+1} for replica {i+1}")
            print(f"Processing bootstrap sample {j+1} for replica {i+1}")
            temp_dir = os.path.join(output_dir, f"temp_contact_{ligand_name}_{i}_{j}")
            os.makedirs(temp_dir, exist_ok=True)
            original_cwd = os.getcwd()
            os.chdir(temp_dir)
            try:
                cmd = [sys.executable, get_ligand_contact_script, pdb_file, dcd_file]
                subprocess.run(cmd, capture_output=True, text=True, check=True)

                contact_files = {
                    'all':       'output/ligand_contact.p',
                    'backbone':  'output/ligand_contact_backbone.p',
                    'sidechain': 'output/ligand_contact_sidechain.p',
                }
                bootstrap_contacts = {}
                for contact_type, pickle_file in contact_files.items():
                    if os.path.exists(pickle_file):
                        with open(pickle_file, 'rb') as f:
                            contacts = pickle.load(f)
                        bootstrap_contacts[contact_type] = contacts
                        log.info(f"    Loaded {contact_type} contacts: {len(contacts)} frames")
                        print(f"    Loaded {contact_type} contacts: {len(contacts)} frames")
                    else:
                        log.warning(f"    Contact file not found: {pickle_file}")
                        print(f"    Warning: Contact file not found: {pickle_file}")
                        bootstrap_contacts[contact_type] = []

                for ct in contact_results:
                    contact_results[ct].append(bootstrap_contacts[ct])

                log.info(f"    Bootstrap sample {j+1} / replica {i+1} completed")
                print(f"    Bootstrap sample {j+1} / replica {i+1} completed")

            except subprocess.CalledProcessError as e:
                log.error(f"    CalledProcessError for bootstrap {j+1} / replica {i+1}: {e}")
                log.error(f"    Stderr: {e.stderr}")
                print(f"    Error: {e}\n    Stderr: {e.stderr}")
            except Exception as e:
                log.error(f"    Error loading results for bootstrap {j+1} / replica {i+1}: {e}")
                print(f"    Error: {e}")
            finally:
                os.chdir(original_cwd)
                if os.path.exists(temp_dir):
                    shutil.rmtree(temp_dir)

    return contact_results


def aggregate_bootstrap_results_original_format(contact_results, ligand_name, log):
    """Aggregate bootstrap results in the format expected by existing analysis scripts."""
    print(f"Aggregating bootstrap results for ligand group: {ligand_name}")
    log.info(f"Aggregating bootstrap results for ligand group: {ligand_name}")

    if not any(contact_results.values()):
        log.warning("No contact results to aggregate")
        print("Warning: No contact results to aggregate")
        return None

    aggregated_results = {}

    for contact_type in ['all', 'backbone', 'sidechain']:
        type_results = contact_results[contact_type]
        if not type_results:
            log.warning(f"No {contact_type} contact results to aggregate")
            print(f"Warning: No {contact_type} contact results to aggregate")
            continue

        log.info(f"Aggregating {contact_type} contacts from {len(type_results)} bootstrap samples")
        print(f"Aggregating {contact_type} contacts from {len(type_results)} bootstrap samples")

        aggregated_frames = []
        for bootstrap_sample in type_results:
            if bootstrap_sample:
                aggregated_frames.extend(bootstrap_sample)

        if not aggregated_frames:
            log.warning(f"No frames found for {contact_type} contacts")
            print(f"Warning: No frames found for {contact_type} contacts")
            continue

        aggregated_results[contact_type] = aggregated_frames
        all_contacts = set()
        for frame_contacts in aggregated_frames:
            all_contacts.update(frame_contacts)

        log.info(f"  {contact_type}: {len(aggregated_frames)} total frames, {len(all_contacts)} unique residues")
        print(f"  {contact_type}: {len(aggregated_frames)} total frames, {len(all_contacts)} unique residues")

    return aggregated_results


def save_bootstrap_summary(contact_results, ligand_name, log):
    """Save a summary file with per-residue bootstrap contact frequencies."""
    print(f"Saving bootstrap summary for ligand group: {ligand_name}")
    log.info(f"Saving bootstrap summary for ligand group: {ligand_name}")

    ligand_output_dir = os.path.join(output_dir, ligand_name)

    for contact_type in ['all', 'backbone', 'sidechain']:
        type_results = contact_results[contact_type]
        if not type_results:
            continue

        all_residues = set()
        for bootstrap_sample in type_results:
            for frame_contacts in bootstrap_sample:
                all_residues.update(frame_contacts)
        all_residues = sorted(all_residues)

        residue_frequencies = {}
        for residue in all_residues:
            bootstrap_freqs = []
            for bootstrap_sample in type_results:
                n_frames = len(bootstrap_sample)
                if n_frames == 0:
                    bootstrap_freqs.append(0.0)
                    continue
                contact_count = sum(1 for fc in bootstrap_sample if residue in fc)
                bootstrap_freqs.append(contact_count / n_frames)
            residue_frequencies[residue] = {
                'mean': np.mean(bootstrap_freqs),
                'std':  np.std(bootstrap_freqs),
                'frequencies': bootstrap_freqs,
            }

        summary_file = os.path.join(ligand_output_dir,
                                    f"{ligand_name}_bootstrap_summary_{contact_type}.txt")
        with open(summary_file, 'w') as f:
            f.write("Bootstrap Contact Frequency Analysis Summary\n")
            f.write(f"Ligand Group: {ligand_name}\n")
            f.write(f"Contact Type: {contact_type}\n")
            f.write(f"Number of bootstrap samples: {len(type_results)}\n")
            f.write(f"Bootstrap parameters: {nrepeat} repeats, {nsample} frames each\n")
            f.write(f"Analysis date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("Residue\tMean_Frequency\tStd_Frequency\tBootstrap_Frequencies\n")
            for residue in all_residues:
                fd = residue_frequencies[residue]
                freq_list = ','.join(f"{v:.4f}" for v in fd['frequencies'])
                f.write(f"{residue}\t{fd['mean']:.4f}\t{fd['std']:.4f}\t{freq_list}\n")

        log.info(f"Bootstrap summary saved to {summary_file}")
        print(f"Bootstrap summary saved to {summary_file}")


def main():
    """Main function to run automated bootstrap contact frequency analysis."""
    print(f"Starting bootstrap contact frequency analysis at "
          f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(get_ligand_contact_script):
        print(f"Error: get_ligand_contact_AT.py not found at {get_ligand_contact_script}")
        sys.exit(1)

    main_log_file = os.path.join(output_dir, "main_discovery.log")
    main_log = setup_logger(main_log_file)

    systems_found = discover_systems_and_replicas(base_dir, main_log)
    main_log.info(f"Found {len(systems_found)} systems: {list(systems_found.keys())}")
    print(f"Found {len(systems_found)} systems: {list(systems_found.keys())}")

    ligand_groups = group_systems_by_ligand(systems_found, main_log)
    main_log.info(f"Created {len(ligand_groups)} ligand groups: {list(ligand_groups.keys())}")
    print(f"Created {len(ligand_groups)} ligand groups: {list(ligand_groups.keys())}")

    if not ligand_groups:
        main_log.warning("No ligand groups to process - exiting")
        print("Warning: No ligand groups to process - exiting")
        return

    for ligand_name, ligand_group in ligand_groups.items():
        log_file = os.path.join(output_dir, f"{ligand_name}_bootstrap.log")
        log = setup_logger(log_file)
        log.info(f"Starting bootstrap analysis for: {ligand_name}")
        print(f"\nStarting bootstrap analysis for: {ligand_name}")
        log.info(f"Systems included: {ligand_group['systems']}")
        print(f"Systems included: {ligand_group['systems']}")
        log.info(f"Total replicas: {len(ligand_group['replicas'])}")
        print(f"Total replicas: {len(ligand_group['replicas'])}")

        try:
            all_topology_dcds = pool_trajectories_for_ligand_group(ligand_group, ligand_name, log)
            if not all_topology_dcds:
                log.warning(f"No valid replicas for {ligand_name} - skipping")
                print(f"Warning: No valid replicas for {ligand_name} - skipping")
                continue

            contact_results = run_contact_analysis(all_topology_dcds, ligand_name, log)
            final_result = aggregate_bootstrap_results_original_format(contact_results, ligand_name, log)

            if final_result is not None:
                for contact_type in ['all', 'backbone', 'sidechain']:
                    if contact_type not in final_result:
                        continue
                    if contact_type == 'all':
                        out_file = os.path.join(output_dir,
                                                f"{ligand_name}_ligand_contact_bootstrap.p")
                    else:
                        out_file = os.path.join(output_dir,
                                                f"{ligand_name}_ligand_contact_{contact_type}_bootstrap.p")
                    with open(out_file, 'wb') as f:
                        pickle.dump(final_result[contact_type], f)
                    log.info(f"✅ {contact_type} contacts saved to {out_file} "
                             f"({len(final_result[contact_type])} frames)")
                    print(f"✅ {contact_type} contacts saved to {out_file} "
                          f"({len(final_result[contact_type])} frames)")

                save_bootstrap_summary(contact_results, ligand_name, log)
                log.info(f"✅ All results saved for {ligand_name}")
                print(f"✅ All results saved for {ligand_name}")

            # Clean up temporary DCD files
            for _, dcds in all_topology_dcds:
                for dcd_file in dcds:
                    if os.path.exists(dcd_file):
                        os.remove(dcd_file)

            log.info(f"✅ Bootstrap analysis completed for {ligand_name}\n")
            print(f"✅ Bootstrap analysis completed for {ligand_name}\n")

        except Exception as e:
            log.error(f"❌ Error processing {ligand_name}: {e}")
            print(f"❌ Error processing {ligand_name}: {e}")
            main_log.error(f"❌ Error processing {ligand_name}: {e}")
            continue

    print(f"\nCompleted bootstrap contact frequency analysis at "
          f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    main_log.info("Bootstrap analysis completed for all ligand groups")


if __name__ == "__main__":
    main()
