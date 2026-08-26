"""
Water analysis using MDAnalysis - works with XTC, DCD, or any MD format.
Configured for receptor systems with TP3 water model.

Only analyzes orthosteric pocket (LIG/LIG2)
Uses only water oxygens (OH2) for accurate distance calculations
"""

import MDAnalysis as mda
import numpy as np
from collections import defaultdict


def count_waters_in_pocket(topology, trajectory,
                           pocket_cutoff=5.0,
                           water_sel="resname TP3"):
    """
    Count water molecules in the orthosteric pocket for each frame.

    Only uses LIG/LIG2 ligands
    Uses only water oxygens for distance calculation

    Parameters:
    -----------
    topology : str
        Path to topology file (PDB, GRO, TPR)
    trajectory : str or list
        Path to trajectory file(s) (XTC, DCD, TRR)
    pocket_cutoff : float
        Distance cutoff from ligand (Angstroms)
    water_sel : str
        MDAnalysis selection for waters

    Returns:
    --------
    dict with occupancy statistics
    """
    u = mda.Universe(topology, trajectory)

    # Define selections for validation - Only OBS ligands
    ligand = u.select_atoms("resname LIG LIG2")
    waters = u.select_atoms(water_sel)

    if len(ligand) == 0:
        raise ValueError("No ligand atoms found! Check resname (LIG, LIG2)")
    if len(waters) == 0:
        raise ValueError("No water atoms found! Check water selection")

    print(f"  Found {len(ligand)} ligand atoms (resnames: {set(ligand.resnames)})")
    print(f"  Found {len(waters)} water atoms ({len(waters)//3} molecules)")
    print(f"  Analyzing {len(u.trajectory)} frames...")

    counts = []
    water_indices_per_frame = {}

    for ts in u.trajectory:
        # Select from universe each frame, use only oxygen atoms
        pocket_waters = u.select_atoms(
            f"(resname TP3 and name O) and around {pocket_cutoff} (resname LIG LIG2)"
        )

        # Count unique water molecules by residue ID
        n_water_molecules = len(set(pocket_waters.resids))

        counts.append(n_water_molecules)
        water_indices_per_frame[ts.frame] = pocket_waters.indices

        if ts.frame % 100 == 0:
            print(f"    Frame {ts.frame}/{len(u.trajectory)}: {n_water_molecules} waters")

    return {
        'counts': counts,
        'mean': np.mean(counts),
        'std': np.std(counts),
        'median': np.median(counts),
        'min': np.min(counts),
        'max': np.max(counts),
        'water_indices_per_frame': water_indices_per_frame
    }


def calculate_water_residence_times(topology, trajectory,
                                    pocket_cutoff=5.0,
                                    water_sel="resname TP3",
                                    intermittent_tolerance=2):
    """
    Calculate water residence times in the orthosteric pocket.

    Only uses LIG/LIG2 ligands
    Uses only water oxygens for distance calculation

    Parameters:
    -----------
    pocket_cutoff : float
        Distance cutoff from ligand (Angstroms)
    water_sel : str
        MDAnalysis selection for waters
    intermittent_tolerance : int
        Number of frames a water can be absent and still count as same residence event

    Returns:
    --------
    dict with residence time statistics
    """
    u = mda.Universe(topology, trajectory)

    # Validate selections exist - Only OBS ligands
    ligand = u.select_atoms("resname LIG LIG2")
    waters = u.select_atoms(water_sel)

    if len(ligand) == 0:
        raise ValueError("No ligand atoms found! Check resname (LIG, LIG2)")

    print(f"  Calculating residence times for {len(u.trajectory)} frames...")

    # Track which waters are in pocket each frame
    # Track by residue ID (not atom index)
    water_presence = defaultdict(list)

    for ts in u.trajectory:
        # Select from universe each frame, use only oxygen atoms
        pocket_waters = u.select_atoms(
            f"(resname TP3 and name O) and around {pocket_cutoff} (resname LIG LIG2)"
        )

        # Get unique residue IDs
        unique_resids = np.unique(pocket_waters.resids)

        for resid in unique_resids:
            water_presence[resid].append(ts.frame)

        if ts.frame % 100 == 0:
            print(f"    Processing frame {ts.frame}/{len(u.trajectory)}")

    # Calculate residence times
    continuous_residence = []
    intermittent_residence = []

    for water_resid, frames in water_presence.items():
        if len(frames) == 0:
            continue

        # Continuous residence
        frames_sorted = sorted(frames)
        current_stretch = 1

        for i in range(1, len(frames_sorted)):
            if frames_sorted[i] == frames_sorted[i-1] + 1:
                current_stretch += 1
            else:
                continuous_residence.append(current_stretch)
                current_stretch = 1
        continuous_residence.append(current_stretch)

        # Intermittent residence
        if intermittent_tolerance > 0:
            intermittent_stretch = 1

            for i in range(1, len(frames_sorted)):
                gap = frames_sorted[i] - frames_sorted[i-1] - 1

                if gap == 0:
                    intermittent_stretch += 1
                elif gap <= intermittent_tolerance:
                    intermittent_stretch += (gap + 1)
                else:
                    intermittent_residence.append(intermittent_stretch)
                    intermittent_stretch = 1

            intermittent_residence.append(intermittent_stretch)

    return {
        'continuous_residence': continuous_residence,
        'intermittent_residence': intermittent_residence,
        'mean_continuous': np.mean(continuous_residence) if continuous_residence else 0,
        'std_continuous': np.std(continuous_residence) if continuous_residence else 0,
        'median_continuous': np.median(continuous_residence) if continuous_residence else 0,
        'mean_intermittent': np.mean(intermittent_residence) if intermittent_residence else 0,
        'std_intermittent': np.std(intermittent_residence) if intermittent_residence else 0,
        'median_intermittent': np.median(intermittent_residence) if intermittent_residence else 0,
        'total_unique_waters': len(water_presence)
    }


def analyze_water_bridges(topology, trajectory,
                         pocket_cutoff=8.0,
                         water_sel="resname TP3",
                         hbond_cutoff=3.5):
    """
    Analyze water-mediated hydrogen bond bridges.

    Detects waters that are simultaneously close to both ligand and protein residues.

    Only uses LIG/LIG2 ligands
    Uses only water oxygens for distance calculation

    Parameters:
    -----------
    pocket_cutoff : float
        Distance to define protein pocket region (Angstroms)
    water_sel : str
        MDAnalysis selection for waters
    hbond_cutoff : float
        Distance cutoff for H-bond detection (Angstroms)

    Returns:
    --------
    dict with bridge statistics
    """
    u = mda.Universe(topology, trajectory)

    # Validate selections - Only OBS ligands
    ligand = u.select_atoms("resname LIG LIG2")
    waters = u.select_atoms(water_sel)
    protein = u.select_atoms(f"protein and around {pocket_cutoff} (resname LIG LIG2)")

    if len(ligand) == 0:
        raise ValueError("No ligand atoms found! Check resname (LIG, LIG2)")

    print(f"  Analyzing water bridges for {len(u.trajectory)} frames...")
    print(f"  Ligand atoms: {len(ligand)}")
    print(f"  Pocket protein atoms: {len(protein)}")
    print(f"  Water molecules: {len(waters)//3}")

    bridge_frames = []
    bridge_lifetimes = []

    in_bridge = False
    current_lifetime = 0

    for ts in u.trajectory:
        # Select from universe each frame, use only oxygen atoms
        waters_near_lig = u.select_atoms(
            f"(resname TP3 and name OH2) and around {hbond_cutoff} (resname LIG LIG2)"
        )
        waters_near_prot = u.select_atoms(
            f"(resname TP3 and name OH2) and around {hbond_cutoff} protein"
        )

        # Find bridging waters (near both)
        lig_resids = set(waters_near_lig.resids)
        prot_resids = set(waters_near_prot.resids)
        bridging_resids = lig_resids.intersection(prot_resids)

        if len(bridging_resids) > 0:
            bridge_frames.append(ts.frame)
            if in_bridge:
                current_lifetime += 1
            else:
                in_bridge = True
                current_lifetime = 1
        else:
            if in_bridge:
                bridge_lifetimes.append(current_lifetime)
                in_bridge = False
                current_lifetime = 0

        if ts.frame % 100 == 0:
            print(f"    Frame {ts.frame}/{len(u.trajectory)}: {len(bridging_resids)} bridging waters")

    # Add final lifetime if still in bridge
    if in_bridge:
        bridge_lifetimes.append(current_lifetime)

    total_frames = len(u.trajectory)
    bridge_fraction = len(bridge_frames) / total_frames if total_frames > 0 else 0

    return {
        'ligand_bridge_frames': bridge_frames,
        'ligand_bridge_fraction': bridge_fraction,
        'ligand_bridge_count': len(bridge_frames),
        'bridge_lifetimes': bridge_lifetimes,
        'mean_bridge_lifetime': np.mean(bridge_lifetimes) if bridge_lifetimes else 0,
        'median_bridge_lifetime': np.median(bridge_lifetimes) if bridge_lifetimes else 0,
        'max_bridge_lifetime': np.max(bridge_lifetimes) if bridge_lifetimes else 0
    }


def full_water_analysis(topology, trajectory,
                       pocket_cutoff=5.0,
                       water_sel="resname TP3",
                       analyze_occupancy=True,
                       analyze_residence=True,
                       analyze_bridges=True,
                       intermittent_tolerance=2):
    """
    Comprehensive water analysis combining all metrics.

    Works with any MD format supported by MDAnalysis (XTC, DCD, TRR, etc.)

    Only analyzes orthosteric pocket (LIG/LIG2)

    Parameters:
    -----------
    topology : str
        Path to topology file
    trajectory : str or list
        Path to trajectory file(s)
    pocket_cutoff : float
        Distance cutoff for pocket definition (Angstroms)
    water_sel : str
        MDAnalysis selection for waters
    analyze_occupancy : bool
        Calculate water occupancy
    analyze_residence : bool
        Calculate residence times
    analyze_bridges : bool
        Analyze water bridges
    intermittent_tolerance : int
        Frames tolerance for intermittent residence

    Returns:
    --------
    dict with all analysis results
    """
    results = {}

    print(f"\n{'='*60}")
    print(f"WATER ANALYSIS - ORTHOSTERIC POCKET")
    print(f"Ligands: LIG, LIG2 only")
    print(f"Topology: {topology}")
    if isinstance(trajectory, list):
        print(f"Trajectories: {len(trajectory)} files")
    else:
        print(f"Trajectory: {trajectory}")
    print(f"{'='*60}\n")

    if analyze_occupancy:
        print("1️⃣  WATER OCCUPANCY ANALYSIS")
        print("-" * 40)
        occupancy = count_waters_in_pocket(topology, trajectory,
                                          pocket_cutoff, water_sel)
        results['occupancy'] = occupancy
        print(f"  ✅ Mean occupancy: {occupancy['mean']:.2f} ± {occupancy['std']:.2f} waters")
        print(f"  ✅ Range: {occupancy['min']} - {occupancy['max']} waters\n")

    if analyze_residence:
        print("2️⃣  RESIDENCE TIME ANALYSIS")
        print("-" * 40)
        residence = calculate_water_residence_times(topology, trajectory,
                                                    pocket_cutoff, water_sel,
                                                    intermittent_tolerance)
        results['residence'] = residence
        print(f"  ✅ Continuous residence: {residence['mean_continuous']:.2f} ± {residence['std_continuous']:.2f} frames")
        print(f"  ✅ Intermittent residence: {residence['mean_intermittent']:.2f} ± {residence['std_intermittent']:.2f} frames")
        print(f"  ✅ Total unique waters: {residence['total_unique_waters']}\n")

    if analyze_bridges:
        print("3️⃣  WATER BRIDGE ANALYSIS")
        print("-" * 40)
        bridges = analyze_water_bridges(topology, trajectory,
                                       pocket_cutoff=pocket_cutoff,
                                       water_sel=water_sel)
        results['bridges'] = bridges
        print(f"  ✅ Bridge fraction: {bridges['ligand_bridge_fraction']*100:.1f}% of frames")
        print(f"  ✅ Mean bridge lifetime: {bridges['mean_bridge_lifetime']:.2f} frames")
        print(f"  ✅ Max bridge lifetime: {bridges['max_bridge_lifetime']} frames\n")

    print(f"{'='*60}")
    print(f"ANALYSIS COMPLETE")
    print(f"{'='*60}\n")

    return results
