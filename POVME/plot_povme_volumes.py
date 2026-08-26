#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Purpose: Plot selective-replica POVME system means with replica standard deviations.
Usage: set povme_dir and SELECTIVE_SYSTEMS, then run python plot_povme_volumes.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict

# ======== CONFIGURATION ========
povme_dir = "/path/to/analysis/povme"

plots_dir = os.path.join(povme_dir, "VOLUME_PLOTS")
if not os.path.exists(plots_dir):
    os.makedirs(plots_dir)

combined_dir = os.path.join(plots_dir, "combined")
if not os.path.exists(combined_dir):
    os.makedirs(combined_dir)

# ===================================================================
# SELECTIVE TRAJECTORY CONFIGURATION
# ===================================================================
# For these systems, use ONLY the listed trajectories
# For systems NOT listed, use ALL found trajectories

SELECTIVE_SYSTEMS = {
    "system_1": ["system_1", "system_1_prod_r1", "system_1_prod_r2"],
    "system_3": ["system_3_prod_r1", "system_3_prod_r2"],
}

# ===================================================================
# FRAME SELECTION: 'last_20', 'last_50', or 'all'
# ===================================================================
FRAME_SELECTION = 'last_20'

# ===================================================================
# COLOR SCHEME
# ===================================================================
COLOR_MAP = {
    "system_1": "#d62728",
    "system_2": "#1f77b4",
    "system_3": "#2ca02c",
}

group_a_systems = ["system_1", "system_2"]
group_b_systems = ["system_3"]
all_systems = group_a_systems + group_b_systems

# ===================================================================
# Helper Functions
# ===================================================================
def extract_system_name(replica_name):
    """Extract system name from replica directory name"""
    parts = replica_name.split('_')
    if len(parts) >= 2:
        return '_'.join(parts[:2])

    return parts[0]


def read_volume_file(volume_file):
    """Read POVME output file"""
    volumes = []

    if not os.path.exists(volume_file):
        return None

    with open(volume_file, 'r') as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith('#') or line.startswith('FRAME') or '---' in line or '===' in line:
                continue

            if '|' in line:
                parts = line.split('|')
                if len(parts) >= 2:
                    try:
                        volume = float(parts[1].strip())
                        if 0 < volume < 100000:
                            volumes.append(volume)
                    except (ValueError, IndexError):
                        continue
            else:
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        volume = float(parts[1])
                        if 0 < volume < 100000:
                            volumes.append(volume)
                    except (ValueError, IndexError):
                        continue

    return np.array(volumes) if volumes else None


# ===================================================================
# Load Volume Data
# ===================================================================
print("Loading POVME volume data...")

replica_dirs = [d for d in os.listdir(povme_dir)
                if os.path.isdir(os.path.join(povme_dir, d))
                and d.startswith("system_")]

volume_data = defaultdict(dict)
all_found_systems = set()

for replica_dir in sorted(replica_dirs):
    replica_path = os.path.join(povme_dir, replica_dir)
    sys_name = extract_system_name(replica_dir)

    # Check if this replica should be included
    if sys_name in SELECTIVE_SYSTEMS:
        if replica_dir not in SELECTIVE_SYSTEMS[sys_name]:
            continue

    # Find volume file
    volume_file = None
    for fname in ["%s_output.txt", "%s_volumes.tabbed.txt", "%s_volumes.dat"]:
        fpath = os.path.join(replica_path, fname % replica_dir)
        if os.path.exists(fpath):
            volume_file = fpath
            break

    if volume_file is None:
        continue

    volumes = read_volume_file(volume_file)

    if volumes is None or len(volumes) == 0:
        continue

    all_found_systems.add(sys_name)
    volume_data[sys_name][replica_dir] = volumes

if not volume_data:
    print("ERROR: No volume data found!")
    exit(1)

print("Loaded systems: %s" % ', '.join(sorted(all_found_systems)))

# ===================================================================
# Determine Frame Range
# ===================================================================
if FRAME_SELECTION == 'last_20':
    n_frames = 20
    frame_label = "Last 20 Frames"
elif FRAME_SELECTION == 'last_50':
    n_frames = 50
    frame_label = "Last 50 Frames"
else:
    n_frames = None
    frame_label = "All Frames"

# ===================================================================
# Calculate System Averages
# ===================================================================
print("Calculating system averages using %s..." % frame_label)

system_data = {}

for sys_name in sorted(all_systems):
    if sys_name not in volume_data:
        continue

    replicas = volume_data[sys_name]
    replica_means = []

    for replica_name, volumes in sorted(replicas.items()):
        if n_frames is None:
            selected_volumes = volumes
        else:
            selected_volumes = volumes[-n_frames:] if len(volumes) >= n_frames else volumes

        replica_means.append(np.mean(selected_volumes))

    system_data[sys_name] = {
        'mean': np.mean(replica_means),
        'std': np.std(replica_means),
        'replicas': len(replicas)
    }

# ===================================================================
# Create Two-Panel Figure
# ===================================================================
print("Creating two-panel bar graph...")

# Panel A: all configured example systems (all trajectories)
panel_a_systems = ["system_1", "system_2"]
panel_a_labels = []
panel_a_lookup = []

for sys in panel_a_systems:
    if sys in system_data:
        panel_a_lookup.append(sys)
        panel_a_labels.append(sys)

# Panel B: the third example system with selective trajectories
panel_b_systems = ["system_3"]
panel_b_labels = []
panel_b_lookup = []

for sys in panel_b_systems:
    if sys in system_data:
        panel_b_lookup.append(sys)
        panel_b_labels.append(sys)

# Create figure with 2 subplots stacked vertically
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12))

# ===== PANEL A: first two example systems =====
if panel_a_lookup:
    sys_means_a = [system_data[s]['mean'] for s in panel_a_lookup]
    sys_stds_a = [system_data[s]['std'] for s in panel_a_lookup]
    sys_colors_a = [COLOR_MAP.get(s, '#000000') for s in panel_a_lookup]
    sys_in_group_a_a = [s in group_a_systems for s in panel_a_lookup]
    sys_replicas_a = [system_data[s]['replicas'] for s in panel_a_lookup]

    x_pos_a = np.arange(len(panel_a_labels))

    # Create bars with white fill and colored outline
    bars_a = ax1.bar(x_pos_a, sys_means_a, yerr=sys_stds_a,
                     color='white', alpha=1.0, capsize=8,
                     linewidth=2.5)

    # Set individual bar properties: color outline and hatching
    for bar, color, in_group_a in zip(bars_a, sys_colors_a, sys_in_group_a_a):
        bar.set_edgecolor(color)
        if in_group_a:
            bar.set_hatch('**')  # Group A systems get ** hatching
        else:
            bar.set_hatch('//')  # Group B systems get // hatching

    ax1.set_xlabel("System", fontsize=12, fontweight='bold')
    ax1.set_ylabel(r"$\mathbf{Binding\ Site\ Volume\ (\AA^{3})}$", fontsize=12, fontweight='bold')
    ax1.set_title("A) Systems 1 and 2 - %s" % frame_label, fontsize=13, fontweight='bold', loc='left')
    ax1.set_xticks(x_pos_a)
    ax1.set_xticklabels(panel_a_labels, fontsize=11, fontweight='bold')
    ax1.grid(True, axis='y', linestyle='--', color='lightgray', alpha=0.7)
    ax1.set_axisbelow(True)

    # Add value labels
    for i, (mean, std, n_reps) in enumerate(zip(sys_means_a, sys_stds_a, sys_replicas_a)):
        ax1.text(i, mean + std + 8, '%.1f\n(n=%d)' % (mean, n_reps),
                ha='center', va='bottom', fontsize=10, fontweight='bold')

# ===== PANEL B: configured examples with selective filtering =====
if panel_b_lookup:
    sys_means_b = [system_data[s]['mean'] for s in panel_b_lookup]
    sys_stds_b = [system_data[s]['std'] for s in panel_b_lookup]
    sys_colors_b = [COLOR_MAP.get(s, '#000000') for s in panel_b_lookup]
    sys_in_group_a_b = [s in group_a_systems for s in panel_b_lookup]
    sys_replicas_b = [system_data[s]['replicas'] for s in panel_b_lookup]

    x_pos_b = np.arange(len(panel_b_labels))

    # Create bars with white fill and colored outline
    bars_b = ax2.bar(x_pos_b, sys_means_b, yerr=sys_stds_b,
                     color='white', alpha=1.0, capsize=8,
                     linewidth=2.5)

    # Set individual bar properties: color outline and hatching
    for bar, color, in_group_a in zip(bars_b, sys_colors_b, sys_in_group_a_b):
        bar.set_edgecolor(color)
        if in_group_a:
            bar.set_hatch('**')  # Group A systems get ** hatching
        else:
            bar.set_hatch('//')  # Group B systems get // hatching

    ax2.set_xlabel("System", fontsize=12, fontweight='bold')
    ax2.set_ylabel(r"$\mathbf{Binding\ Site\ Volume\ (\AA^{3})}$", fontsize=12, fontweight='bold')
    ax2.set_title("B) System 3 - %s (Selective)" % frame_label, fontsize=13, fontweight='bold', loc='left')
    ax2.set_xticks(x_pos_b)
    ax2.set_xticklabels(panel_b_labels, fontsize=11, fontweight='bold')
    ax2.grid(True, axis='y', linestyle='--', color='lightgray', alpha=0.7)
    ax2.set_axisbelow(True)

    # Add value labels
    for i, (mean, std, n_reps) in enumerate(zip(sys_means_b, sys_stds_b, sys_replicas_b)):
        ax2.text(i, mean + std + 8, '%.1f\n(n=%d)' % (mean, n_reps),
                ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()

# Save file
output_file = os.path.join(combined_dir, "Volume_system_averages_selective_bar_with_std.png")
plt.savefig(output_file, dpi=300, bbox_inches="tight")
plt.close()

print("Saved: %s" % output_file)
print("Done!")
