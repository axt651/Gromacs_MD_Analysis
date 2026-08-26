#!/usr/bin/env python3
# Purpose: Plot time series and KDE panels from the distance calculation pickle files.
# Usage: Match USER CONFIGURATION to the calculation script, then run `python plot_residue_distance_selective_traj.py`.

import os
import re
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy.ndimage import gaussian_filter1d
from collections import defaultdict
import matplotlib.colors as mcolors

# === USER CONFIGURATION ===
base_dir        = "/path/to/simulations"
output_base_dir = "/path/to/analysis/distance"

# Residue 1
res1_id    = "100"
res1_chain = "A"
res1_atom  = "CA"

# Residue 2 — set res2_id = None to look up by residue name (matches calc script behavior)
res2_id      = None       # set to a residue number to use a fixed resid
res2_resname = "LIG"      # used only when res2_id is None
res2_chain   = "L"
res2_atom    = "C1"

# KDE equilibration cutoff (ns) — frames before this are excluded from KDE plots.
# Time-series plots always show ALL data. Set to 0 to disable.
KDE_CUTOFF_NS = 0

# === TRAJECTORY FILTER ===
# Use "all" or list the replica folders to include for each example system.
TRAJECTORY_FILTER = {
    "system_1": "all",
    "system_2": ["prod", "prod_r1", "prod_r2"],
    "system_3": ["prod", "prod_r1"],
}

# Optional pooling of an additional system label into an existing group.
SYSTEM_MERGE_MAP = {}

# === aa_map must be defined before get_residue_name() ===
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


def get_residue_name(pdb_path, res_id, res_chain):
    try:
        from vmd import molecule, atomsel
        molid = molecule.load("pdb", pdb_path)
        sel = atomsel(f"resid {res_id} and chain {res_chain}", molid=molid)
        if len(sel.index) == 0:
            molecule.delete(molid)
            return "X"
        resnames  = sel.resname
        resname_3 = resnames[0] if resnames else "X"
        molecule.delete(molid)
        return aa_map.get(resname_3, resname_3[0] if resname_3 and resname_3 != "X" else "X")
    except ImportError:
        print("⚠️ VMD module not found.")
        return "X"
    except Exception as e:
        print(f"⚠️ Error getting residue name: {e}")
        return "X"


def get_label(res_name, res_id, atom_name):
    return f"{res_name}{res_id}{atom_name.lower()}"


def get_ligand_resid_by_name(pdb_path, resname, chain):
    try:
        from vmd import molecule, atomsel
        molid = molecule.load("pdb", pdb_path)
        sel = atomsel(f"resname {resname} and chain {chain}", molid=molid)
        if len(sel.get('index')) == 0:
            molecule.delete(molid)
            return None
        resid = sel.get('resid')[0]
        molecule.delete(molid)
        return str(resid)
    except Exception as e:
        print(f"⚠️ Error finding ligand resid: {e}")
        return None


def find_template_pdb(base_dir):
    for root, dirs, files in os.walk(base_dir):
        if "xyz_with_chains.pdb" in files and "protein_lig" in root:
            return os.path.join(root, "xyz_with_chains.pdb")
    return None


# === System color and linestyle helpers ===
SYSTEM_COLORS = {
    "system_1": "#999999",
    "system_2": "#0072B2",
    "system_3": "#D55E00",
}
SYSTEM_LINESTYLES = {
    "system_1": "-",
    "system_2": "-",
    "system_3": "--",
}

def get_system_color(system):
    return SYSTEM_COLORS.get(system, "gray")

def get_system_linestyle(system):
    return SYSTEM_LINESTYLES.get(system, "-")

system_colors = dict(SYSTEM_COLORS)

def generate_unique_colors(n):
    cmap = plt.colormaps['tab20'] if n <= 20 else plt.colormaps['hsv']
    return [cmap(i / max(n, 1)) for i in range(n)]


def generate_color_shades(base_color, n_shades):
    if n_shades == 1:
        return [base_color]
    rgb = mcolors.to_rgb(base_color)
    return [tuple(c * (0.4 + (i / max(n_shades - 1, 1)) * 0.6) for c in rgb)
            for i in range(n_shades)]


def filter_by_time_cutoff(times, distances, cutoff_ns):
    if cutoff_ns <= 0:
        return list(distances)
    mask     = np.array(times) >= cutoff_ns
    filtered = np.array(distances)[mask]
    if len(filtered) == 0:
        print(f"  ⚠️  KDE cutoff {cutoff_ns} ns removed ALL data — using full trajectory.")
        return list(distances)
    return list(filtered)


def compute_kde_ymax(distances_list):
    ymax = 0.0
    for distances in distances_list:
        if len(distances) > 1:
            kde  = gaussian_kde(distances)
            x    = np.linspace(min(distances), max(distances), 500)
            ymax = max(ymax, kde(x).max())
    return ymax


def plot_kde_on_ax(ax, distances, color, label, linestyle='-', linewidth=2.5, alpha=1.0):
    if len(distances) > 1:
        kde = gaussian_kde(distances)
        x   = np.linspace(min(distances), max(distances), 500)
        ax.plot(x, kde(x), color=color, label=label,
                linestyle=linestyle, linewidth=linewidth, alpha=alpha)


def style_ax(ax, xlabel=True, ylabel=True, xlim=None, ylim=None):
    if xlabel:
        ax.set_xlabel("Distance (Å)", fontsize=14, fontweight="bold")
    if ylabel:
        ax.set_ylabel("Probability Density", fontsize=14, fontweight="bold")
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(0, ylim)
    ax.tick_params(axis='both', labelsize=12)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight('bold')
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    ax.grid(False)
    ax.legend(fontsize=11, framealpha=0.8)


# ── Main data collection ──────────────────────────────────────────────────────
print("\n🔍 Determining distance directory...")
template_pdb = find_template_pdb(base_dir)
if template_pdb:
    print(f"  ✓ Using template PDB: {template_pdb}")
    res1_name = get_residue_name(template_pdb, res1_id, res1_chain)
    if res2_id is None:
        _template_res2_id = get_ligand_resid_by_name(template_pdb, res2_resname, res2_chain)
        if _template_res2_id is None:
            res1_label = get_label(res1_name, res1_id, res1_atom)
            pattern = f"{res1_label}-{res2_resname}"
            suffix  = res2_atom.lower()
            candidates = [
                d for d in os.listdir(output_base_dir)
                if d.startswith(pattern) and d.endswith(suffix)
            ] if os.path.isdir(output_base_dir) else []
            if candidates:
                pair_name    = candidates[0]
                print(f"  ✓ Found matching output directory by scan: {pair_name}")
                distance_dir = os.path.join(output_base_dir, pair_name)
            else:
                print(f"  ⚠️ Could not find '{res2_resname}' in chain '{res2_chain}' and no matching output dir found.")
                pair_name    = f"{get_label(res1_name, res1_id, res1_atom)}-{res2_resname}{res2_atom.lower()}"
                distance_dir = os.path.join(output_base_dir, pair_name)
        else:
            pair_name    = f"{get_label(res1_name, res1_id, res1_atom)}-{get_label(res2_resname, _template_res2_id, res2_atom)}"
            distance_dir = os.path.join(output_base_dir, pair_name)
    else:
        res2_name    = get_residue_name(template_pdb, res2_id, res2_chain)
        pair_name    = f"{get_label(res1_name, res1_id, res1_atom)}-{get_label(res2_name, res2_id, res2_atom)}"
        distance_dir = os.path.join(output_base_dir, pair_name)
else:
    print("  ⚠️ Could not find a template PDB.")
    _fallback_id = res2_id if res2_id else res2_resname
    pair_name    = f"{res1_id}-{_fallback_id}"
    distance_dir = os.path.join(output_base_dir, pair_name)

print(f"  ✓ Distance directory: {distance_dir}")
print(f"  ✓ Pair name: {pair_name}")

if not os.path.exists(distance_dir):
    print(f"❌ Error: Distance directory does not exist: {distance_dir}")

figures_dir = os.path.join(distance_dir, "figures")
os.makedirs(figures_dir, exist_ok=True)
print(f"  ✓ Figures will be saved to: {figures_dir}")

output_png_line         = os.path.join(figures_dir, f"{pair_name}_Distances_vs_Time.png")
output_png_kde_all      = os.path.join(figures_dir, f"{pair_name}_kde_all_trajectories.png")
output_png_kde_combined = os.path.join(figures_dir, f"{pair_name}_kde_combined.png")
output_png_kde_pub      = os.path.join(figures_dir, f"{pair_name}_kde_publication.png")
output_png_kde_2panel   = os.path.join(figures_dir, f"{pair_name}_kde_2panel.png")
output_png_kde_2panel_A = os.path.join(figures_dir, "2KDE", "panel_A.png")
output_png_kde_2panel_B = os.path.join(figures_dir, "2KDE", "panel_B.png")
output_png_kde_4panel   = os.path.join(figures_dir, f"{pair_name}_kde_4panel.png")

plt.figure(figsize=(12, 6))
plotted_any = False

system_data         = defaultdict(list)
system_trajectories = defaultdict(list)
all_traces          = {}

all_files         = [f for f in sorted(os.listdir(distance_dir)) if f.endswith("_distances.pkl")]
trajectory_colors = generate_unique_colors(max(len(all_files), 1))
color_map         = dict(zip(all_files, trajectory_colors))

for filename in all_files:
    path = os.path.join(distance_dir, filename)
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)

        if not data or not isinstance(data, list):
            print(f"⚠️ Skipping {filename}: No or malformed data.")
            continue

        if not isinstance(data[0], tuple):
            print(f"⚠️ Skipping {filename}: Malformed data.")
            continue

        if len(data[0]) == 3:
            frames, times, distances = zip(*data)
            use_time = True
        elif len(data[0]) == 2:
            frames, distances = zip(*data)
            times    = frames
            use_time = False
            print(f"⚠️ {filename}: Old format (no time info)")
        else:
            print(f"⚠️ Skipping {filename}: Unknown data format.")
            continue

#        label = re.sub(r'_[A-Z]\d+[a-z]+-[A-Z]\d+[a-z]+_distances\.pkl$', '', filename)
        label = re.sub(r'_[A-Za-z]+\d+[a-z0-9]*-[A-Za-z]+\d+[a-z0-9]*_distances\.pkl$', '', filename)

        system_key = label
        if "_prod_r" in system_key:
            system_key = system_key.split("_prod_r")[0]
        elif "_prod" in label:
            system_key = label.split("_prod")[0]
        elif "_r" in label:
            parts = label.split("_r")
            if len(parts) > 1 and parts[-1].isdigit():
                system_key = "_r".join(parts[:-1])

        replica = label[len(system_key):].lstrip("_") or "prod"

        allowed = TRAJECTORY_FILTER.get(system_key, "all")
        if allowed != "all" and replica not in allowed:
            print(f"  ⏭️  Skipping {label} (replica '{replica}' not in filter for '{system_key}')")
            continue

        system_key = SYSTEM_MERGE_MAP.get(system_key, system_key)

        sigma              = max(1, len(distances) // 200)
        smoothed_distances = gaussian_filter1d(distances, sigma=sigma)
        x_values           = times if use_time else frames
        plt.plot(x_values, smoothed_distances, label=label, linewidth=2.5,
                 alpha=0.9, color=color_map[filename])
        plotted_any = True

        system_trajectories[system_key].append({
            'label': label, 'times': times, 'frames': frames,
            'distances': distances, 'use_time': use_time
        })

        if use_time and KDE_CUTOFF_NS > 0:
            kde_distances = filter_by_time_cutoff(times, distances, KDE_CUTOFF_NS)
            n_removed     = len(distances) - len(kde_distances)
            print(f"  ℹ️  {label}: KDE uses {len(kde_distances)} frames "
                  f"(discarded first {n_removed} frames < {KDE_CUTOFF_NS} ns)")
        else:
            kde_distances = list(distances)

        system_data[system_key].extend(kde_distances)
        all_traces[label] = kde_distances

    except Exception as e:
        print(f"❌ Error reading {filename}: {e}")

if plotted_any:
    plt.xlabel("Time (ns)", fontsize=16, fontweight="bold")
    plt.ylabel("Distance (Å)", fontsize=16, fontweight="bold")
    plt.title(f"Distance Between {pair_name} vs Time", fontsize=16, fontweight="bold")
    plt.legend(fontsize=10, loc="center left", bbox_to_anchor=(1, 0.5))
    plt.xticks(fontsize=14, fontweight="bold")
    plt.yticks(fontsize=14, fontweight="bold")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_png_line, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Line plot saved as: {output_png_line}")
else:
    print("🚫 No valid distance data found to plot.")

# === Separate time series per system ===
for system_key, trajectories in sorted(system_trajectories.items()):
    if not trajectories:
        continue
    traj_colors = generate_unique_colors(len(trajectories))
    plt.figure(figsize=(12, 6))
    for idx, traj in enumerate(trajectories):
        sigma    = max(1, len(traj['distances']) // 200)
        smoothed = gaussian_filter1d(traj['distances'], sigma=sigma)
        plt.plot(traj['times'], smoothed, label=traj['label'],
                 color=traj_colors[idx], linewidth=2.5, alpha=0.8)
    plt.xlabel("Time (ns)", fontsize=16, fontweight="bold")
    plt.ylabel("Distance (Å)", fontsize=16, fontweight="bold")
    plt.title(f"Distance Between {pair_name}: {system_key}", fontsize=16, fontweight="bold")
    plt.legend(fontsize=12)
    plt.xticks(fontsize=14, fontweight="bold")
    plt.yticks(fontsize=14, fontweight="bold")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(figures_dir, f"{system_key}_time_series_smoothed.png")
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✓ Saved: {out}")

# === Compute global x and y range for all KDE plots ===
all_kde_distances = [d for distances in system_data.values() for d in distances]
kde_xlim = (min(all_kde_distances) - 0.5, max(all_kde_distances) + 0.5) if all_kde_distances else None
kde_ymax = compute_kde_ymax(list(system_data.values())) * 1.05

# === KDE: Individual trajectories ===
if all_traces:
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (label, distances) in enumerate(all_traces.items()):
        color = list(system_colors.values())[i % len(system_colors)]
        plot_kde_on_ax(ax, list(distances), color=color, label=label)
    if kde_xlim:
        ax.set_xlim(kde_xlim)
    if kde_ymax:
        ax.set_ylim(0, kde_ymax)
    ax.set_xlabel("Distance (Å)", fontsize=16, fontweight="bold")
    ax.set_ylabel("Probability Density", fontsize=16, fontweight="bold")
    ax.set_title(f"Distribution of {pair_name} Distances (All Trajectories)", fontsize=16, fontweight="bold")
    ax.legend(fontsize=10, loc="center left", bbox_to_anchor=(1, 0.5))
    ax.tick_params(labelsize=14)
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    ax.grid(False)
    plt.tight_layout()
    plt.savefig(output_png_kde_all, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Individual KDE plot saved as: {output_png_kde_all}")

# === KDE: Combined per system ===
if system_data:
    fig, ax = plt.subplots(figsize=(12, 6))
    for system, distances in sorted(system_data.items()):
        plot_kde_on_ax(ax, distances,
                       color=get_system_color(system),
                       linestyle=get_system_linestyle(system),
                       label=system, linewidth=3.5)
    if kde_xlim:
        ax.set_xlim(kde_xlim)
    if kde_ymax:
        ax.set_ylim(0, kde_ymax)
    ax.set_xlabel("Distance (Å)", fontsize=16, fontweight="bold")
    ax.set_ylabel("Probability Density", fontsize=16, fontweight="bold")
    ax.set_title(f"Distribution of {pair_name} Distances (Per System)", fontsize=16, fontweight="bold")
    ax.legend(fontsize=12, loc="center left", bbox_to_anchor=(1, 0.5))
    ax.tick_params(labelsize=14)
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    ax.grid(False)
    plt.tight_layout()
    plt.savefig(output_png_kde_combined, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Combined system KDE plot saved as: {output_png_kde_combined}")

# === KDE: Publication-ready ===
if system_data:
    fig, ax = plt.subplots(figsize=(12, 6))
    for system, distances in sorted(system_data.items()):
        plot_kde_on_ax(ax, distances,
                       color=get_system_color(system),
                       linestyle=get_system_linestyle(system),
                       label=system, linewidth=6)
    if kde_xlim:
        ax.set_xlim(kde_xlim)
    if kde_ymax:
        ax.set_ylim(0, kde_ymax)
    ax.tick_params(labelsize=24)
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(False)
    plt.tight_layout()
    plt.savefig(output_png_kde_pub, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Publication-ready plot saved as: {output_png_kde_pub}")

# === KDE: 2-Panel ===
if system_data:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    fig.suptitle(f"Distribution of {pair_name} Distances", fontsize=16, fontweight="bold")

    for ax, title, systems in [
        (axes[0], "A: Example group 1", ["system_1", "system_2"]),
        (axes[1], "B: Example group 2", ["system_3"]),
    ]:
        ax.set_title(title, fontsize=14, fontweight="bold")
        for sys in systems:
            color = get_system_color(sys)
            if sys in system_data and len(system_data[sys]) > 1:
                plot_kde_on_ax(ax, system_data[sys], color=color, label=sys,
                               linestyle='-', linewidth=2.5)

    style_ax(axes[0], xlim=kde_xlim, ylim=kde_ymax)
    style_ax(axes[1], ylabel=False, xlim=kde_xlim, ylim=kde_ymax)
    plt.tight_layout()
    plt.savefig(output_png_kde_2panel, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ 2-panel KDE saved as: {output_png_kde_2panel}")

# === KDE: 2-Panel individual publication figures (figures/2KDE/) ===
if system_data:
    kde2_dir = os.path.join(figures_dir, "2KDE")
    os.makedirs(kde2_dir, exist_ok=True)

    panel_configs_2pub = [
        ("A", ["system_1", "system_2"]),
        ("B", ["system_3"]),
    ]

    for panel_label, systems in panel_configs_2pub:
        fig, ax = plt.subplots(figsize=(5, 4))

        for sys in systems:
            color = get_system_color(sys)
            if sys in system_data and len(system_data[sys]) > 1:
                plot_kde_on_ax(ax, system_data[sys], color=color,
                               label=sys, linestyle=get_system_linestyle(sys), linewidth=5)

        if kde_xlim:
            ax.set_xlim(kde_xlim)
        if kde_ymax:
            ax.set_ylim(0, kde_ymax)

        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title("")
        ax.get_legend().remove() if ax.get_legend() else None
        ax.tick_params(axis='both', which='both', labelsize=16, length=6, width=1.5)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontweight('bold')
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
        ax.grid(False)

        plt.tight_layout()
        out = os.path.join(kde2_dir, f"panel_{panel_label}.png")
        plt.savefig(out, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"✅ 2KDE Panel {panel_label} saved: {out}")

# === KDE: 4-Panel (combined) ===
if system_data:
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f"Distribution of {pair_name} Distances", fontsize=18, fontweight="bold")

    panel_configs = [
        (axes[0, 0], "A: System 1", ["system_1"]),
        (axes[0, 1], "B: System 2", ["system_2"]),
        (axes[1, 0], "C: System 3", ["system_3"]),
        (axes[1, 1], "D: All systems", ["system_1", "system_2", "system_3"]),
    ]
    for ax, title, systems in panel_configs:
        ax.set_title(title, fontsize=13, fontweight="bold")
        for sys in systems:
            if sys in system_data and len(system_data[sys]) > 1:
                plot_kde_on_ax(ax, system_data[sys],
                               color=get_system_color(sys),
                               linestyle=get_system_linestyle(sys),
                               label=sys, linewidth=2.5)
        style_ax(ax, ylabel=(ax in [axes[0, 0], axes[1, 0]]), xlim=kde_xlim, ylim=kde_ymax)

    plt.tight_layout()
    plt.savefig(output_png_kde_4panel, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ 4-panel KDE saved as: {output_png_kde_4panel}")

# === KDE: 4-Panel individual publication figures (figures/4KDE/) ===
if system_data:
    kde4_dir = os.path.join(figures_dir, "4KDE")
    os.makedirs(kde4_dir, exist_ok=True)

    panel_configs_pub = [
        ("A", ["system_1"]),
        ("B", ["system_2"]),
        ("C", ["system_3"]),
        ("D", ["system_1", "system_2", "system_3"]),
    ]

    for panel_label, systems in panel_configs_pub:
        fig, ax = plt.subplots(figsize=(5, 4))

        for sys in systems:
            if sys in system_data and len(system_data[sys]) > 1:
                is_dashed = get_system_linestyle(sys) != '-'
                plot_kde_on_ax(ax, system_data[sys],
                               color=get_system_color(sys),
                               linestyle=get_system_linestyle(sys),
                               label=sys, linewidth=3.5 if is_dashed else 4.5)

        if kde_xlim:
            ax.set_xlim(kde_xlim)
        if kde_ymax:
            ax.set_ylim(0, kde_ymax)

        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title("")
        ax.get_legend().remove() if ax.get_legend() else None
        ax.tick_params(axis='both', which='both', labelsize=16, length=6, width=1.5)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontweight('bold')
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
        ax.grid(False)

        plt.tight_layout()
        out = os.path.join(kde4_dir, f"panel_{panel_label}.png")
        plt.savefig(out, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"✅ Panel {panel_label} saved: {out}")

# === Summary Statistics ===
print(f"\n=== Summary Statistics ===")
for system, distances in sorted(system_data.items()):
    if distances:
        print(f"\n{system}:")
        print(f"  N points : {len(distances)}")
        print(f"  Mean     : {np.mean(distances):.2f} Å")
        print(f"  Std      : {np.std(distances):.2f} Å")
        print(f"  Min      : {np.min(distances):.2f} Å")
        print(f"  Max      : {np.max(distances):.2f} Å")
        print(f"  Median   : {np.median(distances):.2f} Å")

# === System groupings (debug) ===
print("\n=== System Groupings (for verification) ===")
for system in sorted(system_data.keys()):
    matching = [l for l in all_traces if
                l == system or l.startswith(system + "_prod_r") or l.startswith(system + "_r")]
    print(f"{system}: {matching}")
