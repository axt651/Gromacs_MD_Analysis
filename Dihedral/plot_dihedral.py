#!/usr/bin/env python3
"""
Plot Chi1 and Chi2 KDE distributions for a target residue across configured systems,
using only selective trajectories (mirrors TRAJECTORY_FILTER from the distance script).

Outputs
───────
  figures/                           — standard diagnostics
  figures/Manuscript/chi1_panel_A.png … chi2_panel_D.png  — bare publication panels
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.stats import gaussian_kde
from collections import defaultdict

# ═══════════════════════════════════════════════════════════════
# USER CONFIGURATION
# Edit only these dummy values and dictionaries.
# =============================================================
target_resid = 100
target_chain = "A"
simulation_base_dir = "/path/to/simulations"
base_dir = "/path/to/analysis/dihedral"

TRAJECTORY_FILTER = {
    "system_1": "all",
    "system_2": ["prod", "prod_r1", "prod_r2"],
    "system_3": ["prod", "prod_r1"],
}
PANELS = {
    "A_system_1": {"label": "(A) System 1", "systems": ["system_1"]},
    "B_system_2": {"label": "(B) System 2", "systems": ["system_2"]},
    "C_system_3": {"label": "(C) System 3", "systems": ["system_3"]},
    "D_all": {"label": "(D) All systems", "systems": ["system_1", "system_2", "system_3"]},
}
PANEL_ORDER = list(PANELS.items())
PANEL_LETTERS = ["A", "B", "C", "D"]
PANEL_POSITIONS = [(0, 0), (0, 1), (1, 0), (1, 1)]
SYSTEM_COLORS = {"system_1": "#000000", "system_2": "#7851A9", "system_3": "#FF0000"}
SYSTEM_LINESTYLES = {"system_1": "-", "system_2": "-", "system_3": "--"}

def get_system_color(system):
    return SYSTEM_COLORS.get(system, "gray")

def get_system_linestyle(system):
    return SYSTEM_LINESTYLES.get(system, "-")

system_colors = dict(SYSTEM_COLORS)

# =============================================================
# RESIDUE DISCOVERY
# ═══════════════════════════════════════════════════════════════
def find_template_pdb():
    for root, _, files in os.walk(simulation_base_dir):
        if "xyz_with_chains.pdb" in files:
            return os.path.join(root, "xyz_with_chains.pdb")
    return None


def get_residue_name(pdb_path, resid, chain):
    aa_map = {
        'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C',
        'GLN':'Q','GLU':'E','GLY':'G','HIS':'H','ILE':'I',
        'LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P',
        'SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V',
        'HSD':'H','HSE':'H','HSP':'H',
    }
    try:
        import vmd
        from vmd import atomselect
        mol = vmd.molecule.load("pdb", pdb_path)
        sel = atomselect.atomselect(mol, f"resid {resid} and chain {chain} and name CA")
        if sel.num > 0:
            resname_3 = sel.get("resname")[0]
            vmd.molecule.delete(mol)
            return aa_map.get(resname_3, 'X')
        vmd.molecule.delete(mol)
    except Exception:
        if pdb_path and os.path.exists(pdb_path):
            with open(pdb_path, 'r') as fh:
                for line in fh:
                    if line.startswith(("ATOM", "HETATM")):
                        try:
                            curr_chain = line[21].strip()
                            curr_resid = int(line[22:26].strip())
                            if curr_chain == chain and curr_resid == resid:
                                return aa_map.get(line[17:20].strip(), 'X')
                        except Exception:
                            continue
    return "X"


template_pdb = find_template_pdb()
res_name     = get_residue_name(template_pdb, target_resid, target_chain)
job_label    = f"{res_name}{target_resid}"
data_dir     = os.path.join(base_dir, job_label)
figures_dir  = os.path.join(data_dir, "figures")
manuscript_dir = os.path.join(figures_dir, "Manuscript")
os.makedirs(figures_dir, exist_ok=True)
os.makedirs(manuscript_dir, exist_ok=True)

print(f"Target Residue : {res_name}{target_resid} (Chain {target_chain})")
print(f"Data directory : {data_dir}")
print(f"Figures dir    : {figures_dir}")
print(f"Manuscript dir : {manuscript_dir}\n")

x_eval = np.linspace(-180, 180, 720)

# ═══════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════
def wrap_angles(angles):
    return ((np.array(angles) + 180) % 360) - 180


def circular_kde(angles, x_eval, bw_method=0.1):
    a = np.array(angles)
    if len(a) < 10 or np.std(a) < 1e-6:
        return np.zeros_like(x_eval)
    extended = np.concatenate([a - 360, a, a + 360])
    try:
        return gaussian_kde(extended, bw_method=bw_method)(x_eval)
    except Exception:
        return gaussian_kde(extended, bw_method=0.1)(x_eval)


def extract_system_key(traj_name):
    """
    system_1_prod_r1  → system_1
    system_2_prod_r3  → system_2
    system_3          → system_3
    """
    for sep in ("_prod_r", "_prod"):
        if sep in traj_name:
            return traj_name.split(sep)[0]
    return traj_name


def extract_replica(traj_name, sys_key):
    """Return the replica suffix (e.g. 'prod_r2') for filter matching."""
    suffix = traj_name[len(sys_key):].lstrip("_") or "prod"
    return suffix

# ═══════════════════════════════════════════════════════════════
# LOAD DATA  (with TRAJECTORY_FILTER applied)
# ═══════════════════════════════════════════════════════════════
all_chi1 = {}
all_chi2 = {}
system_chi1 = defaultdict(list)
system_chi2 = defaultdict(list)
system_trajs_chi1  = defaultdict(dict)
system_trajs_chi2  = defaultdict(dict)
system_trajs_time1 = defaultdict(dict)
system_trajs_time2 = defaultdict(dict)

print("Loading pickle files...\n")
for filename in sorted(os.listdir(data_dir)):
    if not filename.endswith(f"_{job_label}_chi1chi2.pkl"):
        continue
    path = os.path.join(data_dir, filename)
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)

        traj_name = data["trajectory"]
        sys_key   = extract_system_key(traj_name)
        replica   = extract_replica(traj_name, sys_key)

        # ── Apply filter ────────────────────────────────────────
        allowed = TRAJECTORY_FILTER.get(sys_key, None)
        if allowed is None:
            print(f"  ⏭️  Skipping {traj_name} (system '{sys_key}' not in filter)")
            continue
        if allowed != "all" and replica not in allowed:
            print(f"  ⏭️  Skipping {traj_name} (replica '{replica}' not in filter for '{sys_key}')")
            continue

        for chi_key, store_all, store_sys, store_trajs, store_times in [
            ("chi1_data", all_chi1, system_chi1, system_trajs_chi1, system_trajs_time1),
            ("chi2_data", all_chi2, system_chi2, system_trajs_chi2, system_trajs_time2),
        ]:
            raw = data.get(chi_key, [])
            if not raw:
                continue
            if len(raw[0]) == 3:
                times  = np.array([r[1] for r in raw]).flatten()
                angles = wrap_angles([r[2] for r in raw]).flatten()
            else:
                times  = np.arange(len(raw), dtype=float).flatten()
                angles = wrap_angles([r[1] for r in raw]).flatten()

            mask   = np.isfinite(angles)
            angles = angles[mask]
            times  = times[mask]
            if len(angles) == 0:
                continue

            store_all[traj_name]             = angles
            store_sys[sys_key].extend(angles.tolist())
            store_trajs[sys_key][traj_name]  = angles
            store_times[sys_key][traj_name]  = times

        print(f"  ✓ {traj_name}:  chi1 n={len(data.get('chi1_data',[]))}  "
              f"chi2 n={len(data.get('chi2_data',[]))}")

    except Exception as e:
        print(f"  ✗ {filename}: {e}")

print(f"\nSystems loaded: {sorted(system_chi1.keys())}\n")

if not all_chi1 and not all_chi2:
    print("No data loaded — exiting.")
    raise SystemExit(1)

# ═══════════════════════════════════════════════════════════════
# PRE-CALCULATE KDEs
# ═══════════════════════════════════════════════════════════════
print("Pre-calculating KDEs for consistent Y-axis...")

system_kde_chi1 = {}
system_kde_chi2 = {}


def _avg_kde(trajs_dict):
    kde_sum = np.zeros_like(x_eval)
    count   = 0
    for angles in trajs_dict.values():
        if len(angles) >= 2:
            kde_sum += circular_kde(np.array(angles), x_eval)
            count   += 1
    return kde_sum / count if count > 0 else None


for sys_key, trajs in system_trajs_chi1.items():
    y = _avg_kde(trajs)
    if y is not None:
        system_kde_chi1[sys_key] = y

for sys_key, trajs in system_trajs_chi2.items():
    y = _avg_kde(trajs)
    if y is not None:
        system_kde_chi2[sys_key] = y

all_maxes = (
    [np.max(y) for y in system_kde_chi1.values()] +
    [np.max(y) for y in system_kde_chi2.values()] +
    [np.max(circular_kde(a, x_eval)) for a in all_chi1.values() if len(a) >= 2] +
    [np.max(circular_kde(a, x_eval)) for a in all_chi2.values() if len(a) >= 2]
)
global_max_density = max(all_maxes) * 1.1 if all_maxes else 0.01
print(f"Global max density: {global_max_density:.4f}\n")


# ── Axis style helper ─────────────────────────────────────────
def _style_kde_ax(ax, title="", xlabel="Angle (°)", ylabel="Probability Density",
                  fontsize=13, ticksize=12):
    ax.set_xlim(-180, 180)
    ax.set_ylim(0, global_max_density)
    ax.set_xticks([-180, -120, -60, 0, 60, 120, 180])
    ax.tick_params(labelsize=ticksize)
    ax.grid(True, alpha=0.3)
    if title:
        ax.set_title(title, fontsize=fontsize, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=fontsize, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=fontsize, fontweight="bold")


# ═══════════════════════════════════════════════════════════════
# PLOT 1 — All selected trajectories (individual)
# ═══════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, chi_data, chi_label in zip(axes, [all_chi1, all_chi2], ["Chi1", "Chi2"]):
    for traj_name, angles in chi_data.items():
        if len(angles) < 2:
            continue
        sys_key = extract_system_key(traj_name)
        ax.plot(x_eval, circular_kde(angles, x_eval),
                label=traj_name, linewidth=1.5, alpha=0.7,
                color=system_colors.get(sys_key, "gray"),
                linestyle=get_system_linestyle(sys_key))
    _style_kde_ax(ax, title=f"{res_name}{target_resid} {chi_label} — Selected Trajectories")
    ax.legend(fontsize=7, loc="upper left", ncol=2)
plt.tight_layout()
out = os.path.join(figures_dir, f"{job_label}_sel_chi1chi2_all_trajectories.png")
plt.savefig(out, dpi=300, bbox_inches="tight"); plt.close(fig)
print(f"✅ Saved: {out}")


# ═══════════════════════════════════════════════════════════════
# PLOT 2 — Balanced system average
# ═══════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, sys_kde, chi_label in zip(axes, [system_kde_chi1, system_kde_chi2], ["Chi1", "Chi2"]):
    for sys_key, y in sorted(sys_kde.items()):
        ax.plot(x_eval, y, label=sys_key, linewidth=3,
                color=system_colors.get(sys_key, "gray"),
                linestyle=get_system_linestyle(sys_key))
    _style_kde_ax(ax, title=f"{res_name}{target_resid} {chi_label} — System Average")
    ax.legend(fontsize=9)
plt.tight_layout()
out = os.path.join(figures_dir, f"{job_label}_sel_chi1chi2_combined_systems.png")
plt.savefig(out, dpi=300, bbox_inches="tight"); plt.close(fig)
print(f"✅ Saved: {out}")


# ═══════════════════════════════════════════════════════════════
# PLOT 3 — 4-Panel Chi1 (labeled + bare)
# ═══════════════════════════════════════════════════════════════
def _draw_panel(ax, panel_info, sys_kde, labeled=True, lw=3, ticksize=13, fontsize=14):
    for sys_key in panel_info["systems"]:
        if sys_key not in sys_kde:
            continue
        kw = dict(linewidth=lw,
                  color=system_colors.get(sys_key, "gray"),
                  linestyle=get_system_linestyle(sys_key))
        if labeled:
            kw["label"] = sys_key
        ax.plot(x_eval, sys_kde[sys_key], **kw)

    ax.set_xlim(-180, 180)
    ax.set_ylim(0, global_max_density)
    ax.set_xticks([-180, -120, -60, 0, 60, 120, 180])
    ax.tick_params(labelsize=ticksize)
    ax.grid(True, alpha=0.25)

    if labeled:
        ax.set_xlabel("χ Angle (°)", fontsize=fontsize, fontweight="bold")
        ax.set_ylabel("Probability Density", fontsize=fontsize, fontweight="bold")
        ax.set_title(panel_info["label"], fontsize=fontsize, fontweight="bold", pad=8)
        ax.legend(fontsize=10, frameon=False, loc="upper left",
                  handlelength=1.5, labelspacing=0.3)
    else:
        ax.set_xlabel(""); ax.set_ylabel(""); ax.set_title("")


print("\nGenerating 4-panel figures...")

for chi_tag, sys_kde in [("chi1", system_kde_chi1), ("chi2", system_kde_chi2)]:
    greek = "χ1" if chi_tag == "chi1" else "χ2"

    # ── labeled ──────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 11),
                             sharex=True, sharey=True, constrained_layout=True)
    for letter, (r, c), (_, panel_info) in zip(PANEL_LETTERS, PANEL_POSITIONS, PANEL_ORDER):
        ax = axes[r, c]
        _draw_panel(ax, panel_info, sys_kde, labeled=True, lw=3, ticksize=12, fontsize=13)
        ax.text(0.03, 0.97, letter, transform=ax.transAxes,
                fontsize=16, fontweight="bold", va="top", ha="left")
    for ax in axes[0, :]:
        ax.set_xlabel("")
    for ax in axes[:, 1]:
        ax.set_ylabel("")
    fig.suptitle(f"{res_name}{target_resid} {greek} — 4-Panel (selective)",
                 fontsize=15, fontweight="bold")
    out = os.path.join(figures_dir, f"{job_label}_sel_{chi_tag}_4panel_labeled.png")
    plt.savefig(out, dpi=300, bbox_inches="tight"); plt.close(fig)
    print(f"  ✅ Saved: {out}")

    # ── bare ─────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 11),
                             sharex=True, sharey=True, constrained_layout=True)
    for (r, c), (_, panel_info) in zip(PANEL_POSITIONS, PANEL_ORDER):
        _draw_panel(axes[r, c], panel_info, sys_kde, labeled=False, lw=5, ticksize=18)
    out = os.path.join(figures_dir, f"{job_label}_sel_{chi_tag}_4panel_bare.png")
    plt.savefig(out, dpi=300, bbox_inches="tight"); plt.close(fig)
    print(f"  ✅ Saved: {out}")


# ═══════════════════════════════════════════════════════════════
# PLOT 4 — Manuscript: individual bare panels (figures/Manuscript/)
#   Naming: chi1_panel_A.png … chi2_panel_D.png
#   Style : no title, no labels, no legend; thick lines; bold ticks
# ═══════════════════════════════════════════════════════════════
print("\nGenerating Manuscript individual panels...")

manuscript_panel_configs = [
    ("A", ["system_1"]),
    ("B", ["system_2"]),
    ("C", ["system_3"]),
    ("D", ["system_1", "system_2", "system_3"]),
]

for chi_tag, sys_kde in [("chi1", system_kde_chi1), ("chi2", system_kde_chi2)]:
    for panel_label, systems in manuscript_panel_configs:
        fig, ax = plt.subplots(figsize=(5, 4))

        for sys in systems:
            if sys not in sys_kde:
                continue
            ax.plot(x_eval, sys_kde[sys],
                    color=get_system_color(sys),
                    linestyle=get_system_linestyle(sys),
                    linewidth=5)

        ax.set_xlim(-180, 180)
        ax.set_ylim(0, global_max_density)
        ax.set_xticks([-180, -120, -60, 0, 60, 120, 180])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title("")
        if ax.get_legend():
            ax.get_legend().remove()
        ax.tick_params(axis='both', which='both', labelsize=16, length=6, width=1.5)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontweight('bold')
        ax.grid(False)

        plt.tight_layout()
        out = os.path.join(manuscript_dir, f"{chi_tag}_panel_{panel_label}.png")
        plt.savefig(out, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  ✅ Saved: {out}")


# ═══════════════════════════════════════════════════════════════
# PLOT 5 — Per-system KDE + Time Evolution
# ═══════════════════════════════════════════════════════════════
print("\nGenerating per-system plots...")
all_sys_keys = set(system_chi1.keys()) | set(system_chi2.keys())
for sys_key in sorted(all_sys_keys):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f"{res_name}{target_resid} Dihedrals: {sys_key} (selective)",
                 fontsize=16, fontweight="bold")

    for i, (sys_trajs, chi_label) in enumerate([
        (system_trajs_chi1, "Chi1"), (system_trajs_chi2, "Chi2")
    ]):
        ax = axes[0, i]
        for traj_name, angles in sorted(sys_trajs.get(sys_key, {}).items()):
            if len(angles) >= 2:
                ax.plot(x_eval, circular_kde(np.array(angles), x_eval),
                        label=traj_name, alpha=0.7, linewidth=2,
                        color=system_colors.get(sys_key, "gray"))
        _style_kde_ax(ax, title=f"{chi_label} KDE", fontsize=14, ticksize=12)
        ax.legend(fontsize=8, loc="upper left", ncol=2)

    for i, (sys_trajs, sys_times, chi_label) in enumerate([
        (system_trajs_chi1, system_trajs_time1, "Chi1"),
        (system_trajs_chi2, system_trajs_time2, "Chi2"),
    ]):
        ax = axes[1, i]
        for traj_name, angles in sorted(sys_trajs.get(sys_key, {}).items()):
            t = (system_trajs_time1 if chi_label == "Chi1" else system_trajs_time2) \
                .get(sys_key, {}).get(traj_name, np.arange(len(angles)))
            ax.plot(t, angles, label=traj_name, alpha=0.6, linewidth=1,
                    color=system_colors.get(sys_key, "gray"))
        ax.set_title(f"{chi_label} Time Evolution", fontsize=14, fontweight="bold")
        ax.set_xlabel("Time (ns)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Angle (°)", fontsize=12, fontweight="bold")
        ax.set_ylim(-180, 180)
        ax.set_yticks([-180, -90, 0, 90, 180])
        ax.legend(fontsize=8, loc="upper right", ncol=2)
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    out = os.path.join(figures_dir, f"{job_label}_sel_{sys_key}_analysis.png")
    plt.savefig(out, dpi=300, bbox_inches="tight"); plt.close(fig)
    print(f"  ✓ Saved: {out}")


# ═══════════════════════════════════════════════════════════════
# SUMMARY STATISTICS
# ═══════════════════════════════════════════════════════════════
print(f"\n{'='*60}\nSUMMARY STATISTICS — {res_name}{target_resid} (selective)\n{'='*60}")
for sys_key in sorted(set(list(system_chi1.keys()) + list(system_chi2.keys()))):
    print(f"\n{sys_key}:")
    for chi_label, sys_data in [("Chi1", system_chi1), ("Chi2", system_chi2)]:
        if sys_key in sys_data and sys_data[sys_key]:
            a = np.array(sys_data[sys_key])
            print(f"  {chi_label}: mean={np.mean(a):.1f}°  median={np.median(a):.1f}°  "
                  f"std={np.std(a):.1f}°  n={len(a)}")
        else:
            print(f"  {chi_label}: N/A")
