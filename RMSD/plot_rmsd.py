#!/usr/bin/env python3
"""
Purpose: Create smoothed time-series and publication panels from RMSD pickle files.
Usage: set the paths and panel dictionaries below, then run python plot_rmsd.py
"""

import os, re, pickle
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy.signal import savgol_filter
from collections import defaultdict

matplotlib.rcParams.update({
    "font.family":      "Arial",
    "font.size":        9,
    "axes.linewidth":   0.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.direction":  "in",
    "ytick.direction":  "in",
    "xtick.top":        True,
    "ytick.right":      True,
    "pdf.fonttype":     42,   # embeds fonts for journals
    "svg.fonttype":     "none",
})

# ── paths ──────────────────────────────────────────────────────────
analysis_dir  = "/path/to/analysis/rmsd"
all_analysis_dir = os.path.join(analysis_dir, "ALL_analysis")
out_dir       = os.path.join(all_analysis_dir, "receptor", "Manuscript")
os.makedirs(out_dir, exist_ok=True)

# ── processing flags (match your original script) ──────────────────
USE_SMOOTHING      = True
SMOOTHING_WINDOW   = 31
SMOOTHING_POLY     = 3
SKIP_LAST_FRAME    = True

# Downsample standard `prod` trajectories to match prod_r* frame density.
# prod saves every 50000 steps, prod_r every 500000 → ratio = 10.
# Set to 1 to disable.
PROD_DOWNSAMPLE = 10

# ── simulation parameters (copied from original) ───────────────────
DEFAULT_DT             = 0.002
DEFAULT_NSTXOUT_PROD   = 50000
DEFAULT_NSTXOUT_PROD_R = 500000
EQUIL_NSTXOUT          = 5000
DT_EQUIL_123           = 0.001
DT_EQUIL_4PLUS         = 0.002
TIME_PF_EQUIL_123      = (DT_EQUIL_123   * EQUIL_NSTXOUT) / 1000.0
TIME_PF_EQUIL_4PLUS    = (DT_EQUIL_4PLUS * EQUIL_NSTXOUT) / 1000.0
EQUIL_FRAMES_PER_STEP  = 1000

SYSTEM_METADATA = {
    "system_1": {"dt_prod": 0.001, "dt_prod_r": 0.002, "sf_prod": 50000, "sf_prod_r": 500000, "equil_stages": 9},
    "system_2": {"dt_prod": 0.002, "dt_prod_r": 0.002, "sf_prod": 50000, "sf_prod_r": 500000, "equil_stages": 9},
    "system_3": {"dt_prod": 0.002, "dt_prod_r": 0.002, "sf_prod": 50000, "sf_prod_r": 500000, "equil_stages": 9},
}

EQUIL_DATA = {
    "system_1": (9009, 75.0),
    "system_2": (9009, 75.0),
    "system_3": (9009, 75.0),
}

PKL_ALIAS_MAP = {}

# ── colour scheme ───────────────────────────────────────────────────
# example-group base colours (match distance-script group colors):
#   group 1   → grey        #999999
#   group 2    → blue        #0072B2
#   group 3    → orange-red  #D55E00
# replicate_palette() tints each base colour for individual replicates.
_GREY   = "#999999"   # group 1
_BLUE   = "#0072B2"   # group 2
_ORANGE = "#D55E00"   # group 3

SYSTEM_COLOR = {
    "system_1": _GREY,
    "system_2": _BLUE,
    "system_3": _ORANGE,
}

def tint(hex_color, factor):
    """Blend hex_color toward white by factor (0=original, 1=white)."""
    c = matplotlib.colors.to_rgb(hex_color)
    return tuple(v + (1 - v) * factor for v in c)

def replicate_palette(sys_name, n):
    """Return n colours for replicates: darkest → lightest, all readable."""
    base = SYSTEM_COLOR.get(sys_name, "#333333")
    # tint factors spread from 0.0 to 0.55 so even the lightest stays visible
    if n == 1:
        return [base]
    factors = [i * 0.55 / (n - 1) for i in range(n)]
    return [tint(base, f) for f in factors]



REPLICATE_FILTER = {
    "system_1": "all",
    "system_2": "all",
    "system_3": ["prod", "prod_r1", "prod_r2"],
}

def active(sys_name):
    """Return True if this system should be plotted."""
    return sys_name in REPLICATE_FILTER

def replicate_allowed(sys_name, group_key):
    """
    Return True if this replicate group should be plotted.
    group_key is the make_group_key() result, e.g. 'system_3_prod_r4'.
    Matching is done on the suffix after the system name prefix.
    """
    rule = REPLICATE_FILTER.get(sys_name, False)
    if not rule:
        return False
    if rule == "all":
        return True
    # Extract the suffix portion: everything after "<sys_name>_"
    prefix = sys_name + "_"
    suffix = group_key[len(prefix):] if group_key.startswith(prefix) else group_key
    # Also accept bare group key containing the token anywhere (fallback)
    return any(tok in suffix or tok in group_key for tok in rule)

# ── panel layout (filter by SYSTEMS_ACTIVE at plot time) ───────────
PANELS = [
    ("A", "System 1", ["system_1"]),
    ("B", "System 2", ["system_2"]),
    ("C", "System 3", ["system_3"]),
    ("D", "All example systems", ["system_1", "system_2", "system_3"]),
]

# ── short display labels for legend ────────────────────────────────
DISPLAY_LABEL = {
    "system_1": "System 1",
    "system_2": "System 2",
    "system_3": "System 3",
}

# ======================================================================
# HELPER FUNCTIONS  (identical logic to original script)
# ======================================================================
def smooth_data(data, window=31, poly=3):
    arr = np.array(data)
    if len(arr) < window:
        if len(arr) > 5:
            w = min(len(arr) - (len(arr) % 2) - 1, window)
            if w > 3:
                return savgol_filter(arr, w, min(poly, w - 1))
        return arr
    try:
        return savgol_filter(arr, window, poly)
    except Exception as e:
        print(f"  Smoothing warning: {e}")
        return arr


def extract_system_name(lbl):
    label = os.path.basename(lbl).replace(".dcd", "")
    alias = PKL_ALIAS_MAP
    for a, full in alias.items():
        if label.startswith(a):
            return full
    known = sorted(["system_1", "system_2", "system_3"], key=len, reverse=True)
    for s in known:
        if label.startswith(s):
            return s
    parts = label.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 and parts[0] == "d1" else parts[0]


def get_equil_frame_count(sys_name):
    if sys_name in EQUIL_DATA:
        return EQUIL_DATA[sys_name]
    meta  = SYSTEM_METADATA.get(sys_name, {})
    n     = meta.get("equil_stages", 9)
    f123  = min(n, 3) * 1000
    f4p   = max(n - 3, 0) * 1000
    return f123 + f4p, f123 * 0.005 + f4p * 0.01


def build_equil_axis(n_frames):
    """Return equilibration times ending immediately before production t=0."""
    times, t = [], 0.0
    for f in range(n_frames):
        step = (f // EQUIL_FRAMES_PER_STEP) + 1
        dt   = TIME_PF_EQUIL_123 if step <= 3 else TIME_PF_EQUIL_4PLUS
        times.append(t)
        t += dt

    axis = np.array(times)
    if len(axis) == 0:
        return axis

    # Put every equilibration frame at t < 0.  The next frame (the first
    # production frame) is therefore exactly t = 0 ns.  Deriving the shift
    # from the actual frame count also handles systems whose equilibration
    # trajectory length differs from the nominal metadata.
    last_step = (TIME_PF_EQUIL_123
                 if n_frames <= 3 * EQUIL_FRAMES_PER_STEP
                 else TIME_PF_EQUIL_4PLUS)
    return axis - (axis[-1] + last_step)


def time_per_frame_ns(lbl, sys_name):
    meta = SYSTEM_METADATA.get(sys_name, {})
    if "prod_r" in lbl:
        return (meta.get("dt_prod_r", DEFAULT_DT) *
                meta.get("sf_prod_r", DEFAULT_NSTXOUT_PROD_R)) / 1000.0
    return (meta.get("dt_prod", DEFAULT_DT) *
            meta.get("sf_prod",  DEFAULT_NSTXOUT_PROD)) / 1000.0


def calculate_time_axis(lbl, num_frames, is_first=False, has_prepended=False):
    sys_name        = extract_system_name(lbl)
    tpf             = time_per_frame_ns(lbl, sys_name)
    equil_f, _      = get_equil_frame_count(sys_name)

    if "_equil" in lbl and not has_prepended:
        return build_equil_axis(num_frames)

    m = re.search(r"_e(\d+)_(\d+)", lbl)
    if m or has_prepended:
        if has_prepended:
            prod_f = num_frames - equil_f
            if prod_f < 0:
                return build_equil_axis(num_frames)
            eq_ax   = build_equil_axis(equil_f)
            start_ns = float(m.group(1)) if m else 0.0
            prod_ax = start_ns + np.arange(prod_f) * tpf
            return np.concatenate([eq_ax, prod_ax])
        start_ns = float(m.group(1))
        end_ns   = float(m.group(2))
        exp_prod = max(1, round((end_ns - start_ns) / tpf))
        if num_frames > exp_prod + 100:
            eq_ax   = build_equil_axis(num_frames - exp_prod)
            prod_ax = start_ns + np.arange(exp_prod) * tpf
            if len(eq_ax) + len(prod_ax) != num_frames:
                prod_ax = start_ns + np.arange(num_frames - len(eq_ax)) * tpf
            return np.concatenate([eq_ax, prod_ax])
        return start_ns + np.arange(num_frames) * tpf

    if "_equil" not in lbl and num_frames > equil_f + 100 and is_first:
        eq_ax   = build_equil_axis(equil_f)
        prod_ax = np.arange(num_frames - equil_f) * tpf
        return np.concatenate([eq_ax, prod_ax])
    return np.arange(num_frames) * tpf


def make_group_key(lbl):
    key = re.sub(r"_e\d+_\d+.*", "", lbl)
    if key == lbl:
        key = re.sub(r"_e\d+.*", "", lbl)
    return re.sub(r"_prod$", "", key)


# ======================================================================
# LOAD PICKLE FILES
# ======================================================================
pkl_files = [
    os.path.join(analysis_dir, f)
    for f in os.listdir(analysis_dir)
    if f.startswith("RMSDs_") and f.endswith("_aligned_by_receptor.pkl")
]
if not pkl_files:
    raise FileNotFoundError("No RMSD pkl files found in " + analysis_dir)

print(f"Found {len(pkl_files)} pkl files.")

# Print selection summary so you can sanity-check before the plot renders
print("\n── Replicate selection ─────────────────────────────────────")
for sn, rule in REPLICATE_FILTER.items():
    tag = "ALL" if rule == "all" else ", ".join(rule)
    print(f"  {sn:<22} → {tag}")
print("────────────────────────────────────────────────────────────\n")

raw_receptor = {}   # traj_label → rmsd array

for pkl_path in pkl_files:
    base     = os.path.basename(pkl_path)
    raw_name = base.replace("RMSDs_", "").replace("_aligned_by_receptor.pkl", "")
    sys_name = PKL_ALIAS_MAP.get(raw_name, raw_name)

    with open(pkl_path, "rb") as fh:
        data = pickle.load(fh)

    rec_data = data.get("receptor_RMSD", {})
    for traj_path, vals in rec_data.items():
        traj_name  = os.path.basename(traj_path)
        traj_label = traj_name if traj_name.startswith(sys_name) else f"{sys_name}_{traj_name}"
        if SKIP_LAST_FRAME and len(vals) > 1:
            vals = vals[:-1]
        if USE_SMOOTHING:
            vals = smooth_data(vals, SMOOTHING_WINDOW, SMOOTHING_POLY)
        raw_receptor[traj_label] = vals

# ── organise into sys → group → [(lbl, vals), …] ───────────────────
sys_traj      = defaultdict(lambda: defaultdict(list))
sys_equil_val = {}

for lbl, vals in raw_receptor.items():
    sn  = extract_system_name(lbl)
    gk  = make_group_key(lbl)
    sys_traj[sn][gk].append((lbl, vals))
    if "_equil" in lbl and "_e" not in lbl:
        sys_equil_val[sn] = vals

# merge any legacy -NG keys
for alias, target in PKL_ALIAS_MAP.items():
    if alias in sys_traj:
        sys_traj.setdefault(target, defaultdict(list)).update(sys_traj.pop(alias))
    if alias in sys_equil_val:
        sys_equil_val[target] = sys_equil_val.pop(alias)

# ======================================================================
# PLOTTING FUNCTION
# ======================================================================
def plot_panel(ax, systems):
    """Draw all replicates; return (min_t, max_t, max_r, legend_handles)."""
    min_t, max_t, max_r = 0.0, 0.0, 0.0
    legend_handles = []

    for sys_name in systems:
        if sys_name not in sys_traj:
            print(f"  ⚠  No data for {sys_name}")
            continue

        groups     = sys_traj[sys_name]
        prod_grps  = {k: v for k, v in groups.items() if "_equil" not in k}
        plot_grps  = prod_grps if prod_grps else groups
        equil_vals = sys_equil_val.get(sys_name)

        # filter to only selected replicates, then sort
        sorted_grps = sorted(
            [(gk, segs) for gk, segs in plot_grps.items()
             if replicate_allowed(sys_name, gk)],
            key=lambda x: x[0]
        )
        if not sorted_grps:
            print(f"  ⚠  {sys_name}: no replicates matched the filter — check suffix names")
            continue
        n_grps   = len(sorted_grps)
        palette  = replicate_palette(sys_name, n_grps)
        linestyle = "--" if sys_name.endswith("_alternate") else "-"

        # only first replicate goes in the legend (base colour)
        label_added = False

        for i, (grp_name, segments) in enumerate(sorted_grps):
            color = palette[i]
            # within a group, segments are ordered chronologically
            segments = sorted(segments, key=lambda x: x[0])

            for j, (lbl, vals) in enumerate(segments):
                n = len(vals)

                # decide whether equil needs prepending
                has_prepended = False
                if "_equil" not in lbl and equil_vals is not None:
                    m_t = re.search(r"_e(\d+)_(\d+)", lbl)
                    already = False
                    if m_t:
                        tpf = time_per_frame_ns(lbl, sys_name)
                        exp = max(1, round((float(m_t.group(2)) - float(m_t.group(1))) / tpf))
                        already = n > exp + 100
                    else:
                        ef, _ = get_equil_frame_count(sys_name)
                        already = n > ef + 100
                    if not already:
                        vals          = np.concatenate([equil_vals, vals])
                        n             = len(vals)
                        has_prepended = True

                t = calculate_time_axis(lbl, n, is_first=(j == 0),
                                        has_prepended=has_prepended)

                # ── downsample prod to match prod_r frame density ──
                if PROD_DOWNSAMPLE > 1 and "prod_r" not in lbl:
                    t    = t[::PROD_DOWNSAMPLE]
                    vals = vals[::PROD_DOWNSAMPLE]
                    # re-smooth after downsampling so noise level matches
                    # prod_r (which was smoothed at the sparser resolution)
                    vals = smooth_data(vals, SMOOTHING_WINDOW, SMOOTHING_POLY)

                lw    = 0.9
                alpha = 0.85
                leg   = DISPLAY_LABEL.get(sys_name, sys_name) if (not label_added and i == 0 and j == 0) else None

                ax.plot(t, vals, color=color, linewidth=lw, linestyle=linestyle,
                        alpha=alpha, rasterized=True, label=leg)

                if len(t)    > 0: min_t = min(min_t, np.nanmin(t))
                if len(t)    > 0: max_t = max(max_t, t[-1])
                if len(vals) > 0: max_r = max(max_r, np.nanmax(vals))

            if i == 0:
                label_added = True

        # custom legend patch (base colour, full opacity)
        legend_handles.append(
            Line2D([0], [0],
                   color=palette[0], linewidth=2.0, linestyle=linestyle,
                   label=DISPLAY_LABEL.get(sys_name, sys_name))
        )

    return min_t, max_t, max_r, legend_handles


# ======================================================================
# COMPUTE GLOBAL AXIS LIMITS (uniform across all panels)
# ======================================================================
_fig_tmp, _ax_tmp = plt.subplots()
_global_min_t = 0.0
_global_max_t = 0.0
_global_max_r = 0.0
for _, _, _systems in PANELS:
    _mint, _mt, _mr, _ = plot_panel(_ax_tmp, _systems)
    _global_min_t = min(_global_min_t, _mint)
    _global_max_t = max(_global_max_t, _mt)
    _global_max_r = max(_global_max_r, _mr)
plt.close(_fig_tmp)
GLOBAL_XLIM = (_global_min_t * 1.03, _global_max_t * 1.03)
GLOBAL_YLIM = (0, _global_max_r * 1.10) if _global_max_r > 0 else None
print(f"Global time x-limit: {GLOBAL_XLIM}")
print(f"Global RMSD y-limit: {GLOBAL_YLIM}")

# ======================================================================
# BUILD 2 × 2 FIGURE
# ======================================================================
fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 8),          # width × height in inches at 300 dpi → 3600 × 2400 px
    sharex=False, sharey=False,
    constrained_layout=False,
)
plt.subplots_adjust(
    left=0.07, right=0.97,
    top=0.93,  bottom=0.09,
    hspace=0.38, wspace=0.28,
)

panel_axes = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]

for ax, (panel_ltr, panel_title, systems) in zip(panel_axes, PANELS):
    min_t, max_t, max_r, handles = plot_panel(ax, systems)

    # ── axes cosmetics ────────────────────────────────────────────
    ax.set_xlim(*GLOBAL_XLIM)
    ax.axvspan(GLOBAL_XLIM[0], 0, color="0.92", alpha=0.45, zorder=0)
    ax.axvline(0, color="0.25", linewidth=1.0,
               linestyle=(0, (1, 2)), dash_capstyle="round", zorder=1)
    handles.append(mpatches.Patch(facecolor="0.92", edgecolor="0.75",
                                  label="Equilibration (t < 0 ns)"))
    if GLOBAL_YLIM:
        ax.set_ylim(*GLOBAL_YLIM)

    ax.set_xlabel("Time (ns)", fontsize=9, labelpad=3)
    ax.set_ylabel("Receptor RMSD (Å)", fontsize=9, labelpad=3)

    ax.tick_params(axis="both", which="major", labelsize=8, length=3.5)
    ax.tick_params(axis="both", which="minor", length=2.0)
    ax.minorticks_on()

    ax.grid(True, linestyle=":", linewidth=0.4, color="0.75", zorder=0)
    ax.set_axisbelow(True)

    # ── panel label (bold, upper-left inside) ─────────────────────
    ax.text(0.02, 0.97, panel_ltr + ".",
            transform=ax.transAxes,
            fontsize=11, fontweight="bold",
            va="top", ha="left")

    # ── subtitle inside panel (smaller, not bold) ─────────────────
    ax.set_title(panel_title, fontsize=8.5, pad=4, loc="center")

    # ── legend (inside, upper right, compact) ─────────────────────
    leg = ax.legend(
        handles=handles,
        loc="upper right",
        fontsize=7.5,
        frameon=True,
        framealpha=0.85,
        edgecolor="0.6",
        handlelength=1.4,
        handletextpad=0.5,
        labelspacing=0.3,
        borderpad=0.4,
    )
    leg.get_frame().set_linewidth(0.5)

# ── super-title ───────────────────────────────────────────────────
fig.suptitle("Receptor RMSD — RECEPTOR Systems", fontsize=11, fontweight="bold", y=0.99)

# ── save ──────────────────────────────────────────────────────────
# ── save combined figure (PNG only) ──────────────────────────────
out_combined = os.path.join(out_dir, "Receptor_RMSD_4panel_publication.png")
fig.savefig(out_combined, format="png", dpi=300, bbox_inches="tight")
print(f"Saved → {out_combined}")
plt.close(fig)

# ── save individual panels ────────────────────────────────────────
for ax, (panel_ltr, panel_title, systems) in zip(panel_axes, PANELS):
    fig_single, ax_single = plt.subplots(figsize=(6, 4))

    min_t, max_t, max_r, handles = plot_panel(ax_single, systems)

    ax_single.set_xlim(*GLOBAL_XLIM)
    ax_single.axvspan(GLOBAL_XLIM[0], 0, color="0.92", alpha=0.45, zorder=0)
    ax_single.axvline(0, color="0.25", linewidth=1.0,
                      linestyle=(0, (1, 2)), dash_capstyle="round", zorder=1)
    if GLOBAL_YLIM:
        ax_single.set_ylim(*GLOBAL_YLIM)

    ax_single.set_xlabel("")
    ax_single.set_ylabel("")
    ax_single.tick_params(axis="both", which="major", labelsize=18, length=6,
                          width=1.2, direction="out")
    ax_single.tick_params(axis="both", which="minor", length=3.5, width=0.8,
                          direction="out")
    ax_single.yaxis.set_major_locator(plt.MultipleLocator(0.5))
    ax_single.minorticks_on()
    ax_single.grid(True, linestyle=":", linewidth=0.4, color="0.75", zorder=0)
    ax_single.set_axisbelow(True)
    for lbl in ax_single.get_xticklabels() + ax_single.get_yticklabels():
        lbl.set_fontfamily("Times New Roman")
        lbl.set_fontweight("bold")
        lbl.set_fontsize(24)
    # no panel letter, no title, no legend

    out_single = os.path.join(out_dir, f"Panel_{panel_ltr}_Receptor_RMSD.png")
    fig_single.savefig(out_single, format="png", dpi=300, bbox_inches="tight")
    print(f"Saved → {out_single}")
    plt.close(fig_single)
