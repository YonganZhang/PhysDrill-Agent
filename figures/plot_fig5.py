import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

from figure_standards import read_packet, apply_sci_style, normalize_fonts, save_normalized

apply_sci_style()

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/fig_packets/fig5_vertical_tracks.csv"
OUT = ROOT / "output/figures"
OUT.mkdir(parents=True, exist_ok=True)

df = read_packet(DATA)

C_FIELD = "#8B9AA8"
C_FULL = "#C0392B"
C_STATIC = "#2E75B6"
C_UNCON = "#7C6896"
C_SHADE = "#FCE8E6"
C_GRID = "#EAEDF0"

fig = plt.figure(figsize=(6.4, 8.8), facecolor="white")
outer = gridspec.GridSpec(
    2, 1, height_ratios=[1.0, 1.0], hspace=0.29,
    left=0.115, right=0.975, top=0.905, bottom=0.055
)

well_rows = [
    ("16B",   "a  FORGE 16B", (0, 3400)),
    ("well1", "b  MSEEL W1",  (1950, 4420)),
]

tracks = [
    ("wob_kn",    "WOB\n(kN)"),
    ("rpm",       "RPM\n(r/min)"),
    ("rop_mph",   "ROP\n(m/h)"),
    ("log_bmse",  "log10(BMSE)\n(MPa)"),
]

def smooth(s, w=13):
    return s.rolling(w, center=True, min_periods=1).mean()

def shade_accepted_runs(ax, depths, mask):
    in_run = False
    start_d = None
    for d, m in zip(depths, mask):
        if m and not in_run:
            in_run = True
            start_d = d
        elif not m and in_run:
            in_run = False
            ax.axhspan(start_d, d, color=C_SHADE, alpha=0.55, lw=0, zorder=0)
    if in_run:
        ax.axhspan(start_d, depths[-1], color=C_SHADE, alpha=0.55, lw=0, zorder=0)

legend_handles = {}

for ridx, (well, row_title, ylims) in enumerate(well_rows):
    gs_row = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[ridx], wspace=0.14)
    sub_w = df[df["well"] == well].copy()
    sub_w["log_bmse"] = np.log10(np.clip(sub_w["bmse_mpa"].values, 1.0, None))

    pf_full = sub_w[sub_w["policy"] == "full"].sort_values("depth_m")
    acc_depths = pf_full["depth_m"].values
    acc_mask = pf_full["recommended"].astype(bool).values

    for tidx, (col, xlabel) in enumerate(tracks):
        ax = fig.add_subplot(gs_row[0, tidx])
        shade_accepted_runs(ax, acc_depths, acc_mask)

        for pkey, plbl, pcol, lw, alpha, zo in [
            ("sequence_unconstrained", "Unconstrained-Seq",      C_UNCON,  0.72, 0.55, 2),
            ("static_grid",            "Static Grid",            C_STATIC, 0.80, 0.68, 3),
            ("field",                  "Field Actual",           C_FIELD,  1.15, 0.85, 4),
            ("full",                   "PhysDrill-Agent (Full)", C_FULL,   1.12, 0.96, 5),
        ]:
            g = sub_w[sub_w["policy"] == pkey].sort_values("depth_m")
            vals = g[col] if well.startswith("well") else smooth(g[col], 13)
            h, = ax.plot(vals, g["depth_m"], color=pcol, lw=lw, alpha=alpha, zorder=zo)
            if ridx == 0 and tidx == 0:
                legend_handles[plbl] = h

        ax.set_ylim(ylims[1], ylims[0])
        ax.grid(True, color=C_GRID, lw=0.45, alpha=0.85)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.tick_params(axis="y", labelsize=8.0)

        if col == "wob_kn":
            ax.set_xlim(0, 355 if well == "16B" else 225)
            ax.set_xticks([0, 170, 340] if well == "16B" else [0, 100, 200])
        elif col == "rpm":
            ax.set_xlim(0, 138 if well == "16B" else 115)
            ax.set_xticks([0, 60, 120] if well == "16B" else [0, 50, 100])
        elif col == "rop_mph":
            ax.set_xlim(0, 215 if well == "16B" else 98)
            ax.set_xticks([0, 100, 200] if well == "16B" else [0, 45, 90])
        elif col == "log_bmse":
            ax.set_xlim(1.3, 3.6 if well == "16B" else 3.3)
            ax.set_xticks([1.5, 2.5, 3.5] if well == "16B" else [1.5, 2.3, 3.1])

        ax.set_xlabel(xlabel, fontsize=8.2, labelpad=2)
        if tidx == 0:
            ax.set_ylabel("Measured depth (m)", fontsize=8.6, labelpad=3)
            ax.set_title(row_title, fontsize=9.1, fontweight="bold", loc="left", pad=6)
        else:
            ax.tick_params(labelleft=False)

handles_all = [
    legend_handles["Field Actual"],
    legend_handles["PhysDrill-Agent (Full)"],
    legend_handles["Static Grid"],
    legend_handles["Unconstrained-Seq"],
    Patch(facecolor=C_SHADE, alpha=0.75, edgecolor="none"),
]
labels_all = [
    "Field Actual",
    "PhysDrill-Agent (Full)",
    "Static Grid",
    "Unconstrained-Seq",
    "Accepted interval",
]
fig.legend(
    handles_all, labels_all,
    loc="upper center", bbox_to_anchor=(0.535, 0.978),
    ncol=3, frameon=False, fontsize=8.3, handlelength=1.8, columnspacing=1.2
)

normalize_fonts(fig)
save_normalized(
    fig,
    OUT / "fig5_vertical_optimization_tracks.png",
    dpi=300,
    also_pdf=True,
    allow_caption_text=True
)
print("Saved V8 Fig. 5 successfully.")
