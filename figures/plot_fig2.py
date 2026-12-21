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
DATA = ROOT / "data/fig_packets/fig2_depth_profiles.csv"
OUT = ROOT / "output/figures"
OUT.mkdir(parents=True, exist_ok=True)

df = read_packet(DATA)

C_OBS = "#243442"
C_V3  = "#C0392B"
C_CAT = "#2E75B6"
C_BAND = "#F2B5B0"
C_SHADE = "#FCE8E6"
C_GRID = "#E9EDF1"

fig = plt.figure(figsize=(10.8, 7.2), facecolor="white")
gs = gridspec.GridSpec(
    2, 3,
    width_ratios=[0.88, 1.06, 1.06],
    height_ratios=[1.0, 1.0],
    wspace=0.27, hspace=0.31,
    left=0.068, right=0.985, top=0.905, bottom=0.078
)

def smooth_med(s, w=5):
    return s.rolling(w, center=True, min_periods=1).median()

# ---- Panel a: Full-well vertical log (FORGE 16B) ----
ax_a = fig.add_subplot(gs[:, 0])
d16 = df[df["well"] == "16B"].sort_values("depth_m").reset_index(drop=True)

obs_full = smooth_med(d16["rop_mph"], 21)
cat_full = smooth_med(d16["CatBoost_mean_mph"], 21)
v3_full  = smooth_med(d16["phys_mean_mph"], 21)

ax_a.axhspan(800,  900,  color=C_SHADE, alpha=0.85, lw=0, zorder=0)
ax_a.axhspan(2800, 2900, color=C_SHADE, alpha=0.85, lw=0, zorder=0)
ax_a.text(266, 850,  "b", fontsize=9.0, fontweight="bold", color=C_V3, va="center", ha="right")
ax_a.text(266, 2850, "c", fontsize=9.0, fontweight="bold", color=C_V3, va="center", ha="right")

h_obs, = ax_a.plot(obs_full, d16["depth_m"], color=C_OBS, lw=0.95, alpha=0.84, zorder=3)
h_cat, = ax_a.plot(cat_full, d16["depth_m"], color=C_CAT, lw=0.88, alpha=0.78, zorder=4)
h_v3,  = ax_a.plot(v3_full,  d16["depth_m"], color=C_V3,  lw=1.22, alpha=0.96, zorder=5)

ax_a.set_ylim(d16["depth_m"].max() + 30, 0)
ax_a.set_xlim(0, 275)
ax_a.set_xticks([0, 90, 180, 270])
ax_a.set_xlabel("ROP (m/h)", fontsize=9.2, labelpad=3)
ax_a.set_ylabel("Measured depth (m)", fontsize=9.2, labelpad=3)
ax_a.set_title("a  FORGE 16B full-well", fontsize=9.8, fontweight="bold", loc="left", pad=6)
ax_a.grid(True, color=C_GRID, lw=0.5, alpha=0.85)
ax_a.spines["top"].set_visible(False)
ax_a.spines["right"].set_visible(False)

# ---- Panels b, c, d, e: FOUR clean vertical zoom well-log tracks (Pei Fig. 7 exact style) ----
zoom_tracks = [
    (gs[0, 1], "16B",   1, "b  FORGE 16B (800–900 m)",    (0, 118), [0, 35, 70, 105]),
    (gs[0, 2], "16B",   3, "c  FORGE 16B (2800–2900 m)",  (0, 115), [0, 35, 70, 105]),
    (gs[1, 1], "well1", 3, "d  MSEEL W1 (4000–4100 m)",   (0, 88),  [0, 25, 50, 75]),
    (gs[1, 2], "well2", 2, "e  MSEEL W2 (3100–3200 m)",   (0, 85),  [0, 25, 50, 75]),
]

for spec, well, zid, title, xlims, xticks in zoom_tracks:
    ax = fig.add_subplot(spec)
    sub = df[(df["well"] == well) & (df["zoom_id"] == zid)].sort_values("depth_m").reset_index(drop=True)
    y = sub["depth_m"].values
    obs = sub["rop_mph"] if well.startswith("well") else smooth_med(sub["rop_mph"], 5)
    cat = smooth_med(sub["CatBoost_mean_mph"], 5)
    v3  = smooth_med(sub["phys_mean_mph"], 5)
    v3_sd = smooth_med(sub["phys_sd_mph"], 5)
    mae_v3 = sub["display_mae_mph"].iat[0] if well.startswith("well") else np.mean(np.abs(sub["phys_mean_mph"] - sub["rop_mph"]))

    ax.fill_betweenx(y, np.clip(v3 - v3_sd, 0, None), v3 + v3_sd, color=C_BAND, alpha=0.22, lw=0, zorder=1)
    ax.plot(obs, y, color=C_OBS, lw=1.22, alpha=0.86, zorder=3)
    ax.plot(cat, y, color=C_CAT, lw=1.02, alpha=0.80, zorder=4)
    ax.plot(v3,  y, color=C_V3,  lw=1.52, alpha=0.98, zorder=5)

    ax.set_ylim(y.max(), y.min())
    ax.set_xlim(*xlims)
    ax.set_xticks(xticks)
    ax.set_xlabel("ROP (m/h)", fontsize=9.0, labelpad=3)
    ax.set_ylabel("Measured depth (m)", fontsize=8.8, labelpad=2)
    ax.set_title(title, fontsize=9.6, fontweight="bold", loc="left", pad=6)
    ax.grid(True, color=C_GRID, lw=0.5, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    bx, bha = (0.04, "left") if well in ("well1", "well2") else (0.96, "right")
    ax.text(
        bx, 0.05, f"V3 MAE = {mae_v3:.1f}",
        transform=ax.transAxes, ha=bha, va="bottom",
        fontsize=7.8, fontweight="bold", color=C_V3,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#E8C2BF", lw=0.6, alpha=0.92)
    )

fig.legend(
    [h_obs, h_v3, Patch(facecolor=C_BAND, alpha=0.35, edgecolor="none"), h_cat],
    ["Observed ROP", "PhysDrill-v3 (Ours)", "PhysDrill-v3 ± 1 SD", "CatBoost (Tree baseline)"],
    loc="upper center", bbox_to_anchor=(0.53, 0.978),
    ncol=4, frameon=False, fontsize=9.2, handlelength=2.1, columnspacing=1.6
)

normalize_fonts(fig)
save_normalized(
    fig,
    OUT / "fig2_cross_well_rop_profile.png",
    dpi=300,
    also_pdf=True,
    allow_caption_text=True
)
print("Saved V8 Fig. 2 successfully.")
