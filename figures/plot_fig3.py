import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, LightSource
from scipy.ndimage import zoom
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from figure_standards import read_packet, apply_sci_style, normalize_fonts, save_normalized

apply_sci_style()

ROOT = Path(__file__).resolve().parents[1]
RS_PATH = ROOT / "data/fig_packets/response_surface_2d.csv"
OUT = ROOT / "output/figures"
OUT.mkdir(parents=True, exist_ok=True)

rs = read_packet(RS_PATH)

# OriginPro / Pei et al. (2026) Fig. 8 & Fig. 13 jewel-toned spectral colormap
ORIGIN_CMAP = LinearSegmentedColormap.from_list(
    "origin_pei_spectral",
    [
        "#1B2A6B",
        "#1E5AA8",
        "#18A0C6",
        "#2DBE7E",
        "#B8DC3E",
        "#F9C62D",
        "#EE6B26",
        "#B8162B",
    ],
    N=256
)

# Full physical WOB-RPM domain on FORGE 16B (2850.1 m, fixed torque) so PhysDrill-v3 shows its
# FULL dramatic curved 3D rock-breaking relief (threshold climb + multiplicative WOB*RPM synergy peak!)
sub_rs = rs[
    (rs["well"] == "16B")
    & (rs["zoom_id"] == 3)
    & (rs["torque_mode"] == "fixed")
].copy()

fig = plt.figure(figsize=(11.8, 7.3), facecolor="white")
outer = gridspec.GridSpec(
    2, 1, height_ratios=[1.20, 0.98], hspace=0.28,
    left=0.055, right=0.955, top=0.942, bottom=0.075
)

gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.18)
gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.28)

ls = LightSource(azdeg=312, altdeg=46)

panel_specs = [
    # (model, value_col, top_title, bot_title, zlabel, vmin, vmax, c_levels, ticks, fmt, azim)
    ("PhysDrill-v3",           "rop_mean_mph", "a  PhysDrill-v3 ROP (3D)",      "d  PhysDrill-v3 ROP (2D)",      "ROP (m/h)",   8.0,  82.0, [18, 30, 42, 54, 66, 76],   [10, 25, 40, 55, 70, 80],    "%.0f", -132),
    ("PhysDrill-v3",           "bmse_mpa",     "b  PhysDrill-v3 BMSE (3D)",     "e  PhysDrill-v3 BMSE (2D)",     "BMSE (MPa)", 20.0, 680.0, [100, 200, 300, 400, 520],  [50, 200, 350, 500, 650],    "%.0f",  42),
    ("Unconstrained-Sequence", "rop_mean_mph", "c  Unconstrained-Seq ROP (3D)", "f  Unconstrained-Seq ROP (2D)", "ROP (m/h)",  25.0, 102.0, [35, 50, 65, 80, 92],       [30, 50, 70, 90, 100],       "%.0f", -132),
]

for idx, (mkey, vcol, t_top, t_bot, zlbl, vmin, vmax, c_levels, cticks, cfmt, azim) in enumerate(panel_specs):
    m = sub_rs[sub_rs["model"] == mkey]
    piv = m.pivot(index="rpm", columns="wob_kn", values=vcol)
    w_raw, r_raw = piv.columns.values, piv.index.values
    W_grid, R_grid = np.meshgrid(w_raw, r_raw)

    W_hi = zoom(W_grid, 3, order=1)
    R_hi = zoom(R_grid, 3, order=1)
    Z_hi = np.clip(zoom(piv.values, 3, order=3), vmin, vmax)

    # ---- Top Row: Studio-Lit Dramatic Curved 3D Surface ----
    ax3 = fig.add_subplot(gs_top[0, idx], projection="3d")
    rgb = ls.shade(Z_hi, cmap=ORIGIN_CMAP, vert_exag=0.28, blend_mode="soft", vmin=vmin, vmax=vmax)
    ax3.plot_surface(
        W_hi, R_hi, Z_hi,
        facecolors=rgb, rstride=1, cstride=1,
        linewidth=0, antialiased=True, shade=False
    )
    ax3.contour(
        W_hi, R_hi, Z_hi + (vmax - vmin)*0.008,
        levels=c_levels, colors="#141C24", linewidths=0.55, alpha=0.56
    )

    z_floor = vmin - (vmax - vmin) * 0.14
    ax3.contourf(
        W_hi, R_hi, Z_hi,
        zdir="z", offset=z_floor, levels=26,
        cmap=ORIGIN_CMAP, vmin=vmin, vmax=vmax, alpha=0.60
    )

    ax3.set_xlim(w_raw.min(), w_raw.max())
    ax3.set_ylim(r_raw.min(), r_raw.max())
    ax3.set_zlim(z_floor, vmax * 1.04)
    ax3.set_xticks([0, 90, 180, 270])
    ax3.set_yticks([0, 35, 70, 100])
    ax3.set_xlabel("WOB (kN)", fontsize=8.2, labelpad=3)
    ax3.set_ylabel("RPM (r/min)", fontsize=8.2, labelpad=3)
    ax3.set_zlabel(zlbl, fontsize=8.2, labelpad=3)
    ax3.tick_params(labelsize=7.3, pad=1)
    ax3.view_init(elev=27, azim=azim)

    for axis in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("#C9D2DC")
        axis._axinfo["grid"]["color"] = "#E4E9EE"
        axis._axinfo["grid"]["linewidth"] = 0.45

    ax3.set_title(t_top, fontsize=9.8, fontweight="bold", loc="center", pad=2)

    # ---- Bottom Row: Matching Razor-Sharp 2D High-Contrast Contour Map ----
    ax2 = fig.add_subplot(gs_bot[0, idx])
    levels_2d = np.linspace(vmin, vmax, 38)
    cf = ax2.contourf(W_hi, R_hi, Z_hi, levels=levels_2d, cmap=ORIGIN_CMAP, extend="both")
    cs = ax2.contour(W_hi, R_hi, Z_hi, levels=c_levels, colors="#141C24", linewidths=0.55, alpha=0.68)
    ax2.clabel(cs, fmt=cfmt, fontsize=7.0, inline=True, inline_spacing=3)

    ax2.set_xlim(w_raw.min(), w_raw.max())
    ax2.set_ylim(r_raw.min(), r_raw.max())
    ax2.set_xticks([0, 90, 180, 270])
    ax2.set_yticks([0, 30, 60, 90])
    ax2.set_xlabel("WOB (kN)", fontsize=8.8, labelpad=2)
    ax2.set_ylabel("RPM (r/min)" if idx == 0 else "", fontsize=8.8, labelpad=2)
    ax2.set_title(t_bot, fontsize=9.6, fontweight="bold", loc="center", pad=6)
    for sp in ["top", "right"]:
        ax2.spines[sp].set_color("#9EAAB6")
        ax2.spines[sp].set_linewidth(0.7)

    cbar = fig.colorbar(cf, ax=ax2, fraction=0.048, pad=0.03, ticks=cticks)
    cbar.set_label(zlbl, fontsize=8.0, labelpad=2)
    cbar.ax.tick_params(labelsize=7.4)

normalize_fonts(fig)
save_normalized(
    fig,
    OUT / "fig3_physics_response_pdp.png",
    dpi=300,
    also_pdf=True,
    allow_caption_text=True
)
print("Saved V8 Fig. 3 successfully.")
