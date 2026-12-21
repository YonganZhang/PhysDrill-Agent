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
PACK = ROOT / "data/fig_packets"
OUT = ROOT / "output/figures"
OUT.mkdir(parents=True, exist_ok=True)

ca = read_packet(PACK / "candidate_anatomy.csv")
rs = read_packet(PACK / "response_surface_2d.csv")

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

C_OPT = "#C0292B"
C_DARK = "#162830"
C_ELIG = "#1E8E6E"
C_REJ = "#BCC6D0"
C_GRID = "#E9EDF1"

fig = plt.figure(figsize=(11.3, 7.6), facecolor="white")
gs = gridspec.GridSpec(
    2, 2,
    height_ratios=[1.14, 1.0],
    width_ratios=[1.0, 1.04],
    wspace=0.25, hspace=0.33,
    left=0.068, right=0.945, top=0.940, bottom=0.075
)

sub_w1 = ca[(ca["well"] == "well1") & (ca["accepted"] == True)].copy()
el = sub_w1[sub_w1["eligible"] == True]
rej = sub_w1[sub_w1["eligible"] == False]
sel = sub_w1[sub_w1["selected"] == True].iloc[0]

# ---- Panel a: 1:1 Pei Fig. 9a Safe Pareto Frontier (PhysDrill-v3, ZERO five-pointed stars!) ----
ax_a = fig.add_subplot(gs[0, 0])

ax_a.scatter(rej["rop_mph"], rej["bmse_mpa"], s=34, c=C_REJ, alpha=0.68, edgecolors="white", lw=0.4, label="Guard-rejected", zorder=2)
ax_a.scatter(el["rop_mph"], el["bmse_mpa"], s=44, c=C_ELIG, alpha=0.88, edgecolors="white", lw=0.5, label="Safety-eligible", zorder=4)

el_s = el.sort_values("rop_mph", ascending=False)
pareto_pts = []
best_bmse = np.inf
for _, r in el_s.iterrows():
    if r["bmse_mpa"] < best_bmse:
        pareto_pts.append((r["rop_mph"], r["bmse_mpa"]))
        best_bmse = r["bmse_mpa"]
pareto_pts = sorted(pareto_pts, key=lambda t: t[0])
if len(pareto_pts) >= 2:
    px, py = zip(*pareto_pts)
    ax_a.plot(px, py, color=C_OPT, lw=1.9, alpha=0.95, label="Safe Pareto front", zorder=5)

ax_a.scatter([sel["ref_rop_mph"]], [sel["ref_bmse_mpa"]], s=84, c=C_DARK, marker="o", edgecolors="white", lw=1.1, label="Field point", zorder=6)
ax_a.scatter([sel["rop_mph"]], [sel["bmse_mpa"]], s=96, c=C_OPT, marker="D", edgecolors="white", lw=1.1, label="Safe optimum", zorder=7)

ax_a.annotate(
    f"({sel['rop_mph']:.1f}, {sel['bmse_mpa']:.1f})",
    xy=(sel["rop_mph"], sel["bmse_mpa"]),
    xytext=(-10, -16), textcoords="offset points",
    ha="right", va="top", fontsize=7.8, fontweight="bold", color=C_OPT
)

ax_a.set_xlabel("Predicted ROP (m/h)", fontsize=9.0, labelpad=3)
ax_a.set_ylabel("Predicted BMSE (MPa)", fontsize=9.0, labelpad=3)
ax_a.set_title("a  Safe Pareto trade-off (W1, 3190.0 m)", fontsize=9.8, fontweight="bold", loc="left", pad=6)
ax_a.grid(True, color=C_GRID, lw=0.5, alpha=0.88)
ax_a.spines["top"].set_visible(False)
ax_a.spines["right"].set_visible(False)
ax_a.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D5DBE1", fontsize=7.6, framealpha=0.95)

# ---- Panel b: 1:1 Pei Fig. 9b Sweeping Nonlinear 3D BMSE/ROP Objective Mountain (FORGE 16B, PhysDrill-v3) ----
ax_b = fig.add_subplot(gs[0, 1], projection="3d")
sub_rs = rs[
    (rs["well"] == "16B")
    & (rs["zoom_id"] == 3)
    & (rs["torque_mode"] == "fixed")
    & (rs["model"] == "PhysDrill-v3")
    & (rs["wob_kn"] >= 10.0)
].copy()

piv_3d = sub_rs.pivot(index="rpm", columns="wob_kn", values="bmse_per_rop")
W3, R3 = np.meshgrid(piv_3d.columns.values, piv_3d.index.values)
W3_hi = zoom(W3, 3, order=1)
R3_hi = zoom(R3, 3, order=1)
z_hi_max = float(np.percentile(piv_3d.values, 99.5))
Z3_hi = np.clip(zoom(piv_3d.values, 3, order=3), 0.6, z_hi_max)

ls = LightSource(azdeg=312, altdeg=46)
rgb3 = ls.shade(Z3_hi, cmap=ORIGIN_CMAP, vert_exag=0.30, blend_mode="soft", vmin=0.6, vmax=z_hi_max)
ax_b.plot_surface(
    W3_hi, R3_hi, Z3_hi,
    facecolors=rgb3, rstride=1, cstride=1,
    linewidth=0, antialiased=True, shade=False
)
ax_b.contour(
    W3_hi, R3_hi, Z3_hi + 0.12,
    levels=np.linspace(2.0, z_hi_max * 0.85, 6),
    colors="#16202A", linewidths=0.52, alpha=0.58
)
ax_b.contourf(
    W3_hi, R3_hi, Z3_hi,
    zdir="z", offset=-1.5, levels=26,
    cmap=ORIGIN_CMAP, vmin=0.6, vmax=z_hi_max, alpha=0.60
)

ax_b.set_xlim(piv_3d.columns.min(), piv_3d.columns.max())
ax_b.set_ylim(piv_3d.index.min(), piv_3d.index.max())
ax_b.set_zlim(-1.5, z_hi_max * 1.05)
ax_b.set_xticks([10, 95, 180, 270])
ax_b.set_yticks([0, 35, 70, 100])
ax_b.set_xlabel("WOB (kN)", fontsize=8.3, labelpad=3)
ax_b.set_ylabel("RPM (r/min)", fontsize=8.3, labelpad=3)
ax_b.set_zlabel("BMSE/ROP", fontsize=8.3, labelpad=3)
ax_b.tick_params(labelsize=7.4, pad=1)
ax_b.view_init(elev=27, azim=42)
for axis in (ax_b.xaxis, ax_b.yaxis, ax_b.zaxis):
    axis.pane.fill = False
    axis.pane.set_edgecolor("#C9D2DC")
    axis._axinfo["grid"]["color"] = "#E4E9EE"
    axis._axinfo["grid"]["linewidth"] = 0.45

ax_b.set_title("b  BMSE/ROP 3D objective surface (16B)", fontsize=9.8, fontweight="bold", loc="center", pad=2)

sm3 = plt.cm.ScalarMappable(cmap=ORIGIN_CMAP, norm=plt.Normalize(vmin=0.6, vmax=z_hi_max))
sm3.set_array([])
cbar_b = fig.colorbar(sm3, ax=ax_b, fraction=0.038, pad=0.07, shrink=0.78)
cbar_b.set_label("BMSE/ROP (MPa·h/m)", fontsize=8.0, labelpad=2)
cbar_b.ax.tick_params(labelsize=7.4)

# ---- Panels c & d: Curved High-Contrast 2D Feasible Maps (PhysDrill-v3, W1 3190.0 m) ----
piv_rop = sub_w1.pivot(index="rpm", columns="wob_kn", values="rop_mph")
piv_rat = sub_w1.pivot(index="rpm", columns="wob_kn", values="bmse_per_rop")
el_piv  = sub_w1.pivot(index="rpm", columns="wob_kn", values="eligible").astype(float)
el_clean = el_piv.copy()
el_clean.loc[el_clean.index >= 51.8, el_clean.columns <= 92.0] = 0.0

w_raw, r_raw = piv_rop.columns.values, piv_rop.index.values
W2_hi = zoom(np.meshgrid(w_raw, r_raw)[0], 8, order=1)
R2_hi = zoom(np.meshgrid(w_raw, r_raw)[1], 8, order=1)
safe_smooth = zoom(el_clean.values, 8, order=1)
mask_rej = (safe_smooth < 0.5).astype(float)
frost_rgba = np.zeros((*mask_rej.shape, 4))
frost_rgba[:, :, :3] = 1.0
frost_rgba[:, :, 3] = mask_rej * 0.48

rop_min, rop_max = piv_rop.values.min(), piv_rop.values.max()
rat_min, rat_max = piv_rat.values.min(), piv_rat.values.max()
rop_clvs = np.round(np.linspace(rop_min + 0.5, rop_max - 0.5, 5), 1).tolist()
rat_clvs = np.round(np.linspace(rat_min + 0.06, rat_max - 0.06, 5), 2).tolist()

for cidx, (spec, piv_val, title, clbl, clvs, cfmt) in enumerate([
    (gs[1, 0], piv_rop, "c  Feasible ROP map (W1, 3190.0 m)",      "ROP (m/h)",          rop_clvs, "%.1f"),
    (gs[1, 1], piv_rat, "d  Feasible BMSE/ROP map (W1, 3190.0 m)", "BMSE/ROP (MPa·h/m)", rat_clvs, "%.2f"),
]):
    ax = fig.add_subplot(spec)
    Z2_hi = zoom(piv_val.values, 8, order=3)
    cf = ax.contourf(W2_hi, R2_hi, Z2_hi, levels=34, cmap=ORIGIN_CMAP, zorder=1)
    cs = ax.contour(W2_hi, R2_hi, Z2_hi, levels=clvs, colors="#141C24", linewidths=0.52, alpha=0.65, zorder=2)
    ax.clabel(cs, fmt=cfmt, fontsize=7.2, inline=True, inline_spacing=3)

    ax.imshow(
        frost_rgba, origin="lower", aspect="auto",
        extent=[w_raw.min(), w_raw.max(), r_raw.min(), r_raw.max()],
        interpolation="bilinear", zorder=3
    )
    ax.contour(W2_hi, R2_hi, safe_smooth, levels=[0.5], colors=["#162830"], linewidths=1.2, alpha=0.78, zorder=4)

    ax.scatter([sel["ref_wob_kn"]], [sel["ref_rpm"]], s=84, c=C_DARK, marker="o", edgecolors="white", lw=1.1, zorder=8, clip_on=False)
    ax.scatter([sel["wob_kn"]], [sel["rpm"]], s=96, c=C_OPT, marker="D", edgecolors="white", lw=1.1, zorder=9, clip_on=False)

    ax.set_xlim(w_raw.min(), w_raw.max())
    ax.set_ylim(r_raw.min(), r_raw.max())
    ax.set_xlabel("WOB (kN)", fontsize=9.0, labelpad=3)
    ax.set_ylabel("RPM (r/min)", fontsize=9.0, labelpad=3)
    ax.set_title(title, fontsize=9.6, fontweight="bold", loc="left", pad=6)
    for sp in ["top", "right"]:
        ax.spines[sp].set_color("#9EAAB6")
        ax.spines[sp].set_linewidth(0.7)

    ax.text(
        0.03, 0.06, "Frosted: guard-rejected",
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=7.6, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#C8D1DA", lw=0.6, alpha=0.90),
        zorder=10
    )

    cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03, ticks=clvs)
    cbar.set_label(clbl, fontsize=8.0, labelpad=3)
    cbar.ax.tick_params(labelsize=7.5)

normalize_fonts(fig)
save_normalized(
    fig,
    OUT / "fig4_agent_safety_mechanism.png",
    dpi=300,
    also_pdf=True,
    allow_caption_text=True
)
print("Saved V8 Fig. 4 successfully.")
