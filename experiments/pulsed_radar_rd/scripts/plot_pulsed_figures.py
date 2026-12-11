"""python3 experiments/pulsed_radar_rd/scripts/plot_pulsed_figures.py [FRAME_A FRAME_B]   (after matlab pulsed_radar_rd)
Slide figures for the pulse-Doppler work:
  experiments/pulsed_radar_rd/docs/fig_pulsed_rd.pdf      two signal-level range-Doppler maps with truth and CFAR detections
  experiments/pulsed_radar_rd/docs/fig_pulsed_checks.pdf  blind-zone self-test, per-scatterer SNR and clutter CNR (IQ vs Python)"""
import csv
import os
import sys

import matplotlib
import numpy as np
import scipy.io as sio
from matplotlib.colors import LinearSegmentedColormap

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
A = os.path.join(EXP, "..", "..")                       # repository root (dataset/)
FRAMES = [int(f) for f in sys.argv[1:]] or [450, 700]
INK, INK2, GRID = "#1f1f1f", "#5f5f5f", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cfe3f8", "#7fb3ea", BLUE, "#0b3d7a"])

# ------------------------------------------------------------------ range-Doppler maps
def load(fr):
    m = sio.loadmat(f"{A}/dataset/radar_near_rd/radar_near_rd_{fr:04d}.mat", squeeze_me=True)
    return m, np.clip(m["rd_map_db"], 0, 60), m["rd_range_axis_m"], m["rd_velocity_axis_mps"]


def pooled(rd, r, v, vlim, pr=8, pv=4):
    """Max over blocks of pr range x pv Doppler cells: every echo stays visible at slide size."""
    k = (v >= vlim[0]) & (v <= vlim[1])
    rd, v = rd[:, k], v[k]
    nr, nv = rd.shape[0] // pr * pr, rd.shape[1] // pv * pv
    P = rd[:nr, :nv].reshape(nr // pr, pr, nv // pv, pv).max(axis=(1, 3))
    return P, r[:nr].reshape(-1, pr).mean(1), v[:nv].reshape(-1, pv).mean(1)


def style(ax, title):
    ax.set_title(title, fontsize=8.5, loc="left", color=INK)
    ax.set_xlabel("range rate [m/s]")


F1, F2 = FRAMES
fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.9), gridspec_kw=dict(width_ratios=[1, 1, 1]))
m, rd, r, v = load(F1)
P, rp, vp = pooled(rd, r, v, (-90, 5))
im = axs[0].pcolormesh(vp, rp, P, cmap=SEQ, vmin=0, vmax=60, shading="auto", rasterized=True)
style(axs[0], f"(a) frame {F1}, whole map")
axs[0].set_ylabel("range [m]")
Z = dict(r=(480, 660), v=(-54, -38))
axs[0].add_patch(plt.Rectangle((Z["v"][0], Z["r"][0]), Z["v"][1] - Z["v"][0], Z["r"][1] - Z["r"][0],
                               fill=False, ec=ORANGE, lw=1.2))
kr = (r >= Z["r"][0]) & (r <= Z["r"][1]); kv = (v >= Z["v"][0]) & (v <= Z["v"][1])
axs[1].pcolormesh(v[kv], r[kr], rd[np.ix_(kr, kv)], cmap=SEQ, vmin=0, vmax=60, shading="auto", rasterized=True)
lab = np.atleast_2d(m["scatterer_labels"])
z = (lab[:, 2] > Z["r"][0]) & (lab[:, 2] < Z["r"][1]) & (lab[:, 3] > Z["v"][0]) & (lab[:, 3] < Z["v"][1])
axs[1].plot(lab[z, 3], lab[z, 2], ls="none", marker="o", ms=9, mfc="none", mec=ORANGE, mew=0.9, label="scatterer truth")
axs[1].legend(loc="lower right", fontsize=7, frameon=True, framealpha=0.9)
style(axs[1], "(b) zoom, full resolution")
for sp in axs[1].spines.values():
    sp.set_edgecolor(ORANGE)
m2, rd2, r2, v2 = load(F2)
P2, rp2, vp2 = pooled(rd2, r2, v2, (-90, 5))
axs[2].pcolormesh(vp2, rp2, P2, cmap=SEQ, vmin=0, vmax=60, shading="auto", rasterized=True)
lab2 = np.atleast_2d(m2["scatterer_labels"])
deb = lab2[lab2[:, 0] == 2]
if deb.size:
    axs[2].plot(deb[:, 3], deb[:, 2], ls="none", marker="o", ms=11, mfc="none", mec=ORANGE, mew=1.2)
    axs[2].annotate("runway debris:\nground bounce\ncancels the echo", (deb[0, 3], deb[0, 2]),
                    xytext=(-80, 150), fontsize=7, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
style(axs[2], f"(c) frame {F2}, whole map")
cb = fig.colorbar(im, ax=list(axs), fraction=0.025, pad=0.02)
cb.set_label("dB over noise", color=INK)
cb.outline.set_edgecolor(INK2)
fig.savefig(f"{EXP}/docs/fig_pulsed_rd.pdf", bbox_inches="tight", dpi=200)
fig.savefig(f"{EXP}/docs/fig_pulsed_rd.png", bbox_inches="tight", dpi=200)

# ------------------------------------------------------------------ checks
ec = list(csv.DictReader(open(f"{EXP}/results/matlab_pulsed_eclipsing.csv")))
blind = 29.98
x = np.array([float(e["range_m"]) for e in ec])
iq = np.array([float(e["iq_loss_db"]) for e in ec])
xs = np.linspace(0.5, 60, 400)
f = np.clip((np.minimum(2 * xs / 3e8 + 0.2e-6, 50e-6) - np.maximum(2 * xs / 3e8, 0.2e-6)) / 0.2e-6, 1e-6, 1)
sc = [s for s in csv.DictReader(open(f"{EXP}/results/matlab_pulsed_scatterers.csv")) if float(s["python_snr_db"]) > 15]
py = np.array([float(s["python_snr_db"]) for s in sc])
mq = np.array([float(s["iq_snr_db"]) for s in sc])

cl = list(csv.DictReader(open(f"{EXP}/results/matlab_pulsed_clutter_points.csv")))

fig, axs = plt.subplots(1, 3, figsize=(10.4, 2.8))
for ax in axs:
    ax.grid(True, color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
ax = axs[0]
ax.axvspan(0, blind, color=GRID, alpha=0.6, lw=0)
ax.plot(xs, 20 * np.log10(f), color=INK2, lw=2, label="Python model  20 log$_{10}$ f")
ax.plot(x, iq, ls="none", marker="o", ms=6, mfc=BLUE, mec="white", mew=1, label="MATLAB IQ, receiver blanked")
ax.text(blind / 2, -21.5, "blind zone\nc·τ/2 = 30 m", ha="center", va="bottom", fontsize=8, color=INK2)
ax.set_xlim(0, 60)
ax.set_ylim(-22, 2)
ax.set_xlabel("target range [m]")
ax.set_ylabel("SNR loss [dB]")
ax.set_title("Blind zone (Near, τ = 0.2 µs)", fontsize=9, loc="left", color=INK)
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.45), fontsize=7.5, frameon=False)
ax = axs[1]
lim = (15, 75)
ax.fill_between(lim, np.array(lim) - 2, np.array(lim) + 2, color=GRID, alpha=0.8, lw=0)
ax.plot(lim, lim, color=INK2, lw=0.8, ls=(0, (4, 3)))
ax.plot(py, mq, ls="none", marker="o", ms=4.5, mfc=BLUE, mec="white", mew=0.8)
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel("Python SNR (dataset) [dB]")
ax.set_ylabel("measured in IQ map [dB]")
ax.set_title(f"SNR of {len(py)} isolated scatterers (±2 dB shaded)", fontsize=9, loc="left", color=INK)
ax = axs[2]
lim = (-12, 45)
ax.fill_between(lim, np.array(lim) - 3, np.array(lim) + 3, color=GRID, alpha=0.8, lw=0)
ax.plot(lim, lim, color=INK2, lw=0.8, ls=(0, (4, 3)))
for surf, col, lab in (("asphalt", INK, "runway (asphalt)"), ("grass", BLUE, "grass")):
    k = [c for c in cl if c["surface"] == surf]
    ax.plot([float(c["python_cnr_db"]) for c in k], [float(c["iq_cnr_db"]) for c in k], ls="none", marker="o",
            ms=4.5, mfc=col, mec="white", mew=0.8, label=f"{lab} ({len(k)})")
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel("Python CNR [dB]")
ax.set_ylabel("measured in IQ [dB]")
ax.set_title("Ground clutter, runway vs grass (±3 dB)", fontsize=9, loc="left", color=INK)
ax.legend(loc="upper left", fontsize=7.5, frameon=False)
fig.tight_layout()
fig.savefig(f"{EXP}/docs/fig_pulsed_checks.pdf", bbox_inches="tight")
fig.savefig(f"{EXP}/docs/fig_pulsed_checks.png", bbox_inches="tight", dpi=200)
d = mq - py
print(f"{len(d)} scatterers: mean {d.mean():+.2f} rms {np.sqrt((d**2).mean()):.2f} median|d| {np.median(np.abs(d)):.2f} "
      f"within 2 dB {100*np.mean(np.abs(d) < 2):.0f}% max {np.abs(d).max():.2f}")
