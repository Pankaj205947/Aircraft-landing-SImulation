"""Read one frame of the dataset and draw camera + Near and Far range-Doppler maps.

    python3 experiments/pulsed_radar_rd/scripts/show_sample.py                 # all sample frames
    python3 experiments/pulsed_radar_rd/scripts/show_sample.py 450             # one frame
    python3 experiments/pulsed_radar_rd/scripts/show_sample.py 450 --data dataset   # full dataset

Writes samples/preview_NNNN.png. Needs numpy, scipy, matplotlib (opencv not needed).
Also a minimal example of how to read the files for a downstream task (see load_frame).
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.io as sio  # noqa: E402

EXP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SAMPLES = os.path.join(EXP, "samples")

# truth_id classes of a CFAR detection: colour + marker shape (shape keeps them apart without colour)
CLASSES = [("object / scenery (truth_id > 0)", lambda t: t > 0, "#2a7de1", "o"),
           ("ground clutter (truth_id = -1)", lambda t: t == -1, "#e8860c", "s"),
           ("false alarm (truth_id = 0)", lambda t: t == 0, "#d6336c", "X")]


def load_frame(data_dir, frame):
    """Everything a downstream task typically needs for one frame, as plain numpy arrays."""
    f = f"{frame:04d}"
    ld = lambda *p: sio.loadmat(os.path.join(data_dir, *p), squeeze_me=True)  # noqa: E731
    out = {"gt": ld("ground_truth", f"gt_{f}.mat"),
           "lidar": ld("lidar", f"lidar_{f}.mat"),
           "radar_near": ld("radar_near", f"radar_near_{f}.mat"),     # detection list (Python model)
           "radar_far": ld("radar_far", f"radar_far_{f}.mat"),
           "camera_png": os.path.join(data_dir, "camera", f"frame_{f}.png")}
    for mode in ("near", "far"):                                     # signal-level maps (MATLAB)
        p = os.path.join(data_dir, f"radar_{mode}_rd", f"radar_{mode}_rd_{f}.mat")
        out[f"rd_{mode}"] = sio.loadmat(p, squeeze_me=True) if os.path.exists(p) else None
    return out


def draw_rd(ax, m, title, max_range=None):
    M, r, v = m["rd_map_db"], m["rd_range_axis_m"], m["rd_velocity_axis_mps"]
    if max_range is not None:
        keep = r <= max_range
        M, r = M[keep], r[keep]
    im = ax.imshow(M, origin="lower", aspect="auto", cmap="Greys_r", vmin=0, vmax=40,
                   extent=[v[0], v[-1], r[0] / 1e3, r[-1] / 1e3], interpolation="nearest")
    w = m["waveform"]
    vu = float(w["lambda"]) * float(w["prf"]) / 4                  # unambiguous range rate
    lab = np.atleast_2d(m["scatterer_labels"])
    if lab.size:
        # labels hold the TRUE range rate; the map shows it aliased into +/- vu (matters in Far mode)
        vlab = np.mod(lab[:, 3] + vu, 2 * vu) - vu
        ax.scatter(vlab, lab[:, 2] / 1e3, s=60, facecolors="none", edgecolors="#2fb344",
                   linewidths=1.0, label="true scatterer position")
    det = np.atleast_2d(m["cfar_detections"])
    if det.size:
        for name, sel, col, mk in CLASSES:
            k = sel(det[:, 4])
            if k.any():
                ax.scatter(det[k, 1], det[k, 0] / 1e3, s=16, c=col, marker=mk,
                           edgecolors="white", linewidths=0.4, label=f"CFAR: {name}")
    ax.set_xlabel("range rate [m/s]  (negative = closing)")
    ax.set_ylabel("range [km]")
    ax.set_title(title, fontsize=10)
    ax.set_ylim(r[0] / 1e3, r[-1] / 1e3)
    return im


def preview(data_dir, frame, out_png):
    d = load_frame(data_dir, frame)
    g = d["gt"]
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1.45, 1, 1]})
    img = plt.imread(d["camera_png"])
    axs[0].imshow(img)
    axs[0].axis("off")
    x, _, z = np.asarray(g["aircraft_pos"], float)
    axs[0].set_title(f"frame {frame}  |  {g['phase']}  |  x = {x:.0f} m from threshold, height {z - 3:.0f} m",
                     fontsize=10)
    im = None
    for ax, mode in zip(axs[1:], ("near", "far")):
        m = d[f"rd_{mode}"]
        if m is None:
            ax.text(0.5, 0.5, f"no radar_{mode}_rd map", ha="center", transform=ax.transAxes)
            continue
        det = np.atleast_2d(m["cfar_detections"])
        mr = None
        if mode == "far":       # Far map covers 37 km; show the part that holds the scene
            rr = np.atleast_2d(m["scatterer_labels"])[:, 2]
            mr = max(5000.0, 1.3 * rr.max()) if rr.size else 8000.0
        n = det.shape[0] if det.size else 0
        title = f"{mode.capitalize()} radar range-Doppler map ({n} CFAR detections)"
        if mode == "far":
            title += f"\nshown to {mr / 1e3:.1f} km of 37 km; range rate aliased into +/-33 m/s"
        im = draw_rd(ax, m, title, mr)
    h, lab = axs[1].get_legend_handles_labels()
    h2, lab2 = axs[2].get_legend_handles_labels()
    for hh, ll in zip(h2, lab2):
        if ll not in lab:
            h.append(hh); lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.subplots_adjust(left=0.01, right=0.92, bottom=0.2, top=0.92, wspace=0.25)
    if im is not None:
        cax = fig.add_axes([0.935, 0.2, 0.01, 0.72])
        fig.colorbar(im, cax=cax).set_label("power over noise [dB]")
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    print("wrote", out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="*", type=int)
    ap.add_argument("--data", default=SAMPLES, help="dataset folder (default: the samples)")
    ap.add_argument("--out", default=SAMPLES)
    a = ap.parse_args()
    frames = a.frames or sorted(int(os.path.basename(p)[3:7])
                                for p in glob.glob(os.path.join(a.data, "ground_truth", "gt_*.mat")))
    for fr in frames:
        preview(a.data, fr, os.path.join(a.out, f"preview_{fr:04d}.png"))


if __name__ == "__main__":
    main()
