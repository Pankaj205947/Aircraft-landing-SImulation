"""python3 experiments/pulsed_radar_rd/scripts/export_clutter_points.py [DATASET_DIR] [FRAMES...]

Python's ground-clutter CNR (ConstantGammaClutter.cnr) at test points on the runway (asphalt) and on
the grass beside it, for the Near radar in the given frames. Each point is a stationary ground cell
looked at with the beam steered on it, the same definition Python uses for an object's cell.
MATLAB `pulsed_radar_rd([], [], 'CnrPoints', true)` simulates the clutter at the same points from
ground patches and compares (experiments/pulsed_radar_rd/results/matlab_pulsed_clutter_points.csv).

Writes experiments/pulsed_radar_rd/results/clutter_points.csv.
"""
import csv
import math
import os
import sys

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")              # repository root
sys.path.insert(0, os.path.join(ROOT, "scripts"))         # landing_sim package
from landing_sim.geometry import sensor_pose  # noqa: E402
from landing_sim.scene import Scene  # noqa: E402
from landing_sim.sensors.radar import Atmosphere, ConstantGammaClutter, Radar, sensor_az_el  # noqa: E402


FRAMES = [337, 398, 450, 459, 480, 520, 650, 700]
AHEAD_M = [80.0, 150.0, 300.0, 600.0, 1000.0, 1500.0]       # ground distance ahead of the aircraft
LATERAL_M = {"asphalt": [0.0, 15.0], "grass": [-120.0, 90.0]}   # y of the test points


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "dataset")
    frames = [int(f) for f in sys.argv[2:]] or FRAMES
    cal = sio.loadmat(os.path.join(ds, "calibration_metadata.mat"), squeeze_me=True, struct_as_record=False)
    T = np.asarray(cal["RadarNear"].T_body, dtype=float)
    radar = Radar.near(None, atmosphere=Atmosphere(float(cal["RadarNear"].RainRate_mmh)))
    cfg, scene, clutter = radar.config, Scene(targets=[], world_sdf=None), ConstantGammaClutter()
    rows = []
    for fr in frames:
        gt = sio.loadmat(os.path.join(ds, "ground_truth", f"gt_{fr:04d}.mat"), squeeze_me=True)
        o, R_ws = sensor_pose(np.asarray(gt["aircraft_pos"], float), np.asarray(gt["aircraft_rpy"], float), T)
        v = np.asarray(gt["aircraft_vel"], float)
        for surf, ys in LATERAL_M.items():
            for y in ys:
                for a in AHEAD_M:
                    p = np.array([o[0] + a, y, scene.runway.z])
                    if scene.runway.surface_at(p[0], p[1]) != surf:
                        continue
                    rel = p - o
                    r = float(np.linalg.norm(rel))
                    az, el = sensor_az_el(p, o, R_ws)
                    if not (2 * cfg.blind_range <= r <= cfg.max_range and abs(az) <= cfg.az_fov and abs(el) <= cfg.el_fov):
                        continue
                    vr = float(rel @ (-v) / r)
                    cnr = clutter.cnr(radar, scene, o, R_ws, v, rel, r, el, vr)
                    rows.append([fr, surf, *p, r, az, el, vr, 10 * math.log10(max(cnr, 1e-30))])
    out = os.path.join(HERE, "..", "results", "clutter_points.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "surface", "x_m", "y_m", "z_m", "range_m", "az_deg", "el_deg", "vr_mps", "python_cnr_db"])
        w.writerows(rows)
    n = {s: sum(r[1] == s for r in rows) for s in LATERAL_M}
    print(f"{len(rows)} clutter test points ({n}) -> {out}")


if __name__ == "__main__":
    main()
